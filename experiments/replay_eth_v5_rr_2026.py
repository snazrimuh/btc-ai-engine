"""Compare fixed ETH v5 RR gates over available 2026 data, without publishing signals."""
import json

import numpy as np
import pandas as pd

from replay_eth_v5_december import ROOT, engine, retry

START = pd.Timestamp('2026-01-01', tz='Asia/Jakarta').tz_convert('UTC')
END = pd.Timestamp('2026-12-08T07:00:00Z')  # Same completed candle as the prior comparison.
HOUR = pd.Timedelta(hours=1)
COST = .0014


def history():
    end_ms = int(END.timestamp() * 1000) + 500
    inputs = {}
    for market, tf, count in [('futures','1h',360),('futures','15m',1440),('futures','4h',91),
                              ('futures','1d',17),('spot','1h',360)]:
        name = f'{"spot_" if market == "spot" else ""}{tf}'
        cache = pd.read_parquet(ROOT / f'data_cache/ETHUSDT_{name}.parquet')
        fresh = retry(lambda: engine.fetch_closed_klines(market,'ETHUSDT',tf,count,end_ms))
        inputs[name] = (pd.concat([cache,fresh]).drop_duplicates('open_time',keep='last')
                        .sort_values('open_time').loc[lambda d:d.close_time<END])
    cached = pd.read_parquet(ROOT/'data_cache/ETHUSDT_funding.parquet')
    raw = retry(lambda: engine._request_json_with_fallback(engine.FUTURES_HOSTS,'/fapi/v1/fundingRate',{
        'symbol':'ETHUSDT','startTime':int(cached.calc_time.max().timestamp()*1000)+1,'endTime':end_ms,'limit':1000}))
    fresh = pd.DataFrame({'calc_time':pd.to_datetime([r['fundingTime'] for r in raw],unit='ms',utc=True),
                          'last_funding_rate':[float(r['fundingRate']) for r in raw]})
    inputs['funding'] = pd.concat([cached,fresh]).drop_duplicates('calc_time',keep='last').sort_values('calc_time')
    assert inputs['funding'].calc_time.max() >= END-pd.Timedelta(hours=24)
    return inputs


def score(inputs, predictor):
    cfg = predictor.cfg
    aligned = engine.align_mtf(engine.handle_1h_gaps(inputs['1h']),inputs['4h'],inputs['1d'],inputs['15m'],
                               inputs['spot_1h'],inputs['funding'])
    features,_ = engine.build_features(aligned)
    frame = features.loc[(features.open_time>=START-HOUR)&(features.open_time<END-HOUR)].copy()
    x = frame[predictor.feature_cols]
    sigma = (frame.atr_14_raw/frame.close).clip(lower=1e-6)
    bears = (frame.macro_mayer_200d<.95)|(frame.macro_dd_365d<-.25)
    bulls = (frame.macro_mayer_200d>1.05)&(frame.macro_dd_365d>-.15)
    score_by_side = {}
    for side, counter_trend in [('long',bears),('short',bulls)]:
        lightgbm = np.mean([m.predict(x,num_threads=4) for m in getattr(predictor,f'lgb_{side}')],axis=0)
        catboost = getattr(predictor,f'cb_{side}').predict_proba(x,thread_count=4)[:,1]
        score_by_side[side]=cfg['lgb_weight']*lightgbm+cfg['cb_weight']*catboost-cfg['macro_counter_penalty']*counter_trend
        mfe=np.mean([m.predict(x,num_threads=4) for m in predictor.q_models[f'mfe_{side}']],axis=0)
        mae=np.mean([m.predict(x,num_threads=4) for m in predictor.q_models[f'mae_{side}']],axis=0)
        frame[f'tp_{side}']=np.clip(mfe*sigma,*cfg['dyn_tp_clamp'])
        frame[f'sl_{side}']=np.clip(np.maximum(mae+cfg['sl_buffer_atr'],cfg['sl_floor_atr'])*sigma,*cfg['dyn_sl_clamp'])
    long,short=score_by_side['long'],score_by_side['short']
    frame['side']=np.select([(long>=cfg['prob_threshold'])&(long-short>=cfg['prob_margin']),
                            (short>=cfg['prob_threshold'])&(short-long>=cfg['prob_margin'])],[1,-1],default=0)
    frame=frame[frame.side.ne(0)].copy()
    frame['entry_time']=frame.open_time+HOUR
    frame['tp']=np.where(frame.side.eq(1),frame.tp_long,frame.tp_short)
    frame['sl']=np.where(frame.side.eq(1),frame.sl_long,frame.sl_short)
    frame['rr']=frame.tp/(frame.sl+1e-12)
    # The ETH settings and stop range in this run saturate the 50%-equity slot cap.
    minimum_sizing=cfg['risk_per_trade']*min(cfg['conf_low_mult'],cfg['conf_mid_mult'],cfg['conf_high_mult'])*.85
    assert minimum_sizing/max(cfg['dyn_sl_clamp'])>=.50
    return frame[['entry_time','side','tp','sl','rr']]


def replay(bars, signals, threshold, horizon, funding, *, slots=2, fraction=.5, gross_cap=None, cost=COST):
    entries=signals[signals.rr.ge(threshold)].set_index('entry_time')
    opened=[]; trades=[]; equity=peak=1.; dd=0.; skipped=0; peak_entry_exposure=0.; max_open=0
    for stamp, bar in bars.iterrows():
        if stamp in entries.index:
            p=entries.loc[stamp]
            notional=fraction*equity
            already_open=sum(t['notional'] for t in opened)
            if gross_cap is not None:
                notional=min(notional,gross_cap*equity-already_open)
            if len(opened)>=slots or notional<=1e-12: skipped+=1
            else:
                direction=int(p.side)
                trade=dict(entry_time=stamp,side=direction,rr=p.rr,entry=bar.open,
                           tp_pct=round(p.tp,6),sl_pct=round(p.sl,6),
                           tp=round(bar.open*(1+direction*p.tp),2),sl=round(bar.open*(1-direction*p.sl),2),
                           notional=notional,status='OPEN',funding_ret=0.)
                opened.append(trade); trades.append(trade)
                peak_entry_exposure=max(peak_entry_exposure,(already_open+notional)/equity)
                max_open=max(max_open,len(opened))
        for trade in opened[:]:
            long=trade['side']==1
            stop=bar.low<=trade['sl'] if long else bar.high>=trade['sl']
            take=bar.high>=trade['tp'] if long else bar.low<=trade['tp']
            if stamp>trade['entry_time']:
                trade['funding_ret']+=trade['side']*funding.get(stamp,0.)*bar.open/trade['entry']
            expired=(stamp+HOUR-trade['entry_time'])>=horizon*HOUR
            mark=(bar.close/trade['entry']-1)*trade['side']
            if stop or take or expired:
                raw=-trade['sl_pct'] if stop else trade['tp_pct'] if take else mark
                pnl=trade['notional']*(raw-cost-trade['funding_ret'])
                equity+=pnl
                trade.update(exit_time=stamp+HOUR,status='SL' if stop else 'TP' if take else 'TIME',pnl=pnl)
                opened.remove(trade)
            else: trade['unrealized']=trade['notional']*(mark-trade['funding_ret'])
        peak=max(peak,equity);dd=max(dd,1-equity/peak)
    closed=[t for t in trades if t['status']!='OPEN']; wins=sum(t['pnl']>0 for t in closed)
    return dict(rr=threshold,slots=slots,fraction=fraction,max_open=max_open,peak_entry_exposure=peak_entry_exposure,
                signals=len(entries),skipped=skipped,entered=len(trades),closed=len(closed),
                open=len(opened),wins=wins,wr=wins/len(closed) if closed else None,nr=equity-1,dd=dd,
                unrealized=sum(t['unrealized'] for t in opened)),pd.DataFrame(trades)


def main():
    inputs=history(); predictor=engine.BtcAiV2Predictor(ROOT/'artifacts_eth_v5')
    cfg=predictor.cfg
    assert cfg['cycle_counter_penalty']==cfg['lowvol_penalty']==0
    signal=score(inputs,predictor)
    bars=inputs['1h'].set_index('open_time').loc[START:END-HOUR]
    assert bars.index.equals(pd.date_range(START,END-HOUR,freq='h')) and signal.entry_time.isin(bars.index).all()
    funds=inputs['funding'].groupby(inputs['funding'].calc_time.dt.ceil('h')).last_funding_rate.sum()
    out=ROOT/'experiments/results_eth_v5_rr_2026'; out.mkdir(exist_ok=True)
    rows=[]
    for threshold in (.40,.35,.30):
        row,ledger=replay(bars,signal,threshold,cfg['horizon_bars'],funds)
        rows.append(row); ledger.to_csv(out/f'trades_{threshold:.2f}.csv',index=False)
    report=pd.DataFrame(rows)
    report.to_csv(out/'metrics.csv',index=False); signal.to_csv(out/'candidates.csv',index=False)
    (out/'protocol.json').write_text(json.dumps(dict(start=str(START),cutoff=str(END),cost=COST,
        funding='historical rates, candle open mark proxy',features='batched causal full history, not rolling live warmup',
        exit='CryptoSpotter TP/SL/time, SL priority',trained_at=cfg['trained_at_utc']),indent=2))
    print(report.to_string(index=False))


if __name__=='__main__': main()
