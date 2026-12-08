"""Offline, point-in-time ETH v5 replay using public Binance futures candles."""
import argparse
import json
import os
import sys
import time
from functools import partial
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('OMP_NUM_THREADS', '1')
import pandas as pd
import requests

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import live_engine as engine

START=pd.Timestamp('2026-11-28',tz='Asia/Jakarta').tz_convert('UTC')
END=pd.Timestamp('2026-12-09',tz='Asia/Jakarta').tz_convert('UTC')


def retry(fn):
    for attempt in range(4):
        try: return fn()
        except (requests.RequestException,RuntimeError):
            if attempt==3: raise
            time.sleep(.3*(attempt+1))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rr',type=float,choices=(.30,.35,.40),default=.40)
    parser.add_argument('--cutoff',type=pd.Timestamp,help='Timezone-aware last completed hour')
    args=parser.parse_args()
    if args.cutoff is not None and (args.cutoff.tzinfo is None or args.cutoff != args.cutoff.floor('h')):
        parser.error('--cutoff must be a timezone-aware hour boundary')
    name='results_eth_v5_nov28_dec08' if args.rr==.40 else f'results_eth_v5_nov28_dec08_rr_{args.rr:.2f}'
    out=ROOT/'experiments'/name; out.mkdir(exist_ok=True)
    remote=retry(lambda:engine._request_json_with_fallback(engine.FUTURES_HOSTS,'/fapi/v1/time',{}))
    now=pd.Timestamp(remote['serverTime'],unit='ms',tz='UTC')
    cutoff=min(END,now.floor('h'),args.cutoff or END)
    hours=int((cutoff-START)/pd.Timedelta(hours=1))
    assert hours>0
    end_ms=int(cutoff.timestamp()*1000)+500
    specs={('spot','1h'):600+hours,('futures','1h'):600+hours,
           ('futures','15m'):1400+4*hours,('futures','4h'):300+hours//4+2,
           ('futures','1d'):420+hours//24+2}
    history={(market,tf):retry(lambda:engine.fetch_closed_klines(market,'ETHUSDT',tf,n,end_ms))
             for (market,tf),n in specs.items()}
    funding_raw=retry(lambda:engine._request_json_with_fallback(engine.FUTURES_HOSTS,'/fapi/v1/fundingRate',
        {'symbol':'ETHUSDT','limit':200,'endTime':end_ms}))
    funding=pd.DataFrame({'calc_time':pd.to_datetime([r['fundingTime'] for r in funding_raw],unit='ms',utc=True),
                          'last_funding_rate':[float(r['fundingRate']) for r in funding_raw]}).sort_values('calc_time')
    bars=history['futures','1h'].set_index('open_time')
    expected=pd.date_range(START-pd.Timedelta(hours=1),cutoff-pd.Timedelta(hours=1),freq='h')
    assert expected.isin(bars.index).all(), 'Missing futures candles in requested window'
    model=engine.BtcAiV2Predictor(ROOT/'artifacts_eth_v5')
    assert model.cfg['min_dynamic_rr']==.40
    model.cfg['min_dynamic_rr']=args.rr  # Offline instance only; deployed JSON is untouched.
    for m in [*model.lgb_long,*model.lgb_short,*(m for group in model.q_models.values() for m in group)]:
        m.predict=partial(m.predict,num_threads=1)
    for m in (model.cb_long,model.cb_short): m.predict_proba=partial(m.predict_proba,thread_count=1)
    reports=[]
    for stamp in expected[1:]:
        def candles(market,symbol,interval,limit,now_ms):
            df=history[market,interval]
            return df[df.close_time<stamp].tail(limit).copy()
        with patch.object(engine,'fetch_closed_klines',candles), \
             patch.object(engine,'fetch_live_funding_rate',return_value=funding[funding.calc_time<=stamp].tail(120)), \
             patch.object(engine,'fetch_latest_open_price',return_value=(float(bars.loc[stamp,'open']),stamp.isoformat())):
            p=model.run_live_inference()
        assert p['dataSourceMode']=='FULL_FUTURES_SPOT'
        assert pd.Timestamp(p['barOpenTime'])==stamp-pd.Timedelta(hours=1)
        reports.append(dict(entry_time=stamp,decision=p['decision'],reason=p['decisionReason'],
                            rr=p['rawContext']['predRr'],entry=p['entryPrice'],tp=p['tpPrice'],sl=p['slPrice'],
                            tp_pct=p['tpPct'],sl_pct=p['slPct'],size=p['recommendedPosSize'],horizon=p['horizonBars']))
    sig=pd.DataFrame(reports)
    sig.to_csv(out/'signals.csv',index=False)
    results=[]
    for slots in (1,2):
        opened=[]; trades=[]; equity=peak=1.; dd=0.; skipped=0
        for p in sig.itertuples(index=False):
            for position in opened[:]:
                prev=p.entry_time-pd.Timedelta(hours=1)
                bar=bars.loc[prev]; long=position['side']=='LONG'
                stop=bar.low<=position['sl'] if long else bar.high>=position['sl']
                take=bar.high>=position['tp'] if long else bar.low<=position['tp']
                expired=(p.entry_time-position['entry_time']).total_seconds()>=position['horizon']*3600
                if not(stop or take or expired): continue
                raw=-position['sl_pct'] if stop else (position['tp_pct'] if take else (bar.close/position['entry']-1)*(1 if long else -1))
                pnl=position['notional']*(raw-.0014); equity+=pnl
                position.update(exit_time=p.entry_time,status='SL' if stop else ('TP' if take else 'TIME'),pnl=pnl)
                opened.remove(position)
            peak=max(peak,equity); dd=max(dd,1-equity/peak)
            if p.decision not in ('LONG','SHORT'): continue
            if len(opened)>=slots: skipped+=1; continue
            size=min(p.size,1/slots,1-sum(item['size_fraction'] for item in opened))
            if size<=0: skipped+=1; continue
            position=dict(entry_time=p.entry_time,side=p.decision,entry=p.entry,tp=p.tp,sl=p.sl,tp_pct=p.tp_pct,
                          sl_pct=p.sl_pct,horizon=p.horizon,size_fraction=size,notional=size*equity,status='OPEN')
            opened.append(position); trades.append(position)
        # Consume the last complete candle without adding a signal whose entry candle is not closed.
        for position in opened[:]:
            bar=bars.loc[cutoff-pd.Timedelta(hours=1)]; long=position['side']=='LONG'
            stop=bar.low<=position['sl'] if long else bar.high>=position['sl']
            take=bar.high>=position['tp'] if long else bar.low<=position['tp']
            expired=(cutoff-position['entry_time']).total_seconds()>=position['horizon']*3600
            mark=(bar.close/position['entry']-1)*(1 if long else -1)
            if stop or take or expired:
                raw=-position['sl_pct'] if stop else position['tp_pct'] if take else mark
                pnl=position['notional']*(raw-.0014); equity+=pnl
                position.update(exit_time=cutoff,status='SL' if stop else ('TP' if take else 'TIME'),pnl=pnl)
                opened.remove(position)
            else: position['unrealized_before_cost']=position['notional']*mark
        peak=max(peak,equity);dd=max(dd,1-equity/peak)
        closed=[p for p in trades if p['status']!='OPEN']; wins=sum(p['pnl']>0 for p in closed)
        results.append(dict(slots=slots,signals=int(sig.decision.isin(['LONG','SHORT']).sum()),skipped=skipped,
                            entered=len(trades),closed=len(closed),open=len(opened),wins=wins,wr=wins/len(closed) if closed else None,
                            nr_realized=equity-1,realized_dd=dd,unrealized_before_cost=sum(p['unrealized_before_cost'] for p in opened)))
        pd.DataFrame(trades).to_csv(out/f'trades_{slots}_slots.csv',index=False)
    report=pd.DataFrame(results); report.to_csv(out/'metrics.csv',index=False)
    (out/'protocol.json').write_text(json.dumps(dict(start=str(START),cutoff=str(cutoff),source='Binance public futures and spot API',
        trained_at=model.cfg['trained_at_utc'],min_dynamic_rr=args.rr,
        exit='CryptoSpotter TP/SL/time; SL first; no profit lock',cost=.0014,funding_charged=False),indent=2))
    print(START,cutoff); print(sig.groupby(['decision','reason']).size()); print(report.to_string(index=False))


if __name__=='__main__': main()
