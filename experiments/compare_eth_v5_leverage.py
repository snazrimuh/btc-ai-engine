"""Replay ETH v5 RR 0.40 with one or two positions, offline."""
import ast
import heapq
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from live_engine import BtcAiV2Predictor, align_mtf, build_features, handle_1h_gaps


def candidates():
    model = BtcAiV2Predictor(ROOT / 'artifacts_eth_v5')
    cfg = model.cfg | {'round_trip_cost': .0014}

    def read(tf):
        return pd.read_parquet(ROOT / 'data_cache' / f'ETHUSDT_{tf}.parquet')

    aligned = align_mtf(handle_1h_gaps(read('1h')), read('4h'), read('1d'), read('15m'),
                        read('spot_1h'), read('funding'))
    feats,_ = build_features(aligned)
    frame = feats[feats.open_time.dt.year.eq(2026)].copy()
    x = frame[model.feature_cols]
    sigma = (frame.atr_14_raw/frame.close).clip(lower=1e-6)
    for side in ('long','short'):
        lgb = np.mean([m.predict(x,num_threads=4) for m in getattr(model,f'lgb_{side}')],axis=0)
        cb = getattr(model,f'cb_{side}').predict_proba(x,thread_count=4)[:,1]
        frame[f'oof_prob_{side}'] = cfg['lgb_weight']*lgb+cfg['cb_weight']*cb
        mfe = np.mean([m.predict(x,num_threads=4) for m in model.q_models[f'mfe_{side}']],axis=0)
        mae = np.mean([m.predict(x,num_threads=4) for m in model.q_models[f'mae_{side}']],axis=0)
        frame[f'dyn_tp_{side}_pct'] = np.clip(mfe*sigma,*cfg['dyn_tp_clamp'])
        frame[f'dyn_sl_{side}_pct'] = np.clip(np.maximum(mae+cfg['sl_buffer_atr'],cfg['sl_floor_atr'])*sigma,*cfg['dyn_sl_clamp'])
    frame['tp_pct'] = np.clip(cfg['tp_atr_mult']*sigma,*cfg['tp_clamp'])
    frame['sl_pct'] = np.clip(cfg['sl_atr_mult']*sigma,*cfg['sl_clamp'])
    frame['oof_fold'] = 1  # Notebook row marker only; these predictions are in-sample.
    path = ROOT/'notebook_v5_multiscale_quantile_timedecay.ipynb'
    cells = json.loads(path.read_text(encoding='utf-8'))['cells']
    fn = next(node for cell in cells if cell['cell_type']=='code' and 'def run_event_driven_backtest' in ''.join(cell['source'])
              for node in ast.parse(''.join(cell['source'])).body
              if isinstance(node,ast.FunctionDef) and node.name=='run_event_driven_backtest')
    code = ast.unparse(fn)
    # Reuse the notebook's price paths and next-candle locks for every eligible entry.
    # Advancing by one at a time disables its implicit one-position constraint.
    assert code.count('t = exit_idx + 1')==1
    text = code.replace('t = exit_idx + 1','t += 1')
    start = text.index('    brier_long =')
    end = text.index('\n',text.index('    brier_avg =',start))
    namespace = {'np':np,'pd':pd}
    exec(text[:start]+'    brier_avg = np.nan'+text[end:],namespace)
    _, metrics = namespace[fn.name](frame,cfg)
    trades = metrics['trades_df']
    return trades, cfg['round_trip_cost']


def portfolio(trades, slots, gross_limit, original_cost, cost):
    queue=[]; equity=peak=1.; exposure=drawdown=max_exposure=0.; pnls=[]; max_open=0

    def settle():
        nonlocal equity, peak, exposure, drawdown
        stamp=queue[0][0]
        while queue and queue[0][0]==stamp:
            _, size, pnl=heapq.heappop(queue)
            equity+=pnl; exposure-=size; pnls.append(pnl)
        peak=max(peak,equity)
        drawdown=max(drawdown,1-equity/peak)

    for trade in trades.itertuples(index=False):
        # Match the notebook: signal candle must be strictly after the exit candle.
        while queue and queue[0][0]+pd.Timedelta(hours=1)<trade.entry_time:
            settle()
        size=min(trade.pos_size*equity,gross_limit*equity/slots,gross_limit*equity-exposure)
        if size<=1e-12 or len(queue)>=slots:
            continue
        returns=trade.net_ret/trade.pos_size+original_cost-cost
        heapq.heappush(queue,(trade.exit_time,size,size*returns))
        exposure+=size; max_open=max(max_open,len(queue)); max_exposure=max(max_exposure,exposure/equity)
    while queue: settle()
    pnl=np.asarray(pnls)
    assert max_open<=slots and max_exposure<=gross_limit+1e-12
    return dict(slots=slots,gross_limit=gross_limit,cost=cost,trades=len(pnl),win_rate=(pnl>0).mean(),
                net_return=equity-1,profit_factor=pnl[pnl>0].sum()/-pnl[pnl<0].sum(),
                realized_dd=drawdown,max_open=max_open,peak_entry_exposure=max_exposure)


def main():
    trades, cost = candidates()
    report = pd.DataFrame([portfolio(trades,n,cap,cost,fee) for n,cap in ((1,1.),(2,1.),(2,2.))
                           for fee in (cost,2*cost)])
    original=report.iloc[0]
    assert original.trades==250 and abs(original.net_return-1.834506)<1e-6
    out=ROOT/'experiments/results_eth_v5_leverage'; out.mkdir(exist_ok=True)
    report.to_csv(out/'metrics.csv',index=False)
    trades.to_csv(out/'candidates.csv',index=False)
    print(report.to_string(index=False))


if __name__=='__main__': main()
