"""Compare two, three, and four ETH v5 position slots on the same 2026 candidates."""
import argparse
import json

import numpy as np
import pandas as pd

from replay_eth_v5_rr_2026 import COST, END, HOUR, ROOT, START, history, replay


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cost',type=float,default=COST,help='Total entry + exit cost as a fraction of notional')
    cost=parser.parse_args().cost
    if not 0<=cost<1: parser.error('--cost must be a fraction between 0 and 1')
    name='results_eth_v5_slots_2026' if cost==COST else f'results_eth_v5_slots_2026_cost_{cost:g}'
    out=ROOT/'experiments'/name
    original=ROOT/'experiments/results_eth_v5_rr_2026'
    out.mkdir(exist_ok=True)
    signals=pd.read_csv(original/'candidates.csv',parse_dates=['entry_time'])
    assert signals.entry_time.is_unique
    inputs=history()
    bars=inputs['1h'].set_index('open_time').loc[START:END-HOUR]
    assert bars.index.equals(pd.date_range(START,END-HOUR,freq='h'))
    funds=inputs['funding'].groupby(inputs['funding'].calc_time.dt.ceil('h')).last_funding_rate.sum()
    cfg=json.loads((ROOT/'artifacts_eth_v5/inference_config.json').read_text())
    prior=pd.read_csv(original/'metrics.csv').set_index('rr')
    rows=[]
    for threshold in (.40,.35,.30):
        control,_=replay(bars,signals,threshold,cfg['horizon_bars'],funds)
        columns=['entered','closed','wins','nr','dd']
        np.testing.assert_allclose([control[k] for k in columns],prior.loc[threshold,columns].astype(float),atol=1e-10)
        for slots,fraction in ((2,.50),(3,.33),(4,.25)):
            result,ledger=replay(bars,signals,threshold,cfg['horizon_bars'],funds,
                                 slots=slots,fraction=fraction,gross_cap=1.,cost=cost)
            assert result['max_open']<=slots and result['peak_entry_exposure']<=1+1e-12
            rows.append(result)
            ledger.to_csv(out/f'trades_rr_{threshold:.2f}_{slots}_slots.csv',index=False)
    report=pd.DataFrame(rows)
    report.to_csv(out/'metrics.csv',index=False)
    (out/'protocol.json').write_text(json.dumps(dict(start=str(START),cutoff=str(END),cost=cost,
        sizing='50% / 33% / 25% per position, gross <= 100% of realized equity at entry',
        signal_source='results_eth_v5_rr_2026/candidates.csv', funding='historical rate and open-price proxy',
        exit='CryptoSpotter TP/SL/time; SL priority'),indent=2))
    print(report.to_string(index=False))


if __name__=='__main__': main()
