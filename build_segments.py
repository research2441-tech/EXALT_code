"""Build normalized host-pair segments with time-block-disjoint splits for both datasets."""
import pandas as pd, pickle, time
from segments import build, normalize, summary
Q = {'cic': (0.12, 0.35), 'unsw': (0.08, 0.6)}
for ds in ['cic', 'unsw']:
    t0 = time.time()
    df = pd.read_parquet(f'data/{ds}_flows.parquet')
    d = normalize(build(df, ds, L=32, q_benign=Q[ds][0], q_attack=Q[ds][1], seed=0)); del df
    print(ds, d['X'].shape, f'{time.time() - t0:.0f}s'); print(summary(d).T.to_string())
    pickle.dump(d, open(f'data/{ds}_seg.pkl', 'wb'), protocol=4)
