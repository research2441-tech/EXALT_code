"""UNSW-NB15 full records (2,540,047 flows, four CSV parts merged) -> time-stamped flow table."""
import pandas as pd, numpy as np, sys
SRC = sys.argv[1] if len(sys.argv) > 1 else 'data/unsw/raw_data.parquet'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'data/unsw_flows.parquet'
df = pd.read_parquet(SRC)
cat = df.attack_cat.astype(str).str.strip().replace({'Backdoors': 'Backdoor', 'nan': 'Normal', '': 'Normal', 'None': 'Normal'})
cat = np.where(df.Label.astype(int).values == 0, 'Benign', cat)
df['family'] = cat
ip = lambda s: s.astype(str).str.strip()
a, b = ip(df.srcip), ip(df.dstip)
lo = np.where(a <= b, a, b); hi = np.where(a <= b, b, a)
df['pair'] = pd.factorize(pd.Series(lo) + '|' + pd.Series(hi))[0].astype('int64')
df['t'] = df.Stime.astype(float)
df['day'] = (df.t // 86400).astype(int)
# identifiers, clock fields, TTL artefacts (sttl, dttl, ct_state_ttl) and random TCP base sequence numbers are removed
drop = ['srcip', 'sport', 'dstip', 'dsport', 'Stime', 'Ltime', 'sttl', 'dttl', 'ct_state_ttl', 'stcpb', 'dtcpb', 'attack_cat', 'Label']
for col, k in [('proto', 5), ('state', 6), ('service', 8)]:
    v = df[col].astype(str).str.strip(); top = v.value_counts().index[:k]
    for c in top: df[f'{col}={c}'] = (v == c).astype('float32')
    df[f'{col}=other'] = (~v.isin(top)).astype('float32')
    drop.append(col)
df = df.drop(columns=drop)
num = [c for c in df.columns if c not in ('t', 'day', 'pair', 'family')]
df[num] = df[num].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan).fillna(0).astype('float32')
df['raw_label'] = df.family
df.to_parquet(OUT, index=False)
print(len(df)); print(df.family.value_counts().to_string()); print('features', len(num))
