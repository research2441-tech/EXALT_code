"""Corrected CIC-IDS2017 (Engelen et al. release) -> time-stamped flow table.
The public mirror keeps only mm:ss.f of each flow start, so the hour is recovered by joining
on the unordered 5-tuple and start minute against the original GeneratedLabelledFlows files."""
import pandas as pd, numpy as np, ipaddress, os, sys
RAW = sys.argv[1] if len(sys.argv) > 1 else 'data'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'data/cic_flows.parquet'
DAYS = {'monday': ['Monday-WorkingHours'], 'tuesday': ['Tuesday-WorkingHours'],
        'wednesday': ['Wednesday-workingHours'],
        'thursday': ['Thursday-WorkingHours-Morning-WebAttacks', 'Thursday-WorkingHours-Afternoon-Infilteration'],
        'friday': ['Friday-WorkingHours-Morning', 'Friday-WorkingHours-Afternoon-PortScan', 'Friday-WorkingHours-Afternoon-DDos']}
FAMILY = {'BENIGN': 'Benign', 'FTP-Patator': 'BruteForce', 'SSH-Patator': 'BruteForce',
          'DoS Hulk': 'DoS', 'DoS GoldenEye': 'DoS', 'DoS Slowloris': 'DoS', 'DoS Slowhttptest': 'DoS',
          'Web Attack - Brute Force': 'WebAttack', 'Web Attack - XSS': 'WebAttack', 'Web Attack - SQL Injection': 'WebAttack',
          'Infiltration': 'Infiltration', 'Infiltration - Portscan': 'PortScan', 'Portscan': 'PortScan',
          'DDoS': 'DDoS', 'Botnet': 'Botnet'}
ip2int = lambda s: int(ipaddress.IPv4Address(s.strip()))

def ukey(a, b, pa, pb, pr, minute):
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    plo = np.where(a <= b, pa, pb); phi = np.where(a <= b, pb, pa)
    return (pd.Series(lo).astype('int64').astype(str) + '_' + pd.Series(hi).astype('int64').astype(str) + '_' +
            pd.Series(plo).astype('int64').astype(str) + '_' + pd.Series(phi).astype('int64').astype(str) + '_' +
            pd.Series(pr).astype('int64').astype(str) + '_' + pd.Series(minute).astype('int64').astype(str))

def hour_table(files):
    parts = []
    for f in files:
        o = pd.read_csv(f, usecols=[1, 2, 3, 4, 5, 6], header=0, encoding='latin1', low_memory=False)
        o.columns = ['sip', 'sp', 'dip', 'dp', 'pr', 'ts']; parts.append(o.dropna())
    o = pd.concat(parts, ignore_index=True)
    hm = o.ts.str.split(' ', expand=True)[1].str.split(':', expand=True)
    h = hm[0].astype(int).values; m = hm[1].astype(int).values
    h = np.where(h < 7, h + 12, h)                      # 12-h clock without AM/PM in the original export
    a = o.sip.map(ip2int).values; b = o.dip.map(ip2int).values
    k = ukey(a, b, o.sp.astype(float).values, o.dp.astype(float).values, o.pr.astype(float).values, m)
    t = pd.DataFrame({'k': k.values, 'h': h})
    return t.groupby('k').h.agg(lambda x: x.mode().iloc[0])

frames = []
for di, (day, files) in enumerate(DAYS.items()):
    lut = hour_table([f'{RAW}/orig/TrafficLabelling /{f}.pcap_ISCX.csv' for f in files])
    c = pd.read_csv(f'{RAW}/cic/{day}.csv', low_memory=False)
    mm = c.Timestamp.astype(str).str.split(':', expand=True)
    minute = mm[0].astype(int).values; sec = mm[1].astype(float).values
    k = ukey(c['Src IP dec'].values, c['Dst IP dec'].values, c['Src Port'].values, c['Dst Port'].values, c['Protocol'].values, minute)
    hh = k.map(lut).values
    ok = ~pd.isna(hh)
    print(day, 'rows', len(c), 'hour recovered', ok.mean().round(5), flush=True)
    c = c.loc[ok].copy()
    c['t'] = di * 86400.0 + hh[ok].astype(float) * 3600 + minute[ok] * 60 + sec[ok]
    c['day'] = di
    a, b = c['Src IP dec'].values, c['Dst IP dec'].values
    c['pair'] = (np.minimum(a, b).astype('int64') * 4294967296 + np.maximum(a, b).astype('int64'))
    lab = c.Label.astype(str).str.strip()
    c['family'] = lab.map(FAMILY).fillna('EXCLUDED')     # '- Attempted' flows and Heartbleed are kept as context but unlabeled
    c['raw_label'] = lab
    num0 = [x for x in c.columns if c[x].dtype == np.float64 and x != 't']
    c[num0] = c[num0].astype('float32')
    frames.append(c)
df = pd.concat(frames, ignore_index=True)
before = len(df)
hcols = [c for c in df.columns if c not in ('raw_label', 'family')]
hv = pd.util.hash_pandas_object(df[hcols], index=False).values ^ pd.util.hash_pandas_object(df['raw_label'], index=False).values
df = df.loc[~pd.Series(hv).duplicated().values].reset_index(drop=True); del hv
print('exact duplicate rows removed', before - len(df), flush=True)
drop_id = ['Src IP dec', 'Src Port', 'Dst IP dec', 'Dst Port', 'Timestamp', 'Label', 'Attempted Category',
           'FWD Init Win Bytes', 'Bwd Init Win Bytes', 'Fwd Seg Size Min']   # identifiers and testbed OS fingerprints
df = df.drop(columns=drop_id)
num = [col for col in df.columns if col not in ('t', 'day', 'pair', 'family', 'raw_label', 'Protocol')]
for col in num:
    v = df[col].values.astype(np.float32); v[~np.isfinite(v)] = 0; df[col] = v
df.to_parquet(OUT, index=False)
print(df.family.value_counts().to_string())
