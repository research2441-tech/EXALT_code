"""Host-pair flow streams -> fixed-length causal segments with time-block-disjoint splits.

Each flow keeps its true arrival time. Streams are the flows exchanged by an unordered pair of
hosts, ordered by start time. Streams are cut at fixed wall-clock block boundaries, so no segment
crosses a block and every block belongs to exactly one split. Every flow is scored once.
"""
import numpy as np, pandas as pd

SPLITS = ('train', 'val', 'cal', 'test')
# 10-slot cycle -> 60 % train, 10 % val, 10 % cal, 20 % test (test and cal are visited early so that
# a family seen in only two or three blocks still reaches the held-out splits)
PATTERN = [3, 0, 2, 0, 1, 0, 3, 0, 0, 0]

CLASSES = {
    'cic': ['Benign', 'BruteForce', 'DoS', 'DDoS', 'PortScan', 'WebAttack', 'Botnet', 'Infiltration'],
    'unsw': ['Benign', 'Generic', 'Exploits', 'Fuzzers', 'DoS', 'Reconnaissance', 'Analysis', 'Backdoor', 'Shellcode', 'Worms'],
}
RARE = {'cic': ['WebAttack', 'Botnet', 'Infiltration'], 'unsw': ['Analysis', 'Backdoor', 'Shellcode', 'Worms']}


def build(df, dataset, L=32, block_sec=300, seed=0, q_benign=0.15, q_attack=0.4, holdout=None,
          first_gap=3600.0, feat_cols=None):
    classes = [c for c in CLASSES[dataset] if c != holdout]
    rare = set(RARE[dataset])
    rng = np.random.default_rng(seed)
    df = df.sort_values(['pair', 't'], kind='stable').reset_index(drop=True)
    fam = df.family.values
    t = df.t.values.astype(np.float64)
    pair = df.pair.values
    dt = np.diff(t, prepend=np.nan)
    newp = np.r_[True, pair[1:] != pair[:-1]]
    dt[newp] = first_gap
    dt = np.clip(dt, 0.0, None)
    block = np.floor(t / block_sec).astype(np.int64)
    # split assignment per block, stratified on the rarest family the block contains
    counts = pd.Series(fam).value_counts()
    bdf = pd.DataFrame({'block': block, 'fam': fam})
    bdf['n'] = bdf.fam.map(counts).astype(float).fillna(np.inf)
    bdf.loc[bdf.fam.isin(['Benign', 'EXCLUDED']), 'n'] = np.inf
    key = bdf.groupby('block').apply(lambda g: g.loc[g.n.idxmin(), 'fam'] if np.isfinite(g.n.min()) else 'Benign', include_groups=False)
    bsplit = {}
    for k, blocks in key.groupby(key).groups.items():
        bl = np.array(sorted(blocks)); rng.shuffle(bl)
        for i, b in enumerate(bl):
            bsplit[b] = PATTERN[i % len(PATTERN)]
    split = pd.Series(block).map(bsplit).values.astype(np.int8)
    # leave-one-attack-family-out: the held-out family is removed from every split except test
    keep = np.ones(len(df), bool)
    if holdout is not None:
        keep &= ~((fam == holdout) & (split != 3))
    # re-derive gaps after removal so training streams never see the removed flows
    if holdout is not None:
        df, fam, t, pair, block, split = df[keep].reset_index(drop=True), fam[keep], t[keep], pair[keep], block[keep], split[keep]
        dt = np.diff(t, prepend=np.nan); newp = np.r_[True, pair[1:] != pair[:-1]]; dt[newp] = first_gap; dt = np.clip(dt, 0, None)
    grp_new = np.r_[True, (pair[1:] != pair[:-1]) | (block[1:] != block[:-1])]
    gid = np.cumsum(grp_new) - 1
    start = np.flatnonzero(grp_new)
    pos = np.arange(len(t)) - start[gid]
    seg_new = grp_new | (pos % L == 0)
    sid = np.cumsum(seg_new) - 1
    pin = pos % L
    cls_map = {c: i for i, c in enumerate(classes)}
    y = np.array([cls_map.get(f, -1) for f in fam], dtype=np.int64)
    if holdout is not None:
        y[fam == holdout] = -2                      # unseen family, scored only for alerting
    nseg = sid[-1] + 1
    any_rare = np.zeros(nseg, bool); any_att = np.zeros(nseg, bool)
    np.logical_or.at(any_rare, sid, np.isin(fam, list(rare)))
    np.logical_or.at(any_att, sid, ~np.isin(fam, ['Benign', 'EXCLUDED']))
    u = rng.random(nseg)
    keep_seg = any_rare | (any_att & (u < q_attack)) | (~any_att & (u < q_benign))
    if holdout is not None:
        hseg = np.zeros(nseg, bool); np.logical_or.at(hseg, sid, fam == holdout); keep_seg |= hseg
    rows = keep_seg[sid]
    new_sid = np.cumsum(keep_seg) - 1
    S = int(keep_seg.sum())
    feat_cols = feat_cols or [c for c in df.columns if c not in ('t', 'day', 'pair', 'family', 'raw_label', 'Protocol')]
    Xr = df.loc[rows, feat_cols].values.astype(np.float32)
    if 'Protocol' in df.columns:
        p = df.loc[rows, 'Protocol'].values
        Xr = np.concatenate([Xr, np.stack([p == 6, p == 17, (p != 6) & (p != 17)], 1).astype(np.float32)], 1)
        feat_cols = feat_cols + ['proto=tcp', 'proto=udp', 'proto=other']
    s_r, p_r = new_sid[sid[rows]], pin[rows]
    D = Xr.shape[1]
    X = np.zeros((S, L, D), np.float32); DT = np.zeros((S, L), np.float32)
    Y = np.full((S, L), -1, np.int64); M = np.zeros((S, L), bool)
    X[s_r, p_r] = Xr; DT[s_r, p_r] = dt[rows]; Y[s_r, p_r] = y[rows]; M[s_r, p_r] = True
    seg_split = np.zeros(S, np.int8); seg_split[s_r] = split[rows]
    seg_block = np.zeros(S, np.int64); seg_block[s_r] = block[rows]
    seg_pair = np.zeros(S, np.int64); seg_pair[s_r] = pair[rows]
    FAM = np.full((S, L), '', dtype=object); FAM[s_r, p_r] = fam[rows]
    return dict(X=X, DT=DT, Y=Y, M=M, split=seg_split, block=seg_block, pair=seg_pair, fam=FAM,
                classes=classes, rare=[c for c in RARE[dataset] if c in classes], features=feat_cols, L=L)


def normalize(d, clip=8.0):
    """Signed log compression, then z-scores from training flows only."""
    X = d['X']; tr = (d['split'] == 0)[:, None] & d['M']
    Z = np.sign(X) * np.log1p(np.abs(X))
    mu = Z[tr].mean(0); sd = Z[tr].std(0)
    keep = sd > 1e-6
    Z = (Z[..., keep] - mu[keep]) / sd[keep]
    Z = np.clip(Z, -clip, clip) * d['M'][..., None]
    d['X'] = Z.astype(np.float32); d['features'] = [f for f, k in zip(d['features'], keep) if k]
    d['LDT'] = (np.log1p(d['DT']) / 4.0).astype(np.float32)   # log-gap channel shared by every model
    return d


def summary(d):
    rows = []
    for si, s in enumerate(SPLITS):
        m = (d['split'] == si)[:, None] & d['M']
        fam = pd.Series(d['fam'][m]).value_counts()
        rows.append(dict(split=s, segments=int((d['split'] == si).sum()), flows=int(m.sum()), **fam.to_dict()))
    return pd.DataFrame(rows).fillna(0)
