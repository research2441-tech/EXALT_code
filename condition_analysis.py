"""Where do the update rules differ? Recall by position inside a segment and macro-F1 by preceding gap."""
import glob, json, pickle, numpy as np
from sklearn.metrics import f1_score
R = 'results'
KS = ['exalt', 'ltc_semi_fixed', 'ltc_euler_fixed', 'ltc_rk4_fixed', 'cfc', 'gru', 'lgbm']
out = {}
for ds in ['cic', 'unsw']:
    d = pickle.load(open(f'data/{ds}_seg.pkl', 'rb'))
    te = np.flatnonzero(d['split'] == 3)
    Y = d['Y'][te]; M = d['M'][te]; DT = d['DT'][te]; FAM = d['fam'][te]
    pos = np.broadcast_to(np.arange(d['L']), Y.shape)
    # position of a record inside its attack run (consecutive attack records of the same segment)
    run = np.zeros_like(Y)
    for s in range(Y.shape[0]):
        c = 0
        for k in range(Y.shape[1]):
            c = c + 1 if (M[s, k] and Y[s, k] > 0) else 0
            run[s, k] = c
    rare = np.isin(FAM, d['rare'])
    out[ds] = {}
    for k in KS:
        fs = sorted(glob.glob(f'{R}/m/{ds}_{k}_s*.npz'))
        if not fs: continue
        res = dict(run_recall=[], run_correct=[], gap_f1=[], rare_run_recall=[])
        for f in fs:
            P = np.load(f)['Pt'].astype(np.float32); yp = P.argmax(-1)
            rr, rc, rrr = [], [], []
            for j in range(1, 9):
                sel = M & (Y > 0) & (run == j) if j < 8 else M & (Y > 0) & (run >= 8)
                rr.append(float((yp[sel] != 0).mean()) if sel.any() else np.nan)
                rc.append(float((yp[sel] == Y[sel]).mean()) if sel.any() else np.nan)
                sr = sel & rare
                rrr.append(float((yp[sr] == Y[sr]).mean()) if sr.sum() >= 5 else np.nan)
            res['run_recall'].append(rr); res['run_correct'].append(rc); res['rare_run_recall'].append(rrr)
            g = []
            for lo, hi in [(-1, 0), (0, 60), (60, 1e12)]:
                sel = M & (Y >= 0) & (DT > lo) & (DT <= hi)
                labs = np.unique(Y[sel])
                g.append(float(f1_score(Y[sel], yp[sel], labels=labs, average='macro', zero_division=0)))
            res['gap_f1'].append(g)
        out[ds][k] = res
        print(ds, k, 'run-correct', np.round(np.nanmean(res['run_correct'], 0), 3), 'gapF1', np.round(np.mean(res['gap_f1'], 0), 3))
    cnt = [int((M & (Y >= 0) & (DT > lo) & (DT <= hi)).sum()) for lo, hi in [(-1, 0), (0, 60), (60, 1e12)]]
    out[ds]['gap_counts'] = cnt
    out[ds]['run_counts'] = [int((M & (Y > 0) & (run == j)).sum()) for j in range(1, 8)] + [int((M & (Y > 0) & (run >= 8)).sum())]
    print(ds, 'gap counts', cnt, 'run counts', out[ds]['run_counts'])
json.dump(out, open(f'{R}/conditions.json', 'w'))
