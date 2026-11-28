"""Metrics, conformal alerting, test-time perturbations and clustered bootstrap."""
import numpy as np
from sklearn.metrics import f1_score, matthews_corrcoef, balanced_accuracy_score, average_precision_score


def flat(P, d, idx):
    y = d['Y'][idx]; m = d['M'][idx]
    return P[m], y[m], d['fam'][idx][m], np.repeat(d['block'][idx], d['L']).reshape(len(idx), d['L'])[m]


def scores(P, d, idx):
    p, y, fam, _ = flat(P, d, idx)
    k = y >= 0; yp = p.argmax(-1)
    present = np.unique(y[k])
    out = dict(macro_f1=f1_score(y[k], yp[k], labels=present, average='macro', zero_division=0),
               mcc=matthews_corrcoef(y[k], yp[k]), bal_acc=balanced_accuracy_score(y[k], yp[k]))
    att = (y > 0)
    ben = (y == 0)
    out['pr_auc_attack'] = average_precision_score(att[k], 1 - p[k, 0])
    out['far_argmax'] = float((yp[ben] != 0).mean())
    out['det_argmax'] = float((yp[att] != 0).mean())
    pcf = f1_score(y[k], yp[k], labels=present, average=None, zero_division=0)
    for c, f in zip(present, pcf):
        out[f'f1[{d["classes"][c]}]'] = float(f)
    rare = np.isin(fam, d['rare']) & k
    out['rare_recall_argmax'] = float((yp[rare] == y[rare]).mean()) if rare.any() else np.nan
    out['rare_f1'] = float(np.mean([out.get(f'f1[{r}]', np.nan) for r in d['rare'] if f'f1[{r}]' in out]))
    # expected calibration error (top label)
    conf = p[k].max(-1); corr = (yp[k] == y[k]).astype(float)
    bins = np.linspace(0, 1, 16); e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = (conf > lo) & (conf <= hi)
        if s.any():
            e += s.mean() * abs(conf[s].mean() - corr[s].mean())
    out['ece'] = float(e)
    return out


def conformal(Pcal, Ptest, d, cal_idx, test_idx, eps=0.01, eps_u=0.05):
    pc, yc, _, _ = flat(Pcal, d, cal_idx); pt, yt, famt, _ = flat(Ptest, d, test_idx)
    b = np.sort(pc[yc == 0, 0])
    pben = (1 + np.searchsorted(b, pt[:, 0], side='right')) / (len(b) + 1)
    alert = pben <= eps
    a_cal = pc[yc > 0][np.arange((yc > 0).sum()), yc[yc > 0]] if (yc > 0).any() else np.array([0.0])
    a_cal = np.sort(a_cal)
    cred = pt[:, 1:].max(-1) if pt.shape[1] > 1 else np.zeros(len(pt))
    patt = (1 + np.searchsorted(a_cal, cred, side='right')) / (len(a_cal) + 1)
    unknown = alert & (patt < eps_u)
    fam_pred = pt[:, 1:].argmax(-1) + 1
    ben = yt == 0; att = yt > 0; uns = yt == -2
    rare = np.isin(famt, d['rare']) & att
    out = dict(eps=eps, far=float(alert[ben].mean()), det=float(alert[att].mean()),
               rare_det=float(alert[rare].mean()) if rare.any() else np.nan,
               rare_correct=float((alert & (fam_pred == yt))[rare].mean()) if rare.any() else np.nan,
               known_to_unknown=float(unknown[att].mean()))
    if uns.any():
        out.update(unseen_alert=float(alert[uns].mean()), unseen_unknown=float(unknown[uns].mean()), n_unseen=int(uns.sum()))
    return out


def cluster_bootstrap(Pa_list, Pb_list, d, idx, B=1000, seed=0):
    """Paired bootstrap over five-minute blocks of the macro-F1 difference (seed-averaged)."""
    rng = np.random.default_rng(seed)
    y = d['Y'][idx]; m = d['M'][idx] & (y >= 0)
    blk = d['block'][idx]
    ub, inv = np.unique(blk, return_inverse=True)
    preds_a = [P.argmax(-1) for P in Pa_list]; preds_b = [P.argmax(-1) for P in Pb_list]
    labels = np.unique(y[m])
    # per-block confusion counts make each replicate cheap
    C = d['Y'].max() + 1
    def counts(pred):
        cnt = np.zeros((len(ub), C, C), np.int64)
        yy, pp, bb = y[m], pred[m], np.repeat(inv, d['L']).reshape(len(idx), d['L'])[m]
        np.add.at(cnt, (bb, yy, np.clip(pp, 0, C - 1)), 1)
        return cnt
    ca = [counts(p) for p in preds_a]; cb = [counts(p) for p in preds_b]
    def mf1(cm):
        tp = np.diag(cm)[labels]; fp = cm[:, labels].sum(0) - tp; fn = cm[labels, :].sum(1) - tp
        return np.mean(np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0))
    obs = np.mean([mf1(c.sum(0)) for c in ca]) - np.mean([mf1(c.sum(0)) for c in cb])
    diffs = np.empty(B)
    for i in range(B):
        w = np.bincount(rng.integers(0, len(ub), len(ub)), minlength=len(ub))
        diffs[i] = np.mean([mf1(np.tensordot(w, c, 1)) for c in ca]) - np.mean([mf1(np.tensordot(w, c, 1)) for c in cb])
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return dict(delta=float(obs), lo=float(np.percentile(diffs, 2.5)), hi=float(np.percentile(diffs, 97.5)), p=float(max(p, 1 / B)))


def holm(pvals):
    p = np.asarray(pvals); o = np.argsort(p); adj = np.empty_like(p); m = len(p); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


# ---------------- test-time perturbations ----------------
def perturb(d, idx, kind, level, seed=0):
    rng = np.random.default_rng(seed)
    X, DT, M, Y, FAM = d['X'][idx].copy(), d['DT'][idx].copy(), d['M'][idx].copy(), d['Y'][idx].copy(), d['fam'][idx].copy()
    if kind == 'jitter':          # multiplicative log-normal timing noise
        DT = DT * np.exp(rng.normal(0, level, DT.shape)).astype(np.float32)
    elif kind == 'quantize':      # coarser exporter clock (seconds)
        DT = np.floor(DT / level) * level
    elif kind == 'noise':
        X = X + rng.normal(0, level, X.shape).astype(np.float32) * M[..., None]
    elif kind == 'drop':          # flows lost by the exporter; gaps of lost flows accrue to the next kept flow
        S, L = M.shape
        keep = M & (rng.random(M.shape) >= level)
        for s in range(S):
            k = np.flatnonzero(M[s])
            if len(k) == 0: continue
            kk = k[keep[s, k]]
            if len(kk) == 0: kk = k[:1]
            cum = np.cumsum(DT[s, k]); pos = {j: i for i, j in enumerate(k)}
            newdt = np.diff(np.r_[0.0, cum[[pos[j] for j in kk]]]).astype(np.float32); newdt[0] = DT[s, kk[0]] if kk[0] == k[0] else cum[pos[kk[0]]]
            n = len(kk)
            X[s, :n] = X[s, kk]; X[s, n:] = 0; Y[s, :n] = Y[s, kk]; Y[s, n:] = -1
            FAM[s, :n] = FAM[s, kk]; FAM[s, n:] = ''; DT[s, :n] = newdt; DT[s, n:] = 0
            M[s, :n] = True; M[s, n:] = False
    LDT = (np.log1p(DT) / 4.0).astype(np.float32) * M
    return dict(X=X, DT=DT.astype(np.float32), LDT=LDT, M=M, Y=Y, fam=FAM, block=d['block'][idx], split=d['split'][idx],
                classes=d['classes'], rare=d['rare'], L=d['L'])
