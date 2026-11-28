"""Training / inference for all sequence models and the gradient-boosted tree baseline."""
import time, numpy as np, torch, torch.nn.functional as F
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from sklearn.metrics import f1_score
from models import SeqModel


def tensors(d, idx):
    return tuple(torch.from_numpy(d[k][idx]).to(DEV) for k in ('X', 'LDT', 'DT', 'Y'))


def class_prior(d):
    y = d['Y'][(d['split'] == 0)]; y = y[y >= 0]
    C = len(d['classes']); n = np.bincount(y, minlength=C).astype(np.float64) + 1.0
    return n / n.sum()


@torch.no_grad()
def predict(model, d, idx, bs=256, record=None):
    model.eval(); P = []
    for i in range(0, len(idx), bs):
        X, LDT, DT, _ = tensors(d, idx[i:i + bs])
        P.append(torch.softmax(model(X, LDT, DT, record=record), -1).cpu().numpy())
    return np.concatenate(P) if P else np.zeros((0, d['L'], len(d['classes'])), np.float32)


def flow_macro_f1(P, d, idx):
    y = d['Y'][idx]; m = (y >= 0)
    return f1_score(y[m], P[m].argmax(-1), average='macro')


def train_seq(d, kind, seed=0, epochs=12, patience=3, bs=64, lr=3e-3, wd=1e-4, la_tau=1.0, E=48, H=64,
              max_minutes=None, verbose=False, **kw):
    torch.manual_seed(seed); np.random.seed(seed)
    C = len(d['classes']); D = d['X'].shape[-1]
    model = SeqModel(kind, D, C, E=E, H=H, seed=seed, **kw).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    logp = (torch.log(torch.tensor(class_prior(d), dtype=torch.float32)) * la_tau).to(DEV)
    tr = np.flatnonzero(d['split'] == 0); va = np.flatnonzero(d['split'] == 1)
    rng = np.random.default_rng(seed)
    best, best_state, bad, hist = -1, None, 0, []
    t0 = time.time(); n_steps = 0; diverged = False
    for ep in range(epochs):
        model.train(); rng.shuffle(tr); tl = 0.0
        for i in range(0, len(tr), bs):
            X, LDT, DT, Y = tensors(d, tr[i:i + bs])
            logits = model(X, LDT, DT) + logp                    # logit-adjusted loss
            loss = F.cross_entropy(logits.reshape(-1, C), Y.reshape(-1), ignore_index=-1)
            if Y.ge(0).sum() == 0:
                continue
            if not torch.isfinite(loss):
                diverged = True; break
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tl += loss.item(); n_steps += 1
        if diverged:
            break
        sched.step()
        Pv = predict(model, d, va); f = flow_macro_f1(Pv, d, va)
        hist.append((ep, tl, f))
        if verbose:
            print(f'  {kind} ep{ep} loss {tl:.1f} valF1 {f:.4f} {time.time() - t0:.0f}s', flush=True)
        if f > best + 1e-4:
            best, bad = f, 0; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
        if max_minutes and (time.time() - t0) > 60 * max_minutes:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, dict(train_sec=time.time() - t0, epochs=len(hist), val_f1=best, hist=hist, diverged=diverged,
                       params=sum(p.numel() for p in model.parameters() if p.requires_grad))


# ---------- gradient-boosted trees with the same causal context ----------
def tab_features(d, idx, ctx=8):
    X = d['X'][idx]; M = d['M'][idx].astype(np.float32); LDT = d['LDT'][idx]
    S, L, D = X.shape
    cs = np.cumsum(X * M[..., None], 1); cn = np.cumsum(M, 1)
    cs = np.concatenate([np.zeros((S, 1, D), np.float32), cs], 1); cn = np.concatenate([np.zeros((S, 1), np.float32), cn], 1)
    lo = np.maximum(np.arange(L) - ctx, 0)
    ksum = cs[:, np.arange(L)] - cs[:, lo]; kn = cn[:, np.arange(L)] - cn[:, lo]
    ctxm = ksum / np.maximum(kn, 1)[..., None]
    gs = np.cumsum(LDT * M, 1); gmean = (gs - LDT * M) / np.maximum(np.arange(L), 1)
    F_ = np.concatenate([X, LDT[..., None], ctxm, gmean[..., None], np.broadcast_to(np.arange(L)[None, :, None] / L, (S, L, 1))], -1)
    return F_.astype(np.float32)


def train_lgbm(d, seed=0, n_estimators=200):
    import lightgbm as lgb
    tr = np.flatnonzero(d['split'] == 0); va = np.flatnonzero(d['split'] == 1)
    Ft, Fv = tab_features(d, tr), tab_features(d, va)
    yt, yv = d['Y'][tr], d['Y'][va]
    mt, mv = yt >= 0, yv >= 0
    C = len(d['classes'])
    t0 = time.time()
    clf = lgb.LGBMClassifier(objective='multiclass', num_class=C, n_estimators=n_estimators, learning_rate=0.05,
                             num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                             class_weight='balanced', random_state=seed, verbose=-1, n_jobs=int(__import__("os").environ.get("NT","1")))
    clf.fit(Ft[mt], yt[mt], eval_set=[(Fv[mv], yv[mv])], callbacks=[lgb.early_stopping(30, verbose=False)])
    return clf, dict(train_sec=time.time() - t0, params=int(clf.booster_.num_trees()))


def predict_lgbm(clf, d, idx):
    Fx = tab_features(d, idx); S, L, Dd = Fx.shape
    P = clf.predict_proba(Fx.reshape(-1, Dd)).reshape(S, L, -1)
    return P.astype(np.float32)
