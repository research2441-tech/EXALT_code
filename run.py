"""Experiment runner: python run.py <dataset> <tag> <kind1,kind2,...> <seed1,seed2,...> [--robust] [--holdout FAM] [--L 32] [--H 64]"""
import argparse, json, os, pickle, time, numpy as np, pandas as pd, torch
from train import train_seq, predict, train_lgbm, predict_lgbm, class_prior
from evaluate import scores, conformal, perturb
from segments import build, normalize

torch.set_num_threads(int(os.environ.get("NT", "1")))
ap = argparse.ArgumentParser()
ap.add_argument('dataset'); ap.add_argument('tag'); ap.add_argument('kinds'); ap.add_argument('seeds')
ap.add_argument('--robust', action='store_true'); ap.add_argument('--holdout', default=None)
ap.add_argument('--L', type=int, default=32); ap.add_argument('--H', type=int, default=64)
ap.add_argument('--epochs', type=int, default=40); ap.add_argument('--patience', type=int, default=6)
ap.add_argument('--root', default='data'); ap.add_argument('--out', default='results')
a = ap.parse_args()
Q = {'cic': (0.12, 0.35), 'unsw': (0.08, 0.6)}
if a.holdout is None and a.L == 32:
    d = pickle.load(open(f'{a.root}/{a.dataset}_seg.pkl', 'rb'))
else:
    df = pd.read_parquet(f'{a.root}/{a.dataset}_flows.parquet')
    d = normalize(build(df, a.dataset, L=a.L, q_benign=Q[a.dataset][0], q_attack=Q[a.dataset][1], seed=0, holdout=a.holdout))
    del df
va, ca, te = [np.flatnonzero(d['split'] == s) for s in (1, 2, 3)]
os.makedirs(f'{a.out}/{a.tag}', exist_ok=True)
EXD = dict(delta0=1.0, warp_range=(0.01, 100.0), rate_range=((1e-3, 3.0), (0.01, 3.0)))
EXTRA = {'exalt': EXD, 'exalt_nogap': EXD, 'exalt_semi': EXD, 'exalt_euler': EXD,
         'exalt_single': dict(EXD, rate_range=((0.3, 0.3), (1.0, 1.0))),
         'exalt_nowarp': dict(delta0=0.1, warp_range=None, rate_range=((1 / 3600, 10.0), (0.01, 10.0))),
         'exalt_nodelta': dict(EXD, learn_delta=False)}
BASE = {'exalt': 'ltc_exp_arrival', 'exalt_nogap': 'ltc_exp_arrival', 'exalt_single': 'ltc_exp_arrival',
        'exalt_nowarp': 'ltc_exp_arrival', 'exalt_nodelta': 'ltc_exp_arrival',
        'exalt_semi': 'ltc_semi_arrival', 'exalt_euler': 'ltc_euler_arrival'}
PERT = [('jitter', 0.5), ('jitter', 1.0), ('quantize', 1.0), ('drop', 0.1), ('drop', 0.3), ('noise', 0.2)]
for kind in a.kinds.split(','):
    for seed in [int(s) for s in a.seeds.split(',')]:
        name = f'{a.dataset}_{kind}_s{seed}'
        if os.path.exists(f'{a.out}/{a.tag}/{name}.json'):
            continue
        t0 = time.time(); dd = d
        if kind == 'lgbm':
            m, info = train_lgbm(d, seed); pr = lambda D, idx: predict_lgbm(m, D, idx)
        else:
            base = BASE.get(kind, kind)
            if kind == 'exalt_nogap':
                dd = dict(d); dd['LDT'] = np.zeros_like(d['LDT'])
            m, info = train_seq(dd, base, seed=seed, epochs=a.epochs, patience=a.patience, bs=128, H=a.H, **EXTRA.get(kind, {}))
            pr = lambda D, idx: predict(m, D, idx)
        t1 = time.time(); Pt0 = pr(dd, te); inf_sec = time.time() - t1
        if not np.isfinite(Pt0).all():          # training diverged before any finite checkpoint existed
            res = dict(kind=kind, seed=seed, dataset=a.dataset, holdout=a.holdout, L=a.L, H=a.H, diverged=True,
                       info={k: v for k, v in info.items() if k != 'hist'}, hist=info.get('hist'))
            json.dump(res, open(f'{a.out}/{a.tag}/{name}.json', 'w'))
            print(f'{name}: DIVERGED after {info.get("epochs")} epochs', flush=True)
            continue
        Pv0, Pc0 = pr(dd, va), pr(dd, ca)
        # decision-rule prior exponent chosen on validation only (same rule for every model)
        lp = np.log(class_prior(d))
        adj = lambda P, s: (lambda z: np.exp(z - z.max(-1, keepdims=True)) / np.exp(z - z.max(-1, keepdims=True)).sum(-1, keepdims=True))(np.log(np.clip(P, 1e-9, 1)) + s * lp)
        grid = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
        vs = [scores(adj(Pv0, s), d, va)['macro_f1'] for s in grid]
        s_best = grid[int(np.argmax(vs))]
        Pv, Pc, Pt = adj(Pv0, s_best), adj(Pc0, s_best), adj(Pt0, s_best)
        res = dict(prior_shift=s_best, test_raw=scores(Pt0, d, te), kind=kind, seed=seed, dataset=a.dataset, holdout=a.holdout, L=a.L, H=a.H,
                   info={k: v for k, v in info.items() if k != 'hist'}, hist=info.get('hist'),
                   test=scores(Pt, d, te), val=scores(Pv, d, va), infer_sec=inf_sec, n_test_flows=int(d['M'][te].sum()),
                   conformal={str(e): conformal(Pc, Pt, d, ca, te, eps=e) for e in (0.001, 0.005, 0.01, 0.02, 0.05)})
        if kind.startswith('ltc') or kind.startswith('exalt'):
            rec = []; sub = te[:600]
            _ = predict(m, dd, sub, bs=len(sub), record=rec)
            lt = torch.stack(rec, 0).cpu().numpy()                          # [steps, batch, H]
            msk = dd['M'][sub].T                                      # padded steps are excluded
            vals = np.log10(np.clip(lt[msk].reshape(-1), 1e-8, None))
            res['lamT_hist'] = np.histogram(vals, bins=np.linspace(-8, 6, 57))[0].tolist()
            res['lamT_q'] = np.percentile(vals, [5, 25, 50, 75, 95]).tolist()
            cell = m.cell
            k_, g_ = [x.detach().cpu().numpy().tolist() for x in cell.rates()]
            res['kappa'], res['gamma'] = k_, g_
        if a.robust:
            res['robust'] = {}
            for pk, lv in PERT:
                if pk == 'quantize' and a.dataset == 'unsw':
                    continue
                pdd = perturb(dd, te, pk, lv, seed=seed)
                sel = np.arange(len(te))
                Pp = adj(pr(pdd, sel), s_best)
                res['robust'][f'{pk}:{lv}'] = scores(Pp, pdd, sel)['macro_f1']
        np.savez_compressed(f'{a.out}/{a.tag}/{name}.npz', Pt=Pt.astype(np.float16), Pc=Pc.astype(np.float16), Pv=Pv.astype(np.float16))
        json.dump(res, open(f'{a.out}/{a.tag}/{name}.json', 'w'))
        print(f'{name}: testF1 {res["test"]["macro_f1"]:.4f} rare {res["test"]["rare_f1"]:.3f} '
              f'FAR@1% {res["conformal"]["0.01"]["far"]:.4f} rareDet {res["conformal"]["0.01"]["rare_det"]:.3f} '
              f'epochs {info.get("epochs")} {time.time() - t0:.0f}s', flush=True)
