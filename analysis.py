"""Aggregate results into tables (JSON) and black-and-white figures."""
import json, glob, os, pickle, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evaluate import cluster_bootstrap, holm

R = 'results'; FIG = 'figs'
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 7.5, 'axes.linewidth': 0.7, 'xtick.major.width': 0.6,
                     'ytick.major.width': 0.6, 'axes.edgecolor': 'black', 'legend.frameon': False, 'mathtext.fontset': 'dejavuserif'})
NAMES = {'exalt': 'EXALT', 'ltc_semi_fixed': 'LTC-Semi (fixed)', 'ltc_euler_fixed': 'LTC-Euler (fixed)', 'ltc_rk4_fixed': 'LTC-RK4 (fixed)',
         'gru': 'GRU', 'lstm': 'LSTM', 'cfc': 'CfC', 'odernn': 'ODE-RNN', 'ncde': 'Neural CDE', 'transformer': 'Transformer', 'lgbm': 'LightGBM',
         'ltc_exp_fixed': 'Exact update, unit step', 'exalt_semi': 'Semi-implicit, EXALT horizon', 'exalt_euler': 'Explicit Euler, EXALT horizon',
         'exalt_nowarp': 'Wall-clock horizon only', 'exalt_nogap': 'No log-gap input', 'exalt_single': 'Single initial time scale',
         'exalt_nodelta': 'Frozen settling time'}
MAIN = ['exalt', 'ltc_semi_fixed', 'ltc_euler_fixed', 'ltc_rk4_fixed', 'cfc', 'odernn', 'ncde', 'gru', 'lstm', 'transformer', 'lgbm']
DS = ['cic', 'unsw']; DSN = {'cic': 'CIC-IDS2017', 'unsw': 'UNSW-NB15'}


def load(tag):
    out = {}
    for f in glob.glob(f'{R}/{tag}/*.json'):
        r = json.load(open(f)); out.setdefault((r['dataset'], r['kind']), []).append(r)
    return out


def ms(vals, p=3):
    v = np.array([x for x in vals if x is not None and not np.isnan(x)])
    if len(v) == 0: return '–'
    return f'{v.mean():.{p}f} ± {v.std(ddof=0):.{p}f}' if len(v) > 1 else f'{v.mean():.{p}f}'


def main_table(M):
    T = {}
    for ds in DS:
        rows = []
        for k in MAIN:
            rs = M.get((ds, k), [])
            if not rs: continue
            g = lambda f: [f(r) for r in rs]
            rows.append(dict(kind=k, n=len(rs), macro=g(lambda r: r['test']['macro_f1']), rare=g(lambda r: r['test']['rare_f1']),
                             mcc=g(lambda r: r['test']['mcc']), prauc=g(lambda r: r['test']['pr_auc_attack']), ece=g(lambda r: r['test']['ece']),
                             bal=g(lambda r: r['test']['bal_acc']), far=g(lambda r: r['conformal']['0.01']['far']),
                             det=g(lambda r: r['conformal']['0.01']['det']), rdet=g(lambda r: r['conformal']['0.01']['rare_det']),
                             rcor=g(lambda r: r['conformal']['0.01']['rare_correct']), k2u=g(lambda r: r['conformal']['0.01']['known_to_unknown']),
                             robust={p: g(lambda r: r.get('robust', {}).get(p, np.nan)) for p in rs[0].get('robust', {})},
                             train=g(lambda r: r['info']['train_sec']), epochs=g(lambda r: r['info'].get('epochs') or 0),
                             params=rs[0]['info']['params'], shift=g(lambda r: r['prior_shift']),
                             perclass={c: g(lambda r: r['test'].get(f'f1[{c}]', np.nan)) for c in [x[3:-1] for x in rs[0]['test'] if x.startswith('f1[')]}))
        T[ds] = rows
    return T


def significance(ds, kinds, tag='m'):
    d = pickle.load(open(f'data/{ds}_seg.pkl', 'rb'))
    te = np.flatnonzero(d['split'] == 3)
    P = {}
    for k in kinds:
        fs = sorted(glob.glob(f'{R}/{tag}/{ds}_{k}_s*.npz'))
        if fs: P[k] = [np.load(f)['Pt'].astype(np.float32) for f in fs]
    res = {}
    for k in kinds:
        if k == 'exalt' or k not in P or 'exalt' not in P: continue
        res[k] = cluster_bootstrap(P['exalt'], P[k], d, te, B=1000, seed=0)
    ad = holm([v['p'] for v in res.values()])
    for (k, v), a in zip(res.items(), ad): v['p_holm'] = float(a)
    return res


def fig_freq(M):
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.35), gridspec_kw=dict(wspace=0.42))
    z = np.logspace(-2, 1.5, 400)
    ax = axes[0]
    curves = [('exact $e^{-z}$', np.exp(-z), '-', 'black'), ('semi-implicit $(1+z)^{-1}$', 1 / (1 + z), '--', 'black'),
              ('explicit Euler $|1-z|$', np.abs(1 - z), ':', 'black'), ('RK4 $|r(z)|$', np.abs(1 - z + z**2 / 2 - z**3 / 6 + z**4 / 24), '-.', '0.45')]
    for lab, y, ls, c in curves:
        ax.plot(z, y, ls=ls, color=c, lw=1.1, label=lab)
    ax.axhline(1, color='0.6', lw=0.6); ax.axvline(2.785, color='0.45', lw=0.6, ls='-.'); ax.axvline(2.0, color='0.3', lw=0.6, ls=':')
    ax.annotate('RK4 floor 0.27', xy=(1.596, 0.2704), xytext=(0.012, 0.06), fontsize=6.4, arrowprops=dict(arrowstyle='->', lw=0.6))
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(1e-3, 30); ax.set_xlim(1e-2, 30)
    ax.set_xlabel('$z=\\lambda T$ per record'); ax.set_ylabel('retention $|r(z)|$')
    ax.set_title('(a) one-record retention', fontsize=7.5)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.33), fontsize=6.0, ncol=2, handlelength=2.0, columnspacing=0.8)
    bins = np.linspace(-8, 6, 57); cen = (bins[:-1] + bins[1:]) / 2
    sty = {'ltc_euler_fixed': (':', 'black'), 'ltc_semi_fixed': ('--', 'black'), 'ltc_rk4_fixed': ('-.', '0.45'), 'exalt': ('-', 'black')}
    for ax, ds, tt in [(axes[1], 'cic', '(b) learned spectra, CIC-IDS2017'), (axes[2], 'unsw', '(c) learned spectra, UNSW-NB15')]:
        for k, (ls, c) in sty.items():
            rs = M.get((ds, k), [])
            if not rs: continue
            h = np.sum([r['lamT_hist'] for r in rs], 0).astype(float); h /= h.sum()
            ax.plot(cen, h, ls=ls, color=c, lw=1.1, label=NAMES[k].replace(' (fixed)', ' (unit step)'))
        ax.axvline(np.log10(2.785), color='0.45', lw=0.6, ls='-.'); ax.axvline(np.log10(2.0), color='0.3', lw=0.6, ls=':')
        ax.set_xlabel('$\\log_{10}(\\lambda_k T_k)$'); ax.set_ylabel('share of neuron-records'); ax.set_xlim(-5, 3.5)
        ax.set_title(tt, fontsize=7.5)
    axes[1].legend(loc='upper center', bbox_to_anchor=(1.18, -0.33), fontsize=6.0, ncol=2, handlelength=2.2)
    plt.savefig(f'{FIG}/fig2_freq.png', dpi=300, bbox_inches='tight', facecolor='white'); plt.close()


def fig_main(T):
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.9), gridspec_kw=dict(wspace=0.75))
    fig.subplots_adjust(bottom=0.2)
    for ax, ds in zip(axes, DS):
        rows = sorted(T[ds], key=lambda r: np.mean(r['macro']))
        for i, r in enumerate(rows):
            mk = 'D' if r['kind'] == 'exalt' else 'o'
            ax.plot(r['macro'], [i] * len(r['macro']), mk, ms=3.2, mfc='black' if r['kind'] == 'exalt' else 'white', mec='black', mew=0.7)
            ax.plot([np.mean(r['macro'])], [i], '|', ms=9, color='black', mew=1.4)
            ax.plot(r['rare'], [i] * len(r['rare']), 's', ms=3.0, mfc='0.55', mec='0.55', mew=0.4)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([NAMES[r['kind']] for r in rows], fontsize=6.8)
        ax.set_xlabel('F1 on test flows'); ax.set_title(DSN[ds], fontsize=7.8); ax.grid(axis='x', color='0.88', lw=0.5)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker='o', ls='', mfc='white', mec='black', ms=4, label='macro-F1 (seed)'),
         Line2D([], [], marker='|', ls='', color='black', ms=8, mew=1.4, label='macro-F1 (mean)'),
         Line2D([], [], marker='s', ls='', mfc='0.55', mec='0.55', ms=4, label='rare-family F1 (seed)')]
    fig.legend(handles=h, loc='upper center', ncol=3, bbox_to_anchor=(0.5, -0.02), fontsize=6.8)
    plt.savefig(f'{FIG}/fig3_main.png', dpi=300, bbox_inches='tight', facecolor='white'); plt.close()


def fig_conf(M):
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.4), gridspec_kw=dict(wspace=0.3))
    sty = {'exalt': ('-', 'D', 'black'), 'ltc_semi_fixed': ('--', 'o', 'black'), 'gru': (':', 's', 'black'), 'cfc': ('-.', '^', '0.4'), 'lgbm': ('-', 'v', '0.6')}
    eps = ['0.001', '0.005', '0.01', '0.02', '0.05']
    for ax, ds in zip(axes, DS):
        for k, (ls, mk, c) in sty.items():
            rs = M.get((ds, k), [])
            if not rs: continue
            far = np.array([[r['conformal'][e]['far'] for e in eps] for r in rs]).mean(0)
            rd = np.array([[r['conformal'][e]['rare_det'] for e in eps] for r in rs]).mean(0)
            ax.plot(far, rd, ls=ls, marker=mk, color=c, ms=3.2, mfc='black' if k == 'exalt' else 'white', lw=1.0, label=NAMES[k].replace(' (fixed)', ''))
        ax.set_ylim((0.94, 1.004) if ds == 'cic' else (0.75, 1.0))
        ax.set_xscale('log'); ax.set_xlabel('empirical benign false-alarm rate'); ax.set_ylabel('rare-family detection rate')
        ax.set_title(DSN[ds], fontsize=7.8); ax.grid(color='0.9', lw=0.5)
    axes[0].legend(loc='upper center', bbox_to_anchor=(1.15, -0.25), ncol=5, fontsize=6.6)
    plt.savefig(f'{FIG}/fig4_conf.png', dpi=300, bbox_inches='tight', facecolor='white'); plt.close()


def fig_robust(T):
    pert = [('jitter:0.5', 'jitter 0.5'), ('jitter:1.0', 'jitter 1.0'), ('quantize:1.0', '1 s clock'), ('drop:0.1', 'drop 10%'), ('drop:0.3', 'drop 30%'), ('noise:0.2', 'noise 0.2')]
    ks = ['exalt', 'ltc_semi_fixed', 'ltc_rk4_fixed', 'gru', 'cfc', 'transformer', 'lgbm']
    hatch = {'exalt': '', 'ltc_semi_fixed': '////', 'ltc_rk4_fixed': 'xxxx', 'gru': '....', 'cfc': '\\\\\\\\', 'transformer': '----', 'lgbm': ''}
    fc = {'exalt': 'black', 'lgbm': '0.7'}
    fig, axes = plt.subplots(2, 1, figsize=(7.16, 3.9), gridspec_kw=dict(hspace=0.55))
    for ax, ds in zip(axes, DS):
        rows = {r['kind']: r for r in T[ds]}
        pp = [p for p in pert if p[0] in next(iter(rows.values()))['robust']]
        w = 0.8 / len(ks)
        for j, k in enumerate(ks):
            if k not in rows: continue
            base = np.mean(rows[k]['macro'])
            drops = [np.mean(rows[k]['robust'][p]) - base for p, _ in pp]
            ax.bar(np.arange(len(pp)) + (j - len(ks) / 2 + 0.5) * w, drops, w * 0.92, color=fc.get(k, 'white'), edgecolor='black', lw=0.5,
                   hatch=hatch[k], label=NAMES[k].replace(' (fixed)', ''))
        ax.axhline(0, color='black', lw=0.6); ax.set_xticks(range(len(pp))); ax.set_xticklabels([n for _, n in pp])
        ax.set_ylabel('change in macro-F1'); ax.set_title(DSN[ds], fontsize=7.8); ax.grid(axis='y', color='0.9', lw=0.5)
    axes[1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=7, fontsize=6.4, handlelength=1.6, columnspacing=1.0)
    plt.savefig(f'{FIG}/fig5_robust.png', dpi=300, bbox_inches='tight', facecolor='white'); plt.close()


if __name__ == '__main__':
    M = load('m'); A = load('abl')
    T = main_table(M)
    json.dump(T, open(f'{R}/main_table.json', 'w'))
    fig_freq(M); fig_main(T); fig_conf(M); fig_robust(T)
    for ds in DS:
        for r in T[ds]:
            print(ds, r['kind'], r['n'], ms(r['macro']), 'rare', ms(r['rare']), 'FAR', ms(r['far'], 4), 'rdet', ms(r['rdet']), 'shift', r['shift'])
