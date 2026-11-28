"""Onset/gap figure, ablation figure, LOAFO, sensitivity and efficiency figures."""
import json, glob, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analysis import NAMES, load, DSN
R = 'results'; FIG = 'figs'
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 7.5, 'axes.linewidth': 0.7, 'legend.frameon': False, 'mathtext.fontset': 'dejavuserif'})
STY = {'exalt': ('-', 'D', 'black'), 'ltc_semi_fixed': ('--', 'o', 'black'), 'ltc_euler_fixed': (':', 's', 'black'),
       'ltc_rk4_fixed': ('-.', '^', '0.45'), 'cfc': ('-', 'v', '0.65'), 'gru': ('--', 'x', '0.55'), 'lgbm': (':', '+', '0.6')}


def fig_onset():
    C = json.load(open(f'{R}/conditions.json'))
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.35), gridspec_kw=dict(wspace=0.42))
    for ax, ds in zip(axes[:2], ['cic', 'unsw']):
        for k in ['exalt', 'ltc_semi_fixed', 'ltc_euler_fixed', 'ltc_rk4_fixed', 'cfc', 'gru']:
            if k not in C[ds]: continue
            y = np.nanmean(C[ds][k]['run_correct'], 0)
            ls, mk, c = STY[k]
            ax.plot(range(1, 9), y, ls=ls, marker=mk, color=c, ms=3.0, mfc='black' if k == 'exalt' else 'white', lw=1.0, label=NAMES[k].replace(' (fixed)', ''))
        ax.set_xticks(range(1, 9)); ax.set_xticklabels(['1', '2', '3', '4', '5', '6', '7', '≥8'])
        ax.set_xlabel('position inside attack run'); ax.set_ylabel('correct family rate'); ax.set_title(f'({"ab"[ds == "unsw"]}) onset, {DSN[ds]}', fontsize=7.5)
        ax.grid(color='0.9', lw=0.5)
    ax = axes[2]
    labs = ['= 0 s', '0–60 s', '> 60 s']
    ks = ['exalt', 'ltc_semi_fixed', 'ltc_euler_fixed', 'ltc_rk4_fixed', 'cfc', 'gru']
    for j, k in enumerate(ks):
        if k not in C['cic']: continue
        y = np.mean(C['cic'][k]['gap_f1'], 0); ls, mk, c = STY[k]
        ax.plot(np.arange(3) + (j - 2.5) * 0.09, y, ls='', marker=mk, color=c, ms=3.6, mfc='white' if k != 'exalt' else 'black', mew=0.8)
    ax.set_xticks(range(3)); ax.set_xticklabels([f'{l}\n{n / 1000:.1f}k' for l, n in zip(['0 s', '<60 s', '>60 s'], C['cic']['gap_counts'])], fontsize=6.8); ax.set_xlim(-0.6, 2.6)
    ax.set_xlabel('gap before the record'); ax.set_ylabel('macro-F1'); ax.set_title('(c) by preceding gap, CIC-IDS2017', fontsize=7.5)
    ax.grid(axis='y', color='0.9', lw=0.5)
    axes[0].legend(loc='upper center', bbox_to_anchor=(1.75, -0.36), ncol=6, fontsize=6.5, handlelength=2.2)
    plt.savefig(f'{FIG}/fig6_onset.png', dpi=300, bbox_inches='tight', facecolor='white'); plt.close()


def fig_loafo():
    rows = []
    for f in glob.glob(f'{R}/loafo_*/*.json'):
        r = json.load(open(f)); c = r['conformal']['0.01']
        rows.append((r['dataset'], r['holdout'], r['kind'], c.get('unseen_alert', np.nan), c.get('unseen_unknown', np.nan), c['far']))
    if not rows: return rows
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.3), gridspec_kw=dict(wspace=0.3))
    ks = ['exalt', 'ltc_semi_fixed', 'gru', 'lgbm']; mk = {'exalt': 'D', 'ltc_semi_fixed': 'o', 'gru': 's', 'lgbm': '^'}
    fc = {'exalt': 'black', 'ltc_semi_fixed': 'white', 'gru': '0.6', 'lgbm': 'white'}
    for ax, ds in zip(axes, ['cic', 'unsw']):
        fams = sorted({r[1] for r in rows if r[0] == ds})
        for j, k in enumerate(ks):
            xs, ys = [], []
            for i, fm in enumerate(fams):
                v = [r[3] for r in rows if r[0] == ds and r[1] == fm and r[2] == k]
                if v: xs.append(i + (j - 1.5) * 0.12); ys.append(v[0])
            ax.plot(xs, ys, mk[k], ms=4.2, mfc=fc[k], mec='black', mew=0.7, ls='', label=NAMES[k].replace(' (fixed)', ''))
        ax.set_xticks(range(len(fams))); ax.set_xticklabels([f.replace('Reconnaissance', 'Recon.') for f in fams], fontsize=6.8); ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel('unseen flows alerted at $\\varepsilon=0.01$'); ax.set_title(DSN[ds], fontsize=7.8); ax.grid(axis='y', color='0.9', lw=0.5)
    axes[0].legend(loc='upper center', bbox_to_anchor=(1.15, -0.17), ncol=4, fontsize=6.6)
    plt.savefig(f'{FIG}/fig7_loafo.png', dpi=300, bbox_inches='tight', facecolor='white'); plt.close()
    return rows


def fig_sens_cost(T):
    S = {}
    for f in glob.glob(f'{R}/sens*/*.json'):
        r = json.load(open(f)); S[(r['dataset'], r['L'], r['H'])] = r['test']['macro_f1']
    for ds in ['cic', 'unsw']:
        for r in json.load(open(f'{R}/main_table.json'))[ds]:
            if r['kind'] == 'exalt': S[(ds, 32, 64)] = r['macro'][0]
    Lat = json.load(open(f'{R}/latency.json')) if glob.glob(f'{R}/latency.json') else None
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.3), gridspec_kw=dict(wspace=0.62))
    for ax, var, vals, lab in [(axes[0], 'L', [8, 16, 32, 64], 'segment length $L$'), (axes[1], 'H', [16, 32, 64, 128], 'state size $H$')]:
        for ds, ls, mk in [('cic', '-', 'D'), ('unsw', '--', 'o')]:
            ys = [S.get((ds, v, 64) if var == 'L' else (ds, 32, v), np.nan) for v in vals]
            ax.plot(vals, ys, ls=ls, marker=mk, color='black', mfc='white', ms=3.5, lw=1.0, label=DSN[ds])
        ax.set_xscale('log', base=2); ax.set_xticks(vals); ax.set_xticklabels(vals); ax.set_xlabel(lab); ax.set_ylabel('EXALT macro-F1 (seed 0)')
        ax.grid(color='0.9', lw=0.5)
    axes[0].set_title('(a) sensitivity to $L$', fontsize=7.5); axes[1].set_title('(b) sensitivity to $H$', fontsize=7.5)
    axes[0].legend(loc='upper center', bbox_to_anchor=(0.6, -0.27), ncol=2, fontsize=6.6)
    ax = axes[2]
    if Lat:
        items = sorted(Lat['cic'].items(), key=lambda kv: kv[1]['us_per_record'])
        y = np.arange(len(items))
        ax.barh(y, [v['us_per_record'] for _, v in items], 0.62, color=['black' if n == 'EXALT' else 'white' for n, _ in items], edgecolor='black', lw=0.6)
        ax.set_yticks(y); ax.set_yticklabels([n for n, _ in items], fontsize=6.6)
        for yi, (n, v) in zip(y, items):
            ax.text(v['us_per_record'] + 12, yi, f"{v['us_per_record']:.0f}", va='center', fontsize=6.0)
        ax.set_xlim(0, max(v['us_per_record'] for _, v in items) * 1.22)
        ax.set_xlabel('µs per record (1 CPU thread)'); ax.grid(axis='x', color='0.9', lw=0.5)
        ax.set_title('(c) streaming latency, CIC-IDS2017', fontsize=7.5)
    plt.savefig(f'{FIG}/fig8_sens_cost.png', dpi=300, bbox_inches='tight', facecolor='white'); plt.close()
    return S


if __name__ == '__main__':
    fig_onset(); print(fig_loafo())
