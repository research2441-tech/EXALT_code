import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.family': 'DejaVu Serif', 'mathtext.fontset': 'dejavuserif'})
fig, ax = plt.subplots(figsize=(7.16, 3.9)); ax.set_xlim(-1.5, 101.5); ax.set_ylim(0, 62); ax.axis('off')
B = {}
def box(k, x, y, w, h, title, sub=None, fill='white', lw=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=1.0', fc=fill, ec='black', lw=lw))
    B[k] = (x, y, w, h)
    if sub:
        ax.text(x + w / 2, y + h - 2.6, title, ha='center', va='center', fontweight='bold', fontsize=7.1)
        ax.text(x + w / 2, y + (h - 4.4) / 2, sub, ha='center', va='center', fontsize=6.4, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha='center', va='center', fontweight='bold', fontsize=7.1)
def P(k, side, f=0.5):
    x, y, w, h = B[k]; g = 0.35
    return {'l': (x - g, y + h * f), 'r': (x + w + g, y + h * f), 't': (x + w * f, y + h + g), 'b': (x + w * f, y - g)}[side]
def arrow(a, b, ls='-', cs='arc3,rad=0'):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=9, lw=0.9, ls=ls, color='black', connectionstyle=cs, shrinkA=0, shrinkB=0))
# middle row: inference path
y0, h0 = 25, 15
box('exp', 0, y0, 16, h0, 'Flow exporter', 'flow record $x_k$\nstart time $t_k$')
box('str', 19.5, y0, 18.5, h0, 'Host-pair stream', 'order by $t_k$\ngap $\\Delta t_k=t_k-t_{k-1}$')
box('enc', 41.5, y0, 16, h0, 'Flow encoder', '$e_k=\\phi(x_k)$\nwith $\\log(1+\\Delta t_k)$')
box('cell', 61, y0, 19.5, h0, 'EXALT cell', 'gate $f_k$, target $v_k$\nrate $\\lambda_k=\\kappa+\\gamma\\odot f_k$\nexact step over $T_k$', fill='#e6e6e6', lw=1.3)
box('head', 84, y0, 16, h0, 'Readout', 'class scores\n$p_k$ from $[h_k,e_k]$')
for a, b in [('exp', 'str'), ('str', 'enc'), ('enc', 'cell'), ('cell', 'head')]:
    arrow(P(a, 'r'), P(b, 'l'))
# recurrence below the cell
arrow(P('cell', 'b', 0.78), P('cell', 'b', 0.22), cs='arc3,rad=-1.1')
ax.text(55.5, 19.6, 'state $h_{k-1}\\rightarrow h_k$', ha='center', va='center', fontsize=6.4, style='italic')
# top row: training path
box('loss', 38, 49, 45, 11, 'Logit-adjusted cross-entropy (training only)', 'class prior $\\pi_c$; attempted flows masked')
arrow(P('head', 't', 0.5), P('loss', 'r', 0.5), cs='angle,angleA=90,angleB=0,rad=0')
arrow((71.5, 48.65), (71.5, 40.35), ls='--')
arrow((49.5, 48.65), (49.5, 40.35), ls='--')
ax.text(60.5, 44.2, 'reverse-mode\ngradients', ha='center', va='center', fontsize=6.4, style='italic', linespacing=1.1,
        bbox=dict(fc='white', ec='none', pad=0.3))
# bottom row: leakage control and alerting
box('blk', 19.5, 0.5, 18.5, 12.5, 'Time-block split', 'train / val / cal / test\nno block shared')
box('cal', 46, 0.5, 24, 12.5, 'Benign calibration', 'held-out benign scores\nfrom calibration blocks')
box('conf', 77, 0.5, 23, 12.5, 'Conformal alerting', 'pass if $p_{\\mathrm{ben}}>\\varepsilon$\nelse alert family or\nunknown queue')
arrow(P('str', 'b'), P('blk', 't'))
arrow(P('blk', 'r'), P('cal', 'l'))
arrow(P('cal', 'r'), P('conf', 'l'))
arrow((92, 24.65), (92, 13.35))
plt.savefig('figs/fig1_arch.png', dpi=300, bbox_inches='tight', facecolor='white')
