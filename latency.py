"""Per-record streaming latency (batch 1, one CPU thread) and parameter counts."""
import time, json, numpy as np, torch, pickle
from models import SeqModel
torch.set_num_threads(1)
EXD = dict(delta0=1.0, warp_range=(0.01, 100.0), rate_range=((1e-3, 3.0), (0.01, 3.0)))
KINDS = {'EXALT': ('ltc_exp_arrival', EXD), 'LTC-Semi': ('ltc_semi_fixed', {}), 'LTC-Euler': ('ltc_euler_fixed', {}),
         'LTC-RK4': ('ltc_rk4_fixed', {}), 'CfC': ('cfc', {}), 'ODE-RNN': ('odernn', {}), 'NCDE': ('ncde', {}),
         'GRU': ('gru', {}), 'LSTM': ('lstm', {}), 'Transformer': ('transformer', {})}
out = {}
for ds, D, C in [('cic', 80, 8), ('unsw', 55, 10)] * 3:
    out.setdefault(ds, {})
    for name, (kind, kw) in KINDS.items():
        m = SeqModel(kind, D, C, seed=0, **kw).eval()
        n = sum(p.numel() for p in m.parameters())
        x = torch.randn(1, 1, D); l = torch.rand(1, 1); dt = torch.rand(1, 1)
        with torch.no_grad():
            if kind == 'transformer':      # attention must re-read the context window at every arrival
                X = torch.randn(1, 32, D); Lg = torch.rand(1, 32); Dt = torch.rand(1, 32)
                for _ in range(20): m(X, Lg, Dt)
                t0 = time.perf_counter(); R = 300
                for _ in range(R): m(X, Lg, Dt)
            elif kind in ('lstm', 'gru'):
                for _ in range(50): m(x, l, dt)
                t0 = time.perf_counter(); R = 3000
                for _ in range(R): m(x, l, dt)
            else:
                e = m.enc(x[:, 0]); xin = torch.cat([e, l], -1); h = torch.zeros(1, 64)
                step = (lambda h: m.cell(xin, h, dt[:, 0], prev=xin)) if kind == 'ncde' else (lambda h: m.cell(xin, h, dt[:, 0]))
                for _ in range(50): step(h)
                t0 = time.perf_counter(); R = 3000
                for _ in range(R):
                    e = m.enc(x[:, 0]); xin = torch.cat([e, l], -1); h = step(h); m.head(torch.cat([h, e], -1))
            us = (time.perf_counter() - t0) / R * 1e6
        out[ds].setdefault(name, dict(params=n, trials=[]))['trials'].append(us)
        out[ds][name]['us_per_record'] = min(out[ds][name]['trials'])
        print(ds, name, n, round(us, 1), flush=True)
json.dump(out, open('results/latency.json', 'w'), indent=1)
