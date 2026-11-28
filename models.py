"""Sequence models compared in the study. Every model receives the same encoded flow e_k and the same
log-gap channel, and every model reads out from [h_k, e_k] through the same head."""
import math, torch, torch.nn as nn, torch.nn.functional as F


def loguniform(n, lo, hi, g):
    return torch.exp(torch.empty(n).uniform_(math.log(lo), math.log(hi), generator=g))


def inv_softplus(x):
    return x + torch.log(-torch.expm1(-x))


class LTCCell(nn.Module):
    """Liquid time-constant vector field  dh/dt = -(kappa + gamma*f) h + gamma*f*v,
    f = sigmoid(.), v = tanh(.) computed from (e, h). `solver` chooses the discrete update and `clock`
    chooses the integration horizon (fixed unit step or measured inter-arrival gap)."""

    def __init__(self, E, H, solver='exp', clock='arrival', rate_range=None, learn_delta=True, seed=0,
                 delta0=0.1, warp_range=None):
        super().__init__()
        self.H, self.solver, self.clock = H, solver, clock
        self.inp = nn.Linear(E + 1, 2 * H)          # +1: log-gap channel
        self.rec = nn.Linear(H, 2 * H, bias=False)
        g = torch.Generator().manual_seed(seed)
        if rate_range is None:
            rate_range = ((1 / 3600, 10.0), (0.01, 10.0)) if clock == 'arrival' else ((1e-3, 1.5), (0.01, 0.5))
        (klo, khi), (glo, ghi) = rate_range
        self.rho = nn.Parameter(inv_softplus(loguniform(H, klo, khi, g)))    # kappa = 1/tau, per neuron
        self.beta = nn.Parameter(inv_softplus(loguniform(H, glo, ghi, g)))   # gamma, gate-driven rate scale
        self.delta = nn.Parameter(inv_softplus(torch.full((H,), float(delta0))), requires_grad=learn_delta)  # per-record time
        self.warp_range = warp_range
        if warp_range is not None:   # per-neuron weight of wall-clock time in the horizon
            self.omega = nn.Parameter(inv_softplus(loguniform(H, warp_range[0], warp_range[1], g)))
        nn.init.orthogonal_(self.rec.weight, gain=0.5)

    def gates(self, xin, h):
        z = self.inp(xin) + self.rec(h)
        f, v = torch.sigmoid(z[:, :self.H]), torch.tanh(z[:, self.H:])
        return f, v

    def rates(self):
        return F.softplus(self.rho), F.softplus(self.beta)

    def field(self, xin, h):
        f, v = self.gates(xin, h); kappa, gamma = self.rates()
        return -(kappa + gamma * f) * h + gamma * f * v

    def horizon(self, dt):
        if self.clock == 'arrival':
            if self.warp_range is not None:
                return F.softplus(self.delta) + F.softplus(self.omega) * dt[:, None]
            return F.softplus(self.delta) + dt[:, None]
        return torch.ones(dt.shape[0], 1, device=dt.device)

    def forward(self, xin, h, dt, record=None):
        T = self.horizon(dt)
        kappa, gamma = self.rates()
        if self.solver == 'rk4':
            k1 = self.field(xin, h); k2 = self.field(xin, h + 0.5 * T * k1)
            k3 = self.field(xin, h + 0.5 * T * k2); k4 = self.field(xin, h + T * k3)
            hn = h + T / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            if record is not None:
                f, _ = self.gates(xin, h); record.append(((kappa + gamma * f) * T).detach())
            return hn
        f, v = self.gates(xin, h)
        lam = kappa + gamma * f
        drive = gamma * f * v
        if record is not None:
            record.append((lam * T).detach())
        if self.solver == 'euler':
            return h + T * (drive - lam * h)
        if self.solver == 'semi':
            return (h + T * drive) / (1.0 + T * lam)
        hstar = drive / lam                           # frozen-gate equilibrium
        return hstar + (h - hstar) * torch.exp(-lam * T)


class CfCCell(nn.Module):
    def __init__(self, E, H):
        super().__init__()
        self.bb = nn.Linear(E + 1 + H, H); self.f = nn.Linear(H, H); self.g = nn.Linear(H, H); self.hh = nn.Linear(H, H)
        self.delta = nn.Parameter(inv_softplus(torch.full((H,), 0.1)))

    def forward(self, xin, h, dt, record=None):
        b = torch.tanh(self.bb(torch.cat([xin, h], 1)))
        T = F.softplus(self.delta) + dt[:, None]
        s = torch.sigmoid(-self.f(b) * T)
        return s * torch.tanh(self.g(b)) + (1 - s) * torch.tanh(self.hh(b))


class ODERNNCell(nn.Module):
    def __init__(self, E, H, substeps=2):
        super().__init__()
        self.ode = nn.Sequential(nn.Linear(H, H), nn.Tanh(), nn.Linear(H, H), nn.Tanh())
        self.gru = nn.GRUCell(E + 1, H); self.n = substeps

    def forward(self, xin, h, dt, record=None):
        tau = torch.log1p(dt)[:, None] / self.n     # log-warped gap keeps the explicit flow stable
        for _ in range(self.n):
            h = h + tau * self.ode(h)
        return self.gru(xin, h)


class NCDECell(nn.Module):
    """Neural CDE with a linear path X = [log cumulative time, e], one Euler step per interval."""

    def __init__(self, E, H):
        super().__init__()
        self.E1 = E + 1; self.H = H
        self.vf = nn.Sequential(nn.Linear(H, H), nn.ReLU(), nn.Linear(H, H * self.E1))
        self.init = nn.Linear(self.E1, H)

    def forward(self, xin, h, dt, record=None, prev=None):
        if prev is None:
            return torch.tanh(self.init(xin))
        A = torch.tanh(self.vf(h)).view(-1, self.H, self.E1)
        return h + torch.bmm(A, (xin - prev).unsqueeze(-1)).squeeze(-1)


class SeqModel(nn.Module):
    def __init__(self, kind, D, C, E=48, H=64, seed=0, **kw):
        super().__init__()
        torch.manual_seed(seed)
        self.kind, self.H = kind, H
        self.enc = nn.Sequential(nn.Linear(D, E), nn.GELU(), nn.Linear(E, E), nn.GELU())
        if kind in ('lstm', 'gru'):
            self.rnn = (nn.LSTM if kind == 'lstm' else nn.GRU)(E + 1, H, batch_first=True)
        elif kind == 'transformer':
            self.proj = nn.Linear(E + 2, H)
            layer = nn.TransformerEncoderLayer(H, 4, 2 * H, dropout=0.1, batch_first=True, norm_first=True)
            self.tf = nn.TransformerEncoder(layer, 2)
        elif kind == 'cfc':
            self.cell = CfCCell(E, H)
        elif kind == 'odernn':
            self.cell = ODERNNCell(E, H)
        elif kind == 'ncde':
            self.cell = NCDECell(E, H)
        else:  # ltc variants: ltc_<solver>_<clock>
            _, solver, clock = kind.split('_')
            self.cell = LTCCell(E, H, solver=solver, clock=clock, seed=seed, **kw)
        self.head = nn.Sequential(nn.Linear(H + E, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, C))

    def forward(self, X, LDT, DT, record=None):
        B, L, _ = X.shape
        e = self.enc(X)
        xin = torch.cat([e, LDT.unsqueeze(-1)], -1)
        if self.kind in ('lstm', 'gru'):
            hs, _ = self.rnn(xin)
        elif self.kind == 'transformer':
            cum = torch.log1p(torch.cumsum(DT * (torch.arange(L, device=X.device) > 0), 1)) / 4.0
            z = self.proj(torch.cat([xin, cum.unsqueeze(-1)], -1))
            mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=X.device), 1)
            hs = self.tf(z, mask=mask)
        else:
            h = torch.zeros(B, self.H, device=X.device); out = []
            if self.kind == 'ncde':
                cum = torch.log1p(torch.cumsum(DT * (torch.arange(L, device=X.device) > 0), 1)) / 4.0
                path = torch.cat([e, cum.unsqueeze(-1)], -1); prev = None
                for k in range(L):
                    h = self.cell(path[:, k], h, DT[:, k], prev=prev); prev = path[:, k]; out.append(h)
            else:
                for k in range(L):
                    h = self.cell(xin[:, k], h, DT[:, k], record=record); out.append(h)
            hs = torch.stack(out, 1)
        return self.head(torch.cat([hs, e], -1))


def gate_evals(kind):
    """Gate (vector-field) evaluations per flow."""
    return 4 if kind.startswith('ltc_rk4') else 1
