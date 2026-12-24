"""Large-N SYK, q=4, J=1: numerics of the paper.  Solver and ladder from syk_chaos.py.
Writes data.json (small laptop computation, a few minutes)."""
import json, numpy as np
from numpy.fft import rfft, irfft
from scipy.optimize import brentq
from syk_chaos import Grid, solve, ladder

q, al = 4, 0.5
g = Grid(2 ** 17, 16.0)
w, dw, n = g.w, g.dw, g.n
cq = ((1 - al) * np.tan(np.pi * al / 2) / (2 * np.pi)) ** (1.0 / q)
L = 4 * n


def M_of(xi_hat, y):
    """inf_x (x^2+y^2) int xi(dw)/(y^2+(x-w)^2), xi = mu*mu on the grid 2w."""
    k = np.arange(-n, n) * dw
    ker = 1.0 / (y * y + k * k)
    conv = irfft(xi_hat * rfft(ker, L), L)[n: n + 2 * n - 1]
    x = (np.arange(2 * n - 1) - n) * dw
    sel = np.abs(x) < 10
    v = (x[sel] ** 2 + y * y) * conv[sel]
    return float(v.min())


res = []
rho = None
for beta in (0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128):
    rho, it, err, mass = solve(g, q, beta, rho)
    lam, kap = ladder(g, q, beta, rho)
    nf = 0.5 * (1 + np.tanh(0.5 * beta * w))
    mu = 2 * rho * nf * dw
    mu /= mu.sum()
    xi = irfft(rfft(mu, L) ** 2, L)[: 2 * n - 1]          # masses at 2w[0]+k dw
    xi_hat = rfft(xi, L)
    ew = -0.5 * beta * w
    half = np.sum(mu * np.exp(np.clip(ew, -300, 300)))    # 2 G(beta/2)
    Z = float(half ** 2)
    f = lambda lam_: (q - 1) * Z / M_of(xi_hat, lam_ / 2) - 1
    lamA = brentq(f, 1e-3, 8.0, xtol=1e-5) if f(8.0) < 0 else None
    bound = {}
    for s in (0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0):
        bound[s] = (q - 1) * Z / M_of(xi_hat, np.pi * s / beta)
    # windows sup_x mu([x-e,x+e]) / e^al
    cum = np.concatenate([[0], np.cumsum(mu)])
    win = []
    for e in np.geomspace(4 * dw, 2.0, 60):
        k = max(int(round(e / dw)), 1)
        win.append([float(k * dw), float(np.max(cum[2 * k + 1:] - cum[:-(2 * k + 1)]) / (k * dw) ** al)])
    conf = []
    for u in np.linspace(0.02, 0.5, 49):
        G = 0.5 * np.sum(mu * np.exp(np.clip(-beta * u * w, -300, 300)))
        conf.append([float(u), float(beta ** al * G / (cq * (np.pi / np.sin(np.pi * u)) ** al))])
    res.append(dict(beta=beta, err=float(err), lam=lam, ratio=lam * beta / (2 * np.pi),
                    kappa=kap, lamA=lamA, Z=Z, bound=bound, win=win, conf=conf))
    print(beta, err, "ratio %.4f" % (lam * beta / (2 * np.pi)), "lamA_ratio",
          None if lamA is None else "%.3f" % (lamA * beta / (2 * np.pi)), flush=True)
    json.dump(res, open("data.json", "w"))
