"""SYK large-N: finite-temperature spectral function and retarded-ladder exponent.

H = i^{q/2} sum_A J_A psi_A / 2^{q/2}, E J_A^2 = (q-1)!/N^{q-1}, psi^2 = 1 (standard J = 1).
rho: symmetric spectral density of C(t) = Re<psi(t)psi>, mass 1.
mu = 2 rho/(1+e^{-beta w}),  M(t) = 2^{2-q} Re W^{q-1},  W = int mu e^{-iwt},
D(z) = 1/(z - S(z)),  S(z) = -i int_0^inf e^{izt} M(t) dt.
Ladder: K_lam = (q-1) a_lam F[V F^{-1}(a_lam .)],  a_lam(w) = |D(w+i lam/2)|,
V(t) = (Glr(t)/2)^{q-2},  Glr(t) = int rho cos(wt)/cosh(beta w/2).
Usage: syk_chaos.py q log2n W beta1,beta2,... out.json
"""
import sys, json, time
import numpy as np
from scipy import fft
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.optimize import brentq
from scipy.special import gamma


class Grid:
    def __init__(self, n, W):
        self.n = n
        self.dw = 2 * W / n
        self.w = (np.arange(n) - n // 2) * self.dw
        self.dt = 2 * np.pi / (n * self.dw)
        self.t = np.arange(n) * self.dt

    def to_time(self, f):
        """int f(w) e^{-iwt} dw at signed times (fft order)."""
        return fft.fft(fft.ifftshift(f), workers=4) * self.dw

    def half_laplace(self, g, y=0.0):
        """int_0^inf e^{iwt - yt} g(t) dt on the w grid."""
        h = np.zeros(self.n, dtype=complex)
        m = self.n // 2
        h[:m] = g[:m] * np.exp(-y * self.t[:m])
        h[0] *= 0.5
        return fft.fftshift(fft.ifft(h, workers=4)) * self.n * self.dt


def solve(g, q, beta, rho0=None, tol=1e-9, itmax=3000):
    w = g.w
    fermi = 0.5 * (1 + np.tanh(0.5 * beta * w))
    rho = rho0 if rho0 is not None else (1 / np.pi) * 0.3 / (w * w + 0.09)
    rho = rho / (np.sum(rho) * g.dw)
    x = 0.3
    last = 1e9
    for it in range(itmax):
        Wt = g.to_time(2 * rho * fermi)
        M = 2.0 ** (2 - q) * np.real(Wt ** (q - 1))
        S = -1j * g.half_laplace(M)
        new = -np.imag(1.0 / (w - S + 1e-12j)) / np.pi
        new = 0.5 * (new + np.roll(new[::-1], 1))
        new = np.maximum(new, 0)
        mass = np.sum(new) * g.dw
        new /= mass
        err = np.sum(np.abs(new - rho)) * g.dw
        rho = (1 - x) * rho + x * new
        x = max(0.05, x * 0.8) if err > last * 1.02 else min(0.6, x * 1.02)
        last = err
        if err < tol:
            break
    return rho, it, err, mass


def ladder(g, q, beta, rho):
    w = g.w
    Ct = np.real(g.to_time(rho))
    sech = 1.0 / np.cosh(np.clip(0.5 * beta * w, -300, 300))
    V = (np.real(g.to_time(rho * sech)) / 2) ** (q - 2)

    def kappa(lam):
        a = np.abs(g.half_laplace(Ct, y=lam / 2))

        def mv(x):
            h = a * np.ravel(x)
            ht = fft.fft(fft.ifftshift(h), workers=4)
            return (q - 1) * a * np.real(fft.fftshift(fft.ifft(V * ht, workers=4)))

        op = LinearOperator((g.n, g.n), matvec=mv, dtype=float)
        val = eigsh(op, k=1, which="LA", v0=sech, tol=1e-9, return_eigenvectors=False)
        return float(val[0])

    unit = 2 * np.pi / beta
    lam = brentq(lambda l: kappa(l) - 1.0, min(0.02 * unit, 0.2), 2.0 * unit, xtol=1e-7 * min(unit, 1.0))
    return lam, {s: kappa(s * unit) for s in (0.01, 0.5, 1.0, 2.0, 4.0)}


def windows(g, q, beta, rho):
    """sup_x mu([x-e,x+e]) / e^(2/q)."""
    mu = 2 * rho * 0.5 * (1 + np.tanh(0.5 * beta * g.w)) * g.dw
    cum = np.concatenate([[0], np.cumsum(mu)])
    out = {}
    for e in (8 / beta, 32 / beta, 0.1, 0.3, 1.0):
        k = max(int(round(e / g.dw)), 1)
        if 2 * k < g.n:
            out["%.4g" % e] = float(np.max(cum[2 * k:] - cum[:-2 * k]) / e ** (2.0 / q))
    return out


def main():
    q = int(sys.argv[1])
    n = 2 ** int(sys.argv[2])
    g = Grid(n, float(sys.argv[3]))
    betas = [float(b) for b in sys.argv[4].split(",")]
    out = sys.argv[5]
    al = 2.0 / q
    c = ((1 - al) * np.tan(np.pi * al / 2) / (2 * np.pi)) ** (1.0 / q)
    res = []
    rho = None
    for beta in betas:
        t0 = time.time()
        rho, it, err, mass = solve(g, q, beta, rho)
        lam, kap = ladder(g, q, beta, rho)
        w = g.w
        sech = 1.0 / np.cosh(np.clip(0.5 * beta * w, -300, 300))
        gs = {}
        for u in (0.05, 0.25, 0.5):
            a = 0.5 * beta * np.abs(w)
            val = 0.5 * np.sum(rho * (np.exp(-2 * a * u) + np.exp(-2 * a * (1 - u))) / (1 + np.exp(-2 * a))) * g.dw
            gs[u] = float(beta ** al * val / (c * (np.pi / np.sin(np.pi * u)) ** al))
        kc = {s: float(gamma(3 - al) * gamma(al + s) / (gamma(1 + al) * gamma(2 - al + s))) for s in kap}
        rec = dict(q=q, beta=beta, n=n, it=it, err=float(err), mass_defect=float(mass - 1),
                   lam=float(lam), lam_ratio=float(lam * beta / (2 * np.pi)),
                   deficit_times_beta=float((1 - lam * beta / (2 * np.pi)) * beta),
                   kappa=kap, kappa_conformal=kc, G_over_conf=gs,
                   window_const=windows(g, q, beta, rho), sec=time.time() - t0)
        res.append(rec)
        print(json.dumps(rec), flush=True)
        json.dump(res, open(out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
