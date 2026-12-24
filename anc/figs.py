import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import psi
from scipy.optimize import minimize_scalar, brentq

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 10,
                     "axes.linewidth": 0.7, "pdf.fonttype": 42,"lines.linewidth": 1.3, "legend.frameon": False})
d = json.load(open("data.json", encoding="utf-8"))
B = np.array([r["beta"] for r in d])


def save(f, name):
    f.tight_layout()
    f.savefig("../fig/%s.pdf" % name)
    plt.close(f)


def N4(s):
    y = np.linspace(-1, 8, 90001)
    v = s * (1 + 4 * y * y / s ** 2) * (np.pi / 2 - np.imag(psi((1 + s) / 2 + 1j * y)))
    return v.min()


sstar = brentq(lambda s: N4(s) - 3, 1.5, 3.0, xtol=1e-8)
print("s* = %.6f" % sstar)

# 1: exponent against beta
f, ax = plt.subplots(figsize=(6.2, 3.5))
ax.loglog(B, [r["ratio"] for r in d], "ko", ms=4, label=r"computed $\lambda_L\beta/2\pi$")
m = [(r["beta"], r["lamA"] * r["beta"] / (2 * np.pi)) for r in d if r["lamA"]]
ax.loglog(*zip(*m), "s", color="C0", ms=4, label="threshold of Prop. 5.1")
bb = np.geomspace(0.25, 12, 80)
ax.loglog(bb, np.sqrt(3) * bb / (2 * np.pi), "--", color="C2", label=r"$\sqrt{3}\,\beta/2\pi$ (high temperature)")
bb = np.geomspace(10, 160, 80)
ax.loglog(bb, 1 - 6.05 / bb, ":", color="C3", label=r"$1-6.05/\beta$ (Maldacena–Stanford)")
ax.axhline(sstar, color="C1", lw=1, label=r"$s^*_4=2.1396$")
ax.axhline(1, color="0.4", lw=0.8)
ax.set_xlabel(r"$\beta$"); ax.set_ylabel(r"$\lambda\beta/2\pi$"); ax.set_ylim(0.025, 9)
ax.legend(fontsize=8, loc="lower right")
save(f, "exponent")

# 2: norm of the ladder against s
f, ax = plt.subplots(figsize=(6.2, 3.5))
ss = np.linspace(0.15, 6, 200)
ax.semilogy(ss, 3 / (1 + 2 * ss), "k", label=r"conformal $k(s)=3/(1+2s)$")
ax.semilogy(ss, [3 / N4(s) for s in ss], color="C1", label=r"$3/N_4(s)$ (limit of the upper bound)")
for r, c in zip([r for r in d if r["beta"] in (16, 128)], ("C0", "C3")):
    k = sorted((float(a), b) for a, b in r["kappa"].items() if float(a) >= 0.4)
    ax.semilogy(*zip(*k), "o", color=c, ms=4, label=r"computed $\|K\|$, $\beta=%g$" % r["beta"])
    k = sorted((float(a), b) for a, b in r["bound"].items() if float(a) >= 0.4)
    ax.semilogy(*zip(*k), "x--", color=c, ms=5, lw=0.8, label=r"bound of Prop. 5.1, $\beta=%g$" % r["beta"])
ax.axhline(1, color="0.4", lw=0.8)
ax.set_xlabel(r"$s=\lambda\beta/2\pi$"); ax.set_ylim(0.15, 12)
ax.legend(fontsize=8, ncol=2)
save(f, "norms")

# 3: the certificate for q=4
f, (a1, a2) = plt.subplots(1, 2, figsize=(6.2, 2.7))
ss = np.linspace(0.5, 4, 120)
a1.plot(ss, [N4(s) for s in ss], "k"); a1.axhline(3, color="C1", lw=1)
a1.axvline(sstar, color="C1", lw=0.8, ls=":"); a1.set_xlabel("$s$"); a1.set_ylabel("$N_4(s)$")
y = np.linspace(-0.5, 2.0, 400); s = 2.14
a2.plot(-y, s * (1 + 4 * y * y / s ** 2) * (np.pi / 2 - np.imag(psi((1 + s) / 2 + 1j * y))), "k")
a2.axhline(3, color="C1", lw=1); a2.set_xlabel(r"$\tau$"); a2.set_ylim(2.8, 6)
a2.set_title(r"the function under the infimum, $s=2.14$", fontsize=9)
save(f, "threshold")

# 4: windows
f, ax = plt.subplots(figsize=(6.2, 3.1))
for r, c in zip([r for r in d if r["beta"] in (2, 8, 32, 128)], ("C2", "C0", "C3", "k")):
    e, v = zip(*r["win"])
    ax.semilogx(e, v, color=c, label=r"$\beta=%g$" % r["beta"])
    ax.plot([1 / r["beta"]] * 2, [0, 0.12], color=c, lw=1)
ax.set_xlabel(r"$r$"); ax.set_ylabel(r"$\sup_x\,\mu_\beta(I_r(x))/r^{1/2}$"); ax.set_ylim(0, 1.8)
ax.legend(fontsize=8)
save(f, "windows")

# 5: conformal limit
f, ax = plt.subplots(figsize=(6.2, 3.1))
for r, c in zip([r for r in d if r["beta"] in (2, 8, 32, 128)], ("C2", "C0", "C3", "k")):
    u, v = zip(*r["conf"])
    ax.plot(u, v, color=c, label=r"$\beta=%g$" % r["beta"])
ax.axhline(1, color="0.4", lw=0.8)
ax.set_xlabel(r"$u$"); ax.set_ylabel(r"$\beta^{1/2}G_\beta(\beta u)/c(u)$"); ax.set_ylim(0, 1.08)
ax.legend(fontsize=8, ncol=2, loc="lower right")
save(f, "conformal")
