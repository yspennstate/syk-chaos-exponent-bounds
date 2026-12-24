"""Exact check that N_4(2.14) > 3, where
N_4(s) = inf_tau s (1+4 tau^2/s^2) (pi/2 + Im psi((1+s)/2 + i tau)).
For tau>=0 the value is at least s*pi/2 > 3 and for tau<=-5 an analytic bound applies (see the paper).
Here y=-tau in [0,5].  Write x=(1+s)/2 and I(y)=sum_n y/((x+n)^2+y^2).  On [y1,y2], by convexity,
I(y) <= sum_{n<N} y2/((x+n)^2+y1^2) + atan(y2/(x+N-1/2)),  and atan z <= z,
and the function is >= s (1+4 y1^2/s^2) (pi/2 - that bound).
All arithmetic is rational: pi is replaced by a smaller decimal and each term of the sum is
rounded up at the thirtieth decimal.  The interval is bisected until every piece gives a bound > 3."""
from fractions import Fraction as F
from math import atan, pi

s = F(214, 100)
x = (1 + s) / 2
N = 400
PI_LOW = F(314159265358979, 10 ** 14)      # smaller than pi
SCALE = 10 ** 30
squares = [(x + n) ** 2 for n in range(N)]


def up(r):
    """r rounded up to a multiple of 1/SCALE, as an integer number of units."""
    return -((-r.numerator * SCALE) // r.denominator)


def lower(y1, y2):
    total = sum(up(y2 / (q + y1 * y1)) for q in squares) + up(y2 / (x + N - F(1, 2)))
    return s * (1 + 4 * y1 * y1 / s ** 2) * (PI_LOW / 2 - F(total, SCALE))


stack, count, worst = [(F(0), F(5))], 0, None
while stack:
    a, b = stack.pop()
    v = lower(a, b)
    if v > 3:
        count += 1
        worst = v if worst is None else min(worst, v)
        continue
    if b - a < F(1, 10 ** 9):
        raise SystemExit("FAILED near y=%.6f (bound %.8f)" % (a, v))
    c = (a + b) / 2
    stack += [(a, c), (c, b)]
print("certified on [0,5]: %d intervals, smallest interval bound %.9f" % (count, float(worst)))
print("lower bound for tau>=0: s*pi/2 > %.5f" % float(s * PI_LOW / 2))
tail = (4 / s) * ((x - 1) * 5 - (x - 1) ** 3 / 15)
print("lower bound for y>=5: %.4f" % float(tail))
assert s * PI_LOW / 2 > 3 and tail > 3

# floating point comparison, not part of the check


def f(y, M=2000):
    X, S = float(x), float(s)
    I = sum(y / ((X + n) ** 2 + y * y) for n in range(M)) + atan(y / (X + M - 0.5))
    return S * (1 + 4 * y * y / S ** 2) * (pi / 2 - I)


lo, hi = 0.0, 2.0
for _ in range(80):
    m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
    lo, hi = (lo, m2) if f(m1) < f(m2) else (m1, hi)
print("floating point minimum %.7f at y=%.4f" % (f(lo), lo))
