"""General server curves p(L). Checks the general theorems numerically (no closed forms assumed).
Assumptions: p>0 decreasing, T(L)=L p(L) increasing & concave, eps(L)=-L p'/p nondecreasing."""
import numpy as np
from scipy.optimize import brentq, minimize_scalar, minimize

def fam(name, eta=1.0, beta=0.6, K=4):
    if name == 'shed':   p = lambda L: eta / (eta + L)
    elif name == 'power': p = lambda L: (1 + L / eta) ** (-beta)
    elif name == 'sat':  p = lambda L: eta * (-np.expm1(-L / eta)) / L if L > 1e-12 else 1.0
    elif name == 'mm1k':
        def p(L):
            r = L / eta
            if abs(r - 1) < 1e-9: return 1 - 1 / (K + 1)
            return 1 - r**K * (1 - r) / (1 - r**(K + 1))
    return p

def d(f, L, h=1e-6): return (f(L + h) - f(L - h)) / (2 * h) if L > h else (f(L + h) - f(L)) / h
def eps(p, L): return -L * d(p, L) / p(L)

def check_assumptions(p, Lmax=200):
    Ls = np.linspace(1e-3, Lmax, 4000); T = Ls * np.array([p(L) for L in Ls])
    e = np.array([eps(p, L) for L in Ls])
    return dict(T_incr=bool(np.all(np.diff(T) > -1e-12)), T_concave=bool(np.all(np.diff(T, 2) < 1e-9)),
                eps_nondecr=bool(np.all(np.diff(e) > -1e-6)), eps_max=float(e.max()))

def r_i(xi, Lo, s, p): L = xi + Lo; return p(L) * (xi + s * Lo)
def cost_i(xi, Lo, s, lam, c, p): return lam / r_i(xi, Lo, s, p) + c * xi
def br(Lo, s, lam, c, p):
    return minimize_scalar(lambda y: cost_i(y, Lo, s, lam, c, p), bounds=(1e-10, 1e4), method='bounded', options={'xatol': 1e-12}).x

def x_ne(N, s, lam, c, p):  # symmetric FOC: lam (p + k x p') = c k^2 x^2 p^2, L = N x
    k = 1 + s * (N - 1)
    g = lambda x: lam * (p(N * x) + k * x * d(p, N * x)) - c * k**2 * x**2 * p(N * x)**2
    return brentq(g, 1e-10, 1e4, xtol=1e-14)
def x_opt(N, s, lam, c, p):
    k = 1 + s * (N - 1)
    return minimize_scalar(lambda x: lam / (k * x * p(N * x)) + c * x, bounds=(1e-10, 1e4), method='bounded', options={'xatol': 1e-12}).x
def x_quota(N, s, lam, c, p):  # private quota: own success a(x) = T(Nx)/N, FOC lam T'(Nx) = c (k a)^2
    k = 1 + s * (N - 1); T = lambda L: L * p(L)
    g = lambda x: lam * d(T, N * x) - c * (k * T(N * x) / N) ** 2
    return brentq(g, 1e-10, 1e4, xtol=1e-14)
def s_star(N, lam, c, p):
    f = lambda s: s * N / (1 + s * (N - 1)) - eps(p, N * x_opt(N, s, lam, c, p))
    return brentq(f, 1e-9, 1 - 1e-9, xtol=1e-12)
def price(N, s, lam, c, p):  # total per-request price c' making NE = opt
    k = 1 + s * (N - 1); x = x_opt(N, s, lam, c, p); L = N * x
    return lam * (p(L) + k * x * d(p, L)) / (k**2 * x**2 * p(L)**2)

def asym_br(N, s, lam, c, p, seed, tries=12):
    """Solve all N first-order conditions from random asymmetric starts; return the worst spread found."""
    from scipy.optimize import least_squares
    rng = np.random.default_rng(seed); out = []
    def F(z):
        x = np.exp(z); L = x.sum(); P = p(L); dP = d(p, L)
        zi = x + s * (L - x)
        return (lam * (P + dP * zi) / (P * zi) ** 2 - c) / c
    for _ in range(tries):
        sol = least_squares(F, np.log(rng.uniform(0.3, 3, N) * x_ne(N, s, lam, c, p)), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=20000)
        if np.max(np.abs(sol.fun)) < 1e-5: out.append(np.exp(sol.x))
    return np.array(out)

if __name__ == '__main__':
    lam, c = 1.0, 0.2
    for name in ('shed', 'power', 'sat', 'mm1k'):
        p = fam(name); A = check_assumptions(p); print(name, A)
        errs = []
        for N in (2, 5, 20):
            for s in (0.0, 0.3, 0.7, 0.95):
                xn = x_ne(N, s, lam, c, p); k = 1 + s * (N - 1)
                errs.append(abs(br((N - 1) * xn, s, lam, c, p) - xn) / xn)       # FOC point is a best response
                xa = asym_br(N, s, lam, c, p, seed=N)                              # every FOC solution = symmetric NE
                errs.append(np.max(np.abs(xa - xn)) / xn if len(xa) else 1.0)
                xo = x_opt(N, s, lam, c, p)
                # random asymmetric profiles never beat the symmetric optimum
                rng = np.random.default_rng(1)
                for _ in range(20):
                    xs = rng.uniform(.2, 3, N) * xo; L = xs.sum()
                    soc = sum(lam / (p(L) * (xx + s * (L - xx))) + c * xx for xx in xs)
                    errs.append(max(0, N * (lam / (k * xo * p(N * xo)) + c * xo) - soc))
                # regime rule: NE > opt  iff  sN/k < eps(L_opt)
                rule = s * N / k < eps(p, N * xo); errs.append(0 if (xn > xo) == rule or abs(xn - xo) / xo < 1e-6 else 1)
                # quota NE <= pool NE, equal at s=1
                errs.append(max(0, x_quota(N, s, lam, c, p) - xn) / xn)
                # price restores optimum
                cp = price(N, s, lam, c, p); errs.append(abs(x_ne(N, s, lam, cp, p) - xo) / xo); errs.append(0 if cp > 0 else 1)
            ss = s_star(N, lam, c, p); errs.append(abs(x_ne(N, ss, lam, c, p) - x_opt(N, ss, lam, c, p)) / x_opt(N, ss, lam, c, p))
        print('   max error over all checks:', max(errs), '  s* for N=2,5,20,200:', [round(s_star(N, lam, c, p), 4) for N in (2, 5, 20, 200)])
