"""New analytical results for the TNSE revision, with numerical verification.

R1: exact price of anarchy for every sharing level s (load-shedding server).
R2: threshold s* when sharing itself costs gamma per delivered copy.
R3: which real rate limiters satisfy Assumption 1.
"""
import numpy as np
from scipy.optimize import brentq, minimize_scalar

# ---------------------------------------------------------------- basic model
def k_of(s, N):  return 1.0 + s*(N-1)
def m_of(s, N):  return (1.0-s)*(N-1)

def x_ne_shed(s, N, lam, c, eta):
    k, m = k_of(s, N), m_of(s, N)
    return (lam*m + np.sqrt(lam**2*m**2 + 4*c*eta**2*k**2*lam)) / (2*c*eta*k**2)

def x_opt_shed(s, N, lam, c, eta):
    return np.sqrt(lam/(c*k_of(s, N)))

def social_cost_shed(x, s, N, lam, c, eta):
    """Social cost at the symmetric rate x, server p(L)=eta/(eta+L)."""
    L = N*x
    p = eta/(eta+L)
    z = k_of(s, N)*x
    return N*(lam/(p*z) + c*x)

# ------------------------------------------------- R1: exact PoA for every s
def poa_exact(s, N, lam, c, eta):
    return social_cost_shed(x_ne_shed(s,N,lam,c,eta), s,N,lam,c,eta) / \
           social_cost_shed(x_opt_shed(s,N,lam,c,eta), s,N,lam,c,eta)

def poa_formula(s, N, lam, c, eta):
    """PoA = 1 + (u-1)^2 / (u (2+D)),  u = xNE/xOPT,  D = N/(rho sqrt(k))."""
    rho = eta*np.sqrt(c/lam)
    k = k_of(s, N)
    u = x_ne_shed(s,N,lam,c,eta)/x_opt_shed(s,N,lam,c,eta)
    D = N/(rho*np.sqrt(k))
    return 1.0 + (u-1.0)**2/(u*(2.0+D))

def u_closed(s, N, lam, c, eta):
    """u = xNE/xOPT solves k u^2 - (m/(rho sqrt k)) u - 1 = 0, i.e.
    u = (mu + sqrt(mu^2 + 4/k))/2 with mu = m/(rho k^{3/2})."""
    rho = eta*np.sqrt(c/lam)
    k, m = k_of(s,N), m_of(s,N)
    mu = m/(rho*k**1.5)
    return (mu + np.sqrt(mu**2 + 4.0/k))/2.0

# -------------------------- R2: threshold with a per-copy sharing cost gamma
def ne_resid(x, s, N, lam, c, eta, gam):
    L, k = N*x, k_of(s,N)
    p = eta/(eta+L); eps = L/(eta+L)
    return lam*(1-(k/N)*eps)/(k*k*x*x*p) - (c + gam*s*(N-1)*p*(1-eps/N))

def opt_resid(L, s, N, lam, c, eta, gam):
    k = k_of(s,N)
    p = eta/(eta+L); eps = L/(eta+L)
    T  = L*p; Tp = p*(1-eps)
    return lam*N*N*Tp/(k*T*T) - (c + gam*s*(N-1)*Tp)

def solve_ne(s,N,lam,c,eta,gam):
    return brentq(ne_resid, 1e-12, 1e9, args=(s,N,lam,c,eta,gam), xtol=1e-14, rtol=1e-15)

def solve_opt(s,N,lam,c,eta,gam):
    return brentq(opt_resid, 1e-12, 1e9, args=(s,N,lam,c,eta,gam), xtol=1e-14, rtol=1e-15)/N

def s_star(N,lam,c,eta,gam=0.0):
    f = lambda s: solve_ne(s,N,lam,c,eta,gam) - solve_opt(s,N,lam,c,eta,gam)
    lo, hi = 1e-9, 1-1e-9
    if f(lo) <= 0: return 0.0
    if f(hi) >= 0: return 1.0
    return brentq(f, lo, hi, xtol=1e-12)

# --------------------------- R3: do real rate limiters satisfy Assumption 1?
def erlang_b(a, cch):
    """Erlang-B blocking probability for offered load a and cch servers."""
    inv = 1.0
    for j in range(1, cch+1):
        inv = 1.0 + inv*j/a
    return 1.0/inv

LIMITERS = {
    "random load shedding  p=eta/(eta+L)":      lambda L, eta=1.0: eta/(eta+L),
    "power family beta=0.6 (1+L/eta)^-0.6":     lambda L, eta=1.0: (1+L/eta)**-0.6,
    "exponential  eta(1-e^{-L/eta})/L":         lambda L, eta=1.0: eta*(1-np.exp(-L/eta))/L,
    "M/M/1/1 loss system (Erlang-B, c=1)":      lambda L, eta=1.0: 1.0/(1.0+L/eta),
    "M/M/1/K accept, K=4":                      lambda L, eta=1.0: 1.0 - ((1-(L/eta))/(1-(L/eta)**5)*(L/eta)**4 if abs(L/eta-1)>1e-9 else 0.2),
    "M/M/c/c accept (Erlang-B), c=4":           lambda L, eta=1.0: 1.0 - erlang_b(L/eta, 4),
    "fluid token bucket p=min(1,eta/L)":        lambda L, eta=1.0: min(1.0, eta/L),
}

def check_assumption(p, Ls):
    """Return (strictly decreasing, T increasing, T strictly concave, eps nondecreasing)."""
    P  = np.array([p(L) for L in Ls])
    T  = Ls*P
    dP = np.gradient(P, Ls)
    dT = np.gradient(T, Ls)
    d2T= np.gradient(dT, Ls)
    eps= -Ls*dP/P
    deps=np.gradient(eps, Ls)
    tol = 1e-9
    return (bool(np.all(dP < tol)), bool(np.all(dT > -tol)), bool(np.all(d2T < tol)),
            bool(np.all(deps > -1e-6)), float(eps.min()), float(eps.max()))

if __name__ == "__main__":
    lam, c, eta = 1.0, 0.2, 2.24
    print("== R1: PoA formula vs direct computation ==")
    worst = 0.0
    for N in [2,5,10,50,200,1000]:
        for rho in [0.25,1.0,2.0,10.0,100.0]:
            et = rho*np.sqrt(lam/c)
            for s in np.linspace(1e-6, 1-1e-6, 25):
                a = poa_exact(s,N,lam,c,et); b = poa_formula(s,N,lam,c,et)
                uc = u_closed(s,N,lam,c,et); ud = x_ne_shed(s,N,lam,c,et)/x_opt_shed(s,N,lam,c,et)
                worst = max(worst, abs(a-b)/a, abs(uc-ud)/ud)
    print(f"  max relative gap over 750 settings: {worst:.3e}")

    # is PoA maximised at an endpoint?
    bad = []
    for N in [2,3,5,10,50,200,1000]:
        for rho in [0.1,0.25,1.0,2.0,10.0,100.0]:
            et = rho*np.sqrt(lam/c)
            ss = np.linspace(1e-9, 1-1e-9, 2001)
            v  = np.array([poa_formula(s,N,lam,c,et) for s in ss])
            if v.max() > max(v[0], v[-1])*(1+1e-9): bad.append((N,rho,v.argmax()))
    print(f"  interior PoA maxima found: {len(bad)} of 42 grids")

    print("\n== R2: threshold s* with a per-copy sharing cost ==")
    print(f"  {'N':>5} {'rho':>6} {'gamma=0':>9} {'0.05':>9} {'0.2':>9} {'1.0':>9}")
    for N in [10, 50, 200]:
        for rho in [0.5, 2.0]:
            et = rho*np.sqrt(lam/c)
            row = [s_star(N,lam,c,et,g) for g in (0.0,0.05,0.2,1.0)]
            print(f"  {N:>5} {rho:>6} " + " ".join(f"{r:9.4f}" for r in row))

    print("\n== R3: which rate limiters satisfy Assumption 1 ==")
    Ls = np.linspace(0.02, 20, 4000)
    for name, p in LIMITERS.items():
        dec, inc, conc, mono, e0, e1 = check_assumption(p, Ls)
        ok = dec and inc and conc and mono
        print(f"  {name:42s} dec={dec!s:5s} T inc={inc!s:5s} T concave={conc!s:5s} "
              f"eps nondecr={mono!s:5s} eps in [{e0:.3f},{e1:.3f}]  -> {'YES' if ok else 'no'}")
