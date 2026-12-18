"""X1 large theory sweep and X5 price sensitivity (closed forms only)."""
import json, numpy as np, theory as T
lam, c = 1.0, 0.2; eta_of = lambda rho: rho * np.sqrt(lam / c)
Ns = [2, 5, 10, 20, 50, 100, 200, 500, 1000]; Ss = np.round(np.linspace(0, 1, 21), 3); Rs = [0.25, 0.5, 1, 2, 4]
X1 = []
for N in Ns:
    for rho in Rs:
        eta = eta_of(rho); ss = T.s_star(N, lam, eta, c)
        for s in Ss:
            X1.append(dict(N=N, rho=rho, s=float(s), s_star=ss, poa_pool=T.poa(N, s, lam, eta, c), poa_quota=T.poa(N, s, lam, eta, c, True),
                           ratio=T.x_ne(N, s, lam, eta, c) / T.x_opt(N, s, lam, eta, c)))
# X5: price computed with wrong s or c
X5 = []
for N in (10, 100):
    for rho in (0.5, 2):
        eta = eta_of(rho)
        for s in (0.0, 0.2, 0.5, 0.8):
            for fs in (0.5, 0.8, 1.0, 1.25, 2.0):
                for fc in (0.5, 0.8, 1.0, 1.25, 2.0):
                    sh = min(1.0, s * fs) if s > 0 else (0.05 * (fs - 1) if fs > 1 else 0.0)
                    tau = T.tax(N, sh, lam, eta, c * fc)
                    x = T.x_ne(N, s, lam, eta, c + tau) if c + tau > 0 else np.nan
                    X5.append(dict(N=N, rho=rho, s=s, f_s=fs, f_c=fc, cost_ratio=float(T.cost(x, N, s, lam, eta, c) / T.cost(T.x_opt(N, s, lam, eta, c), N, s, lam, eta, c))))
json.dump(dict(X1=X1, X5=X5), open('../results/sweep.json', 'w'))
a = np.array([r['cost_ratio'] for r in X5]); print('X5 worst cost ratio with s,c off by up to 2x:', np.nanmax(a), ' median', np.nanmedian(a))
for N in (100,):
    for rho in (2,):
        sub = [r for r in X5 if r['N'] == N and r['rho'] == rho and r['s'] == 0.5]
        print('N=100 rho=2 s=.5:', [(r['f_s'], r['f_c'], round(r['cost_ratio'], 3)) for r in sub if r['f_c'] == 1.0 or r['f_s'] == 1.0])
# compare with doing nothing at same settings
nothing = [T.poa(N, s, lam, eta_of(rho), c) for N in (10, 100) for rho in (0.5, 2) for s in (0.0, 0.2, 0.5, 0.8)]
print('no price worst', max(nothing), 'median', np.median(nothing))
print('X1 rows', len(X1), ' max PoA pool', max(r['poa_pool'] for r in X1))
