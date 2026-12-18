"""Checks the two new analytical results against brute force.

(1) PoA(s) = 1 + (u-1)^2 / (u (2+D)), with the two regime bounds
       s <= s*   (racing)      PoA < 2      and in fact PoA <= 1 + m/(k(2 rho sqrt k + N))
       s >= s*   (free riding) PoA <= 1 + rho k / N <= 1 + rho
(2) costly sharing: each delivered copy costs gamma to the sender.
    equilibrium   lam (1 - (k/N) eps) / (k^2 x^2 p) = c + gamma s (N-1) p (1 - eps/N)
    optimum       lam N^2 T'/(k T^2)                = c + gamma s (N-1) T'
"""
import numpy as np
from scipy.optimize import brentq, minimize_scalar
np.seterr(all='ignore')

def k_of(s,N): return 1+s*(N-1)
def m_of(s,N): return (1-s)*(N-1)

# ------------------------------------------------------------------ (1) PoA
def poa_parts(s,N,lam,c,eta):
    rho=eta*np.sqrt(c/lam); k,m=k_of(s,N),m_of(s,N)
    mu=m/(rho*k**1.5); u=(mu+np.sqrt(mu**2+4.0/k))/2.0; D=N/(rho*np.sqrt(k))
    return u,D,rho,k,m
def poa(s,N,lam,c,eta):
    u,D,_,_,_=poa_parts(s,N,lam,c,eta); return 1.0+(u-1.0)**2/(u*(2.0+D))
def poa_direct(s,N,lam,c,eta):
    k,m=k_of(s,N),m_of(s,N)
    xne=(lam*m+np.sqrt(lam**2*m**2+4*c*eta**2*k**2*lam))/(2*c*eta*k**2)
    xo=np.sqrt(lam/(c*k))
    C=lambda x: N*(lam*(eta+N*x)/(eta*k*x)+c*x)
    return C(xne)/C(xo)
def s_star(N,lam,c,eta):
    f=lambda s:(poa_parts(s,N,lam,c,eta)[0]-1.0)
    if f(1e-12)<=0: return 0.0
    if f(1-1e-12)>=0: return 1.0
    return brentq(f,1e-12,1-1e-12,xtol=1e-14)

print("== (1) PoA formula and the two regime bounds ==")
worst_f=worst_r=worst_g=0.0; n=0
for N in (2,3,5,10,50,200,1000):
    for rho in (0.05,0.25,1.0,2.0,10.0,100.0):
        lam,c=1.0,0.2; eta=rho*np.sqrt(lam/c)
        ss=s_star(N,lam,c,eta)
        for s in np.linspace(1e-9,1-1e-9,400):
            n+=1
            p=poa(s,N,lam,c,eta); worst_f=max(worst_f,abs(p-poa_direct(s,N,lam,c,eta))/p)
            u,D,rh,k,m=poa_parts(s,N,lam,c,eta)
            if s<=ss:                                   # racing branch
                worst_r=max(worst_r,p-(1.0+m/(k*(2*rh*np.sqrt(k)+N))))
                assert p<2.0+1e-12,(N,rho,s,p)
            else:                                       # free riding branch
                worst_g=max(worst_g,p-(1.0+rh*k/N))
print(f"  settings checked                       : {n}")
print(f"  max relative error of the formula      : {worst_f:.3e}")
print(f"  racing bound slack (must be <= 0)      : {worst_r:.3e}")
print(f"  free-riding bound slack (must be <= 0) : {worst_g:.3e}")
print(f"  PoA < 2 held on every racing point.")


# ----------------------------------- (1b) is the PoA ever largest in between?
print()
print("== (1b) where on the sharing axis is the loss largest? ==")
grids = interior = 0
for N in (2,3,5,10,50,200,1000):
    for rho in (0.05,0.25,1.0,2.0,10.0,100.0):
        lam,c=1.0,0.2; eta=rho*np.sqrt(lam/c)
        ss=np.linspace(1e-9,1-1e-9,400)
        ps=np.array([poa(x,N,lam,c,eta) for x in ss])
        j=int(ps.argmax()); grids+=1
        if j not in (0,len(ss)-1): interior+=1
print(f"  grids checked                           : {grids}")
print(f"  grids whose largest PoA was in between  : {interior}")

# ------------------------------------------------------- (2) costly sharing
def ne_cond(x,s,N,lam,c,eta,g):
    L=N*x; k=k_of(s,N); p=eta/(eta+L); eps=L/(eta+L)
    return lam*(1-(k/N)*eps)/(k*k*x*x*p)-(c+g*s*(N-1)*p*(1-eps/N))
def opt_cond(L,s,N,lam,c,eta,g):
    k=k_of(s,N); p=eta/(eta+L); eps=L/(eta+L); T=L*p; Tp=p*(1-eps)
    return lam*N*N*Tp/(k*T*T)-(c+g*s*(N-1)*Tp)
def cost_i(xi,xo,s,N,lam,c,eta,g):
    """cost of one agent that plays xi while the other N-1 play xo"""
    L=xi+(N-1)*xo; p=eta/(eta+L); z=xi+s*(N-1)*xo
    return lam/(p*z)+c*xi+g*s*(N-1)*p*xi
def social(x,s,N,lam,c,eta,g):
    L=N*x; p=eta/(eta+L); T=L*p; k=k_of(s,N)
    return N*N*lam/(k*T)+c*L+g*s*(N-1)*T

print("\n== (2) costly sharing: conditions vs brute force ==")
rng=np.random.default_rng(0); wn=wo=0.0
for _ in range(400):
    N=int(rng.integers(2,60)); s=float(rng.uniform(0.01,0.99)); lam=float(rng.uniform(.3,3))
    c=float(rng.uniform(.05,.6)); eta=float(rng.uniform(.3,5)); g=float(rng.uniform(0,2))
    xn=brentq(ne_cond,1e-12,1e9,args=(s,N,lam,c,eta,g),xtol=1e-15,rtol=1e-15)
    r=minimize_scalar(lambda v: cost_i(np.exp(v),xn,s,N,lam,c,eta,g),
                      bracket=(np.log(xn)-2,np.log(xn)+2),method='brent',options=dict(xtol=1e-13))
    wn=max(wn,abs(np.exp(r.x)-xn)/xn)
    Lo=brentq(opt_cond,1e-12,1e9,args=(s,N,lam,c,eta,g),xtol=1e-15,rtol=1e-15)
    r2=minimize_scalar(lambda v: social(np.exp(v),s,N,lam,c,eta,g),
                       bracket=(np.log(Lo/N)-2,np.log(Lo/N)+2),method='brent',options=dict(xtol=1e-13))
    wo=max(wo,abs(np.exp(r2.x)-Lo/N)/(Lo/N))
print(f"  max relative error, equilibrium condition vs best reply : {wn:.3e}")
print(f"  max relative error, optimum condition vs direct minimum : {wo:.3e}")

def s_star_g(N,lam,c,eta,g):
    f=lambda s:(brentq(ne_cond,1e-12,1e9,args=(s,N,lam,c,eta,g),xtol=1e-15,rtol=1e-15)
                -brentq(opt_cond,1e-12,1e9,args=(s,N,lam,c,eta,g),xtol=1e-15,rtol=1e-15)/N)
    if f(1e-9)<=0: return 0.0
    if f(1-1e-9)>=0: return 1.0
    return brentq(f,1e-9,1-1e-9,xtol=1e-13)
print("\n  is s* decreasing in gamma?")
bad=0; tot=0
for N in (2,5,10,50,200):
    for rho in (0.25,0.5,2.0,10.0):
        eta=rho*np.sqrt(1.0/0.2)
        vals=[s_star_g(N,1.0,0.2,eta,g) for g in (0.0,0.02,0.05,0.1,0.2,0.5,1.0,2.0)]
        tot+=1
        if any(vals[i+1]>vals[i]+1e-9 for i in range(len(vals)-1)): bad+=1
print(f"  grids where s* was not monotone in gamma: {bad} of {tot}")
