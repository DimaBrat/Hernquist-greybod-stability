"""Core numerics for: Greybody factors of a black hole in a Hernquist dark-matter halo.
Metric of Cardoso et al. (2022): f=(1-2M_BH/r) e^Upsilon, h=1-2m(r)/r.  Units G=c=hbar=M_BH=1."""
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import minimize_scalar
import mpmath as mp

# ----------------------------------------------------------------- spacetime
class Halo:
    """Black hole of mass MBH in a Hernquist halo of mass M and scale a0 (M=0 or a0=inf: Schwarzschild)."""
    def __init__(s, M=0.0, a0=np.inf, MBH=1.0):
        s.M, s.a0, s.MBH = M, a0, MBH
        s.halo = M > 0 and np.isfinite(a0)
        if s.halo:
            s.xi = 2*a0 - M + 4*MBH
            s.c = np.sqrt(M/s.xi)
    def Ups(s, r):
        if not s.halo: return 0.0*r
        return -np.pi*s.c + 2*s.c*np.arctan((r + s.a0 - s.M)/np.sqrt(s.M*s.xi))
    def m(s, r):
        if not s.halo: return s.MBH + 0*r
        return s.MBH + s.M*r**2/(s.a0+r)**2*(1-2*s.MBH/r)**2
    def f(s, r): return (1-2*s.MBH/r)*np.exp(s.Ups(r))
    def h(s, r): return 1-2*s.m(r)/r
    def F(s, r): return s.f(r)*s.h(r)
    def dFa(s, r):
        """analytic derivative of f*h"""
        MBH = s.MBH; g = 1-2*MBH/r; dg = 2*MBH/r**2
        if s.halo:
            U = s.Ups(r); z = (r+s.a0-s.M)/np.sqrt(s.M*s.xi)
            dU = 2*s.c/np.sqrt(s.M*s.xi)/(1+z**2)
            e = np.exp(U); f = g*e; df = dg*e + g*e*dU
            q = s.M*r**2/(s.a0+r)**2; dq = s.M*2*r*s.a0/(s.a0+r)**3
            m = MBH + q*g**2; dm = dq*g**2 + q*2*g*dg
        else:
            f = g; df = dg; m = MBH; dm = 0.0
        h = 1-2*m/r; dh = 2*m/r**2 - 2*dm/r
        return df*h + f*dh
    def V(s, r, l):
        """massless scalar: V = f l(l+1)/r^2 + (fh)'/(2r)"""
        return s.f(r)*l*(l+1)/r**2 + s.dFa(r)/(2*r)
    def lam(s):  return np.exp(s.Ups(2*s.MBH)/2)          # redshift factor lambda
    def TH(s):   return s.lam()/(8*np.pi*s.MBH)            # Hawking temperature
    def rph_bc(s):
        res = minimize_scalar(lambda r: -s.f(r)/r**2, bounds=(2.5, 5), method='bounded', options={'xatol': 1e-12})
        r = res.x; return r, r/np.sqrt(s.f(r))
    def rpeak(s, l):
        res = minimize_scalar(lambda r: -s.V(r, l), bounds=(2.2, 6), method='bounded', options={'xatol': 1e-13})
        return res.x

class HaloEM(Halo):
    """electromagnetic field: V = f l(l+1)/r^2"""
    def V(s, r, l): return s.f(r)*l*(l+1)/r**2

def lam_bounds(M, a0, MBH=1.0):
    """exact two-sided bound on lambda, Eq. (lambound)"""
    D = a0 - M + 2*MBH; xi = 2*a0 - M + 4*MBH
    return np.exp(-M/D), np.exp(-M/D + M**2*xi/(3*D**3))

# ----------------------------------------------------------------- tortoise grid
def rx_grid(H, l, xmin=-90., xmax=2000., dx=0.01):
    """uniform tortoise grid with x=0 at the peak of V; returns x, r, V, r_peak"""
    rp = H.rpeak(l)
    def rhs(x, y):                      # y = ln(r-2), MBH=1
        eps = np.exp(y[0]); r = 2.0 + eps
        q = H.M*r**2/(H.a0+r)**2 if H.halo else 0.0
        return [np.sqrt(np.exp(H.Ups(r))/r**2*(1-2*q*eps/r**2))]
    y0 = [np.log(rp-2*H.MBH)]
    xs = np.arange(xmin, xmax+dx/2, dx)
    i0 = np.searchsorted(xs, 0.)
    sp = solve_ivp(rhs, (0, xs[-1]*(1+1e-12)), y0, t_eval=xs[i0:], rtol=1e-12, atol=1e-13, method='DOP853')
    sm = solve_ivp(rhs, (0, xs[0]*(1+1e-12)), y0, t_eval=xs[:i0][::-1], rtol=1e-12, atol=1e-13, method='DOP853')
    y = np.concatenate([sm.y[0][::-1], sp.y[0]])
    eps = np.exp(y); r = 2*H.MBH + eps
    V = H.V(r, l); V[eps < 1e-12] = 0.0
    return xs, r, V, rp

# ----------------------------------------------------------------- Poschl-Teller, WKB-1, WKB-3
def pt_params(H, l):
    rp = H.rpeak(l); V0 = H.V(rp, l); e = 1e-4
    Vrr = (H.V(rp+e, l) - 2*V0 + H.V(rp-e, l))/e**2
    Vxx = H.F(rp)*Vrr
    return V0, np.sqrt(-Vxx/(2*V0)), Vxx
def gamma_pt(w, V0, k):
    a = np.sinh(np.pi*w/k)**2
    return a/(a + np.cosh(np.pi*np.sqrt(V0/k**2 - 0.25 + 0j)).real**2)
def gamma_wkb1(w, V0, Vxx):
    return 1/(1+np.exp(2*np.pi*(V0-w**2)/np.sqrt(-2*Vxx)))
def peak_derivs(x, V, half=1.0, deg=16):
    from numpy.polynomial import chebyshev as C
    m = np.abs(x) <= half
    c = C.chebfit(x[m]/half, V[m], deg)
    return np.array([C.chebval(0., C.chebder(c, k))/half**k for k in range(7)])
def gamma_wkb3(ws, d):
    """Iyer-Will third-order WKB"""
    V0 = d[0]; Q2 = -d[2]; Q3 = -d[3]; Q4 = -d[4]; Q5 = -d[5]; Q6 = -d[6]
    out = []
    for w in np.atleast_1d(ws):
        K0 = 1j*(w**2 - V0)/np.sqrt(2*Q2)
        def G(K):
            a2 = K**2
            L2 = (1/np.sqrt(2*Q2))*((1/8)*(Q4/Q2)*(0.25+a2) - (1/288)*(Q3/Q2)**2*(7+60*a2))
            L3 = (K/(2*Q2))*((5/6912)*(Q3/Q2)**4*(77+188*a2) - (1/384)*(Q3**2*Q4/Q2**3)*(51+100*a2)
                 + (1/2304)*(Q4/Q2)**2*(67+68*a2) + (1/288)*(Q3*Q5/Q2**2)*(19+28*a2) - (1/288)*(Q6/Q2)*(5+4*a2))
            return K - (K0 - 1j*L2 - L3)
        K = K0
        for it in range(100):
            g = G(K); hh = 1e-7*(1+abs(K)); dg = (G(K+hh)-g)/hh
            Kn = K - g/dg
            if abs(Kn-K) < 1e-13: K = Kn; break
            K = Kn
        out.append(1/(1+np.exp(2j*np.pi*K)))
    return np.array(out).real

# ----------------------------------------------------------------- exact (Numerov) and HPM
def numerov_multi(x, V, ws):
    """integrate psi''=(V-w^2)psi from the horizon (psi=e^{-iwx}); returns Gamma, 1-|R|^2, A"""
    ws = np.atleast_1d(ws); n = len(x); dx = x[1]-x[0]; c = dx*dx/12.
    p_prev = np.exp(-1j*ws*x[0]); p = np.exp(-1j*ws*x[1])
    k2 = lambda i: ws**2 - V[i]
    a_prev = 1+c*k2(0); a_cur = 1+c*k2(1)
    for i in range(1, n-1):
        a_next = 1+c*k2(i+1)
        p_next = (2*(1-5*c*k2(i))*p - a_prev*p_prev)/a_next
        p_prev, p = p, p_next; a_prev, a_cur = a_cur, a_next
    Vm = 0.5*(V[-1]+V[-2]); k = np.sqrt(ws**2 - Vm)
    psim = 0.5*(p+p_prev); dpsi = (p-p_prev)/dx
    A = (psim*k + 1j*dpsi)/(2*k); B = (psim*k - 1j*dpsi)/(2*k)
    return ws/(k*np.abs(A)**2), 1-np.abs(B/A)**2, A
def numerov_full(x, V, ws):
    ws = np.atleast_1d(ws); n = len(x); dx = x[1]-x[0]; c = dx*dx/12.
    out = np.empty((n, len(ws)), complex)
    out[0] = np.exp(-1j*ws*x[0]); out[1] = np.exp(-1j*ws*x[1])
    K2 = ws[None, :]**2 - V[:, None]
    Afac = 1 + c*K2; Bfac = 2*(1-5*c*K2)
    for i in range(1, n-1):
        out[i+1] = (Bfac[i]*out[i] - Afac[i-1]*out[i-1])/Afac[i+1]
    return out
def decomp_end(x, V, phi, ws):
    dx = x[1]-x[0]; Vm = 0.5*(V[-1]+V[-2]); k = np.sqrt(ws**2 - Vm)
    psim = 0.5*(phi[-1]+phi[-2]); dpsi = (phi[-1]-phi[-2])/dx
    return (psim*k + 1j*dpsi)/(2*k), k
def cumtrap(y, dx):
    out = np.zeros_like(y); out[1:] = np.cumsum(0.5*(y[1:]+y[:-1]), axis=0)*dx
    return out
def hpm(x, V, V0, kap, ws, N=6):
    """amplitudes A_n (n=0..N) of e^{-iwx} at x_max for the homotopy (Volterra) series around PT"""
    ws = np.atleast_1d(ws); dx = x[1]-x[0]
    with np.errstate(over='ignore'):
        Vpt = V0/np.cosh(kap*x)**2
    dV = (V - Vpt)[:, None]
    u1 = numerov_full(x, Vpt, ws); u2 = np.conj(u1)
    W = 2j*ws[None, :]
    phi = u1.copy(); A = []
    a0, k = decomp_end(x, V, phi, ws); A.append(a0)
    for n in range(1, N+1):
        S = dV*phi
        J1 = cumtrap(u1*S, dx); J2 = cumtrap(u2*S, dx)
        phi = (u2*J1 - u1*J2)/W
        an, _ = decomp_end(x, V, phi, ws); A.append(an)
    return np.array(A), k
def pade_at1(c):
    """diagonal Pade [L/M] of sum c_n p^n at p=1"""
    N = len(c)-1; L = N//2; Mm = N - L
    Amat = np.array([[c[k-j] if k-j >= 0 else 0 for j in range(1, Mm+1)] for k in range(L+1, L+Mm+1)])
    rhs = -np.array([c[k] for k in range(L+1, L+Mm+1)])
    b = np.concatenate([[1], np.linalg.solve(Amat, rhs)])
    a = [sum(b[j]*c[i-j] for j in range(0, min(i, Mm)+1)) for i in range(L+1)]
    return sum(a)/sum(b)
def gamma_hpm(A, ws, k, N=None):
    """HPM grey-body factor from the amplitudes: partial sum of order N (default: all), or 'pade'"""
    if isinstance(N, str):
        return np.array([ws[j]/(k[j]*abs(pade_at1(A[:, j]))**2) for j in range(len(ws))])
    S = A if N is None else A[:N+1]
    return ws/(k*np.abs(S.sum(0))**2)

# ----------------------------------------------------------------- production job (one halo, one l)
WS = np.round(np.arange(0.005, 1.2001, 0.005), 4)
M_HALO = 10.0
def job(args):
    a0, l = args
    H = Halo(M_HALO if np.isfinite(a0) else 0., a0)
    x, r, V, rp = rx_grid(H, l, dx=0.01, xmax=2000)
    out = {'exact': numerov_multi(x, V, WS)[0]}
    if l <= 2:
        V0, kap, Vxx = pt_params(H, l)
        xs, _, Vs, _ = rx_grid(H, l, dx=0.002, xmin=-5, xmax=5); d = peak_derivs(xs, Vs)
        out.update(pt=gamma_pt(WS, V0, kap), wkb1=gamma_wkb1(WS, V0, Vxx), wkb3=gamma_wkb3(WS, d),
                   ptpar=np.array([V0, kap, Vxx, rp]))
        As, ks = [], []
        for j in range(0, len(WS), 30):
            A, k = hpm(x, V, V0, kap, WS[j:j+30], N=6); As.append(A); ks.append(k)
        out.update(hpmA=np.concatenate(As, 1), k=np.concatenate(ks))
    return a0, l, out
def job_scaling(args):
    """max_w |Gamma(w)-Gamma_Schw(w/lam)| with lam at the horizon and at the peak of V"""
    cls, a0, l = args
    cls = {'scalar': Halo, 'em': HaloEM}[cls]
    H = cls(M_HALO, a0); S = cls(0., np.inf)
    x, r, V, _ = rx_grid(H, l); g = numerov_multi(x, V, WS)[0]
    xs, rs, Vs, _ = rx_grid(S, l)
    res = []
    for lam in (H.lam(), np.exp(H.Ups(H.rpeak(l))/2)):
        res.append(np.max(abs(g - numerov_multi(xs, Vs, WS/lam)[0])))
    return res
def job_lowfreq(a0):
    """s-wave cross section at very low frequency (long grid), in units of the horizon area"""
    ws = np.array([2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2])
    H = Halo(M_HALO if np.isfinite(a0) else 0., a0)
    x, r, V, _ = rx_grid(H, 0, dx=0.05, xmax=30000)
    g = numerov_multi(x, V, ws)[0]
    return ws, np.pi*g/ws**2/(16*np.pi)
def boonserm_visser_I(H, l):
    """I_l = int V dx (Boonserm-Visser bound Gamma >= sech^2(I/2w))"""
    g = lambda r: H.V(r, l)/np.sqrt(H.F(r))
    return quad(g, 2.0, 50, limit=400)[0] + quad(g, 50, np.inf, limit=400)[0]

# ----------------------------------------------------------------- sixth-order WKB (+ Pade) in high precision
mp.mp.dps = 50
NT = 14
def _ser_mul(a, b):
    n = len(a); c = [mp.mpf(0)]*n
    for i in range(n):
        if a[i] == 0: continue
        for j in range(n-i): c[i+j] += a[i]*b[j]
    return c
class HernMP:
    def __init__(s, M, a0, MBH=1):
        s.M = mp.mpf(M); s.a0 = mp.mpf(a0); s.MBH = mp.mpf(MBH); s.halo = M > 0
        if s.halo: s.xi = 2*s.a0-s.M+4*s.MBH; s.c = mp.sqrt(s.M/s.xi)
    def Ups(s, r):
        if not s.halo: return mp.mpf(0)
        return -mp.pi*s.c + 2*s.c*mp.atan((r+s.a0-s.M)/mp.sqrt(s.M*s.xi))
    def m(s, r):
        if not s.halo: return s.MBH
        return s.MBH + s.M*r**2/(s.a0+r)**2*(1-2*s.MBH/r)**2
    def f(s, r): return (1-2*s.MBH/r)*mp.exp(s.Ups(r))
    def h(s, r): return 1-2*s.m(r)/r
    def V(s, r, l): return s.f(r)*l*(l+1)/r**2 + mp.diff(lambda q: s.f(q)*s.h(q), r)/(2*r)
    def Vs_x(s, l):
        """Taylor coefficients of V(x) around its maximum in the tortoise coordinate"""
        rm = mp.findroot(lambda r: mp.diff(lambda q: s.V(q, l), r), mp.mpf(3) if l > 0 else mp.mpf('2.88'))
        g = mp.taylor(lambda r: mp.sqrt(s.f(r)*s.h(r)), rm, NT); v = mp.taylor(lambda r: s.V(r, l), rm, NT)
        d = [mp.mpf(0)]*(NT+1)
        def powers(d):
            P = [[mp.mpf(1)]+[mp.mpf(0)]*NT]
            for j in range(NT): P.append(_ser_mul(P[-1], d))
            return P
        for k in range(NT):
            P = powers(d); rhs = [sum(g[j]*P[j][i] for j in range(NT+1)) for i in range(NT+1)]
            d[k+1] = rhs[k]/(k+1)
        P = powers(d)
        return rm, [sum(v[j]*P[j][i] for j in range(NT+1)) for i in range(NT+1)]
def _rs_energy(b, n, order=10):
    Nb = n+3*order+20
    sq = [mp.sqrt(mp.mpf(i)) for i in range(Nb+2)]
    def qapply(v):
        w = [mp.mpf(0)]*Nb
        for i, c in enumerate(v):
            if c == 0: continue
            if i+1 < Nb: w[i+1] += c*sq[i+1]/mp.sqrt(2)
            if i > 0: w[i-1] += c*sq[i]/mp.sqrt(2)
        return w
    def Wp(p, v):
        k = p+2
        if k not in b: return [mp.mpf(0)]*Nb
        w = v
        for _ in range(k): w = qapply(w)
        return [b[k]*c for c in w]
    E0 = 2*n+1; psi = [[mp.mpf(0)]*Nb]; psi[0][n] = mp.mpf(1); E = [mp.mpf(E0)]; cache = {}
    for j in range(1, order+1):
        Ej = mp.mpf(0); rhs = [mp.mpf(0)]*Nb
        for p in range(1, j+1):
            key = (p, j-p)
            if key not in cache: cache[key] = Wp(p, psi[j-p])
            w = cache[key]; Ej += w[n]
            for i in range(Nb): rhs[i] -= w[i]
        E.append(Ej)
        for i_ in range(1, j+1):
            for i in range(Nb): rhs[i] += E[i_]*psi[j-i_][i]
        newp = [mp.mpf(0)]*Nb
        for m_ in range(Nb):
            if m_ == n: continue
            newp[m_] = rhs[m_]/((2*m_+1)-E0)
        psi.append(newp)
    return E
def _wkb_polys(Vs, order=6):
    a = {k: -Vs[k] for k in range(2, len(Vs))}; a2 = a[2]
    b = {k: a[k]*a2**(-mp.mpf(k+2)/4) for k in range(3, 2*order+1)}
    Mo = order-1; npts = Mo+2; vals = []
    for n in range(npts):
        E = _rs_energy(b, n, order=2*Mo); vals.append([E[2*m_] for m_ in range(1, Mo+1)])
    polys = []
    for m_ in range(Mo):
        nus = [mp.mpf(n)+mp.mpf(1)/2 for n in range(npts)]; ys = [vals[n][m_] for n in range(npts)]
        deg = m_+2
        A = mp.matrix([[nu**dd for dd in range(deg+1)] for nu in nus[:deg+1]])
        c = mp.lu_solve(A, mp.matrix(ys[:deg+1])); polys.append([c[dd] for dd in range(deg+1)])
    return a2, polys
def _series_coeffs(V0, a2, polys, K):
    I = mp.mpc(0, 1); s = mp.sqrt(a2); cs = [V0, -I*s*2*K]
    for m_, p in enumerate(polys, start=1): cs.append(-I*s*I**m_*sum(ci*K**i for i, ci in enumerate(p)))
    return cs
def _pade_eval(cs, L, Mq):
    p, q = mp.pade(cs[:L+Mq+1], L, Mq)
    return mp.polyval(p[::-1], 1)/mp.polyval(q[::-1], 1)
def gamma_wkb6(Vs, omegas, pade=None):
    """sixth-order WKB grey-body factor; pade=(3,3) for the Pade-resummed version; nan if no solution"""
    V0 = Vs[0]; a2, polys = _wkb_polys(Vs, 6); out = []
    for w in omegas:
        w = mp.mpf(float(w)); K0 = mp.mpc(0, 1)*(w**2-V0)/mp.sqrt(4*a2)
        if pade is None: F = lambda K: sum(_series_coeffs(V0, a2, polys, K))-w**2
        else: F = lambda K: _pade_eval(_series_coeffs(V0, a2, polys, K), *pade)-w**2
        try: K = mp.findroot(F, K0)
        except Exception: K = mp.nan
        out.append(float(mp.re(1/(1+mp.exp(2*mp.pi*mp.mpc(0, 1)*K)))))
    return np.array(out)
