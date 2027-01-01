"""Week 2 refit under WEEK2_RULES.md (v4: band edges, full-precision params). usage: python -I fit.py dataset.csv OUTDIR [C]"""
import os, sys, zlib, numpy as np, pandas as pd
from scipy import optimize, stats
from multiprocessing import Pool
DATA, OUT = sys.argv[1], sys.argv[2]
C = float(sys.argv[3]) if len(sys.argv) > 3 else np.pi  # spike rule: pole radius <= 1 - C/N
END, SEED, L = "2025-12-01", 20261229, 16*600
FK = np.arange(L//2+1)/L
SERIES = {"AAM": ("LOD_residual_ms", [1976, 1984, 1990]), "AOH": ("LOD_residual_AOH_ms", [1982, 1984, 1990])}
d = pd.read_csv(DATA, parse_dates=["Date"]).set_index("Date").loc[:END]
idx = d.loc["2002-04-01":].LOD_cryo_ms.dropna().index
def mnum(i): return np.asarray(i.year*12+i.month-1, int)
def tdec(i): return np.asarray(i.year+(i.month-.5)/12, float)
def weights(X): return (np.linalg.inv(X.T@X)@X.T)[1]
def harm(t, K): return [f(2*np.pi*k*t) for k in range(1, K+1) for f in (np.cos, np.sin) if not (k == 6 and f is np.cos)]  # at 2 months cos is identically 0 for mid-month dates
def child(*key): return np.random.default_rng([SEED, zlib.crc32("|".join(map(str, key)).encode())])
t = tdec(idx); X = np.column_stack([np.ones_like(t), t-t.mean()]+harm(t, 2))
pos = mnum(idx)-mnum(idx)[0]; wl = np.zeros(L); wl[pos] = weights(X); WK = np.abs(np.fft.rfft(wl))**2
MULT = np.full(len(FK), 2.0); MULT[0] = 0; MULT[-1] = 1
w24 = weights(np.column_stack([np.ones(288), np.arange(288)/12.0-287/24]))

MODELS = {"plateau": ("plateau", 0, 4), "GGM": ("ggm", 0, 4), "power law": ("power", 0, 3)}
for p in (1, 2, 3, 5, 7, 10, 12, 15, 18, 24): MODELS[f"AR{p}+white"] = ("ar", p, p+2)
for p in (0, 1, 2, 3): MODELS[f"ARFIMA({p},d,0)+white"] = ("arfima", p, p+3)

def levinson(u):
    """u -> AR coefficients (stationary) and Jacobian da/du"""
    p = len(u); a = np.zeros(0); J = np.zeros((0, p))
    for m in range(p):
        k = np.tanh(u[m]); dk = np.zeros(p); dk[m] = 1-k*k
        J = np.vstack([J-k*J[::-1]-np.outer(a[::-1], dk), dk]); a = np.r_[a-k*a[::-1], k]
    return a, J

def spectrum(name, th, f):
    fam, p, k = MODELS[name]
    if fam == "plateau": return np.exp(th[0])/(1+(f/np.exp(th[1]))**th[2])+np.exp(th[3])
    if fam == "ggm": return np.exp(th[0])/(1+(f/np.exp(th[1]))**2)**(th[2]/2)+np.exp(th[3])
    if fam == "power": return np.exp(th[0])*f**(-th[1])+np.exp(th[2])
    n0 = 1 if fam == "ar" else 2; a = th[n0:-1]
    D = np.abs(1-np.exp(-2j*np.pi*np.outer(f, np.arange(1, len(a)+1)))@a)**2
    s = np.exp(th[0])/D
    if fam == "arfima": s = s*(2*np.sin(np.pi*f))**(-2*th[1])
    return s+np.exp(th[-1])
def to_theta(name, u):
    fam, p, k = MODELS[name]
    if fam not in ("ar", "arfima"): return np.asarray(u, float)
    n0 = 1 if fam == "ar" else 2
    return np.r_[u[:n0], levinson(u[n0:-1])[0], u[-1]]

def poles(a, N):
    r = np.roots(np.r_[1, -a]) if len(a) else np.zeros(0, complex)
    return r[np.abs(np.angle(r)) > 2*np.pi/N]

class Fit:
    def __init__(s, name, f, P, N):
        s.name, s.f, s.P, s.N = name, f, P, N
        s.fam, s.p, s.k = MODELS[name]; s.rmax = 1-C/N
        if s.fam in ("ar", "arfima"):
            s.Z = np.exp(-2j*np.pi*np.outer(f, np.arange(1, s.p+1))); s.lg = np.log(2*np.sin(np.pi*f))
        lo, hi = np.full(s.k, -40.0), np.full(s.k, 20.0)
        if s.fam in ("plateau", "ggm"): lo[1], hi[1], lo[2], hi[2] = np.log(1/7200), np.log(.2), .3, 8
        if s.fam == "power": lo[1], hi[1] = 0, 6
        if s.fam == "arfima": lo[1], hi[1] = 0, .49
        if s.p: lo[-1-s.p:-1], hi[-1-s.p:-1] = -6, 6
        s.lo, s.hi = lo, hi
    def whittle(s, u):
        with np.errstate(all="ignore"):
            v = spectrum(s.name, to_theta(s.name, u), s.f); val = np.sum(np.log(v)+s.P/v)
        return val if np.isfinite(val) else 1e12
    def ar_obj(s, u):
        n0 = 1 if s.fam == "ar" else 2
        a, J = levinson(u[n0:-1]); A = 1-s.Z@a; D = (A*A.conj()).real
        with np.errstate(all="ignore"):
            sp = np.exp(u[0])/D
            if s.fam == "arfima": sp = sp*np.exp(-2*u[1]*s.lg)
            w = np.exp(u[-1]); v = sp+w; val = np.sum(np.log(v)+s.P/v); gv = 1/v-s.P/v**2
        g = np.zeros(s.k); g[0] = gv@sp; g[-1] = w*gv.sum()
        if s.fam == "arfima": g[1] = gv@(-2*s.lg*sp)
        if s.p:
            ga = 2*((gv*sp/D)@(A.conj()[:, None]*s.Z).real)
            lam = poles(a, s.N); over = np.abs(lam)-s.rmax
            if np.any(over > 0):
                q = np.r_[1, -a]; dq = np.polyder(q)
                for l, e in zip(lam, over):
                    if e <= 0: continue
                    val += 1e9*e*e
                    dl = l**np.arange(s.p-1, -1, -1)/np.polyval(dq, l)
                    ga += 2e9*e*(np.conj(l)/abs(l)*dl).real
            g[n0:-1] = J.T@ga
        if not (np.isfinite(val) and np.all(np.isfinite(g))): return 1e12, np.zeros(s.k)
        return val, g
    def ok(s, u):
        if not s.p: return True
        lam = poles(to_theta(s.name, u)[(1 if s.fam == "ar" else 2):-1], s.N)
        return bool(np.all(np.abs(lam) <= s.rmax+2e-4))
    def start(s, rng):
        lv, lw = np.log(np.median(s.P)), np.log(np.median(s.P)*.2)
        if s.fam in ("plateau", "ggm"):
            return np.array([np.log(s.P[:3].mean())+rng.normal(), np.log(rng.uniform(1/600, 1/15)), rng.uniform(.8, 7), lw+rng.normal()])
        if s.fam == "power":
            a = rng.uniform(.5, 5); return np.array([np.log(s.P[2]*s.f[2]**a), a, lw+rng.normal()])
        z = rng.normal(0, .8, s.p)/np.sqrt(1+np.arange(s.p)/3)
        if s.p: z[0] = rng.uniform(-.5, 3)
        head = [lv+rng.uniform(-5, 0)]+([rng.uniform(0, .49)] if s.fam == "arfima" else [])
        return np.r_[head, z, lw+rng.uniform(-3, 2)]
    def search(s, starts):
        bd = list(zip(s.lo, s.hi)); sols = []
        ar = s.fam in ("ar", "arfima")
        for u0 in starts:
            u0 = np.clip(u0, s.lo, s.hi)
            o = optimize.minimize(s.ar_obj if ar else s.whittle, u0, jac=ar, method="L-BFGS-B", bounds=bd, options=dict(maxiter=800, ftol=1e-12))
            if s.ok(o.x): sols.append((s.whittle(o.x), o.x))
        return min(sols, key=lambda z: z[0]) if sols else (np.inf, None)

def nested(name, done):
    fam, p, k = MODELS[name]; out = []
    for other, u in done.items():
        f2, p2, _ = MODELS[other]
        if u is None: continue
        if f2 == fam and fam in ("ar", "arfima") and p2 < p: out.append(np.r_[u[:-1], np.zeros(p-p2), u[-1]])
        if fam == "arfima" and f2 == "ar" and p2 == p: out.append(np.r_[u[0], 0.0, u[1:]])
    return out

def window(x, th, name, rng):
    st = range(0, len(x)-287, 12); real = np.std([w24@x[a:a+288] for a in st], ddof=1)
    sp = np.zeros(len(FK)); sp[1:] = spectrum(name, th, FK[1:]); sim = []
    for _ in range(6):
        g = rng.normal(size=(250, len(FK)))+1j*rng.normal(size=(250, len(FK)))
        Z = np.sqrt(L*sp/2)*g; Z[:, 0] = 0; y = np.fft.irfft(Z, n=L, axis=1)[:, :len(x)]
        sim.append(np.stack([y[:, a:a+288]@w24 for a in st], 1).std(1, ddof=1))
    lo, hi = np.percentile(np.concatenate(sim), [5, 95]); return real, lo, hi

def job(key):
    series, y0, variant = key; col = SERIES[series][0]
    done_file = f"{OUT}/part_{variant}_{series}_{y0}.csv"
    if os.path.exists(done_file): return pd.read_csv(done_file).to_dict("records")
    x = d.loc[f"{y0}-01-01":, col].dropna(); tt = tdec(x.index); N = len(x)
    A = np.column_stack([np.ones_like(tt)]+harm(tt, 6))
    assert np.abs(A).max(0).min() > .5 and np.linalg.cond(A) < 10, "degenerate harmonic design"
    r = x.values-A@np.linalg.lstsq(A, x.values, rcond=None)[0]
    h = np.hanning(N); P = (np.abs(np.fft.rfft((r-r.mean())*h))**2/np.sum(h**2))[1:-1]; f = np.fft.rfftfreq(N)[1:-1]
    if variant == "bands":
        cpy = f*12; keep = np.all([np.abs(cpy-k) > .1+1e-9 for k in range(1, 7)], axis=0); f, P = f[keep], P[keep]
    xw = d.loc["1976-01-01":, col].dropna().values
    rows, done = [], {}
    for name, (fam, p, k) in MODELS.items():
        fit = Fit(name, f, P, N); n = 50 if fam in ("ar", "arfima") else 40
        runs = []
        for run in (0, 1):
            rng = child(series, y0, variant, name, run)
            runs.append(fit.search(nested(name, done)+[fit.start(rng) for _ in range(n)]))
        fun, u = min(runs, key=lambda z: z[0]); done[name] = u
        if u is None:
            rows.append(dict(variant=variant, series=series, start=y0, model=name, adequate=False, stable=False)); continue
        th = to_theta(name, u)
        def lim(th):
            sp = np.zeros(len(FK)); sp[1:] = spectrum(name, th, FK[1:]); return 2.8*float(np.sqrt(np.sum(MULT*sp*WK)/L))
        other = [lim(to_theta(name, z[1])) if z[1] is not None else np.inf for z in runs]
        ks = stats.kstest(P/spectrum(name, th, f), "expon").pvalue
        real, lo, hi = window(xw, th, name, child(series, y0, variant, name, "w"))
        rmax_pole = 0.
        if p:
            lam = poles(th[(1 if fam == "ar" else 2):-1], N); rmax_pole = float(np.abs(lam).max()) if len(lam) else 0.
        rows.append(dict(variant=variant, series=series, start=y0, model=name, N=N, AIC=2*k+2*fun, KS_p=ks, limit80=lim(th),
                         real_sd24=real, sd24_lo=lo, sd24_hi=hi, max_pole=rmax_pole, pole_limit=1-C/N,
                         adequate=bool(ks > .05 and lo <= real <= hi), stable=bool(abs(runs[0][0]-runs[1][0]) < .25 and abs(other[0]-other[1]) < .003),
                         params=" ".join(f"{v:.17g}" for v in th)))
    pd.DataFrame(rows).to_csv(f"{OUT}/part_{variant}_{series}_{y0}.csv", index=False)
    print("done", key, flush=True)
    return rows

if __name__ == "__main__":
    keys = [(s, y, v) for v in ("bands", "nobands") for s, (c, st) in SERIES.items() for y in st]
    with Pool(os.cpu_count() or 2) as pool: out = sum(pool.map(job, keys, chunksize=1), [])
    res = pd.DataFrame(out)
    res["dAIC"] = res.AIC-res.groupby(["variant", "series", "start"]).AIC.transform("min")
    res.to_csv(f"{OUT}/week2_models.csv", index=False); print("ALL DONE")
