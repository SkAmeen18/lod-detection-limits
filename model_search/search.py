"""Model-search rerun. Models, data handling and acceptance rules come from fit.py; only the search is new.
usage: python -I search.py dataset.csv HOURS LIMITS (e.g. pi,half)"""
import os, sys, glob, time, warnings
warnings.filterwarnings("ignore")
here = os.path.dirname(os.path.abspath(__file__)); sys.path.append(here)
DATA = sys.argv[1]; HOURS = float(sys.argv[2])
TAGS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["pi", "half", "two", "four"]
sys.argv = ["fit.py", DATA, here]
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import optimize, stats
import fit

LIMITS = {"half": np.pi/2, "pi": np.pi, "two": 2*np.pi, "four": 4*np.pi}
N_RANDOM, N_POLE, N_HOP, PATIENCE = 30, 60, 250, 80

def step_down(a):
    """AR coefficients -> u (inverse of fit.levinson). None if not stationary."""
    a = np.array(a, float); u = np.zeros(len(a))
    for m in range(len(a)-1, -1, -1):
        k = a[-1]
        if not abs(k) < 1: return None
        u[m] = np.arctanh(k); b = a[:-1]; a = (b+k*b[::-1])/(1-k*k)
    return u

def coeffs(roots): return -np.real(np.poly(roots))[1:] if len(roots) else np.zeros(0)

def pair(m, rng, freq=None):
    """one conjugate pole pair; freq in cycles per month"""
    if freq is None: freq = rng.uniform(1/m.N, .5) if rng.random() < .5 else rng.choice(m.f, p=m.peak)
    gap = m.rmax*(1-abs(rng.normal(0, .02))) if rng.random() < .6 else rng.uniform(.3, m.rmax)
    z = min(gap, m.rmax)*np.exp(2j*np.pi*freq); return [z, np.conj(z)]

def build(m, head_noise, roots):
    u = step_down(coeffs(roots))
    return None if u is None else np.r_[head_noise[0], u, head_noise[1]]

def heads(m, rng):
    lv, lw = np.log(np.median(m.P)), np.log(np.median(m.P)*.2)
    head = [lv+rng.uniform(-5, 0)]+([rng.uniform(0, .49)] if m.fam == "arfima" else [])
    return head, [lw+rng.uniform(-3, 2)]

def pole_start(m, rng):
    roots = []
    while m.p-len(roots) >= 2: roots += pair(m, rng)
    if m.p-len(roots): roots += [rng.uniform(-.5, .999)]
    return build(m, heads(m, rng), roots)

def split(m, u):
    n0 = 1 if m.fam == "ar" else 2
    a = fit.levinson(u[n0:-1])[0]
    return list(u[:n0]), [u[-1]], (list(np.roots(np.r_[1, -a])) if m.p else [])

def swap_pair(m, u, rng, freq=None):
    """move one pole pair of u somewhere else"""
    head, tail, roots = split(m, u)
    cx = [z for z in roots if z.imag > 1e-8]
    if not cx: return None
    z = cx[rng.integers(len(cx))]
    for target in (z, np.conj(z)):
        roots.pop(int(np.argmin(np.abs(np.array(roots)-target))))
    return build(m, (head, tail), roots+pair(m, rng, freq))

def hop(m, u, rng):
    if m.p >= 2 and rng.random() < .5:
        v = swap_pair(m, u, rng)
        if v is not None: return v
    v = u.copy()
    for i in rng.choice(m.k, size=min(m.k, int(rng.integers(1, 4))), replace=False): v[i] += rng.normal(0, .7)
    return v

def local(m, u0):
    """minimise from u0; never return something worse than a feasible start; restart while it still improves"""
    ar = m.fam in ("ar", "arfima")
    u = np.clip(u0, m.lo, m.hi)
    best = (m.whittle(u), u) if m.ok(u) else (np.inf, None)
    for _ in range(4):
        o = optimize.minimize(m.ar_obj if ar else m.whittle, u, jac=ar, method="L-BFGS-B",
                              bounds=list(zip(m.lo, m.hi)), options=dict(maxiter=1500, ftol=1e-12))
        if not m.ok(o.x): break
        val = m.whittle(o.x)
        if not val < best[0]-1e-3:
            if val < best[0]: best = (val, o.x)
            break
        best, u = (val, o.x), o.x
    return best

def one_search(m, done, rng):
    """one independent search; `done` holds this search's own lower-order solutions"""
    starts = fit.nested(m.name, done)+[m.start(rng) for _ in range(N_RANDOM)]
    ar = m.fam in ("ar", "arfima")
    if ar and m.p >= 2:
        starts += [v for v in (pole_start(m, rng) for _ in range(N_POLE)) if v is not None]
        # add one pole pair to each lower-order solution, at the worst-fitted frequencies
        for name, u in done.items():
            fam, p, k = fit.MODELS[name]
            if fam != m.fam or u is None or m.p-p < 2: continue
            resid = m.P/fit.spectrum(name, fit.to_theta(name, u), m.f)
            n0 = 1 if fam == "ar" else 2
            a = fit.levinson(u[n0:-1])[0]; roots = list(np.roots(np.r_[1, -a])) if p else []
            for j in np.argsort(resid)[::-1][:6]:
                extra = pair(m, rng, m.f[j])+[0]*(m.p-p-2)
                v = build(m, (list(u[:n0]), [u[-1]]), roots+extra)
                if v is not None: starts.append(v)
    best = (np.inf, None)
    for u0 in starts:
        r = local(m, u0)
        if r[0] < best[0]: best = r
    if best[1] is not None:
        since = 0
        for _ in range(N_HOP if ar else 30):
            r = local(m, hop(m, best[1], rng))
            if r[0] < best[0]-1e-4: best, since = r, 0
            else: since += 1
            if since >= PATIENCE: break
    return best

def units_of(m, u):
    """pole groups of a solution: conjugate pairs and single real poles"""
    roots = [z for z in split(m, u)[2] if abs(z) > 1e-6]
    return [[z, np.conj(z)] for z in roots if z.imag > 1e-8]+[[z.real] for z in roots if abs(z.imag) <= 1e-8]

def reductions(m, big, u_big, rng, n=40):
    """starts for a lower order made by dropping poles from a higher-order solution"""
    units = units_of(big, u_big); head, tail, _ = split(big, u_big)
    radius = np.array([abs(g[0]) for g in units]); out = []
    for i in range(n):
        order = np.argsort(-radius) if i == 0 else rng.permutation(len(units))
        roots = []
        for j in order:
            if len(roots)+len(units[j]) <= m.p: roots += units[j]
        v = build(m, (head, tail), roots+[0]*(m.p-len(roots)))
        if v is not None: out.append(v)
    return out

def backward(f, P, N, sols, run, key, deadline):
    """within one search, try to improve each order from the next higher orders"""
    for fam in ("ar", "arfima"):
        names = [n for n, v in fit.MODELS.items() if v[0] == fam]
        for i in range(len(names)-2, -1, -1):
            m = fit.Fit(names[i], f, P, N); m.peak = P/P.sum()
            if m.p < 1: continue
            if time.time() > deadline: return False   # unfinished: do not mark as checked
            rng = fit.child("back2", *key, names[i], run)
            cur = sols[names[i]]; best = (m.whittle(cur), cur) if cur is not None else (np.inf, None)
            before = best[0]
            for big_name in names[i+1:i+3]:
                if sols.get(big_name) is None: continue
                for v in reductions(m, fit.Fit(big_name, f, P, N), sols[big_name], rng):
                    r = local(m, v)
                    if r[0] < best[0]: best = r
            if best[0] < before-.01:
                since = 0
                for _ in range(N_HOP):
                    r = local(m, hop(m, best[1], rng))
                    if r[0] < best[0]-1e-4: best, since = r, 0
                    else: since += 1
                    if since >= PATIENCE: break
            sols[names[i]] = best[1]
    return True

def prepare(series, y0, variant):
    col = fit.SERIES[series][0]
    x = fit.d.loc[f"{y0}-01-01":, col].dropna(); tt = fit.tdec(x.index); N = len(x)
    A = np.column_stack([np.ones_like(tt)]+fit.harm(tt, 6))
    r = x.values-A@np.linalg.lstsq(A, x.values, rcond=None)[0]
    h = np.hanning(N); P = (np.abs(np.fft.rfft((r-r.mean())*h))**2/np.sum(h**2))[1:-1]; f = np.fft.rfftfreq(N)[1:-1]
    if variant == "bands":
        keep = np.all([np.abs(f*12-k) > .1+1e-9 for k in range(1, 7)], axis=0); f, P = f[keep], P[keep]
    return f, P, N, fit.d.loc["1976-01-01":, col].dropna().values

def describe(m, name, u, other, x_all, key):
    fam, p, k = fit.MODELS[name]; series, y0, variant = key
    th = fit.to_theta(name, u)
    def lim(th):
        sp = np.zeros(len(fit.FK)); sp[1:] = fit.spectrum(name, th, fit.FK[1:])
        return 2.8*float(np.sqrt(np.sum(fit.MULT*sp*fit.WK)/fit.L))
    limits = [lim(fit.to_theta(name, z[1])) if z[1] is not None else np.inf for z in other]
    ks = stats.kstest(m.P/fit.spectrum(name, th, m.f), "expon").pvalue
    real, lo, hi = fit.window(x_all, th, name, fit.child(series, y0, variant, name, "w"))
    rmax_pole = 0.
    if p:
        lam = fit.poles(th[(1 if fam == "ar" else 2):-1], m.N); rmax_pole = float(np.abs(lam).max()) if len(lam) else 0.
    fun = min(z[0] for z in other)
    return dict(AIC=2*k+2*fun, KS_p=ks, limit80=lim(th), real_sd24=real, sd24_lo=lo, sd24_hi=hi, max_pole=rmax_pole,
                pole_limit=m.rmax, adequate=bool(ks > .05 and lo <= real <= hi),
                stable=bool(abs(other[0][0]-other[1][0]) < .25 and abs(limits[0]-limits[1]) < .003),
                AIC_search0=2*k+2*other[0][0], AIC_search1=2*k+2*other[1][0],
                limit_search0=limits[0], limit_search1=limits[1], params=" ".join(f"{v:.17g}" for v in th))

def text(u): return "" if u is None else " ".join(f"{v:.17g}" for v in u)
def vector(s): return None if str(s) in ("", "nan") else np.array(str(s).split(), float)

def job(args):
    tag, series, y0, variant, deadline = args
    fit.C = LIMITS[tag]; key = (series, y0, variant)
    name_csv = f"prog_{tag}_{variant}_{series}_{y0}.csv"; path = f"{here}/out/{name_csv}"
    old = [p for p in glob.glob(f"/kaggle/input/**/{name_csv}", recursive=True)+[path] if os.path.exists(p)]
    have = {}
    for p in old:
        for r in pd.read_csv(p).to_dict("records"):
            if r["model"] not in have or r["stage"] > have[r["model"]]["stage"]: have[r["model"]] = r
    def save(): pd.DataFrame([have[n] for n in fit.MODELS if n in have]).to_csv(path, index=False)
    if have: save()
    if len(have) == len(fit.MODELS) and all(r["stage"] == 2 for r in have.values()): return
    f, P, N, x_all = prepare(series, y0, variant); done = [{}, {}]
    # stage 1: two independent searches, lowest order first
    for name in fit.MODELS:
        if name in have:
            for run in (0, 1): done[run][name] = vector(have[name][f"u{run}"])
            continue
        if time.time() > deadline: return
        t0 = time.time(); m = fit.Fit(name, f, P, N); m.peak = P/P.sum(); row = dict(limit=tag, variant=variant, series=series, start=y0, model=name, N=N, stage=1)
        for run in (0, 1):
            done[run][name] = one_search(m, done[run], fit.child("search2", tag, series, y0, variant, name, run))[1]
            row[f"u{run}"] = text(done[run][name])
        row["seconds"] = round(time.time()-t0, 1); have[name] = row; save()
    # stage 2: from higher orders downwards, then the acceptance checks
    if time.time() > deadline: return
    for run in (0, 1):
        if not backward(f, P, N, done[run], run, (tag,)+key, deadline): return
    for name in fit.MODELS:
        m = fit.Fit(name, f, P, N)
        res = [(np.inf, None) if done[run][name] is None else (m.whittle(done[run][name]), done[run][name]) for run in (0, 1)]
        best = min(res, key=lambda z: z[0]); row = have[name]
        if best[1] is None: row.update(adequate=False, stable=False)
        else: row.update(describe(m, name, best[1], res, x_all, key))
        row.update(u0=text(res[0][1]), u1=text(res[1][1]), stage=2)
    save()

def collect(total):
    files = glob.glob(f"{here}/out/prog_*.csv")
    if not files: print("\nNothing finished yet: run again"); return
    res = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    res = res[res.stage == 2].copy()
    if not len(res): print("\nNo cell finished yet: add this notebook's output as input and run it again"); return
    cell = ["variant", "series", "start", "model"]
    prev = pd.read_csv(f"{here}/previous.csv")
    res = res.merge(prev, on=["limit"]+cell, how="left")
    res["gain_over_previous"] = res.previous_AIC-res.AIC
    res["worse_than_previous"] = res.AIC > res.previous_AIC+.25
    # a looser spike limit allows every solution of a stricter one, so its AIC cannot be higher
    res["worse_than_stricter_limit"] = False
    for loose, strict in (("half", "pi"), ("pi", "two"), ("two", "four")):
        s = res[res.limit == strict].set_index(cell).AIC
        sel = res.limit == loose
        v = res[sel].set_index(cell).AIC
        res.loc[sel, "worse_than_stricter_limit"] = (v > s.reindex(v.index)+.25).values
    res["searches_stable"] = res.stable
    res["stable"] = res.stable.astype(bool) & ~res.worse_than_previous & ~res.worse_than_stricter_limit
    res["dAIC"] = res.AIC-res.groupby(["limit", "variant", "series", "start"]).AIC.transform("min")
    res.drop(columns=["u0", "u1"]).to_csv(f"{here}/out/search_models.csv", index=False)
    print(f"\n{len(res)} of {total} fits done")
    if len(res) < total:
        print("NOT COMPLETE: add this notebook's output as input and run it again"); return
    print("ALL DONE")
    for tag in [t for t in LIMITS if t in set(res.limit)]:
        r = res[res.limit == tag]
        print(f"{tag:5s}: stable {int(r.stable.sum())}/204, better than previous by >0.25: {int((r.gain_over_previous > .25).sum())}, "
              f"worse than previous: {int(r.worse_than_previous.sum())}, worse than stricter limit: {int(r.worse_than_stricter_limit.sum())}")
    b = res[res.adequate.astype(bool) & res.stable & (res.dAIC <= 10)]
    print("\nBest-supported detection limits (ms/yr)")
    print(b.groupby(["limit", "series", "variant"]).limit80.agg(["min", "max", "count"]).round(3).to_string())
    a = res[res.adequate.astype(bool) & res.stable]
    print(f"\nSmallest limit of any adequate and stable fit: {a.limit80.min():.4f} ms/yr (previous run: 0.035)")

if __name__ == "__main__":
    os.makedirs(f"{here}/out", exist_ok=True)
    deadline = time.time()+HOURS*3600
    cells = [(s, y, v) for v in ("bands", "nobands") for s, (c, st) in fit.SERIES.items() for y in st]
    jobs = [(tag, s, y, v, deadline) for tag in TAGS for s, y, v in cells]
    total = len(jobs)*len(fit.MODELS); t0 = time.time()
    with Pool(os.cpu_count() or 2) as pool:
        r = pool.map_async(job, jobs, chunksize=1)
        while not r.ready():
            r.wait(600)
            n = m2 = 0
            for p in glob.glob(f"{here}/out/prog_*.csv"):
                try:
                    d = pd.read_csv(p); n += len(d); m2 += int((d.stage == 2).sum())
                except Exception: pass
            print(f"{(time.time()-t0)/3600:.2f} h: {n}/{total} fits searched, {m2}/{total} fully checked", flush=True)
        r.get()
    collect(total)
