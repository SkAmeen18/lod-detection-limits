import os, sys, glob, time, warnings, numpy as np, pandas as pd
from multiprocessing import Pool, TimeoutError
warnings.filterwarnings('ignore')
Y0, NSIM, LADDERS, HOURS = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
here = os.path.dirname(os.path.abspath(__file__)); sys.path.append(here)
sys.argv = ['fit.py', os.environ['LOD_DATA'], '/tmp/unused']
import fit
KNOWN = {1984: -2552.96, 1990: -2247.62}   # best real-data AR15 AIC found in test searches
CHAIN = [f'AR{p}+white' for p in (1, 2, 3, 5, 7, 10, 12, 15)]
COLS = ['start', 'sim', 'gain', 'aic_ggm', 'aic_ar15', 'at_limit', 'ladders_near_best', 'gain_6ladders']

def data():
    x = fit.d.loc[f'{Y0}-01-01':, 'LOD_residual_AOH_ms'].dropna(); tt = fit.tdec(x.index); N = len(x)
    A = np.column_stack([np.ones_like(tt)]+fit.harm(tt, 6)); r = x.values-A@np.linalg.lstsq(A, x.values, rcond=None)[0]
    h = np.hanning(N); P = (np.abs(np.fft.rfft((r-r.mean())*h))**2/np.sum(h**2))[1:-1]; f = np.fft.rfftfreq(N)[1:-1]
    k = np.all([np.abs(f*12-j) > .1+1e-9 for j in range(1, 7)], axis=0); return f[k], P[k], N

def ggm(f, P, N, seed, n):
    m = fit.Fit('GGM', f, P, N); rng = np.random.default_rng(seed)
    val, u = m.search([m.start(rng) for _ in range(n)])
    assert u is not None, 'GGM fit failed'
    return 2*m.k+2*val, fit.to_theta('GGM', u)

def ladder(f, P, N, rng):
    done = {}
    for name in CHAIN:
        m = fit.Fit(name, f, P, N); n = 30 if name == CHAIN[-1] else 15
        val, u = m.search(fit.nested(name, done)+[m.start(rng) for _ in range(n)]); done[name] = u
    return (2*m.k+2*val, u, m) if u is not None else (np.inf, None, m)

def one(job):
    i, f, P, S, N = job            # i = -1 is the real data
    Q = P if i < 0 else S*np.random.default_rng(1000+i).exponential(size=len(S))
    base = ggm(f, Q, N, 2000+i, 80)[0]
    runs = [ladder(f, Q, N, np.random.default_rng([20261231, Y0, i+1, j])) for j in range(LADDERS)]
    aic = np.array([r[0] for r in runs]); best, u, m = runs[int(np.argmin(aic))]
    at = False
    if u is not None:
        lam = fit.poles(fit.to_theta(CHAIN[-1], u)[1:-1], N); at = bool(len(lam) and np.abs(lam).max() >= m.rmax-3e-4)
    return [Y0, i, base-best, base, best, at, int((aic < best+.25).sum()), base-aic[:max(1, LADDERS//2)].min()]

def summary(b):
    b = b.drop_duplicates('sim'); real = b[b.sim == -1].iloc[0]; s = b[(b.sim >= 0) & np.isfinite(b.gain)]
    ge = int((s.gain >= real.gain).sum())
    row = dict(start=Y0, real_gain=real.gain, real_at_limit=bool(real.at_limit), real_aic_ar15=real.aic_ar15,
               n_surrogates=len(s), failed=NSIM-len(s), surrogates_at_limit=int(s.at_limit.sum()), median_gain=s.gain.median(),
               gain_95pct=s.gain.quantile(.95), max_gain=s.gain.max(), surrogates_gain_ge_real=ge, p=(ge+1)/(len(s)+1),
               median_ladders_near_best=s.ladders_near_best.median(), share_only_1_ladder=(s.ladders_near_best == 1).mean(),
               gain_95pct_6ladders=s.gain_6ladders.quantile(.95))
    pd.DataFrame([row]).to_csv(os.path.join(here, f'out_surrogates_v2_{Y0}.csv'), index=False)
    print(); [print(f'{k}: {v}') for k, v in row.items()]

if __name__ == '__main__':
    f, P, N = data(); th = ggm(f, P, N, 1, 40)[1]; S = fit.spectrum('GGM', th, f)
    prog = os.path.join(here, f'surr_progress_{Y0}.csv')
    old = glob.glob(f'/kaggle/input/**/surr_progress_{Y0}.csv', recursive=True)+glob.glob(prog)
    have = pd.concat([pd.read_csv(p, on_bad_lines='skip').dropna() for p in old]).drop_duplicates('sim') if old else pd.DataFrame(columns=COLS)
    have.to_csv(prog, index=False)
    jobs = [(i, f, P, S, N) for i in range(-1, NSIM) if i not in set(have.sim)]
    print(f'start {Y0}: {NSIM+1} jobs, {len(have)} already done, {len(jobs)} to run', flush=True)
    t0 = time.time(); n = 0
    with open(prog, 'a') as log, Pool(os.cpu_count() or 2) as pool:
        it = pool.imap_unordered(one, jobs, chunksize=1)
        while n < len(jobs):
            try: o = it.next(timeout=max(1, HOURS*3600-(time.time()-t0)))
            except TimeoutError: break
            n += 1; log.write(','.join(map(str, o))+chr(10)); log.flush()
            if o[1] == -1:
                short = o[4]-KNOWN[Y0]
                print(f'REAL DATA: AR15 AIC {o[4]:.2f} (best known {KNOWN[Y0]}, difference {short:+.2f}), gain {o[2]:.1f}, '
                      f'{o[6]} of {LADDERS} searches near best', flush=True)
                if short > .25: print('WARNING: the search fell short on the real data', flush=True)
            if n <= 4 or n % 5 == 0 or n == len(jobs):
                el = time.time()-t0; print(f'{n}/{len(jobs)} after {el/3600:.2f} h; about {el/n*(len(jobs)-n)/3600:.1f} h left', flush=True)
    b = pd.read_csv(prog); left = NSIM+1-b.sim.nunique()
    print(f'saved {os.path.basename(prog)}; {left} jobs remain')
    if left == 0: summary(b)
