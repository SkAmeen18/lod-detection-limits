"""Section 4.5: search for spectral lines above 1.5 cycles per year in the two residuals.
Each bin is compared with the running median of 31 bins; the search-wide p-value compares the largest ratio
with that of 2000 simulated white-noise series given the same taper."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diag import *
def background(P, h=15):   # running median of up to 31 bins; the window is cut short at the ends, no bin is repeated
    return np.array([np.median(P[max(0, j-h):j+h+1]) for j in range(len(P))])/np.log(2)
def ratio(P, k): return (P/background(P))[k]
for col, name, starts in (('LOD_residual_ms', 'AAM', (1976, 1984, 1990)), ('LOD_residual_AOH_ms', 'AOH', (1982, 1984, 1990))):
    for y in starts:
        f, P, N = pgram(col, f'{y}-01-01'); k = f*12 > 1.5; q = ratio(P, k); rng = np.random.default_rng(y); h = np.hanning(N)
        fa = np.fft.rfftfreq(N)[1:-1]*12; keep = np.all([np.abs(fa-j) > .1+1e-9 for j in range(1, 7)], axis=0); mx = []
        for _ in range(2000):
            Z = np.abs(np.fft.rfft(rng.normal(size=N)*h))**2/np.sum(h**2); mx.append(ratio(Z[1:-1][keep], k).max())
        i = q.argmax(); print(f'{name} from {y}: largest peak {f[k][i]*12:.2f} cycles/yr, {q[i]:.1f}x background, search-wide p = {np.mean(np.array(mx) >= q[i]):.3f}')
