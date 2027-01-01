"""Section 2.1: predicted ice-sheet LOD trend and its 95% range (Monte Carlo; same rules and seed as the preprint notebook)."""
import os, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = pd.read_csv(ROOT+'/data/dataset.csv', parse_dates=['Date']).set_index('Date').loc['2002-04-01':'2025-12-01']
g = d[d.LOD_cryo_ms.notna()]; n = len(g); t = np.asarray(g.index.year+(g.index.month-.5)/12, float)
X = np.column_stack([np.ones(n), t-t.mean()]+[f(2*np.pi*k*t) for k in (1, 2) for f in (np.cos, np.sin)]); w = np.linalg.pinv(X)[1]
LOD0_MS, R_E, C_M = 86_400_000.0, 6.371e6, 7.1236e37
N = 10000; r = np.random.default_rng(20260101+3)
scale = r.normal(1.0, .10, N)                                          # mass scale, 10%
lat_g, lat_a = r.uniform(65, 80, N), r.uniform(-90, -70, N)            # source latitude
kappa = r.normal(.756, .03, N)                                         # elastic factor
G, A = g.GRN_mass_Gt.values, g.ANT_mass_Gt.values
mg = -scale*((G+r.normal(size=(N, n))*g.GRN_mass_unc_Gt.values)@w); ma = -scale*((A+r.normal(size=(N, n))*g.ANT_mass_unc_Gt.values)@w)
f = lambda lat: 2/3-np.cos(np.radians(lat))**2
s = kappa*LOD0_MS*1e12*R_E**2/C_M*(mg*f(lat_g)+ma*f(lat_a))
print(n, 'months; predicted trend %.4f ms/yr, 95%% range %.4f to %.4f; rigid Earth %.4f' % (s.mean(), *np.percentile(s, [2.5, 97.5]), w@g.LOD_cryo_ms.values))
