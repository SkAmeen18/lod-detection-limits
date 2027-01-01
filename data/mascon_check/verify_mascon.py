"""Predicted ice-sheet trend with the RL06.3Mv04 series.
usage: python verify_mascon.py greenland_mass_200204_202609.txt antarctica_mass_200204_202609.txt"""
import os,sys,numpy as np,pandas as pd
here=os.path.dirname(os.path.abspath(__file__))
def load(f):
    a=np.array([l.split() for l in open(f) if l.strip() and not l.startswith('HDR')],float)
    def month(y):
        yr=int(y); return (pd.Timestamp(yr,1,1)+pd.Timedelta(days=(y-yr)*(366 if yr%4==0 else 365))).to_period('M')
    s=pd.Series(a[:,1],index=[month(y) for y in a[:,0]]).loc[:'2025-12']
    return s[~s.index.duplicated()]
d=pd.read_csv(os.path.join(here,'..','dataset.csv'),parse_dates=['Date']); d=d.set_index(d.Date.dt.to_period('M')).loc[:'2025-12']
d=d.dropna(subset=['LOD_cryo_ms']); idx=d.index
new={'GRN':load(sys.argv[1]),'ANT':load(sys.argv[2])}
for k,v in new.items(): print(k,'missing months',len(idx.difference(v.index)),'extra',len(v.index.difference(idx)))
t=np.array([p.year+(p.month-.5)/12 for p in idx]); X=np.column_stack([t**0,t-t.mean()]+[f(2*np.pi*k*t) for k in (1,2) for f in (np.cos,np.sin)])
tr=lambda y: np.linalg.lstsq(X,np.asarray(y),rcond=None)[0][1]
R,LOD0,Cm=6.371e6,8.64e7,7.1236e37
def lod(g,a): return sum(LOD0*(-m)*1e12*R**2*(2/3-np.cos(np.radians(la))**2)/Cm for m,la in ((g,72),(a,-80)))
res={}
for lab,g,a in (('old',d.GRN_mass_Gt,d.ANT_mass_Gt),('new',new['GRN'][idx],new['ANT'][idx])):
    res[lab]=(tr(g),tr(a),tr(lod(g.values,a.values)))
    print(lab,'n',len(idx),'GRN %.3f ANT %.3f Gt/yr  rigid LOD %.6f ms/yr  x0.756 %.6f'%(*res[lab],res[lab][2]*.756))
for i,n in enumerate(('GRN','ANT','LOD')): print(n,'change %.3f%%'%(100*(res['new'][i]/res['old'][i]-1)))
