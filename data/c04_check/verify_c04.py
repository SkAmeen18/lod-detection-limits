import pandas as pd, numpy as np
ds=pd.read_csv('../dataset.csv',parse_dates=['Date']).set_index('Date')
def load(f,new):
    r=[]
    for l in open(f):
        a=l.split()
        try:
            y,m,d=int(a[0]),int(a[1]),int(a[2])
            if not 1962<=y<=2030: continue
            if new: lod,err=float(a[12]),float(a[20])
            else: lod,err=float(a[7]),float(a[13])   # 14 C04: y m d mjd x y ut1 lod dX dY xerr yerr ut1err loderr
        except Exception: continue
        r.append((pd.Timestamp(y,m,d),lod*1000,err*1000))
    t=pd.DataFrame(r,columns=['d','lod','err']).set_index('d')
    return t.resample('MS').agg({'lod':'mean','err':'mean'}).assign(n=t.lod.resample('MS').count())
for name,f,new in (('20 C04','eopc04.1962-now',True),):
    t=load(f,new).reindex(ds.index); d=(ds.LOD_obs_ms-t.lod).dropna()
    for lab,a,b in (('all','1962','2026'),('1962-2001','1962','2001'),('2002-2021','2002','2021'),('2022-2026','2022-04','2026-08')):
        x=d[a:b]
        if len(x): print(name,lab,'n=%d max|diff|=%.2e ms rms=%.2e exact(<5e-6)=%d'%(len(x),x.abs().max(),np.sqrt((x**2).mean()),(x.abs()<5e-6).sum()))
    print(' err max diff',(ds.LOD_obs_err_ms-t.err).abs().max(),' N_days mismatch',int((ds.N_days!=t.n).sum()))
    print(' last months diff',d.tail(6).round(6).tolist())
