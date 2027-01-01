import os, sys, glob, time, zlib, numpy as np, pandas as pd
here=os.path.dirname(os.path.abspath(__file__)); sys.path.append(here)
NREP=int(sys.argv[1]); SHARD=int(sys.argv[2]); NSHARDS=int(sys.argv[3]); HOURS=float(sys.argv[4])
sys.argv=['fit_week2.py',os.environ['LOD_DATA'],'/tmp/unused']
import fit_week2 as F
from multiprocessing import Pool, TimeoutError
def step_down(a):
    a=np.array(a,float); k=[]
    while len(a):
        km=a[-1]; k.append(km); a=(a[:-1]+km*a[:-1][::-1])/(1-km*km)
    return np.array(k[::-1])
def u_from_theta(m,th):
    fam,p,_=F.MODELS[m]
    if fam not in ('ar','arfima'): return th
    n0=1 if fam=='ar' else 2
    return np.r_[th[:n0],np.arctanh(np.clip(step_down(th[n0:-1]),-1+1e-12,1-1e-12)),th[-1]]
def one(job):
    key,i=job; v,s,y0,m,th=key
    T0=np.array(th)
    x=F.d.loc[f'{y0}-01-01':,F.SERIES[s][0]].dropna(); t=F.tdec(x.index); N=len(x); th=np.array(th)
    A=np.column_stack([np.ones(N)]+F.harm(t,6))
    rng=F.child('boot',v,s,y0,m,i)
    sp=np.zeros(len(F.FK)); sp[1:]=F.spectrum(m,th,F.FK[1:])
    g=rng.normal(size=len(F.FK))+1j*rng.normal(size=len(F.FK)); Z=np.sqrt(F.L*sp/2)*g; Z[0]=0; Z[-1]=Z[-1].real*np.sqrt(2)
    y=np.fft.irfft(Z,n=F.L)[:N]; r=y-A@np.linalg.lstsq(A,y,rcond=None)[0]
    h=np.hanning(N); P=(np.abs(np.fft.rfft((r-r.mean())*h))**2/np.sum(h**2))[1:-1]; f=np.fft.rfftfreq(N)[1:-1]
    if v=='bands':
        keep=np.all([np.abs(f*12-k)>.1+1e-9 for k in range(1,7)],axis=0); f,P=f[keep],P[keep]
    fit=F.Fit(m,f,P,N)
    u0=u_from_theta(m,th)
    def lim(u):
        s2=np.zeros(len(F.FK)); s2[1:]=F.spectrum(m,F.to_theta(m,u),F.FK[1:])
        return 2.8*float(np.sqrt(np.sum(F.MULT*s2*F.WK)/F.L))
    sols=[fit.search([z]) for z in [u0]+[fit.start(rng) for _ in range(30)]]
    def best(part):
        good=[(z[0],n,z[1]) for n,z in enumerate(part) if z[1] is not None]
        return (min(good,key=lambda z:z[0]),len(good)) if good else ((np.nan,-1,None),0)
    (fun,win,u),n_ok=best(sols); (fun4,_,u4),_=best(sols[:5])
    pole=np.nan
    if u is not None and fit.p:
        a=F.to_theta(m,u)[(1 if fit.fam=='ar' else 2):-1]; lam=F.poles(a,N); pole=float(np.abs(lam).max()) if len(lam) else 0.0
    L4=lim(u) if u is not None else np.nan
    L4short=lim(u4) if u4 is not None else np.nan
    return (v,s,y0,m,i,L4,win,fun,n_ok,pole,1-F.C/N if fit.p else np.nan,fun4,L4short)

KEY=['variant','series','start','model','rep']
COLS=KEY+['limit','winner','fun','n_ok','pole','cap','fun_4','limit_4']

def summarise(b,q):
    g=b.groupby(['variant','series','start','model']).limit
    t=pd.DataFrame(dict(lo=g.quantile(.025),med=g.median(),hi=g.quantile(.975),dropped=g.apply(lambda z:int(z.isna().sum())))).reset_index()
    t=t.merge(q[['variant','series','start','model','limit80','dAIC','adequate']])
    k=b.copy(); k['better']=(k.fun_4-k.fun)>0.25
    k=k.groupby(['variant','series','start','model']).agg(share_improved_by_30=('better','mean'),lo_4=('limit_4',lambda z:z.quantile(.025)),hi_4=('limit_4',lambda z:z.quantile(.975))).reset_index()
    t=t.merge(k)
    t.to_csv(os.path.join(here,f'boot_summary_{NREP}.csv'),index=False); print(t.to_string(index=False),flush=True)

if __name__=='__main__':
    q=pd.read_csv(os.path.join(here,'boot_fits.csv'))
    keys=[(x.variant,x.series,int(x.start),x.model,tuple(float(z) for z in x.params.split())) for x in q.itertuples()]
    for k in keys:  # round trip check of the parameter mapping
        back=F.to_theta(k[3],u_from_theta(k[3],np.array(k[4]))); assert np.allclose(back,k[4],atol=1e-6),k[:4]
    prog=os.path.join(here,f'progress_shard{SHARD}.csv')
    old=glob.glob('/kaggle/input/**/progress_shard*.csv',recursive=True)+glob.glob(os.path.join(here,'progress_shard*.csv'))
    parts=[pd.read_csv(p,on_bad_lines='skip').dropna(subset=['limit_4','cap','n_ok','fun','winner'],how='all') for p in sorted(set(old))]
    have=pd.concat(parts).drop_duplicates(KEY) if parts else pd.DataFrame(columns=COLS)
    done=set(have[KEY].itertuples(index=False,name=None))
    mine=[(k,i) for i in range(NREP) if i%NSHARDS==SHARD for k in keys]
    jobs=[(k,i) for k,i in mine if k[:4]+(i,) not in done]
    print(f'{len(keys)} fits; this part has {len(mine)} jobs, {len(mine)-len(jobs)} already done, {len(jobs)} to run',flush=True)
    if len(have): have.to_csv(prog,index=False)
    else: open(prog,'w').write(','.join(COLS)+chr(10))
    t0=time.time(); n=0
    with open(prog,'a') as log, Pool(os.cpu_count() or 2) as pool:
        it=pool.imap_unordered(one,jobs,chunksize=1)
        while n<len(jobs):
            try: o=it.next(timeout=max(1,HOURS*3600-(time.time()-t0)))
            except TimeoutError: break
            n+=1; log.write(','.join(map(str,o))+chr(10)); log.flush()
            if n==len(keys) or n%50==0 or n==len(jobs):
                el=time.time()-t0; print(f'{n}/{len(jobs)} after {el/3600:.2f} h; about {el/n*(len(jobs)-n)/3600:.1f} h left',flush=True)
    b=pd.read_csv(prog).drop_duplicates(KEY)
    got=set(b[KEY].itertuples(index=False,name=None))
    left=sum(k[:4]+(i,) not in got for k,i in mine)
    total=sum(k[:4]+(i,) not in got for i in range(NREP) for k in keys)
    print(f'saved {os.path.basename(prog)}; {left} jobs of this part remain; {total} of {NREP*len(keys)} remain overall',flush=True)
    if total==0:
        b.sort_values(KEY).to_csv(os.path.join(here,f'boot_reps_{NREP}.csv'),index=False); summarise(b,q)
