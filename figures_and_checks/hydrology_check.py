"""Section 4.5: does the hydrological correction add noise at 1-6 cycles per year? Takes a few minutes."""
import sys,os
HERE=os.path.dirname(os.path.abspath(__file__)); R_=os.path.dirname(HERE)
sys.path.insert(0,HERE); sys.path.insert(0,R_+'/model_search')
from diag import *
sys.argv=['x',R_+'/data/dataset.csv',HERE]
import fit as F
from multiprocessing import Pool
T=.0085
d['AO']=d.LOD_residual_AOH_ms+d.LOD_HAM_ms
C={'AAM':'LOD_residual_ms','AO':'AO','AOH':'LOD_residual_AOH_ms'}
def job(k):
    nm,y=k; f,P,N=pgram(C[nm],f'{y}-01-01'); thg=smooth('GGM',f,P); g=8+2*np.sum(np.log(spec('GGM',thg,f))+P/spec('GGM',thg,f))
    done={}; best=None
    for s in range(2):
        done={}
        for p in (1,2,3,5,7,10,12,15):
            n=f'AR{p}+white'; ft=F.Fit(n,f,P,N); rng=np.random.default_rng([5,s,p,y]); v,u=ft.search(F.nested(n,done)+[ft.start(rng) for _ in range(30)]); done[n]=u
        if best is None or v<best[0]: best=(v,u)
    th=F.to_theta('AR15+white',best[1]); s1=spec('AR15+white',th,f); sg=spec('GGM',thg,f); q=f*12>1
    return nm,y,'GGM-AR15 AIC %.1f'%(g-34-2*best[0]),'gain>1cpy %.1f'%np.sum(2*((np.log(sg)+P/sg)-(np.log(s1)+P/s1)))if 0 else '', 'mean power 1-2cpy %.2f 2-6cpy %.2f (e-4)'%(P[(f*12>1.1)&(f*12<1.9)].mean()*1e4,P[f*12>2].mean()*1e4),'L80 GGM %.3f AR15 %.3f'%(lim('GGM',thg),lim('AR15+white',th))
if __name__=='__main__':
    with Pool(4) as p:
        for r in p.imap(job,[(a,y) for y in (1984,1990) for a in C]): print(*r,flush=True)
    for a,t in (('1982','2025'),('1984','2025'),('1990','2025'),('1984','2004'),('2005','2025')):
        x=d.loc[a:t]; tt=td(x.index);N=len(x);A=np.column_stack([np.ones(N)]+harm(tt,6));h=np.hanning(N);f=np.fft.rfftfreq(N)*12
        G=lambda c:(lambda v:np.fft.rfft((v-A@np.linalg.lstsq(A,v,rcond=None)[0])*h))(x[c].values.astype(float))
        k=(f>1.1)&(f<6)&np.all([np.abs(f-q)>.1 for q in range(1,7)],axis=0); R=G('AO')[k]; Z=G('LOD_HAM_ms')[k]; O=G('LOD_residual_AOH_ms')[k]
        b=np.vdot(Z,R).real/np.vdot(Z,Z).real
        rng=np.random.default_rng(1);B=[]
        n=k.sum(); bl=5
        for _ in range(2000):
            i=(rng.integers(0,n-bl,n//bl)[:,None]+np.arange(bl)).ravel(); B.append(np.vdot(Z[i],R[i]).real/np.vdot(Z[i],Z[i]).real)
        print(a,t,'HAM admittance in AO residual %.2f'%b,np.round(np.percentile(B,[2.5,97.5]),2),'var ratio AOH/AO %.2f'%(np.vdot(O,O).real/np.vdot(R,R).real))
