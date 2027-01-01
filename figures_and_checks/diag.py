import numpy as np, pandas as pd
from scipy import optimize, stats
import os
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d=pd.read_csv(ROOT+'/data/dataset.csv',parse_dates=['Date']).set_index('Date').loc[:'2025-12-01']
m=pd.read_csv(ROOT+'/results/search_models.csv')
idx=d.loc['2002-04-01':].LOD_cryo_ms.dropna().index
L=16*600; FK=np.arange(L//2+1)/L
mn=lambda i:np.asarray(i.year*12+i.month-1,int); td=lambda i:np.asarray(i.year+(i.month-.5)/12,float)
def harm(t,K): return [f(2*np.pi*k*t) for k in range(1,K+1) for f in (np.cos,np.sin) if not (k==6 and f is np.cos)]
t=td(idx); X=np.column_stack([np.ones_like(t),t-t.mean()]+harm(t,2)); w=np.linalg.pinv(X)[1]
wl=np.zeros(L); wl[mn(idx)-mn(idx)[0]]=w; WK=np.abs(np.fft.rfft(wl))**2
MULT=np.full(len(FK),2.); MULT[0]=0; MULT[-1]=1
def pgram(col,a,b='2025-12-01',bands=True):
    x=d.loc[a:b,col].dropna(); tt=td(x.index); N=len(x)
    A=np.column_stack([np.ones_like(tt)]+harm(tt,6)); r=x.values-A@np.linalg.lstsq(A,x.values,rcond=None)[0]
    h=np.hanning(N); P=(np.abs(np.fft.rfft((r-r.mean())*h))**2/np.sum(h**2))[1:-1]; f=np.fft.rfftfreq(N)[1:-1]
    if bands:
        keep=np.all([np.abs(f*12-k)>.1+1e-9 for k in range(1,7)],axis=0); f,P=f[keep],P[keep]
    return f,P,N
def spec(name,th,f):
    if name=='plateau': return np.exp(th[0])/(1+(f/np.exp(th[1]))**th[2])+np.exp(th[3])
    if name=='GGM': return np.exp(th[0])/(1+(f/np.exp(th[1]))**2)**(th[2]/2)+np.exp(th[3])
    a=th[1:-1]; D=np.abs(1-np.exp(-2j*np.pi*np.outer(f,np.arange(1,len(a)+1)))@a)**2
    return np.exp(th[0])/D+np.exp(th[-1])
def lim(name,th):
    s=np.zeros(len(FK)); s[1:]=spec(name,th,FK[1:]); return 2.8*np.sqrt(np.sum(MULT*s*WK)/L)
def par(start,model,series='AOH',variant='bands'):
    r=m[(m.limit=='pi')&(m.variant==variant)&(m.series==series)&(m.start==start)&(m.model==model)].iloc[0]
    return np.array([float(v) for v in r.params.split()]),r
def smooth(name,f,P,n=40,seed=1):
    rng=np.random.default_rng(seed); lo=[-40,np.log(1/7200),.3,-40]; hi=[20,np.log(.2),8,20]
    def obj(u):
        v=spec(name,u,f); z=np.sum(np.log(v)+P/v); return z if np.isfinite(z) else 1e12
    best=None
    for _ in range(n):
        u0=[np.log(P[:3].mean())+rng.normal(),np.log(rng.uniform(1/600,1/15)),rng.uniform(.8,7),np.log(np.median(P)*.2)+rng.normal()]
        o=optimize.minimize(obj,np.clip(u0,lo,hi),method='L-BFGS-B',bounds=list(zip(lo,hi)),options=dict(maxiter=800,ftol=1e-12))
        if best is None or o.fun<best.fun: best=o
    return best.x
