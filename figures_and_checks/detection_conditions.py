"""Table S2 and Section 5.1: noise reduction and record length for L80 = 0.0085 ms/yr."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from diag import *
L2=12*1600; F2=np.arange(L2//2+1)/L2; M2=np.full(len(F2),2.); M2[0]=0; M2[-1]=1
def limn(mod,th,yrs):
    n=int(yrs*12); t=(np.arange(n)+.5)/12; X2=np.column_stack([np.ones(n),t-t.mean()]+harm(t,2)); w=np.linalg.pinv(X2)[1]
    s=np.zeros(len(F2)); s[1:]=spec(mod,th,F2[1:]); return 2.8*np.sqrt(np.sum(M2*s*np.abs(np.fft.rfft(w,L2))**2)/L2)
B=m[(m.limit=='pi')&(m.variant=='bands')&(m.series=='AOH')&(m.adequate==True)&(m.stable==True)&(m.dAIC<=10)]; assert len(B)==11
for r in B.itertuples():
    th,_=par(r.start,r.model); s=np.zeros(len(FK)); s[1:]=spec(r.model,th,FK[1:]); c=MULT*s*WK/L*7.84; z=FK*12<.2
    print(r.start,r.model,'remove %.3f'%(1-((.0085**2-c[~z].sum())/c[z].sum())**.5),'years',next((q for q in range(24,301,2) if limn(r.model,th,q)<=.0085),None))
