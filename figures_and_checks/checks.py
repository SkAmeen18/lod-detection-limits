"""Exploratory checks, made after the main results: where AR(15) gains over GGM,
the start-year and window dependence (Table 2), and residual variability by period."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from diag import *
col='LOD_residual_AOH_ms'
print('== check reproduction, and where AR15 gains over GGM')
for y in (1984,1990):
    f,P,N=pgram(col,f'{y}-01-01')
    out={}
    for mod in ('AR15+white','GGM','plateau'):
        th,r=par(y,mod); s=spec(mod,th,f); k=len(th)
        aic=2*k+2*np.sum(np.log(s)+P/s)
        print(y,mod,'AIC',round(aic,1),round(r.AIC,1),'L80',round(lim(mod,th),4),round(r.limit80,4))
        out[mod]=(s,aic,k)
    sa,aa,ka=out['AR15+white']; sg,ag,kg=out['GGM']
    dj=2*((np.log(sg)+P/sg)-(np.log(sa)+P/sa)); cpy=f*12
    print(' dAIC',round(ag-aa,1),'raw gain',round(dj.sum(),1),'penalty',2*(ka-kg))
    for lo,hi in [(0,.25),(.25,.5),(.5,.9),(1.1,1.9),(2.1,2.9),(3.1,3.9),(4.1,4.9),(5.1,5.9),(0,1),(1,3),(3,6.1)]:
        q=(cpy>=lo)&(cpy<hi); print('   %.2f-%.2f cpy: %.1f  (n=%d)'%(lo,hi,dj[q].sum(),q.sum()))
    th,_=par(y,'AR15+white'); r_=np.roots(np.r_[1,-th[1:-1]]); 
    for z in sorted(r_,key=lambda z:-abs(z)):
        if np.angle(z)>=0: print('   pole |r| %.4f at %.2f cpy'%(abs(z),np.angle(z)/(2*np.pi)*12))
    # which frequencies make up sigma_b^2
    for mod in ('AR15+white','plateau'):
        th,_=par(y,mod); s=np.zeros(len(FK)); s[1:]=spec(mod,th,FK[1:]); c=np.cumsum(MULT*s*WK); c/=c[-1]
        print('  ',mod,'sigma^2 share below f cpy:',{q:round(float(c[np.searchsorted(FK*12,q)]),2) for q in (0.02,0.04,0.1,0.2,0.5)})
print('== plateau/GGM L80 by start year (same search)')
for y in range(1982,1995):
    f,P,N=pgram(col,f'{y}-01-01'); out=[y,N]
    for mod in ('plateau','GGM'): out.append(round(lim(mod,smooth(mod,f,P)),4))
    print(*out)
print('== Table 2: window, months, corner period (yr), limit (ms/yr)')
col='LOD_residual_AOH_ms'
for a,b in ((1982,2025),(1984,2025),(1990,2025),(1982,2017),(1984,2019),(1986,2021),(1988,2023)):
    f,P,N=pgram(col,f'{a}-01-01',f'{b}-12-01'); th=smooth('plateau',f,P)
    print(f'{a}-{b},{N},{1/(np.exp(th[1])*12):.1f},{lim("plateau",th):.3f}')
print('== residual variability')
for col,name,a in (('LOD_residual_ms','AAM','1976-01-01'),('LOD_residual_AOH_ms','AOH','1982-01-01')):
    x=d.loc[a:,col].dropna(); tt=td(x.index)
    A=np.column_stack([np.ones_like(tt)]+harm(tt,6)); r=pd.Series(x.values-A@np.linalg.lstsq(A,x.values,rcond=None)[0],index=x.index)
    s=r.rolling(13,center=True).mean().dropna()
    print(name,'13-month mean: std by period')
    for lo,hi in ((a[:4],'1989'),('1990','1999'),('2000','2009'),('2010','2017'),('2018','2025')):
        print('  ',lo,hi,round(float(s.loc[lo:hi].std()),3),'mean',round(float(s.loc[lo:hi].mean()),3), 'rms of month-to-month',round(float(r.loc[lo:hi].diff().std()),3))
    sl=lambda y:np.polyfit(td(r.loc[str(y):str(y+5)].index),r.loc[str(y):str(y+5)],1)[0]
    print('   6-yr trends',{y:round(float(sl(y)),3) for y in range(int(a[:4]),2021,6)})
