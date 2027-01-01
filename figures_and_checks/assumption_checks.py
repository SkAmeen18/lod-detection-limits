"""Section 4.7: checks of the main assumptions, made after comments on a draft.
Takes two to three minutes on two cores. Exploratory."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diag import *
from multiprocessing import Pool
col='LOD_residual_AOH_ms'; d['AO']=d.LOD_residual_AOH_ms+d.LOD_HAM_ms
LF=.95/12
def sim(s,N,rng):  # series of N months with two-sided density s on FK
    z=(rng.normal(size=len(FK))+1j*rng.normal(size=len(FK)))*np.sqrt(L*s/2); z[0]=0; return np.fft.irfft(z,n=L)[:N]
def one(a):
    y,mod,seed=a; rng=np.random.default_rng([9,y,seed]); th,_=par(y,mod); s=np.zeros(len(FK)); s[1:]=spec(mod,th,FK[1:])
    ix=d.loc[f'{y}-01-01':].index; N=len(ix); x=sim(s,N,rng); tt=td(ix); A=np.column_stack([np.ones(N)]+harm(tt,6)); r=x-A@np.linalg.lstsq(A,x,rcond=None)[0]
    h=np.hanning(N); P=(np.abs(np.fft.rfft((r-r.mean())*h))**2/np.sum(h**2))[1:-1]; f=np.fft.rfftfreq(N)[1:-1]; k=np.all([np.abs(f*12-j)>.1+1e-9 for j in range(1,7)],axis=0)
    w_=np.zeros(N); w_[mn(idx)-mn(ix)[0]]=w
    return y,mod,w_@x,lim(mod,smooth(mod,f[k],P[k],n=8,seed=seed))/2.8
def ksj(a):
    y,mod,seed=a; rng=np.random.default_rng([11,y,seed]); th,_=par(y,mod); s=np.zeros(len(FK)); s[1:]=spec(mod,th,FK[1:])
    ix=d.loc[f'{y}-01-01':].index; N=len(ix); x=sim(s,N,rng); tt=td(ix); A=np.column_stack([np.ones(N)]+harm(tt,6)); r=x-A@np.linalg.lstsq(A,x,rcond=None)[0]
    h=np.hanning(N); P=(np.abs(np.fft.rfft((r-r.mean())*h))**2/np.sum(h**2))[1:-1]; f=np.fft.rfftfreq(N)[1:-1]; k=np.all([np.abs(f*12-j)>.1+1e-9 for j in range(1,7)],axis=0)
    u=smooth(mod,f[k],P[k],n=6,seed=seed); return y,mod,stats.kstest(P[k]/spec(mod,u,f[k]),'expon').pvalue
if __name__=='__main__':
    print('== 1b BIC vs AIC, pi limit, bands'); 
    for ser in ('AOH','AAM'):
      for y in sorted(m[m.series==ser].start.unique()):
        for v in ('bands','nobands'):
            g=m[(m.limit=='pi')&(m.variant==v)&(m.series==ser)&(m.start==y)&(m.adequate==True)&(m.stable==True)].copy()
            f,P,N=pgram({'AOH':col,'AAM':'LOD_residual_ms'}[ser],f'{y}-01-01',bands=v=='bands'); n=len(f)
            g['k']=[len(str(p).split()) for p in g.params]; g['BIC']=g.AIC-2*g.k+np.log(n)*g.k; g['dB']=g.BIC-g.BIC.min(); g=g.sort_values('BIC')
            print(ser,y,v,'nbins',n,[(a,round(b,3),round(c,1)) for a,b,c in zip(g.model,g.limit80,g.dB) if c<=10])
    print('== 1a low-frequency-only fits (<0.95 cpy)')
    for c in (col,'AO','LOD_residual_ms'):
        for y in (1982,1984,1990):
            f,P,N=pgram(c,f'{y}-01-01'); k=f<LF
            print(c[:20],y,'bins',k.sum(),{mo:(round(lim(mo,smooth(mo,f[k],P[k])),4),round(lim(mo,smooth(mo,f,P)),4)) for mo in ('plateau','GGM')},'(LF-only, full band)')
    b=pd.read_csv(ROOT+'/results/bootstrap_33_fits.csv'); b['rlo']=b.limit80**2/b.hi; b['bc']=b.limit80**2/b.med
    print('== 4 bias-adjusted: lowest log-pivot lower bound',b.rlo.min(),b.loc[b.rlo.idxmin(),['variant','series','start','model']].tolist()); print(' pivot lo below .0133:',(b.rlo<.0133).sum(),' below .0113',(b.rlo<.0113).sum(),' bias-corrected limit range best AOH bands',b[(b.series=='AOH')&(b.variant=='bands')&~b.model.isin(['GGM','plateau'])].bc.agg(['min','max']).round(3).tolist())
    print('== 5 test with estimated spectrum')
    with Pool(2) as p: R=pd.DataFrame(p.map(one,[(y,mo,s) for y in (1984,1990) for mo in ('plateau','GGM') for s in range(600)],chunksize=20),columns=['y','m','b','se'])
    for (y,mo),g in R.groupby(['y','m']):
        true=lim(mo,par(y,mo)[0])/2.8; t=(g.b/g.se).abs(); c=np.percentile(t,95)
        ds=np.linspace(1,12,221)*true; pw=[np.mean(np.abs(g.b+q)/g.se>c) for q in ds]; L5=ds[np.argmax(np.array(pw)>=.8)]
        print(y,mo,'sd(b)/true %.2f'%(g.b.std()/true),'reject at 1.96: %.3f'%np.mean(t>1.96),'critical t for 5%%: %.2f'%c,'L80 size-corrected %.3f vs %.3f'%(L5,2.8*true),'median se/true %.2f'%(g.se.median()/true))
    print('== taper: thinned bins, and size of the KS test')
    for y in (1982,1984,1990):
        f,P,N=pgram(col,f'{y}-01-01')
        for mo in ('plateau','GGM'):
            print(y,mo,'all bins %.4f'%lim(mo,smooth(mo,f,P)),'every 2nd',[round(lim(mo,smooth(mo,f[i::2],P[i::2])),4) for i in (0,1)],'every 3rd',[round(lim(mo,smooth(mo,f[i::3],P[i::3])),4) for i in (0,1,2)])
    with Pool(2) as p: R=pd.DataFrame(p.map(ksj,[(y,mo,s) for y in (1984,1990) for mo in ('plateau','GGM') for s in range(400)],chunksize=20),columns=['y','m','p'])
    print('KS p<0.05 when the model is true:',R.groupby(['y','m']).p.apply(lambda q:round((q<.05).mean(),3)).to_dict(),'5th percentile of p',R.groupby(['y','m']).p.quantile(.05).round(3).to_dict())
    g=m[(m.limit=='pi')&(m.adequate==True)&(m.stable==True)]; print('adequate fits',len(g),'KS p quantiles',g.KS_p.quantile([0,.1,.25]).round(3).tolist())
    b=m[(m.limit=='pi')&(m.dAIC<=10)&(m.adequate==True)&(m.stable==True)]; print('best-supported KS min',b.KS_p.min().round(3),len(b))
    g=m[(m.adequate==True)&(m.stable==True)]
    for th in (.05,.15):
        c=g[g.KS_p>th]; e=c[(c.limit=='pi')&(c.dAIC<=10)&(c.series=='AOH')&(c.variant=='bands')]
        print('KS threshold',th,'accepted fits',len(c),'smallest limit %.4f'%c.limit80.min(),'best AOH, bands excluded',len(e),'%.3f-%.3f'%(e.limit80.min(),e.limit80.max()))
