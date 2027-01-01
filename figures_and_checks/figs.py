import sys; import os; HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); os.chdir(HERE); os.makedirs('figs',exist_ok=True)
from diag import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
BL,OR,AQ='#257de0','#f47230','#00b894'; INK='#222222'; GR='#8a8a8a'
plt.rcParams.update({'font.family':'Carlito','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':GR,
 'axes.linewidth':.8,'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'legend.frameon':False,'savefig.dpi':300,'mathtext.fontset':'dejavusans'})
# Fig 1: residuals
fig,ax=plt.subplots(2,1,figsize=(6.5,4.2),sharex=True)
ice=d.loc['2002-04-01':,'LOD_cryo_ms'].dropna()
for a,(col,title,start,marks) in zip(ax,(('LOD_residual_ms','(a) AAM residual',  '1976-01-01',(1976,1984,1990)),('LOD_residual_AOH_ms','(b) AOH residual','1982-01-01',(1982,1984,1990)))):
    x=d.loc[start:,col].dropna(); tt=td(x.index)
    A=np.column_stack([np.ones_like(tt)]+harm(tt,6)); r=x.values-A@np.linalg.lstsq(A,x.values,rcond=None)[0]
    a.axvspan(2002.25,2026,color='#000000',alpha=.05,lw=0)
    a.plot(tt,r,color='#b5b5b5',lw=.6,label='monthly')
    a.plot(tt,pd.Series(r).rolling(13,center=True).mean(),color=BL,lw=1.6,label='13-month mean')
    ti=td(ice.index); b=np.linalg.lstsq(X,ice.values,rcond=None)[0][1]
    mid=np.nanmean(r[tt>=2002.25]); a.plot([ti[0],ti[-1]],[mid+b*(ti[0]-ti.mean()),mid+b*(ti[-1]-ti.mean())],color=INK,lw=1.6,ls='--',label='predicted ice-sheet trend')
    for y in marks: a.axvline(y,color=GR,lw=.7,ls=':')
    a.set_title(title,loc='left',fontsize=10); a.set_ylabel('ms')
ax[0].legend(ncol=3,fontsize=9,loc='lower left'); ax[1].set_xlim(1975,2027)
fig.tight_layout(); fig.savefig('figs/fig1.png'); plt.close(fig)
# Fig 2: limits with bootstrap intervals, all 33 fits
b=pd.read_csv(ROOT+'/results/bootstrap_33_fits.csv'); assert len(b)==33
fig,ax=plt.subplots(2,2,figsize=(6.5,5.0),sharey=True,gridspec_kw=dict(width_ratios=[1.6,1]))
n=0
for a,(var,ser,title) in zip(ax.flat,(('bands','AOH','(a) AOH, seasonal bands excluded'),('bands','AAM','(b) AAM, bands excluded'),('nobands','AOH','(c) AOH, seasonal bands kept'),('nobands','AAM','(d) AAM, bands kept'))):
    g=b[(b.variant==var)&(b.series==ser)].copy(); g['sm']=g.model.isin(['GGM','plateau']); g=g.sort_values(['start','sm','model'])
    x=0; last=None; tick={}
    for r in g.itertuples():
        if last is not None and r.start!=last: x+=1.3
        last=r.start; col=BL if not r.sm else OR; mk='o' if not r.sm else 's'; face=col if r.adequate else 'white'
        a.errorbar(x,r.limit80,yerr=[[r.limit80-r.lo],[r.hi-r.limit80]],fmt=mk,ms=5,color=col,mfc=face,elinewidth=1.1,capsize=2)
        tick.setdefault(r.start,[]).append(x); x+=1; n+=1
    a.set_yscale('log'); a.set_ylim(.006,.7)
    a.set_yticks([.01,.03,.1,.3]); a.set_yticklabels(['0.01','0.03','0.1','0.3']); a.minorticks_off()
    a.set_xticks([np.mean(v) for v in tick.values()]); a.set_xticklabels([str(k) for k in tick]); a.set_xlim(-1,max(x,3 if ser=='AAM' else x)-.2)
    a.axhline(.0085,color=INK,ls='--',lw=1); a.axhline(.0113,color=INK,ls=':',lw=1); a.yaxis.grid(True,color='#e6e6e6',lw=.6); a.set_axisbelow(True)
    a.set_title(title,loc='left',fontsize=10)
assert n==33
for a in ax[:,0]: a.set_ylabel(r'$L_{80}$ (ms/yr)')
for a in ax[1]: a.set_xlabel('first year of noise fit')
h=[Line2D([],[],marker='o',ls='',color=BL,label='AR + white'),Line2D([],[],marker='s',ls='',color=OR,label='plateau or GGM'),
   Line2D([],[],marker='s',ls='',color=OR,mfc='white',label='fails adequacy'),Line2D([],[],color=INK,ls='--',label='ice trend 0.0085'),Line2D([],[],color=INK,ls=':',label='rigid Earth 0.0113')]
fig.legend(handles=h,ncol=5,loc='lower center',fontsize=8.5,handletextpad=.4,columnspacing=1.0)
fig.tight_layout(rect=(0,.05,1,1)); fig.savefig('figs/fig2.png'); plt.close(fig)
# Fig 3: spectra and where AR15 gains
fig,ax=plt.subplots(2,2,figsize=(6.5,4.8),sharex=True,gridspec_kw=dict(height_ratios=[1.6,1]))
for j,y in enumerate((1984,1990)):
    col='LOD_residual_AOH_ms'; f,P,N=pgram(col,f'{y}-01-01'); fa,Pa,_=pgram(col,f'{y}-01-01',bands=False); cpy=f*12
    a=ax[0,j]; a.loglog(fa*12,Pa,color='#c4c4c4',lw=.6,label='periodogram')
    ff=np.geomspace(fa[0],.5,3000)
    for mod,c,ls,lab in (('AR15+white',BL,'-','AR(15) + white'),('GGM',OR,'--','GGM + white'),('plateau',AQ,':','plateau + white')):
        th,_=par(y,mod); a.loglog(ff*12,spec(mod,th,ff),color=c,lw=1.5,ls=ls,label=lab)
    a.set_title(f'({"ab"[j]}) AOH residual from {y}',loc='left',fontsize=10)
    tha,_=par(y,'AR15+white'); thg,_=par(y,'GGM'); sa=spec('AR15+white',tha,f); sg=spec('GGM',thg,f)
    c=np.cumsum(2*((np.log(sg)+P/sg)-(np.log(sa)+P/sa)))
    b_=ax[1,j]; b_.semilogx(cpy,c,color=BL,lw=1.5); b_.axhline(0,color=GR,lw=.7); b_.set_ylim(-10,95)
    b_.set_title(f'({"cd"[j]}) cumulative gain of AR(15) over GGM',loc='left',fontsize=10); b_.set_xlabel('frequency (cycles per year)')
    for z in (a,b_): z.axvspan(1,6,color='#000000',alpha=.05,lw=0); z.set_xlim(fa[0]*12,6)
    b_.set_xticks([.03,.1,.3,1,3,6]); b_.set_xticklabels(['0.03','0.1','0.3','1','3','6']); b_.minorticks_off()
ax[0,1].sharey(ax[0,0]); ax[0,0].set_ylim(1e-7,60); ax[0,0].set_ylabel('spectral density (ms²)'); ax[1,0].set_ylabel(r'$2\,\Delta \ln L$')
ax[0,0].legend(fontsize=8.5,loc='lower left')
fig.tight_layout(); fig.savefig('figs/fig3.png'); plt.close(fig)
