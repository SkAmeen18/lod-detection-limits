"""Numbers on the 33 bootstrap fits quoted in the manuscript. Run merge_bootstrap.py first.
usage: python -I summary_33.py"""
import os, numpy as np, pandas as pd
here = os.path.dirname(os.path.abspath(__file__)); p = lambda n: os.path.join(here, n)
K=['variant','series','start','model']
t=pd.read_csv(p('bootstrap_33_fits.csv'))
new=pd.concat([pd.read_csv(p('progress_new0.csv')),pd.read_csv(p('progress_new1.csv'))])
old=pd.read_csv(p('first_run_replicates.csv'))
r=pd.concat([new.merge(t[t.source=='new run'][K]),old.merge(t[t.source=='first run'][K])]).drop_duplicates(K+['rep'])
assert len(r)==6600, len(r)
# independent recomputation of percentiles
q=r.groupby(K).limit.quantile([.025,.5,.975]).unstack().reset_index()
m=t.merge(q,on=K); print('max pct diff',np.abs(m[['lo','med','hi']].values-m[[.025,.5,.975]].values).max())
for x in (.0085,.0113,.0133,.016): 
    s=r[r.limit<x]; print('reps below',x,len(s),'; fits with lo below:',int((t.lo<x).sum()))
print(r[r.limit<.0113].sort_values('limit')[K+['rep','limit']].to_string(index=False))
t['smooth']=t.model.isin(['GGM','plateau']); t['best']=~t.smooth
print('n best',t.best.sum(),'n smooth',t.smooth.sum())
for n,s in (('best',t[t.best]),('smooth',t[t.smooth]),('all',t)):
    for c,v in (('lo/fit',s.lo/s.limit80),('hi/fit',s.hi/s.limit80),('med/fit',s.med/s.limit80),('hi/lo',s.hi/s.lo)):
        print(n,c,round(v.min(),3),round(v.median(),3),round(v.max(),3))
    print(n,'lo',s.lo.min().round(4),s.lo.max().round(4),'hi',s.hi.min().round(4),s.hi.max().round(4))
b=t[t.best]
for (s,v),g in b.groupby(['series','variant']):
    print(s,v,len(g),'max lo',g.lo.max().round(4),'min hi',g.hi.min().round(4),'all overlap',g.lo.max()<g.hi.min())
    print(g.groupby('start')[['lo','med','hi','limit80']].agg(['min','max']).round(3).to_string())
r['imp']=(r.fun_4-r.fun)>.25
a=r.groupby(K).agg(imp=('imp','mean'),lo4=('limit_4',lambda z:z.quantile(.025)),hi4=('limit_4',lambda z:z.quantile(.975)),med4=('limit_4','median')).reset_index().merge(t)
s=a[a.best]
print('share improved best',s.imp.min(),s.imp.max(),r.merge(s[K]).imp.mean(),'smooth',a[a.smooth].imp.max())
for c,o in (('lo4','lo'),('hi4','hi'),('med4','med')):
    d=(a[o]/a[c]-1); print(c,'rel change 30 vs 4: min',d.min().round(3),'max',d.max().round(3),'abs>10%',int((d.abs()>.1).sum()))
rng=np.random.default_rng(1)
f=t.loc[t.lo.idxmin()]; print('lowest',f.to_dict())
x=r.merge(pd.DataFrame([f[K]])).limit.values
bs=np.quantile(rng.choice(x,(100000,len(x))),.025,axis=1)
print('MC of lowest lo: 5-95%',np.quantile(bs,[.05,.95]).round(4),'P<0.0113',(bs<.0113).mean(),'P<.0085',(bs<.0085).mean(), 'min5',np.sort(x)[:8].round(4))
