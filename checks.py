import json,itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
r=Path('results')
out=Path('checks')
out.mkdir(exist_ok=True)
def get(name):
 return pd.read_csv(r/(name+'.csv'),float_precision='round_trip')
raw=get('car_raw_accounting')
sp=get('splits')
base=get('car_baseline_rerun')
pair=get('car_pairwise_rerun')
rad=json.loads((r/'shift_radius.json').read_text())
d=pd.read_csv(r/'cell_features.csv.gz')
cols=[c for c in d.columns if c not in ('label','donor')]
ids=sorted(d.donor.unique())
G='car_raw_accounting.csv';B='car_baseline_rerun.csv';P='car_policy_rerun.csv';S='splits.csv';T='car_pairwise_rerun.csv';C='shift_aware_results.csv';R='shift_radius.json';U='radius_check.csv';L='summary.csv';V='verification.json';F='cell_features.csv.gz';Q='quantile_check.csv';O='influence_check.csv'
n=len(ids); N=int(raw.matched.sum()); assert N==len(d) and d.label.sum()==raw.BCR.sum()
assert n==7 and sp.groupby(['donor','method']).size().nunique()==1
per=sp.groupby(['donor','method']).size().iloc[0]
assert len(sp)==n*per*3 and not sp.duplicated(['donor','seed','method']).any()
rule=['fixed','adaptive','tolerance95']
sp['above']=sp.fpr>.05
g=sp.groupby('method')[['above','fpr','tpr']].mean().loc[rule]
counts=sp.groupby('method').above.sum().loc[rule]
sd=sp.groupby(['method','donor'])[['above','fpr','tpr']].mean()
by=sp.groupby(['donor','method']).above.sum().unstack()
influence=(sd.loc['fixed']-sd.loc['tolerance95'])*100
om=pd.DataFrame([influence.drop(index=h).mean() for h in ids],index=ids)
om.index.name='omitted';om.to_csv(out/O)
bm=base.groupby('model')[['auc','brier','fpr','tpr']].mean()
# Independently refit five-donor models for the reported 90/95/99% sweep.
# Recreate six-donor negative score CDFs separately for the simultaneous stress test.
sensitivity=[];negscore={}
for held in ids:
 rest=d[d.donor!=held];cd=sorted(rest.donor.unique())[0]
 train=rest[rest.donor!=cd];cal=rest[(rest.donor==cd)&(rest.label==0)];te=d[d.donor==held]
 assert set(train.donor).isdisjoint({cd,held}) and cd!=held
 m=LogisticRegression(max_iter=500).fit(train[cols],train.label)
 ref=m.predict_proba(cal[cols])[:,1]
 sc=m.predict_proba(te[cols])[:,1]
 y=te.label.to_numpy()
 for q in [.9,.95,.99]:
  tau=np.quantile(ref,q,method='higher');fp=(sc[y==0]>tau).sum();tp=(sc[y==1]>tau).sum()
  sensitivity.append(dict(donor=held,cal=cd,q=q,threshold=tau,fp=fp,n0=int((y==0).sum()),tp=tp,n1=int((y==1).sum()),fpr=fp/(y==0).sum(),tpr=tp/(y==1).sum()))
 model=LogisticRegression(max_iter=2000).fit(rest[cols],rest.label)
 negscore[held]=model.predict_proba(te.loc[te.label==0,cols])[:,1]
qrows=pd.DataFrame(sensitivity);qrows.to_csv(out/Q,index=False)
se=qrows.groupby('q')[['fpr','tpr']].mean()
assert np.allclose(se.loc[.95],bm.loc['logistic',['fpr','tpr']],atol=1e-15,rtol=0)
pairs=[]
for i,j in itertools.combinations(ids,2):
 u,v=negscore[i],negscore[j]
 ks=ks_2samp(u,v).statistic
 m0,n0=len(u),len(v);beta=.05
 b1=ks+np.sqrt(np.log(2/beta)*(m0+n0)/(2*m0*n0))
 b2=ks+np.sqrt(np.log(4*len(pair)/beta)/(2*m0))+np.sqrt(np.log(4*len(pair)/beta)/(2*n0))
 pairs.append([i,j,ks,b1,b2])
dd=pd.DataFrame(pairs,columns=['a','b','ks','script_radius','adjusted_radius'])
dd.to_csv(out/U,index=False)
assert np.isclose(dd.ks.max(),rad['r_hat'],atol=1e-14,rtol=0)
assert np.isclose(dd.script_radius.max(),rad['r_upper'],atol=1e-14,rtol=0)
up=dd.adjusted_radius.max()
print(counts,g,up)
