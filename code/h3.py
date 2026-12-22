import numpy as np,pandas as pd
from scipy.stats import binom
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from pathlib import Path
p=Path('results'); d=pd.read_csv(Path('results/cell_features.csv.gz')); f=['CD79A','MS4A1','CD19','CD3D','CD3E','CD8A','NKG7','LYZ']; rows=[]
for donor in sorted(d.donor.unique()):
 te=d[d.donor==donor]; rest=d[d.donor!=donor]; cd=sorted(rest.donor.unique())[0]; ca=rest[rest.donor==cd]; tr=rest[rest.donor!=cd]; m=LogisticRegression(max_iter=500).fit(tr[f],tr.label); pc=m.predict_proba(ca[f])[:,1]; pt=m.predict_proba(te[f])[:,1]; yy=te.label.to_numpy(); neg=np.flatnonzero(yy==0); pos=np.flatnonzero(yy==1); fixed=np.quantile(pc[ca.label==0],.95,method='higher');
 for seed in range(100):
  rng=np.random.default_rng(seed); perm=rng.permutation(neg); n=min(500,len(neg)//2); ref=perm[:n]; test=perm[n:]; s=np.sort(pt[ref]); k=int(binom.ppf(.95,n,.95))+1; robust=s[k-1] if k<=n else np.inf
  for name,t in [('fixed',fixed),('adaptive',np.quantile(s,.95,method='higher')),('tolerance95',robust)]:
   rows.append([donor,seed,name,n,len(test),len(pos),t,(pt[test]>t).mean(),(pt[pos]>t).mean(),roc_auc_score(yy[np.r_[test,pos]],pt[np.r_[test,pos]])])
a=pd.DataFrame(rows,columns=['donor','seed','method','reference_n','negative_test_n','positive_test_n','threshold','fpr','tpr','auc']); a.to_csv(p/'splits.csv',index=False); a['violation']=a.fpr>.05; b=a.groupby(['donor','method'])[['fpr','tpr','auc','violation']].mean().reset_index(); b.to_csv(p/'donors.csv',index=False); print(b.groupby('method')[['fpr','tpr','auc','violation']].mean()); print(b.to_string(index=False))
