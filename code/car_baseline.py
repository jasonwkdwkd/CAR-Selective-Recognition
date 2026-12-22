import numpy as np,pandas as pd,itertools
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score,brier_score_loss
from scipy.stats import ks_2samp,binom
from pathlib import Path
d=pd.read_csv('results/cell_features.csv.gz'); f=['CD79A','MS4A1','CD19','CD3D','CD3E','CD8A','NKG7','LYZ']; ids=sorted(d.donor.unique()); p=[]; shift=[]; policy=[]
for held in ids:
 rest=d[d.donor!=held]; cd=sorted(rest.donor.unique())[0]; tr=rest[rest.donor!=cd]; ca=rest[rest.donor==cd];te=d[d.donor==held]
 for name,model,cols in [('single',LogisticRegression(max_iter=500),['CD79A']),('logistic',LogisticRegression(max_iter=500),f),('RF',RandomForestClassifier(n_estimators=40,max_depth=8,random_state=42,n_jobs=1),f)]:
  model.fit(tr[cols],tr.label); ref=model.predict_proba(ca[cols])[:,1][ca.label==0]; pred=model.predict_proba(te[cols])[:,1]; neg=pred[te.label==0];pos=pred[te.label==1]; t=np.quantile(ref,.95,method='higher')
  p.append([held,name,roc_auc_score(te.label,pred),brier_score_loss(te.label,pred),(neg>t).mean(),(pos>t).mean()])
  if name=='logistic':
   for radius in [0,.01,.02,.04,.05]:
    a=.05-radius;k=int(binom.ppf(.95,len(ref),1-a))+1 if a>0 else len(ref)+1;t=np.sort(ref)[k-1] if k<=len(ref) else np.inf
    policy.append([held,radius,(neg>t).mean(),(pos>t).mean(),np.isinf(t)])
for a,b in itertools.combinations(ids,2):
 tr=d[~d.donor.isin([a,b])];m=LogisticRegression(max_iter=500).fit(tr[f],tr.label);s=[]
 for held in [a,b]:
  te=d[(d.donor==held)&(d.label==0)];s.append(m.predict_proba(te[f])[:,1])
 row=[a,b,ks_2samp(*s).statistic]
 for n in [10,20,50]:
  h=[np.histogram(z,bins=np.linspace(0,1,n+1))[0]/len(z) for z in s];row.append(abs(h[0]-h[1]).sum()/2)
 shift.append(row)
p=pd.DataFrame(p,columns=['donor','model','auc','brier','fpr','tpr']);p.to_csv('results/car_baseline_rerun.csv',index=False);print(p.groupby('model')[['auc','brier','fpr','tpr']].mean()); print(p.assign(violation=p.fpr>.05).groupby('model').violation.sum())
s=pd.DataFrame(shift,columns=['a','b','KS','TV10','TV20','TV50']);s.to_csv('results/car_pairwise_rerun.csv',index=False);print(s.describe())
q=pd.DataFrame(policy,columns=['donor','radius','fpr','tpr','abstain']);q.to_csv('results/car_policy_rerun.csv',index=False);print(q.groupby('radius')[['fpr','tpr','abstain']].mean())
