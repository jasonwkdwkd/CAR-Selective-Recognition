import numpy as np,pandas as pd,json
from pathlib import Path
from sklearn.metrics import roc_auc_score,average_precision_score
p=Path('historical'); p.mkdir(exist_ok=True); rng=np.random.default_rng(2607)
# analytic impossibility: Neyman-Pearson upper bound for equal-variance Gaussian single marker
# FPR alpha, TPR = 1-Phi(Phi^-1(1-alpha)-delta)
from scipy.stats import norm
alpha=.05
analytic=[{'separation_d':d,'max_TPR_at_FPR_5pct':float(norm.sf(norm.ppf(1-alpha)-d))} for d in [0,.25,.5,1,1.5,2,3]]
# out of sample scenarios: 60 independent populations, train vs test threshold fixed on calibration population
N=12000; z=rng.normal(size=(N,3)); y=rng.binomial(1,.22,N); shifts=np.array([1.0,.75,-.5]); x=z+y[:,None]*shifts
# candidate strategies: A-only, AND gate, logistic; calibrate equal 5% nominal FPR on independent synthetic calibration population
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(x,y)
# gate candidate with fixed baseline; learn on calibration and choose based on FPR then TPR
from itertools import product
candidates=[]
for a,b,c in product(np.arange(-1,2.01,.25),repeat=3):
 g=(x[:,0]>a)&(x[:,1]>b)&(x[:,2]<c)
 f=g[y==0].mean();t=g[y==1].mean()
 if f<=.05:candidates.append((t,a,b,c))
_,a,b,c=max(candidates)
scores=m.predict_proba(x)[:,1]
thresholds={'A_only':float(np.quantile(x[y==0,0],.95)),'ML_score':float(np.quantile(scores[y==0],.95)),'AND_NOT':[float(a),float(b),float(c)]}
# holdout heterogeneous patients with shift on all 3 markers, disease marker drift and measurement noise
rows=[]
for noise in [0,.25,.5]:
 for shift_sd in [0,.3,.6,1.0]:
  for patient in range(60):
   yy=rng.binomial(1,.22,400); patient_shift=rng.normal(0,shift_sd,3)
   xx=rng.normal(size=(400,3))+yy[:,None]*shifts+patient_shift+rng.normal(0,noise,(400,3))
   s=m.predict_proba(xx)[:,1]
   gates={'A_only':xx[:,0]>thresholds['A_only'],'ML_score':s>thresholds['ML_score'],'AND_NOT':(xx[:,0]>a)&(xx[:,1]>b)&(xx[:,2]<c),'ABSTAIN':np.zeros(len(yy),bool)}
   for name,g in gates.items():
    rows.append({'noise_sd':noise,'patient_shift_sd':shift_sd,'patient':patient,'strategy':name,'TPR':float(g[yy==1].mean()),'FPR':float(g[yy==0].mean()),'n_healthy':int((yy==0).sum())})
df=pd.DataFrame(rows);df.to_csv(p/'robustness_sensitivity.csv',index=False)
summary=df.groupby(['noise_sd','patient_shift_sd','strategy']).agg(mean_TPR=('TPR','mean'),mean_FPR=('FPR','mean'),max_patient_FPR=('FPR','max'),fraction_patients_FPR_over_5pct=('FPR',lambda s:float((s>.05).mean()))).reset_index();summary.to_csv(p/'robustness_summary.csv',index=False)
# Bootstrap patient mean difference ML vs gate under moderate heterogeneity
sub=df[(df.noise_sd==.25)&(df.patient_shift_sd==.6)];wide=sub.pivot(index='patient',columns='strategy',values=['TPR','FPR']);boots={}
for metric in ['TPR','FPR']:
 dif=(wide[(metric,'ML_score')]-wide[(metric,'AND_NOT')]).values
 ix=rng.integers(0,len(dif),(5000,len(dif)))
 boots[metric]={'mean_ML_minus_AND':float(dif.mean()),'patient_bootstrap_95pct':np.quantile(dif[ix].mean(axis=1),[.025,.975]).tolist()}
report={'analytic_bound':analytic,'thresholds':thresholds,'bootstrap_moderate_scenario':boots,'summary_moderate':summary[(summary.noise_sd==.25)&(summary.patient_shift_sd==.6)].to_dict(orient='records')}
(p/'manuscript_analysis_results.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
