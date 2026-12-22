"""Locked reconstruction of legacy synthetic benchmark, not historical source."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np, pandas as pd, math, json, sys, scipy, sklearn
from sklearn.linear_model import LogisticRegression
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
rng=np.random.default_rng(20261207);off=np.array([1.1,-.9,.7])
def sample(n,shift,noise):
 b=rng.normal(0,shift,(n,1,1));y=rng.binomial(1,.22,(n,400));x=y[:,:,None]*off+b+rng.normal(size=(n,400,3))+rng.normal(0,noise,(n,400,3));return x,y,b
x,y,b=sample(30,0,0)
model=LogisticRegression().fit(x.reshape(-1,3),y.ravel())
sc=model.decision_function(x.reshape(-1,3)).reshape(y.shape);t=np.quantile(sc[y==0],.95);tm=np.quantile(x[:,:,0][y==0],.95)
summary=[];patient=[];checks=0
for noise in (0,.25,.5):
 for shift in (0,.3,.6,1):
  x,y,b=sample(60,shift,noise);sc=model.decision_function(x.reshape(-1,3)).reshape(y.shape)
  for rule in ('single','fixed',100,200,500):
   if rule=='single':th=np.repeat(tm,60);pred=x[:,:,0]>th[:,None]
   elif rule=='fixed':th=np.repeat(t,60);pred=sc>th[:,None]
   else:
    ref=b+rng.normal(size=(60,rule,3))+rng.normal(0,noise,(60,rule,3))
    rs=model.decision_function(ref.reshape(-1,3)).reshape(60,rule);k=math.floor((rule+1)*.05);th=np.sort(rs,axis=1)[:,-k]
    assert np.allclose(th,np.partition(rs,rule-k,axis=1)[:,rule-k],atol=0,rtol=0)
    pred=sc>th[:,None]
   f=(pred&(y==0)).sum(1)/(y==0).sum(1);tp=(pred&(y==1)).sum(1)/(y==1).sum(1)
   for i in range(60):
    # independent count-based crosscheck, no vectorized selection mask
    neg=[j for j in range(400) if y[i,j]==0];pos=[j for j in range(400) if y[i,j]==1]
    score=x[i,:,0] if rule=='single' else sc[i]
    fp=sum(float(score[j])>float(th[i]) for j in neg);hit=sum(float(score[j])>float(th[i]) for j in pos)
    assert fp/len(neg)==f[i] and hit/len(pos)==tp[i]
    checks+=2;patient.append([noise,shift,str(rule),i,len(neg),len(pos),fp,hit,th[i],f[i],tp[i]])
   summary.append([noise,shift,str(rule),100*f.mean(),100*f.max(),100*tp.mean(),100*(f>.05).mean()])
df=pd.DataFrame(summary,columns=['noise','shift','rule','mean_fpr','max_fpr','mean_tpr','cap_exceedance'])
df.to_csv(out/'summary.csv',index=False)
p=pd.DataFrame(patient,columns=['noise','shift','rule','patient','negative_n','positive_n','false_positive','true_positive','threshold','fpr','tpr']);p.to_csv(out/'patient_counts.csv',index=False)
check=p.groupby(['noise','shift','rule'],sort=False).agg(mean_fpr=('fpr','mean'),max_fpr=('fpr','max'),mean_tpr=('tpr','mean'),cap_exceedance=('fpr',lambda a:(a>.05).mean())).reset_index()
m=df.merge(check,on=['noise','shift','rule'],suffixes=('_a','_b'))
errors={c:float(np.max(abs(m[c+'_a']-100*m[c+'_b']))) for c in ['mean_fpr','max_fpr','mean_tpr','cap_exceedance']}
assert max(errors.values())<1e-12
# plot every scenario, all five rules; no selected scenarios
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black'})
fig,axes=plt.subplots(3,3,figsize=(10,8),sharex=True)
colors={'single':'#a05195','fixed':'#d95f02','100':'#1b9e77','200':'#377eb8','500':'#153b60'}
labels={'single':'Single marker','fixed':'Fixed logistic','100':'Reference 100','200':'Reference 200','500':'Reference 500'}
for j,n in enumerate([0,.25,.5]):
 for i,(metric,ylabel) in enumerate([('mean_fpr','Mean FPR (%)'),('max_fpr','Maximum FPR (%)'),('mean_tpr','Mean TPR (%)')]):
  ax=axes[i,j]
  for r in colors:
   s=df[(df.noise==n)&(df.rule==r)];ax.plot(s['shift'],s[metric],marker='o',ms=3,lw=1.4,color=colors[r],label=labels[r])
  if i<2:ax.axhline(5,color='black',lw=.8,ls='--')
  ax.text(.02,.98,chr(65+i*3+j),transform=ax.transAxes,va='top',fontweight='bold')
  if i==0:ax.set_title(f'Noise SD {n:.2f}')
  if j==0:ax.set_ylabel(ylabel)
  if i==2:ax.set_xlabel('Patient shift SD')
  ax.set_xticks([0,.3,.6,1]);ax.grid(alpha=.17)
handles,lab=axes[0,0].get_legend_handles_labels();fig.legend(handles,lab,loc='lower center',ncol=5,frameon=False)
fig.tight_layout(rect=(0,.045,1,1));fig.savefig(out/'Figure13_Extended_Recalibration.png',dpi=300);fig.savefig(out/'Figure13_Extended_Recalibration.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'});plt.close(fig)
v={'seed':20261207,'patient_rate_crosschecks':checks,'patient_rows':len(p),'scenario_rule_rows':len(df),'summary_fields':len(df)*4,'max_summary_delta':errors,'software':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__},'fixed_logistic_threshold':float(t),'single_marker_threshold':float(tm),'coefficients':model.coef_.tolist(),'intercept':model.intercept_.tolist()}
(out/'verification.json').write_text(json.dumps(v,indent=2));print(json.dumps(v,indent=2))
