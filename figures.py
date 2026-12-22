import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from pathlib import Path
plt.rcParams.update({'font.family':'Liberation Serif','font.size':11,'text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black'})
p=Path('art');p.mkdir(exist_ok=True)
x=np.linspace(-3.5,5.5,150); X,Y=np.meshgrid(x,x)
fig=plt.figure(figsize=(7.5,6.2),facecolor='white'); ax=fig.add_axes([.04,.12,.79,.77],projection='3d')
for mu,c in [((0,0),'#16834b'),((2,2),'#c33d38')]:
 z=np.exp(-((X-mu[0])**2+(Y-mu[1])**2)/2)/(2*np.pi)
 ax.plot_surface(X,Y,z,color=c,alpha=.68,linewidth=0,antialiased=True,rcount=100,ccount=100)
ax.set(xlim=(-3.5,5.5),ylim=(-3.5,5.5),zlim=(0,.17),xlabel='Marker A (standardized)',ylabel='Marker B (standardized)')
ax.set_zlabel('Probability density',labelpad=12); ax.set_xticks(range(-3,6,2)); ax.set_yticks(range(-3,6,2)); ax.set_zticks(np.arange(0,.17,.04)); ax.view_init(27,-60); ax.set_box_aspect((1,1,.78))
for axis in (ax.xaxis,ax.yaxis,ax.zaxis): axis.pane.set_facecolor((1,1,1,1)); axis._axinfo['grid']['color']=(.85,.85,.85,1)
fig.legend(handles=[Patch(facecolor='#16834b',label='Healthy cells'),Patch(facecolor='#c33d38',label='Disease-associated cells')],loc='upper center',bbox_to_anchor=(.5,.98),ncol=2,frameon=False)
fig.text(.5,.045,'Illustrative synthetic distributions',ha='center',fontsize=11)
fig.savefig(p/'density.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
plt.close(fig)
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt, numpy as np,pandas as pd,sys,io,os
from matplotlib.patches import Rectangle
from scipy.stats import norm,beta,binom
from PIL import Image
mpl.rcParams.update({'font.family':'Liberation Sans','font.size':8.5,'axes.labelsize':9,'axes.linewidth':1,'axes.spines.right':False,'axes.spines.top':False,'legend.fontsize':7.6,'legend.frameon':False,'xtick.labelsize':8,'ytick.labelsize':8,'lines.linewidth':1.2,'lines.markersize':4,'xtick.major.width':1,'ytick.major.width':1,'pdf.fonttype':42,'mathtext.fontset':'dejavusans'})
B,O,T,P,N='#006EA6','#CE5200','#008671','#96518C','#203E62'
pal=[B,O,T,P,N];mm=['o','s','^','D','v']
def make(h=6.25):return plt.figure(figsize=(6.8,h))
def panel(a,s,x=-.19,y=1.07):a.text(x,y,s,weight='bold',fontsize=11,transform=a.transAxes,va='bottom')
def cap(a):a.axhline(5,color='#333333',lw=1,ls='--',zorder=0)
def save(j):
 f.savefig(f'art/p{j}.png',dpi=120)
 if 'full' in sys.argv:
  f.savefig(f'art/Figure{j}.pdf')
  tmp=io.BytesIO();f.savefig(tmp,format='png',dpi=600);im=Image.open(tmp).convert('RGB');im.save(f'art/Figure{j}.tiff',compression='tiff_lzw',dpi=(600,600));im.thumbnail((2150,2700));im.save(f'art/f{j}.png')
 plt.close(f)
def roc(a):
 x=np.linspace(.000001,.2,1000)
 for j,v in enumerate([0,.5,1,2,3]):a.plot(100*x,100*norm.cdf(v+norm.ppf(x)),color=[N,P,T,B,O][j],ls=[':',(0,(4,2)),'-.','-','-'][j],label=f'δ = {v}')
 a.axvline(5,ls=':',color='black',lw=1);a.set(xlabel='Healthy-cell FPR (%)',ylabel='Maximum TPR (%)',xlim=(0,20),ylim=(0,103));a.legend(loc='upper left',bbox_to_anchor=(-.03,-.22),ncol=3,columnspacing=1,handlelength=1.4)
def risk(a):
 x=np.logspace(1,5,300);a.loglog(x,-100*np.expm1(np.log(.05)/x),color=B);cap(a);a.scatter(59,100*(1-.05**(1/59)),s=20,color=O,zorder=4);a.text(85,8,'n = 59');a.set(xlabel='Independent negative observations',ylabel='95% upper bound (%)',xlim=(10,1e5));a.minorticks_off()
f=make(7.05)
a=f.add_axes([.035,.805,.94,.145]);a.axis('off');panel(a,'a',-.01,1.01)
for j,(title,s) in enumerate([('Phenotype','RNA, protein and\nreceptor identity'),('Perturb','Functional\nevidence'),('Optimize','Recognition at\na fixed cap'),('Recognize','Conditional\ncell selection'),('Validate','Binding, killing and\ntissue specificity')]):
 x=.094+.203*j;a.text(x,.75,title,ha='center',weight='bold',transform=a.transAxes);a.text(x,.4,s,ha='center',va='center',transform=a.transAxes,fontsize=8);a.plot([x-.086,x+.086],[.07,.07],lw=2,c=[N,B,T,O,P][j],transform=a.transAxes)
 if j<4:a.annotate('',xy=(x+.125,.79),xytext=(x+.078,.79),xycoords='axes fraction',arrowprops=dict(arrowstyle='->',lw=1))
a=f.add_axes([.112,.485,.36,.26]);panel(a,'b')
co=pd.read_csv('results/car_raw_accounting.csv')
xx=np.arange(7)
a.bar(xx,co.BCR/1000,color=B,label='BCR')
a.bar(xx,(co.matched-co.BCR)/1000,bottom=co.BCR/1000,color=T,label='TCR')
a.set(xticks=xx,xticklabels=['D'+str(j+1) for j in xx],ylabel='Matched cells (thousands)',ylim=(0,11.8),xlabel='Specimen');a.legend(ncol=2,loc='upper center',handlelength=1)
for j,v in enumerate(co.matched):a.text(j,v/1000+.23,f'{v:,}',ha='center',fontsize=6.55)
a=f.add_axes([.625,.485,.335,.26]);panel(a,'c',-.255)
for j,(v,n) in enumerate(zip([300,317,16],['Fixed','Empirical','Tolerance'])):
 a.barh(2-j,v/7,color=pal[j],height=.56);a.text(v/7+1.5,2-j,f'{v}/700',va='center',fontsize=8)
a.set(yticks=[2,1,0],yticklabels=['Fixed','Empirical','Tolerance'],xlabel='Splits above the 5% FPR cap (%)',xlim=(0,63),ylim=(-.55,2.55));a.tick_params(axis='y',labelsize=7.3)
a=f.add_axes([.105,.083,.41,.255]);panel(a,'d');x=np.arange(4)
for j,(v,n) in enumerate([([31.8,29.6,41,0],'TPR'),([10.1,6.6,8.9,0],'FPR'),([60,43.3,55,0],'Above cap')]):a.bar(x+.25*(j-1),v,.23,color=pal[j],label=n)
a.set(xticks=x,xticklabels=['Single','AND–NOT','Logistic','Abstain'],ylabel='Rate (%)',ylim=(0,80));cap(a);a.legend(ncol=3,columnspacing=.85,handlelength=1,loc='upper center')
a=f.add_axes([.586,.062,.39,.28]);a.axis('off');panel(a,'e',-.06,1.045)
for j,(title,s) in enumerate([('Specify','Choose the protected population\nand its false-positive cap.'),('Evaluate','Maximize worst-case sensitivity\nwithin the error budget.'),('Abstain','Defer selection if the evidence\ncannot support the threshold.')]):
 y=.94-j*.344;a.add_patch(Rectangle((0,y-.23),.014,.27,color=pal[j]));a.text(.06,y,title,weight='bold');a.text(.06,y-.04,s,va='top',fontsize=8.4)
save(1)
f=make(6.1)
a=f.add_axes([.03,.52,.46,.455]);a.imshow(Image.open('art/density.tiff').crop((470,60,3900,3440)));a.axis('off');panel(a,'a',-.04,.97)
a=f.add_axes([.59,.59,.335,.31]);panel(a,'b',-.31,1.22)
v=np.linspace(0,3,300);q=np.linspace(-4,-.31,300);z=norm.cdf(v[None,:]+norm.ppf(10**q[:,None]));im=a.imshow(z,origin='lower',extent=(0,3,-4,-.31),aspect='auto',cmap='viridis',vmin=0,vmax=1);a.contour(v,q,z,levels=[.25,.5,.75],colors='white',linewidths=1);a.set(xlabel='Standardized separation, δ',ylabel='log₁₀ healthy-cell FPR');f.colorbar(im,ax=a,pad=.065,fraction=.06,label='TPR')
a=f.add_axes([.105,.165,.36,.29]);panel(a,'c');roc(a)
a=f.add_axes([.6,.165,.36,.29]);panel(a,'d');risk(a)
save(2)
f=make(5.65);axs=f.subplots(2,2);f.subplots_adjust(left=.112,right=.96,top=.925,bottom=.10,wspace=.44,hspace=.52)
def ks(n):return np.ceil(.95*(n-1)).astype(int)+1,1+binom.ppf(.95,n,.95).astype(int)
a,b,c,d=axs.flat
for ax,ch in zip(axs.flat,'abcd'):panel(ax,ch,-.22)
n=np.unique(np.rint(np.geomspace(60,10000,60)).astype(int));u=np.linspace(.00001,.12,600);delta=np.linspace(.5,4,120)
for i,name in enumerate(['Plug-in','Tolerance']):
 k=ks(n)[i];a.semilogx(n,100*beta.sf(.05,n-k+1,k),color=pal[i],marker=mm[i],ms=2.3,label=name)
 k=ks(np.array([500]))[i][0];b.plot(100*u,beta.pdf(u,501-k,k)/100,c=pal[i],ls=['-','--'][i],label=name)
 w=np.linspace(1e-6,.3,3000);y=np.trapezoid(norm.cdf(delta[:,None]+norm.ppf(w))*beta.pdf(w,501-k,k),w,axis=1);d.plot(delta,100*y,color=pal[i],ls=['-','--'][i],label=name)
cap(a);a.set(xlabel='Reference negatives, n',ylabel='P(FPR > 5%) (%)',ylim=(0,72));a.legend(loc='center right');b.axvline(5,color='black',ls=':',lw=1);b.set(xlabel='Population FPR (%)',ylabel='Density per percentage point');b.legend()
for j,g in enumerate([.1,.05,.01]):
 x=np.geomspace(.001,.1,8);c.loglog(100*x,np.ceil(np.log(g)/np.log1p(-x)),color=pal[j],marker=mm[j],label=f'γ = {g}')
c.minorticks_off();c.set(xlabel='FPR cap (%)',ylabel='Minimum reference size');c.legend()
d.plot(delta,100*norm.cdf(delta+norm.ppf(.05)),c='#555555',lw=2.8,label='Known quantile',zorder=0);d.legend(loc='lower right');d.set(xlabel='Standardized separation, δ',ylabel='Expected TPR (%)')
save(3)
def read(s):return pd.read_csv('results/'+s+'.csv')
d=read('donors');m=read('car_baseline_rerun')
f=make(7.28);axs=f.subplots(4,2);f.subplots_adjust(left=.105,right=.967,top=.945,bottom=.063,wspace=.37,hspace=.81)
for a,ch in zip(axs.flat,'abcdefgh'):panel(a,ch,-.21,1.055)
for j,a in enumerate(axs[0]):
 for i,name in enumerate(['single','RF','logistic']):
  v=m[m.model==name][['auc','fpr'][j]].values*(100 if j else 1)
  a.scatter(i+np.linspace(-.15,.15,7),v,c=pal[i],s=21,marker=mm[i],edgecolor='white',linewidth=.4);a.hlines(v.mean(),i-.34,i+.34,lw=1.1,color='black')
 a.set(xticks=[0,1,2],xticklabels=['CD79A','Forest','Logistic'],ylabel=['Held-out AUROC','TCR-cell FPR (%)'][j])
 if j:cap(a);a.set_ylim(0,13);a.text(1.94,11,'11.22%',fontsize=7.6)
a,b=axs[1];q=[90,95,99];vs=100*pd.read_csv('checks/quantile_check.csv').fpr.values.reshape(7,3)
for j,v in enumerate(vs):a.plot(q,v,marker=(mm+['X','p'])[j],color=(pal+['#B68E00','#74858D'])[j],ms=3,alpha=.8)
a.plot(q,vs.mean(0),'ko-',lw=1.9,label='Mean');cap(a);a.legend();a.set(xticks=q,xlabel='Calibration percentile',ylabel='Logistic FPR (%)')
rules=['fixed','adaptive','tolerance95'];labs=['Fixed','Empirical','Tolerance'];ids=['D'+str(i) for i in range(1,8)]
for i,rule in enumerate(rules):b.bar(np.arange(7)+(i-1)*.26,d[d.method==rule].fpr*100,width=.25,label=labs[i],color=pal[i])
cap(b);b.set(xticks=np.arange(7),xticklabels=ids,ylabel='Mean FPR (%)',ylim=(0,13),xlabel='Specimen');b.legend(loc='upper right',ncol=1,borderaxespad=.04,fontsize=7,labelspacing=.12,handlelength=1)
for i,a in enumerate(axs[2]):
 v=100*d.pivot(index='method',columns='donor',values=['violation','tpr'][i]).loc[rules].values
 im=a.imshow(v,cmap=['Blues','BuGn'][i],aspect='auto',vmin=[0,80][i],vmax=100)
 for r in range(3):
  for c in range(7):a.text(c,r,f'{v[r,c]:.0f}' if i==0 else f'{v[r,c]:.1f}',ha='center',va='center',fontsize=7.3,color='white' if v[r,c]>[62,92][i] else 'black')
 a.set(xticks=range(7),xticklabels=ids,yticks=range(3),yticklabels=labs,xlabel=['Splits above cap (of 100)','Mean sensitivity (%)'][i]);a.tick_params(length=0,pad=3,labelsize=7.6);a.spines[:].set_visible(False)

g=d.set_index(['method','donor'])[['violation','tpr']];r=g.loc['fixed']-g.loc['tolerance95'];v=(r.sum()-r)/6*100
print(v);v.to_csv('art/omission.csv')
for j,a in enumerate(axs[3]):
 y=v.iloc[:,j];a.vlines(range(7),0,y,colors=[B,O][j],lw=1.8);a.scatter(range(7),y,c=[B,O][j],s=18)
 a.set(xticks=range(7),xticklabels=ids,xlabel='Omitted specimen',ylabel=['Cap reduction (pp)','TPR cost (pp)'][j],ylim=(0,[55,4][j]));a.axhline(r.mean().iloc[j]*100,ls='--',color='#444444',lw=1)
save(4)
f=make(7.25);axs=f.subplots(3,2);f.subplots_adjust(left=.104,right=.965,top=.929,bottom=.079,wspace=.39,hspace=.64)
for a,ch in zip(axs.flat,'abcdef'):panel(a,ch,-.2)
a,b,c,h=axs.flat[:4];v=read('car_pairwise_rerun');a.scatter(v.KS,v.TV20,color=B,s=22);a.axvline(.05,ls='--',c=O,lw=1);a.set(xlabel='Empirical KS distance',ylabel='20-bin histogram TV',xlim=(0,.55))
v=read('car_policy_rerun').groupby('radius').mean(numeric_only=True)
for j,col in enumerate(['tpr','fpr','abstain']):b.plot(v.index*100,100*v[col],marker=mm[j],c=pal[j],label=['TPR','FPR','Abstention'][j])
b.set(xlabel='Assumed shift radius (%)',ylabel='Specimen mean (%)',ylim=(-4,105));b.legend(loc='center left')
v=pd.read_csv('checks/radius_check.csv')
for j,col in enumerate(['ks','adjusted_radius']):c.plot(np.arange(1,22),100*v[col],marker=mm[j],ms=3,ls=['-','--'][j],c=pal[j],label=['KS','Adjusted bound'][j])
cap(c);c.legend(ncol=2,columnspacing=.6,fontsize=7.0);c.set(xlabel='Specimen pair',ylabel='Distance (%)',xticks=[1,5,9,13,17,21],ylim=(0,83))
v=read('shift_aware_results').groupby('rule').mean(numeric_only=True).loc[['empirical','tolerance','shift_aware']]
for j,col in enumerate(['violation','tpr','abstained']):h.bar(np.arange(3)+.25*(j-1),100*v[col],.23,color=pal[j],label=['Above cap','TPR','Abstain'][j])
h.set(xticks=[0,1,2],xticklabels=['Empirical','Tolerance','Shift-aware'],ylabel='Mean rate (%)',ylim=(0,124));h.legend(ncol=3,columnspacing=.7,handlelength=1,fontsize=7,loc='upper center')

for ax,col,cm,lab in zip(axs[2],['KS','TV20'],['Blues','BuGn'],['Pairwise KS (%)','20-bin TV (%)']):
 mat=np.full((7,7),np.nan)
 for _,row in read('car_pairwise_rerun').iterrows():
  i,j=[sorted(d.donor.unique()).index(row[t]) for t in ['a','b']];mat[i,j]=mat[j,i]=row[col]*100
 ax.imshow(mat,cmap=cm,aspect='auto',vmin=0)
 for (i,j),u in np.ndenumerate(mat):
  if i!=j:ax.text(j,i,f'{u:.1f}',ha='center',va='center',fontsize=7,color='white' if u>.6*np.nanmax(mat) else 'black')
 ax.set(xticks=range(7),yticks=range(7),xticklabels=ids,yticklabels=ids,xlabel=lab);ax.tick_params(length=0,pad=3);ax.spines[:].set_visible(False)
save(5)
f=make(6.45);axs=f.subplots(3,3,sharex=True,sharey='row');f.subplots_adjust(left=.104,right=.97,top=.915,bottom=.158,wspace=.22,hspace=.37);v=read('summary')
for i,col in enumerate(['mean_fpr','max_fpr','mean_tpr']):
 for j,noise in enumerate([0,.25,.5]):
  a=axs[i,j];panel(a,chr(97+3*i+j),-.15,1.025)
  if i==0:a.set_title('Noise SD '+format(noise,'.2f'),fontsize=8.6)
  for k,r in enumerate(['single','fixed','100','200','500']):
   z=v[(v.noise==noise)&(v.rule==r)];a.plot(z['shift'],z[col],marker=mm[k],color=[P,O,T,B,N][k],label=['Single','Fixed','100 negatives','200 negatives','500 negatives'][k],ms=3,ls=['-','-','--','-.','-'][k])
  if not j:a.set_ylabel(['Mean FPR (%)','Maximum FPR (%)','Mean TPR (%)'][i])
  if i<2:cap(a)
  if i==2:a.set_xlabel('Patient shift SD')
  a.set_xticks([0,.3,.6,1])
f.legend(*a.get_legend_handles_labels(),loc='lower center',ncol=5,columnspacing=1.25,fontsize=8)
save(6)
