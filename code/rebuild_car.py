import pandas as pd,numpy as np,glob,os,gzip
from pathlib import Path
from scipy.io import mmread
from scipy.sparse import csr_matrix
markers=['CD79A','MS4A1','CD19','CD3D','CD3E','CD8A','NKG7','LYZ']
data=[]; counts=[]
assert len(list(Path("raw_data").glob("*matrix.mtx.gz")))==7
for path in sorted(Path('raw_data').glob('*matrix.mtx.gz')):
 stem=path.name.removesuffix('_matrix.mtx.gz'); tag=stem.split('_',1)[1]
 f=pd.read_csv('raw_data/'+stem+'_features.tsv.gz',sep='\t',header=None)
 b=pd.read_csv('raw_data/'+stem+'_barcodes.tsv.gz',header=None)[0].str.replace(r'[.-][0-9]+$','',regex=True)
 assert not b.duplicated().any()
 with gzip.open(path,'rb') as g: X=mmread(g).tocsr()
 assert X.shape==(len(f),len(b))
 total=np.asarray(X.sum(axis=0)).ravel(); num=np.asarray((X>0).sum(axis=0)).ravel(); mito=np.asarray(X[f[1].str.startswith('MT-').to_numpy()].sum(axis=0)).ravel()
 qc=(total>=500)&(num>=200)&(mito/np.maximum(1,total)<=.2)
 sets=[]
 for kind in ['BCR','TCR']:
  paths=list(Path('raw_data').glob('*_'+tag+'_'+kind+'_filtered_contig_annotations.csv.gz'));  
  if not paths and stem.startswith('GSM7798532_'):
   # The corresponding contig files omit one character in their sample tag.
   candidates={tag[:i]+tag[i+1:] for i in range(len(tag))}
   paths=[x for x in Path('raw_data').glob('*_'+kind+'_filtered_contig_annotations.csv.gz') if x.name.split('_',1)[1].removesuffix('_'+kind+'_filtered_contig_annotations.csv.gz') in candidates]
  if len(paths)!=1: raise ValueError('Expected one matched annotation file for '+stem.split('_')[0]+' '+kind)
  c=pd.read_csv(paths[0]); ok=np.ones(len(c),bool)
  for col in ['productive','high_confidence','is_cell']:ok &= c[col].astype(str).str.lower().isin(['true','t'])
  sets.append(set(c.loc[ok,'barcode'].str.replace(r'[.-][0-9]+$','',regex=True)))
 B,T=sets; positive=b.isin(B-T);negative=b.isin(T-B); keep=qc&(positive|negative)
 vals={}
 for m in markers:
  i=np.flatnonzero(f[1].eq(m)); assert len(i)==1,(m,i)
  vals[m]=np.log1p(np.asarray(X[i[0],:].todense()).ravel()[keep]*10000/total[keep])
 d=pd.DataFrame(vals);d['label']=positive[keep].astype(int).to_numpy();d['donor']=stem.split('_')[0]
 counts.append([stem.split("_")[0],len(b),qc.sum(),keep.sum(),d.label.sum()]);data.append(d);print(counts[-1],flush=True)
pd.concat(data,ignore_index=True).to_csv('results/cell_features.csv.gz',index=False)
pd.DataFrame(counts,columns=['donor','raw_barcodes','qc','matched','BCR']).to_csv('results/car_raw_accounting.csv',index=False)
