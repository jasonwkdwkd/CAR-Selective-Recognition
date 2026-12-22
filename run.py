import os,sys,subprocess,shutil
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
def run(name,*args):
 subprocess.run([sys.executable,'code/'+name+'.py',*args],check=True)
Path('results').mkdir(exist_ok=True)
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--raw',action='store_true',help='Also run the GEO analyses from raw_data/')
args=parser.parse_args()
run('reproduce_extended','results')
if args.raw:
 run('rebuild_car')
 for name in ['car_baseline','h3','shift']:run(name)
