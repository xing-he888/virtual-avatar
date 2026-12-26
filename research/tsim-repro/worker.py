import os,subprocess,sys,json,csv
from pathlib import Path
method=sys.argv[1]
for i in range(1,5):
 name=f'batch_{i:04d}'
 base=Path('exact-batches')/(name+'-'+method)
 p=base.with_suffix('.csv')
 n=json.load(open('../../data/tsim/exact/runtime/batches/'+name+'/manifest.json'))['num_questions']
 if p.exists() and len(list(csv.DictReader(open(p))))==n:continue
 with open(base.with_suffix('.log'),'w') as log:
  subprocess.run([sys.executable,'-B','retrieve.py',method,'exact','batches/'+name,'128000'],stdout=log,stderr=subprocess.STDOUT,check=True)
 assert len(list(csv.DictReader(open(p))))==n
print('done',method)
