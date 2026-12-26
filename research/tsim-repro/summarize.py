"""Aggregate reference retrieval outputs only; reads no memory database."""
from pathlib import Path
from statistics import mean,median
from collections import Counter
import csv,json
root=Path(__file__).resolve().parent
D=root.parents[1]/'data/tsim'
r={}
for m in ('standard','tsim'):
 r[m]={}
 for f in sorted((root/'exact-batches').glob(f'*-{m}.csv')):
  batch=f.stem.split('-')[0]
  needed=json.load(open(D/'exact/runtime/batches'/batch/'manifest.json'))['global_ids']
  a=list(csv.DictReader(open(f)))
  if len(a)!=len(needed):continue
  assert set(needed)=={x['id'] for x in a}
  for x in a:
   assert int(x['all_hit'])<=int(x['hit']) and int(x['returned'])==5
   x['batch']=batch
   r[m][x['id']]=x
def stat(rows):
 n=len(rows)
 pct=lambda p: round(100*sum(p)/n,2)
 return [n,sum(int(x['all_hit']) for x in rows),pct(int(x['all_hit']) for x in rows),pct(int(x['hit']) for x in rows),pct(x['rank']=='1' for x in rows),round(mean(int(x['tokens_est']) for x in rows),1),round(median(float(x['seconds']) for x in rows)*1000,2)]
ids=sorted(r['tsim'].keys()&r['standard'].keys())
print('complete', {m:len(d) for m,d in r.items()},'paired',len(ids))
if not ids:quit()
with open(root/'summary.csv','w') as f:
 w=csv.writer(f)
 w.writerow('group value method n all_count all_pct any_pct first_any_pct mean_context_est median_ms'.split())
 for key in ['total','batch','num_snippets','multiple','topic','creator']:
  def label(i):
   a=r['tsim'][i]
   assert a['num_snippets']==r['standard'][i]['num_snippets']
   if key=='multiple':return 'yes' if int(a['num_snippets'])>1 else 'no'
   return a.get(key,'all')
  for v in sorted(set(map(label,ids))):
   group=[i for i in ids if label(i)==v]
   for m in r:
    line=[key,v,m,*stat([r[m][i] for i in group])]
    w.writerow(line)
    if key!='creator':print(*line)
print('paired (standard,tsim)',Counter((r['standard'][i]['all_hit'],r['tsim'][i]['all_hit']) for i in ids))
