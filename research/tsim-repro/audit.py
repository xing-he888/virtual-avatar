from pathlib import Path
from src.eval import original_main_runner as o
from collections import Counter
D=Path('../../data/tsim')
for p in sorted((D/'exact/runtime/batches').glob('*')):
 r=o.load_runtime_package(str(p))
 h=o.build_mixed_history(128000,2024,runtime_package=r)
 messages=[o.normalize_text(x) for b in h['history'] for x,role in b]
 count=Counter()
 for q in r['queries']:
  docs=o.expected_docs(q)
  for snippet in docs:
   key=o.normalize_text(snippet)
   count['snippets']+=1
   count['contained']+=int(any(key in y for y in messages))
   count['identical']+=int(key in messages)
  count['covered']+=int(all(any(o.normalize_text(s) in y for y in messages) for s in docs))
  count['questions']+=1
  count['q_words']+=len(q['query'].split())
 print(p.name,count,flush=True)
