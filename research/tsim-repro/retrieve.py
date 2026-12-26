"""Evaluation only. Import pinned reference classes and unchanged defaults."""
from pathlib import Path
import os,sys,time,csv,tempfile,torch,json
from src.eval import original_main_runner as o
from src.tsim.config import as_runner_kwargs
from src.tsim.indexer import ConversationalRAG_TSimBlockFreeFinal
from src.baselines.standard import ConversationalRAG_Standard
torch.set_num_threads(4)
D=Path(__file__).resolve().parents[2]/'data'/'tsim'
method,runid,batch,budget=sys.argv[1:5]
out=Path.cwd()/f'{runid}-{batch}-{method}'
package=o.load_runtime_package(str(D/runid/'runtime'/batch))
history=o.build_mixed_history(int(budget),2024,runtime_package=package)
qs=package['queries']
assert o.method_config('tsim')==as_runner_kwargs()
botcls=ConversationalRAG_TSimBlockFreeFinal if method=='tsim' else ConversationalRAG_Standard
with tempfile.TemporaryDirectory(dir=D) as tmp:
 os.chdir(tmp)
 bot=botcls(model_name=str(D/'bge'),**o.method_config(method))
 assert bot.embedding_model.get_sentence_embedding_dimension()==1024
 print('begin',method,len(qs),history['history_tokens'],history['history_msgs'],bot.embedding_model.device,flush=True)
 start=time.perf_counter()
 import threading
 stop=threading.Event()
 def progress():
  while not stop.wait(60):
   print('index progress',round(time.perf_counter()-start),getattr(bot,'episode_id_counter',None),getattr(bot,'raw_id_counter',None),flush=True)
 if method=='tsim':threading.Thread(target=progress,daemon=True).start()
 injected=o.inject_history_for_method(method,bot,history['history'])
 stop.set()
 elapsed=time.perf_counter()-start
 print('index',injected,elapsed,getattr(bot,'episode_id_counter',None),flush=True)
 with open(str(out)+'.csv','w') as f:
  w=csv.writer(f);w.writerow(['id','topic','creator','hit','rank','chars','tokens_est','seconds','returned','num_snippets','all_hit'])
  for i,q in enumerate(qs):
   if hasattr(bot,'set_current_question_meta'):bot.set_current_question_meta(q)
   prompt=o.PromptManager.build_eval_prompt(q['query'])
   t=time.perf_counter();ctx=bot.retrieve_context(prompt);dt=time.perf_counter()-t
   docs=o.expected_docs(q);hit,rank=o.expected_hit_rank(ctx,docs)
   assert ctx and all(c.strip() for c in ctx) and docs
   w.writerow([q['global_id'],q['topic'],q['creator'],hit,rank,sum(map(len,ctx)),sum(map(o.estimate_text_tokens,ctx)),dt,len(ctx),len(docs),int(all(o.expected_hit_rank(ctx,[v])[0] for v in docs))])
   if i%50==0:f.flush();print(i,round(time.perf_counter()-start,2),flush=True)
 print('done',time.perf_counter()-start,flush=True)
 os.chdir(out.parent)
