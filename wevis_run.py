import os,sys,time,json,csv,resource,argparse
os.environ['OMP_NUM_THREADS']='4';os.environ['TOKENIZERS_PARALLELISM']='false'
sys.path.insert(0,'wevis-src')
import torch
from PIL import Image
from transformers import AutoProcessor,AutoModelForImageTextToText
from wevisone_vl.engine import WeVisOneVL
from wevisone_vl.prompts import build_prompt
from training.rl.reward import parse_boxes
torch.set_num_threads(4)
p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');p.add_argument('--limit',type=int,default=230);args=p.parse_args()
rows=json.load(open('results/queries.json'))
if args.pilot: rows=[next(r for r in rows if r['kind']==k) for k in ('hard_absent','present','absent')]
else:
 hard=[r for r in rows if r['kind']=='hard_absent']; present=[r for r in rows if r['kind']=='present']; absent=[r for r in rows if r['kind']=='absent']; rows=(hard+[r for pair in zip(present,absent) for r in pair])[:args.limit]
print('loading',flush=True); t=time.perf_counter()
m=WeVisOneVL.__new__(WeVisOneVL);m.device=torch.device('cpu');m.backend='transformers';m.vllm=None
m.processor=AutoProcessor.from_pretrained('models/wevis',min_pixels=16*32*32,max_pixels=448*448,trust_remote_code=True,local_files_only=True)
m.model=AutoModelForImageTextToText.from_pretrained('models/wevis',dtype=torch.bfloat16,low_cpu_mem_usage=True,attn_implementation='sdpa',trust_remote_code=True,local_files_only=True).eval()
print('loaded',time.perf_counter()-t,flush=True)
def iou(a,b):
 x=max(0,min(a[2],b[2])-max(a[0],b[0]));y=max(0,min(a[3],b[3])-max(a[1],b[1]));z=x*y
 return z/max(1e-12,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-z)
path='results/wevis_pilot.jsonl' if args.pilot else 'results/wevis_full.jsonl'
with open(path,'w') as f:
 for i,r in enumerate(rows):
  im=Image.open('images/'+r['file']).convert('RGB');t=time.perf_counter();prompt=build_prompt('referring',r['category']);response=m.generate_text(im,prompt,max_new_tokens=128);secs=time.perf_counter()-t
  parsed=parse_boxes(response); boxes=[[b[0]*im.width/1000,b[1]*im.height/1000,b[2]*im.width/1000,b[3]*im.height/1000] for bs in parsed.values() for b in bs]
  best=max((iou(b,g) for b in boxes for g in r['gt_boxes']),default=0.)
  o=dict(image_id=r['image_id'],file=r['file'],kind=r['kind'],category=r['category'],boxes=boxes,gt_boxes=r['gt_boxes'],best_iou=best,hit=int(best>=.5),rejected=int(not boxes),seconds=secs,response=response,rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  f.write(json.dumps(o)+'\n');f.flush();print(json.dumps({'done':i+1,**o}),flush=True)
