"""CPU Grounding DINO benchmark."""
import os,sys,time,json,csv,resource,argparse
os.environ['OMP_NUM_THREADS']='4'; os.environ['TOKENIZERS_PARALLELISM']='false'
import torch
from PIL import Image
from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
torch.set_num_threads(4)
p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true'); args=p.parse_args()
rows=json.load(open('results/queries.json')); rows=rows[:3] if args.pilot else rows
proc=AutoProcessor.from_pretrained('models/dino',local_files_only=True)
model=AutoModelForZeroShotObjectDetection.from_pretrained('models/dino',local_files_only=True).eval()
out=[]
def iou(a,b):
 x=max(0,min(a[2],b[2])-max(a[0],b[0])); y=max(0,min(a[3],b[3])-max(a[1],b[1])); inter=x*y
 return inter/max(1e-12,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)
for ix,row in enumerate(rows):
 im=Image.open('images/'+row['file']).convert('RGB'); start=time.perf_counter(); inputs=proc(images=im,text=row['category']+'.',return_tensors='pt')
 with torch.inference_mode(): output=model(**inputs)
 result=proc.post_process_grounded_object_detection(output,threshold=0.25,text_threshold=0.25,target_sizes=[(im.height,im.width)])[0]
 secs=time.perf_counter()-start; boxes=result['boxes'].tolist(); scores=result['scores'].tolist()
 for threshold in (0.25,0.35,0.45):
  bb=[b for b,s in zip(boxes,scores) if s>threshold]; best=max((iou(b,g) for b in bb for g in row['gt_boxes']),default=0.)
  out.append(dict(image_id=row['image_id'],file=row['file'],kind=row['kind'],category=row['category'],threshold=threshold,boxes=json.dumps(bb),scores=json.dumps([s for s in scores if s>threshold]),gt_boxes=json.dumps(row['gt_boxes']),best_iou=best,hit=int(best>=.5),rejected=int(not bb),seconds=secs))
 print(json.dumps({'done':ix+1,'total':len(rows),'kind':row['kind'],'category':row['category'],'seconds':secs,'boxes':len(boxes),'rss_kb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}),flush=True)
 path='results/pilot_dino.csv' if args.pilot else 'results/per_query.csv'
 with open(path,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=out[0].keys());w.writeheader();w.writerows(out)
