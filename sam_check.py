import os,csv,json,time
os.environ['OMP_NUM_THREADS']='4'
import torch
from transformers import Sam2Processor,Sam2Model
from PIL import Image
torch.set_num_threads(4)
rows=list(csv.DictReader(open('results/per_query.csv')))
rows=[r for r in rows if r['threshold']=='0.35' and r['kind'] in ('absent','hard_absent') and json.loads(r['boxes'])][:3]
p=Sam2Processor.from_pretrained('models/sam',local_files_only=True);m=Sam2Model.from_pretrained('models/sam',local_files_only=True).eval();out=[]
for row in rows:
 im=Image.open('images/'+row['file']).convert('RGB'); boxes=json.loads(row['boxes']); start=time.perf_counter()
 inp=p(images=im,input_boxes=[boxes],return_tensors='pt')
 with torch.inference_mode(): result=m(**inp)
 masks=p.post_process_masks(result.pred_masks,original_sizes=inp['original_sizes'])
 out.append({'image_id':row['image_id'],'category':row['category'],'input_boxes':len(boxes),'pred_mask_shape':list(result.pred_masks.shape),'restored_mask_shape':[list(x.shape) for x in masks],'seconds':time.perf_counter()-start})
 print(json.dumps(out[-1]),flush=True)
json.dump(out,open('results/sam_check.json','w'),indent=2)
