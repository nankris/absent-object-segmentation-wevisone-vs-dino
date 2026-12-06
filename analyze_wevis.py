import json,csv,statistics,collections
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
path='results/per_query.csv'
rows=list(csv.DictReader(open(path))); d=[r for r in rows if not r.get('model') or r['model']=='dino']; w=[json.loads(x) for x in open('results/wevis_full.jsonl') if x.strip()]
keys=['image_id','file','kind','category','threshold','boxes','scores','gt_boxes','best_iou','hit','rejected','seconds','model','response']
for r in d:r.update(model='dino',response='')
for r in w:
 r.update(model='wevisone',threshold='',scores='',boxes=json.dumps(r['boxes']),gt_boxes=json.dumps(r['gt_boxes']))
with open(path,'w',newline='') as f:
 wr=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');wr.writeheader();wr.writerows(d+w)
s=json.load(open('results/summary.json')); groups=collections.defaultdict(list)
for r in w:groups[r['kind']].append(r)
def stats(group,kind):
 key='hit' if kind=='present' else 'rejected';n=len(group);v=sum(int(r[key]) for r in group);return {'count':n,'successes':v,'rate':v/n if n else None}
s['wevisone']={'model':'tencent/WeVisOne-VL-2B','max_pixels':448*448,'max_new_tokens':128,'task':'referring','mean_seconds_per_query':statistics.mean(float(r['seconds']) for r in w),'peak_rss_kib':max(r['rss_kb'] for r in w),'results':{k:stats(groups[k],k) for k in ('present','absent','hard_absent')}}
ids={(str(r['image_id']),r['kind'],r['category']) for r in w}; s['matched_dino']={}
for t in ('0.25','0.35','0.45'):
 s['matched_dino'][t]={k:stats([r for r in d if r['threshold']==t and r['kind']==k and (r['image_id'],r['kind'],r['category']) in ids],k) for k in ('present','absent','hard_absent')}
json.dump(s,open('results/summary.json','w'),indent=2)
fig,ax=plt.subplots(figsize=(7,5))
for kind,label in [('absent','Absent'),('hard_absent','Hard absent')]:
 vals=[s['matched_dino'][t] for t in ('0.25','0.35','0.45')];line=ax.plot([v[kind]['rate']*100 for v in vals],[v['present']['rate']*100 for v in vals],'-o',label='DINO: '+label)
 for t,v in zip(('0.25','0.35','0.45'),vals):ax.annotate(t,(v[kind]['rate']*100,v['present']['rate']*100),xytext=(5,5),textcoords='offset points')
 v=s['wevisone']['results'];ax.scatter(v[kind]['rate']*100,v['present']['rate']*100,marker='X',s=100,color=line[0].get_color(),label='WeVisOne: '+label)
ax.set(xlabel='Absent rejection rate (%)',ylabel='Present hit rate (IoU ≥ 0.5, %)',title='Matched queries: DINO sweep and WeVisOne');ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig('results/tradeoff.png',dpi=160);plt.close(fig)
wm={(str(r['image_id']),r['kind'],r['category']):r for r in w};subset=[r for r in d if r['threshold']=='0.35' and r['kind'] in ('absent','hard_absent') and (r['image_id'],r['kind'],r['category']) in wm];chosen=[r for r in subset if r['kind']=='absent'][:3]+[r for r in subset if r['kind']=='hard_absent'][:3]
import os
if all(os.path.exists('images/'+r['file']) for r in chosen):
    fig,axes=plt.subplots(len(chosen),2,figsize=(10,3*len(chosen)),squeeze=False)
    for axrow,r in zip(axes,chosen):
     wr=wm[(r['image_id'],r['kind'],r['category'])]
     for ax,rr,name,color in [(axrow[0],r,'DINO','red'),(axrow[1],wr,'WeVisOne','cyan')]:
      ax.imshow(Image.open('images/'+r['file']));boxes=json.loads(rr['boxes'])
      for x1,y1,x2,y2 in boxes:ax.add_patch(patches.Rectangle((x1,y1),x2-x1,y2-y1,fill=False,color=color,linewidth=2))
      ax.set_title(f"{r['kind']}: {r['category']} | {name}: {len(boxes)} box(es)");ax.axis('off')
    fig.tight_layout();fig.savefig('results/grid_absent.png',dpi=130);plt.close(fig)
else:
    print('Skipping results/grid_absent.png: COCO example images are not shipped; run prepare.py to fetch them.')
