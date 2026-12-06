import json,csv,statistics,collections
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
rows=[r for r in csv.DictReader(open('results/per_query.csv')) if not r.get('model') or r['model']=='dino']; groups=collections.defaultdict(list)
for r in rows: groups[(r['threshold'],r['kind'])].append(r)
summary={'hardware':'box CPU (8 vCPU, 4 threads used), no GPU','model':'IDEA-Research/grounding-dino-tiny','text_threshold':0.25,'results':{},'n_unique_images':len(set(r['image_id'] for r in rows)),'query_counts':{k:len(groups[('0.25',k)]) for k in ('present','absent','hard_absent')},'mean_seconds_per_query':statistics.mean(float(r['seconds']) for r in rows if r['threshold']=='0.25')}
for t in ('0.25','0.35','0.45'):
 summary['results'][t]={}
 for kind in ('present','absent','hard_absent'):
  group=groups[(t,kind)]; key='hit' if kind=='present' else 'rejected'; summary['results'][t][kind]={'count':len(group),'successes':sum(int(r[key]) for r in group),'rate':sum(int(r[key]) for r in group)/len(group) if group else None}
json.dump(summary,open('results/summary.json','w'),indent=2)
fig,ax=plt.subplots(figsize=(7,5))
for kind,label in [('absent','Absent'),('hard_absent','Hard absent')]:
 vals=[summary['results'][t] for t in ('0.25','0.35','0.45')]
 ax.plot([v[kind]['rate']*100 for v in vals],[v['present']['rate']*100 for v in vals],'-o',label=label)
 for t,v in zip(('0.25','0.35','0.45'),vals):ax.annotate(t,(v[kind]['rate']*100,v['present']['rate']*100),xytext=(5,5),textcoords='offset points')
ax.set(xlabel='Absent rejection rate (%)',ylabel='Present hit rate (IoU ≥ 0.5, %)',title='Grounding DINO: box-threshold sweep');ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig('results/tradeoff.png',dpi=160);plt.close(fig)
print('DINO summary and chart written; run analyze_wevis.py for the combined results.')
