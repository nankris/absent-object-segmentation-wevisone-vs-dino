import json,random,collections,os,subprocess,concurrent.futures
r=random.Random(42); data=json.load(open('instances_val2017.json')); cats={c['id']:c for c in data['categories']}; anns=collections.defaultdict(list)
for a in data['annotations']:
 anns[a['image_id']].append(a)
ims=[im for im in data['images'] if anns[im['id']]]; r.shuffle(ims); selected=ims[:100]; rows=[]
pairs=[('cat','dog'),('dog','cat'),('motorcycle','bicycle'),('bicycle','motorcycle'),('horse','cow'),('cow','horse'),('bus','truck'),('truck','bus'),('knife','fork'),('fork','knife')]
nameid={c['name']:i for i,c in cats.items()}
for im in selected:
 aa=anns[im['id']]; present=set(a['category_id'] for a in aa); pid=r.choice(sorted(present)); same=[i for i,c in cats.items() if i not in present and c['supercategory']==cats[pid]['supercategory']]; absent=r.choice(same or sorted(set(cats)-present))
 for kind,cid in [('present',pid),('absent',absent)]:
  rows.append(dict(image_id=im['id'],file=im['file_name'],kind=kind,category=cats[cid]['name'],gt_boxes=[[a['bbox'][0],a['bbox'][1],a['bbox'][0]+a['bbox'][2],a['bbox'][1]+a['bbox'][3]] for a in aa if a['category_id']==cid]))
hard=[]
for im in ims:
 aa=anns[im['id']]; present={a['category_id'] for a in aa}; possible=[(a,b) for a,b in pairs if nameid[a] in present and nameid[b] not in present]
 if possible:
  a,b=r.choice(possible); hard.append(dict(image_id=im['id'],file=im['file_name'],kind='hard_absent',category=b,anchor=a,gt_boxes=[]))
 if len(hard)==30:break
rows+=hard
os.makedirs('images',exist_ok=True)
def get(f):
 p='images/'+f
 if not os.path.isfile(p): subprocess.run(['curl','-fsSL','--max-time','60','https://images.cocodataset.org/val2017/'+f,'-o',p],check=True,stdout=subprocess.DEVNULL)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:list(ex.map(get,sorted({x['file'] for x in rows})))
json.dump(rows,open('results/queries.json','w'),indent=2)
print('prepared',len(rows),'queries',len({x['image_id'] for x in rows}),'images')
