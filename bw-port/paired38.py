import csv,tarfile,re,sys
from pathlib import Path
data=[]
for file in sys.argv[1:]:
 with tarfile.open(file) as t:
  def read(k):
   a=[m for m in t if m.name.endswith('/'+k) and m.isfile()]
   assert len(a)==1,k
   return t.extractfile(a[0]).read().decode(errors='replace')
  for mode in ['off','on']:
   s=read(mode+'/ph.out')
   assert 'JOB DONE.' in s
   row={'job':Path(file).name.split('.')[0],'mode':mode,'external':float(read(mode+'/seconds'))}
   for k,m,v,c in re.findall(r'^\s*(\S+)\s+:\s+.*?CPU\s+(?:(\d+)m)?\s*([\d.]+)s WALL(?:\s+\(\s*(\d+) calls)?',s,re.M):
    row[k]=round(int(m or 0)*60+float(v),4)
    row[k+' calls']=c
   for key in ['V30_MIX','V30_RESIDUAL','V8_STATS']:
    row.update(dict(re.findall(r'(\w+)=([^ ]+)',re.search('^'+key+r' (.*)',s,re.M)[1])))
   assert row['verified']=='8820' and float(row['max_ratio'])<1
   row['freq']=[float(x) for x in read(mode+'/freq').split()]
   assert len(row['freq'])==21
   data.append(row)
   print(row['job'],mode,*[row.get(k) for k in 'external sth_kernel cgsolve ffts com_dvloc seconds corrections'.split()])
  print('delta',max(abs(a-b) for a,b in zip(data[-1]['freq'],data[-2]['freq'])))
with open('BW38-40.csv','w',newline='') as f:
 w=csv.DictWriter(f,list(dict.fromkeys(k for r in data for k in r)))
 w.writeheader()
 w.writerows(data)
