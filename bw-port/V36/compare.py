from pathlib import Path as P
import csv,re,hashlib,math
a=P("ag888-A800.4cX4g2Cy")
b=P("BW-port/Ag888-BW34-1456356.6LIUXLsZ")
c=P("BW-port/Ag888-BW321-1455648.Dy6ceHew")
out=P('BW-port/V36')
e=P('BW-port/Ag888-BW35-1458223.hwGzCTd8')
for line in (a/'CASE.sha256').read_text().splitlines():
 h,f=line.split()
 for root in [a,c]:
  assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h
 if f.endswith('.in'):assert hashlib.sha256((b/f).read_bytes()).hexdigest()==h
assert (b/'scf.sha256').read_bytes()==(c/'scf.sha256').read_bytes()
def parse(d,stage):
 log=(d/(stage+'.out')).read_text(errors='replace')
 assert 'JOB DONE.' in log
 if stage=='ph':assert log.count('Convergence has been achieved')==7 and re.search('convergence threshold += +1.0E-20',log)
 t={}
 for m in re.finditer(r'^\s*(\S+)\s*:\s*.*?CPU\s+([0-9msh. ]+?)\s+WALL(?: +\( *(\d+) calls\))?',log,re.M):
  t[m[1]]=(round(sum(float(x)*{'s':1,'m':60,'h':3600}[u] for x,u in re.findall(r'([\d.]+)([smh])',m[2])),5),m[3] or '')
 return t
for stage,ds in [('pw',{'BW_CPU':c/'scf','A800':a/'scf'}),('ph',{'BW_DP_321':c/'v27','BW_MP_321':c/'v30','BW34_NFS':b/'shared','BW34_local':b/'local','BW35_off':e/'off','BW35_on':e/'on','A800_DP':a/'dp','A800_MP':a/'mixed'})]:
 t=[parse(x,stage) for x in ds.values()]
 with (out/(stage+'-timings.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['QE_timer']+[k+'_'+u for k in ds for u in ['WALL_s','calls']])
  for k in sorted(set().union(*t)):
   row=[k]+[x for data in t for x in data.get(k,('',''))];w.writerow(row)
   if k in 'PWSCF electrons c_bands fft fftw ffts PHONON sth_kernel dfpt_kernel cgsolve dfptd_cg solve_linter dv_of_drho drhodv davcio write_rec h_psi:pot ortho init_us_2'.split():print(*row)
 if stage=='ph':
  freq=[[float(x) for x in re.findall(r'\[THz\]\s*=\s*(\S+)\s*\[cm-1\]',(d/'ph.out').read_text())] for d in ds.values()]
  assert all(len(z)==21 and all(map(math.isfinite,z)) for z in freq)
  with (out/'modes.csv').open('w',encoding='utf-8-sig',newline='') as f:
   w=csv.writer(f);w.writerow(['mode_cm-1',*ds]);w.writerows([i,*z] for i,z in enumerate(zip(*freq),1))
  for j in [3,4,6,7]:
   v=[abs(x-y) for x,y in zip(freq[5],freq[j])];print(j,max(v),max(v[3:]))
