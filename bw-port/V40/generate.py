from pathlib import Path
s=Path('V38/bw38.sh').read_text()
b=Path('V39/bw39.sh').read_text()
s=s.replace('bw38','bw40').replace('BW38-','BW40-').replace('-J BW38','-J BW40').replace('PASS_BW38','PASS_BW40')
start='sed "s|$prev/bare17.o'
s=s.replace(start,b[b.index('cat >local39.f90'):b.index(start)]+start).replace('$run/io36.o $run/cache33.o','$run/wrap39.o -Wl,--wrap=compute_dvloc_ $run/io36.o $run/cache33.o')
s=s.replace('export BW38_FFT=$mode','export BW38_FFT=on LOCAL39=$mode')
check=next(l for l in b.splitlines() if 'local39.tsv' in l)
s=s.replace(' check_ph "$mode"',' check_ph "$mode"'+chr(10)+check)
s=s.replace('awk -v mode="$mode" \'$1=="FFT38_COUNTS"', '''awk -v mode="$mode" -v saved="$(tail -1 local39.tsv |awk '{print $3-$5}')" '$1=="FFT38_COUNTS"''').replace('(mode=="on" && (fw+bw!=4817 || n<2 || e>1e-10)) || (mode=="off" && fw+bw!=0)','fw+bw+saved!=4817 || n<2 || e>1e-10')
assert 'fw+bw+saved' in s and '-v saved=' in s
Path('V40/bw40.sh').write_text(s)
