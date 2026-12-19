from pathlib import Path
p=Path('V39')
s=Path('V37/bw37.sh').read_text().replace('bw37','bw39').replace('BW37-','BW39-').replace('-J BW37','-J BW39').replace('PASS_BW37','PASS_BW39')
s=s.replace('export BW37_DV=$mode','export BW37_DV=on LOCAL39=$mode').replace('if(m=="off"){if(seen||checks)exit 12}','if(0){exit 12}')
patch="""cat >local39.f90 <<'END39'
"""+(p/'local39.f90').read_text()+"""END39
gfortran -O3 -ffree-line-length-none "${mods[@]}" -c local39.f90
objcopy --redefine-sym local39_=__wrap_compute_dvloc_ --redefine-sym real39_=__real_compute_dvloc_ local39.o wrap39.o
"""
s=s.replace('sed "s|$prev/bare17.o',patch+'sed "s|$prev/bare17.o').replace('$run/io36.o $run/cache33.o','$run/wrap39.o -Wl,--wrap=compute_dvloc_ $run/io36.o $run/cache33.o')
s=s.replace(' check_ph "$mode"',""" check_ph "$mode"
 awk -v m="$mode" '$1=="LOCAL39"{c=$2;h=$3;n=$4;t=$5;e=$6}END{print m,c,h,n,t,e;if(c!=883||(m=="on" && (h<600||t<1||e>1e-12))||(m=="off"&&h))exit 39}' "$mode/ph.out" |tee -a local39.tsv""")
(p/'bw39.sh').write_text(s)
