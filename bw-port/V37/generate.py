from pathlib import Path

here = Path(__file__).resolve().parent
s = (here.parent / "V36" / "bw36.sh").read_text()
cpp = (here / "dv37.cpp").read_text()
f90 = (here / "dv37.f90").read_text()

s = s.replace("BW36", "BW37").replace("bw36", "bw37").replace("qebw36", "qebw37")

old = 'export LD_LIBRARY_PATH="$prev:$r/lib:$r/hip/lib:${LD_LIBRARY_PATH:-}"'
assert s.count(old) == 1
s = s.replace(old, 'export LD_LIBRARY_PATH="$run:$prev:$r/lib:$r/hip/lib:${LD_LIBRARY_PATH:-}"')

marker = "mods=()\n"
assert s.count(marker) == 1
sources = "cat >dv37.cpp <<'DV37CPP'\n" + cpp + "DV37CPP\ncat >dv37.f90 <<'DV37F90'\n" + f90 + "DV37F90\n"
s = s.replace(marker, sources + marker)

old = 'gfortran -O2 -ffree-line-length-none -I"$prev" "${mods[@]}" -c loc35.f90 -o loc35.o'
assert s.count(old) == 1
add = old + r'''
clang++ -std=c++17 -O2 -fPIC -shared -x hip --offload-arch=gfx936 --hip-link \
  -I"$r/include" -I"$r/hip/include" -L"$r/lib" -L"$r/hip/lib" \
  dv37.cpp -lhipfft -o libdv37.so
gfortran -O2 -ffree-line-length-none -I"$prev" "${mods[@]}" -c dv37.f90 -o dv37.o
objcopy --redefine-sym dv37_=__wrap___dfpt_dev_grid_MOD_dfpt_dev_dv_of_drho dv37.o wrap37.o
nm wrap37.o | awk '$3=="__wrap___dfpt_dev_grid_MOD_dfpt_dev_dv_of_drho"{ok=1}END{exit !ok}'
'''.replace("$", "$")
s = s.replace(old, add)

old = "--wrap=__uspp_init_MOD_init_us_2 -o $run/bw37.x |"
assert s.count(old) == 1
s = s.replace(old, "--wrap=__uspp_init_MOD_init_us_2 $run/wrap37.o $run/libdv37.so -Wl,--wrap=__dfpt_dev_grid_MOD_dfpt_dev_dv_of_drho -o $run/bw37.x |")

old = 'nm bw37.x | awk \'$3=="__wrap_vloc_psi_k_acc_"{ok=1}END{exit !ok}\''
assert s.count(old) == 1
s = s.replace(old, old + '\nnm bw37.x | awk \'$3=="__wrap___dfpt_dev_grid_MOD_dfpt_dev_dv_of_drho"{ok=1}END{exit !ok}\'')

old = 'for lib in cg30 sym6 fft9 proj16;do grep -F "$prev/lib$lib.so" bw37.ldd;done'
assert s.count(old) == 1
s = s.replace(old, old + '\ngrep -F "$run/libdv37.so" bw37.ldd')

old = "sed 's|v27/|off/|g;s|v30/|on/|g' \"$prev/compare16.sh\" >compare36.sh"
assert s.count(old) == 1
s = s.replace(old, "sed 's|v27/|off/|g;s|v30/|on/|g' \"$prev/compare16.sh\" >compare37.sh")
s = s.replace("bash compare36.sh |tee matrix-check.tsv", "bash compare37.sh |tee matrix-check.tsv")

old = "printf 'mode\\tget_save_calls\\tget_save_GB\\tget_save_s\\tdavcio_calls\\tdavcio_GB\\tdavcio_s\\tpeak_RSS_MiB\\n' >buffers.tsv"
assert s.count(old) == 1
s = s.replace(old, old + "\nprintf 'mode\\tdevice_calls\\tbatched_ffts\\tdevice_s\\tchecks\\tmax_abs\\tmax_rel\\n' >dv37.tsv")

start = s.index("for mode in off on;do\n")
end_marker = ' mkdir "$scratch/$mode"\n'
end = s.index(end_marker, start)
new_head = '''for mode in off on;do
 export BW35_LOC=on
 export BW37_DV=$mode
 echo "Starting $mode $(date)"
 mkdir "$mode"
 sed '/^[[:space:]]*&inputph/a\\ reduce_io=.true.' ph.in >"$mode/ph.in"
 grep -Fq 'reduce_io=.true.' "$mode/ph.in"
 sed '/reduce_io=/d' "$mode/ph.in" |cmp - ph.in
'''
s = s[:start] + new_head + s[end:]

old = 'END{if(rss<=0||b<=0||bb<=0||(m=="off"&&d<=0))exit 40'
assert s.count(old) == 1
s = s.replace(old, 'END{if(rss<=0||b<=0||bb<=0)exit 40')

old = ' if(ncache!=1||bad||cache<=0||(m=="off" && t["davcio"]<=0)||!("write_rec" in t)||c<=a)exit 5'
assert s.count(old) == 1
s = s.replace(old, ' if(ncache!=1||bad||cache<=0||!("write_rec" in t)||c<=a)exit 5')

needle = "done\n paste off/freq on/freq"
assert s.count(needle) == 1
stats = r''' awk -v m="$mode" '
 /^BW37_DV /{
  for(i=1;i<=NF;i++){p=index($i,"=");if(p){k=substr($i,1,p-1);v[k]=substr($i,p+1)}}
  calls=v["calls"]+0;ffts=v["ffts"]+0;sec=v["seconds"]+0;seen=1
 }
 /^BW37_DV_CHECK /{
  if(NF!=7)exit 14
  checks++;if($4+0>abs)abs=$4+0;if($5+0>rel)rel=$5+0
 }
 END{
  if(m=="off"){if(seen||checks)exit 12}
  else if(!seen||calls!=84||ffts!=calls*7||sec<=0||checks<3||rel>1e-9)exit 14
  printf "%s\t%d\t%d\t%.6f\t%d\t%.6e\t%.6e\n",m,calls,ffts,sec,checks,abs,rel
 }' "$mode/ph.out" |tee -a dv37.tsv
done
printf 'mode\tdv_cpu_s\tdv_wall_s\tcalls\n' >dv_timers.tsv
for mode in off on;do awk -v m="$mode" '
 $1=="dv_of_drho"{
  for(i=1;i<=NF;i++){
   if($i=="CPU"){cpu=$(i-1);gsub(/s$/,"",cpu)}
   if($i=="WALL"){wall=$(i-1);gsub(/s$/,"",wall)}
   if($i=="("){calls=$(i+1);gsub(/[^0-9]/,"",calls)}
  }
 }
 END{if(calls<=0)exit 15;printf "%s\t%.4f\t%.4f\t%d\n",m,cpu+0,wall+0,calls}
 ' "$mode/ph.out" |tee -a dv_timers.tsv;done
paste off/freq on/freq'''
s = s.replace(needle, stats)

old = '''awk 'NR==2{a=$5;d=$7}NR==3{printf "davcio calls %d -> %d, saved %.4fs\\n",a,$5,d-$7;if($5>=a)print "NOTICE: no reduction in davcio calls"}' buffers.tsv'''
assert s.count(old) == 1
s = s.replace(old, '''awk 'NR==3{printf "DV calls %d, batched FFTs %d, device %.3fs, checks %d, max rel %.3e\\n",$2,$3,$4,$5,$7}' dv37.tsv''')
assert "PASS_BW37_888" in s
(here / "bw37.sh").write_text(s, newline="\n")
print("wrote", here / "bw37.sh", len(s))
