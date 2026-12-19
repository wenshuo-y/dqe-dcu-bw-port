# V46–V55 优化计划：先同名小项，后结构性大项

基线：V45 on，PHONON 120.35 s（QE WALL）/ 121.13 s（外部墙钟）；A800 mixed 72.61 s；差 47.74 s（1.66×）。
数据与拆分见 `docs/V45-vs-A800.md`、`bw-port/V45-vs-A800.csv`。

## 阶段一：同名小项（V46–V50）

目标：把 V45 与 A800 同名、叶级不重复的差距约 9.6 s + V33 缓存 2.88 s（合计 ~12.5 s）收回 8–10 s，
PHONON 120.35 → **~110–112 s**（1.52–1.55× A800）。

| 版本 | 目标项（V45 s → A800 s） | 主要改法 | 预期收益 | 开关 / 回退 |
|---|---|---:|---|---|
| **V46** | `init_us_2` 缓存：V33_CACHE 2.88 + init_us_2 0.73（A800 0.10） | cache33.c 命中路径每次 memcpy 5.3 MB × 3534 次 ≈ 18.8 GB。① 连续同 slot 命中且 out 未被改写时跳过 memcpy（加轻量样本校验）；② 不可能跳过时按 n=npwq 行数而非 ld 行数拷；保留 64 次抽样真算 memcmp | −2.0~2.8 s | BW46_CACHE=on/off；V33 计数必须与 V45 一致 |
| **V47** | `fft` 2.02 / `ffts` 1.40 / `calbec` 1.82（A800 0.62 / 0.23 / 0.74） | 先用 clock 调用栈定位剩余 617/3998/873 次调用者（calbec 多出的 ~488 次来自 ch_psi 复核的 h_psi）；剩余 fft/ffts 搬到 V38 的 GPU FFT 批路径，calbec 的 β 投影走 rocBLAS 批量 | −2.5~3.5 s | BW47_FFT2=on/off |
| **V48** | `dvqpsi_us` 2.11（含 dvqpsi_us_on 0.84）/ `dv_of_drho` 0.82 / `drhodv` 0.87 / `drhodvloc` 0.23（A800 0.81 / 0.27 / 0.59 / 0.02） | 核对 dvqpsi_us 的 736 次调用与 A800 7 次的差别（是否可并批）；dv_of_drho 的 93 次里 9 次是 CPU 抽检；drhodv 的 7 次 hook 循环下放 | −1.5~2.0 s | BW48_POST=on/off |
| **V49** | `ef_shift` 1.70（A800 0.69，84 次 × 20 ms） | 每次 fwfft/invfft('Rho') 密集网格 + zaxpy；把 3 个 perturb 的 FFT 合批、zaxpy 下放，去 host 往返 | −0.8~1.0 s | BW49_EFS=on/off |
| **V50** | `dynmat0` 1.13（含 dynmat_us 0.91 → dynus_nl 0.81、d2ionq 0.22、dynus_loc 0.10） + `phq_init` 1.68 / `init_vloc` 0.24 / `phq_setup` 0.24 | 一次性块：dynus_nl 的原子对循环写 kernel 或至少 -O3 向量化；phq_init 分段打点找 1.68 s 的去处 | −1.0~1.5 s | BW50_INIT=on/off |
| （可选项） | `ch_psi` 复核 4.54 s（278 次 × 16 ms，每 32 次 solve 一次真残差） | 降频到每 128 次（~72 次）→ −3.3 s；或仅 speed 模式放开，默认保持验证强度 | 0 或 −3.3 s | 单独 env，默认关 |

注：上表各项按叶级计，不重复计嵌套（如 dynmat_us/dynus_nl 不另算）；不同项发生在不同层，收益不做严格相加。

## 阶段二：结构性大项（V51–V55）

目标：在阶段一基础上再 −18~24 s，PHONON → **~88–92 s**（1.21–1.27× A800）。

| 版本 | 目标（V45 s → A800 口径） | 主要改法 | 预期收益 |
|---|---|---|---:|
| **V51** | cgsolve Fortran 包装 **8.03 s**（cgsolve 76.91 = run19 64.34 + ch_psi 4.54 + 包装 8.03） | run19 接口加 leading dimension（像已有 ldu/ldev）直接吃 diag、b、x，删掉 `pre=diag(:n,:)`、`xx=x(:n,:)`、`bb=b(:n,:)`、`x(1:n,:)=xx` 四份拷贝（~8 MB/次 × 8820 ≈ 70 GB）；`map(i)=…` 按 current_k（35 个）缓存 | −5~7 s |
| **V52** | `ortho` **8.95 s**（8821 次 × 1.01 ms；A800 融在 dfptd_cg 内） | apply41 的两次 zgemm（b×m×n, n×m×b）与投影流/ CG 的 finish、direction 合并到同一 stream 批；目标把 host 往返 + 小矩阵 zgemm 开销压掉一半 | −4~6 s |
| **V53** | `apply_dpot_b` **6.56 s**（8086 次 × 0.81 ms；A800 融在 dfptd_cg 内） | 每次对 nbnd 带做 FFT+乘 dV+FFT；按 35 k 或全部 active bands 批量化，V44 potential cache 的 device 指针直接接给 kernel | −4~5 s |
| **V54** | `incdrhoscf` **4.15 s**（8821 次 × 0.47 ms；A800 dfptd_drho 0.01） | V42 已显存累加；剩下 expand+FFT。与 apply_dpot_b / finish 共享批 FFT，或直接在设备端累加 drho 不再每次回 host | −2.5~3.5 s |
| **V55** | 结构收口：把 V30 CG 引擎 + ortho + apply_dpot + incdrhoscf 合成一次 84 调用的设备 Sternheimer 引擎（形如 A800 的 dfptd_sth 62.43） | 以 V51–V54 的单点结果为基础，做一次“整批 (nksq×npert)”驱动：一次调用跑完 35 k × 18 bands 的 CG 迭代，不再走 QE CPU 循环逐 (ik,ipert) 回调 | −4~8 s |

## 收尾/可选（V56+）

- CG 内核 64.34 vs A800 dfptd_cg 59.15（+5.19，8.8%）：FFT 前后 31.7 s（54%）是最大块——hipFFT plan 尺寸/批、fp32 覆盖率（当前 180524/198219=91%）、finish/fill/direction 融合，目标 −3~5 s。
- BW37_IO 7.07 s（A800 的 davcio+write_rec ≈ 3 s）：dpsi/dvpsi 常驻 host 或异步预取，目标 −3~4 s。

## 执行与验收约定（每个版本）

1. 以 bw45.sh 为模板生成 bwXX.sh：新增源文件与链接替换；两臂同一二进制，`BWXX_*=on/off` 门控（off 必须与上一稳定版行为逐位一致）。
2. 登录节点先过 compile-check（chk423 同法：gfortran -O2 编译、objcopy/--redefine-sym 改名 wrap、clang++ -x hip 编译）。
3. 提交单作业，两臂 off/on；跑 validate.py（7 个 dynmat.1.x.xml + freq：max_abs_delta / 频率差）与 V8_CHECK（8820）、V30_MIX、V30_RESIDUAL 检查。
4. 保留标准：收益 ≥0.3 s（>0.3%），全部验证通过，无 OOM/超时；否则回退并把结论记入 V46+ notes。
5. 通过后归档到 `BW-port/Vxx/`、更新 `BW41-4x.csv` / HISTORY / README，推送 GitHub（CI review-gates 绿）。

## 里程碑（预期）

| 节点 | PHONON | vs A800 mixed |
|---|---:|---:|
| V45 现状 | 120.35 s | 1.66× |
| V50 完成（同名小项） | ~110–112 s | ~1.52–1.55× |
| V55 完成（结构性大项） | ~88–92 s | ~1.21–1.27× |
| 收尾项后（V56+） | ~80–85 s | ~1.10–1.17× |
