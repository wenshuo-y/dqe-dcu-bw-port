# DM-QE / Z100SM

自 V25 起，曙光项目根目录为 /work/home/ac3zi3gllm/DM-QE-DCU。提交文件、日志和新建运行目录均放在该处。不要改写旧的 ph24.link 或覆盖旧版 ph.x。

V25 复用以下目录，请保留。

- Ag888.6G4B6Psb 提供 8×8×8 SCF、Γ 点输入与赝势
- Ag888-v24-51730871.VBPlMC 提供对照库、目标文件及链接模板
- QE-Z100SM-v1/run-51472485.zvh4lE 提供 QE 静态库、主程序对象和 bridge.o
- Ag-v8/AgLi3H3-51481883.5Hktda 和 ag-v10-51504172.eI3bog 提供对称性及 FFT 组件
- 外部 MKL 仍使用 /work/home/ac3zi3gllm/apprepo/dpgen/v0.12.1-python39/app/dpgen-v0.12.1/lib

V25 仅需上传 qe-agli-v25-888.slurm。在项目根目录执行 sbatch qe-agli-v25-888.slurm。结果为 Ag888-v25-作业号.随机后缀 和 Ag888-v25-作业号.log。用 PASS_V25_888 判断验收。对比 summary.tsv、cg-profile.tsv、maps.tsv、matrix-check.tsv、frequencies.tsv。
 
V26 在同一项目目录执行 sbatch qe-agli-v26-888.slurm。脚本内含 V25、V26 两版 CG 源码，复用 V24 链接模板和原有 SCF。新增 potential.tsv 记录局域势逻辑读取量，实测对比见 cg-profile.tsv 和 summary.tsv。

V27 在项目根目录执行 sbatch qe-agli-v27-888.slurm。以 V25 为对照，V27 尝试投影与 FFT 并行。stream.tsv 记录投影流平均用时，path.tsv 记录从网格准备到两路汇合的平均耗时。cg-profile.tsv 中 projection_or_join 对 V25 是串行投影时间，对 V27 是主流等待投影的时间。优先比较 summary.tsv 中声子总耗时。

V28 在项目根目录执行 sbatch qe-agli-v28-888.slurm。复用同一份 SCF，在单张 DCU 上顺序比较 V27 与 V28 的 Γ 声子。第 10 个 CG 搜索方向起使用单精度 FFT 和局域势乘法，双精度复核与修正。查看 summary.tsv、mixed.tsv、matrix-check.tsv 和 frequencies.tsv。PASS_V28_888 表示通过校验，是否加速另看耗时。

V29 上传 qe-agli-v29-888.slurm 到 /work/home/ac3zi3gllm/DM-QE-DCU 后执行 sbatch qe-agli-v29-888.slurm。同一 SCF，8³ Γ，tr2_ph=1e-16。V27 双精度对照与 V29 无 LOWG 的混合精度 CG 各跑一次，按能带残差下降 1e-4 或满足容差后统一双精度复核。结果自动生成 Ag888-v29-作业号.随机后缀.tar.gz 和 Ag888-v29-作业号.log。查看 summary.tsv、per-solve.tsv、mixed.tsv、residual.tsv、matrix-check.tsv、frequencies.tsv。残差比使用预条件范数。PASS_V29_888 仅表示脚本校验通过。

V30 在 DM-QE-DCU 目录提交 sbatch qe-agli-v30-888.slurm。两版使用 1e-20，V30 在内层残差下降至 1e-5 倍或达到容差时复核。验收线未放宽。与同次 V27 比较性能，refinement.tsv 记录重启及复核，matrix-check.tsv 添加相对误差。下载 Ag888-v30-作业号.随机后缀.tar.gz 及同作业号日志。
