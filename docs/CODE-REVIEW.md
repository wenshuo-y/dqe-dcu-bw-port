# 代码审查流程

已具备的三层审查能力（本机 DSH，desktop profile）：

1. **会话内 `/review`** —— 已安装并启用的社区插件 `@michengai/dsh-code-review`
   会启动一个独立子 Agent，读取 git 变更、相关源码和测试，返回带优先级、文件路径和行号的报告。
   - `/review` 打开范围选择（对比基准分支 / 未提交更改 / 某次提交 / 自定义要求）
   - `/review-status` 查看进度或最近报告
   - `/review-cancel` 取消
2. **GitHub PR CI** —— `.github/workflows/review-gates.yml`
   每次 push/PR 自动跑 bash 语法检查、python 语法检查、禁止提交二进制文件的检查。
   若需要真正的“模型审查”，在 GitHub 上加一个 `anthropics/claude-code-action` 或
   `openai/codex-action` 的 workflow，把 `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` 放进 repo secrets。
3. **分支保护 + CODEOWNERS** —— `.github/CODEOWNERS` 已指向仓库所有者 `@wenshuo-y`。
   分支保护（要求 1 个 approve、要求 CI 通过、禁止直接 push）需要在 GitHub Settings → Branches →
   `main` → Add branch protection rule 里手动添加。私有仓库在免费账户下此 API 返回
   `Upgrade to GitHub Pro or make this repository public to enable this feature.`（已实测，2026-12-19），
   需要 Pro 或把仓库设为 public；或者至少用 “Require status checks to pass” 的 Ruleset 版本。

## 建议的审查要点（针对本仓库 bw-port 改动）

- bash 脚本改动：`bash -n` 通过；路径/符号名与 `v30.link` 一致；`--wrap` 的符号拼写与
  `objcopy` 重命名一致；dev/on 两臂必须对称切换。
- C++/HIP 改动：有没有把宿主机指针当作显存指针；同步点是否正确；错误分支是否 `exit` 非零。
- Fortran 改动：只允许 NC / 串行 / 单 q 路径；拒绝了不支持的输入（`error stop`）；
  首调用参考值对比是否仍然生效。
- 结果改动：重新跑 `validate.py`（dynmat max abs delta < 1e-6，freq delta < 0.1 cm^-1），
  再更新 `BW41-44.csv`。
