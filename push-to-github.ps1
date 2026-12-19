# 把本仓库推到 GitHub（在 D:\Codex\qe例子\dm-qe-dcu-git 下运行）
# 前置：本机已登录 GitHub（任选其一）
#   A. 已装 GitHub CLI：gh auth login          （推荐）
#   B. 用 Git Credential Manager：git push 时浏览器登录一次
#   C. 在 GitHub 先手动建一个空仓库，再把 $remote 改成它的 https 地址
#
# 用法（PowerShell）：
#   $repo = 'dqe-dcu-bw-port'        # 你自己定的仓库名
#   .\push-to-github.ps1 -Repo $repo -Visibility private

param(
  [Parameter(Mandatory=$true)][string]$Repo,
  [ValidateSet('private','public')][string]$Visibility = 'private'
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$hasGh = [bool](Get-Command gh -ErrorAction SilentlyContinue)
if ($hasGh) {
  $user = (gh api user --jq .login)
  Write-Host "GitHub user: $user"
  gh repo create "$user/$Repo" "--$Visibility" --source . --remote origin --push
  if ($LASTEXITCODE -ne 0) { throw "gh repo create/push failed" }
  Write-Host "Pushed: https://github.com/$user/$Repo"
} else {
  Write-Host "未找到 gh CLI。请先在 GitHub 网页新建空仓库 $Repo，然后执行："
  Write-Host "  git remote add origin https://github.com/<你的用户名>/$Repo.git"
  Write-Host "  git push -u origin main"
  Write-Host "（首次 push 会弹 Git Credential Manager 的浏览器登录）"
}
