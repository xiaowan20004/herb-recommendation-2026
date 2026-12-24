# GitHub 上传步骤

1. 登录 GitHub，在右上角选择 New repository。填写仓库名，例如 herb-recommendation-2026。选择 Public，保持 Add README、.gitignore 和 license 均不勾选，点击 Create repository。
2. 新页面选择 HTTPS，复制仓库地址，格式为 https://github.com/你的用户名/仓库名.git。
3. 在 Windows 打开 PowerShell，逐行运行以下命令。

```powershell
Set-Location -LiteralPath 'E:\WEB搜索推荐系统\Herb_Recommendation_GitHub'
git init -b main
git add .
git status
git commit -m "Add herb recommendation final solution"
```

如果提交提示缺少身份，设置 Git 用户名和邮箱，然后重试 commit。

```powershell
git config --global user.name "你的GitHub用户名"
git config --global user.email "你的GitHub邮箱"
git commit -m "Add herb recommendation final solution"
```

4. 将下面地址替换为第2步复制的实际地址，逐行运行。

```powershell
git remote add origin https://github.com/你的用户名/仓库名.git
git push -u origin main
```

按提示使用浏览器登录并完成 GitHub 身份验证。仓库约 153 MB，首次上传需要一些时间。成功后刷新仓库页面，复制浏览器地址作为报告中的代码链接。请先确认竞赛预测、权重与提交文件允许公开。
