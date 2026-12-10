# 从本地仓库到可引用的公开代码（操作指南）

本地仓库已经准备好（`evalprotocol-release/`，23 个已提交文件，14 项测试通过，演示可复现）。
你只需要做 **三步**，就能拿到论文里要填的两个值：GitHub 仓库地址和 Zenodo DOI。

---

## 第一步：在 GitHub 建仓库并推送（约 5 分钟）

1. 打开 https://github.com/new，登录你的 GitHub 账号。
2. Repository name 填 `evalprotocol`（或你想要的名字）。
3. **不要**勾选 "Add a README file"、".gitignore"、"license"——
   这三个文件本地已经准备好了，勾选会造成冲突。
4. 选择 Public（论文可复现必须是公开仓库），点 Create repository。

创建后 GitHub 会显示一段命令，在 Git Bash 里执行（把 `rainBro-max` 换成你的 GitHub 用户名）：

```bash
cd D:\matlab\locationPy\evalprotocol-release
git remote add origin https://github.com/rainBro-max/evalprotocol.git
git branch -M main
git push -u origin main
```

如果 push 时要求登录：GitHub 已不再接受账号密码，需要用 **Personal Access Token**。
在 https://github.com/settings/tokens 生成（勾选 `repo` 权限），把 token 当作密码粘贴。

推送完成后，浏览器打开 `https://github.com/rainBro-max/evalprotocol` 确认文件都在。

---

## 第二步：用 Zenodo 给仓库归档，拿到 DOI（约 10 分钟）

Zenodo 是 CERN 运营的长期存档平台，会给软件分配正式 DOI，期刊普遍认可。

1. 打开 https://zenodo.org，点右上角 Log in，选择 **GitHub** 登录并授权。
2. 进入 https://zenodo.org/account/settings/github/，
   在仓库列表里找到 `rainBro-max/evalprotocol`，把开关打开（Enable）。
   **注意**：Zenodo 不是开关一开就归档，而是靠 GitHub 的 Release 事件触发
   （设置页第三步原文："Go to GitHub and create a release. Zenodo will
   automatically receive and process your release."）。
3. 去 GitHub 创建 Release：打开
   https://github.com/rainBro-max/evalprotocol/releases →
   **Draft a new release** →
   - Tag version：新建标签 `v0.1.0`
   - Release title：`v0.1.0 - Initial release`
   - Description：`First public release of EvalProtocol with synthetic and ACL case studies.`
   - 点 **Publish release**。
4. 稍等片刻，打开 https://zenodo.org/me/deposits，会看到一个由该 Release
   自动生成的 deposit。点它进入编辑页，核对：
   - **Title**：由仓库信息填充，可保留。
   - **Authors**：会自动读取仓库根目录的 `CITATION.cff`，应显示 `Han, Wuwei`。
     若显示 `Anonymous`，说明用的是旧版本，请先更新 CITATION.cff 并重新发 Release。
     **DOI 一旦发布，作者元数据永久固定，务必 Publish 前核对。**
   - **Description**：可填
     `Reference implementation of the evaluation protocol described in the manuscript submitted to Measurement Science and Technology. Includes truth isolation, disjoint splits, budget accounting, paired inference and claim auditing.`
   - **License**：选 MIT（和仓库 LICENSE 一致）。
   - **Keywords**：evaluation protocol, reproducibility, truth isolation, paired inference。
5. 点 **Save draft**，然后点 **Publish**。
   - 第一次发布后 DOI 就固定了，形如 `10.5281/zenodo.12345678`。
   - 记下这个 DOI，这就是论文里的 `CODE_DOI_PLACEHOLDER` 要替换的值。

> 说明：Zenodo 会同时给两个 DOI —— 带版本号的是具体某一版，不带版本号的是 concept DOI。
> 论文里建议用 **concept DOI**（形如 `10.5281/zenodo.1234567`），
> 这样以后你更新代码发新版，引用仍然指向最新版本。

---

## 第三步：把 DOI 和地址填回仓库与论文

### 3.1 更新仓库元数据

作者已写入 `CITATION.cff`（`Han, Wuwei`，无单位）。拿到 DOI 后只需把 `url` 字段
的占位改成真实 DOI：

```yaml
url: "https://doi.org/10.5281/zenodo.你的DOI"
```

然后提交：

```bash
cd D:\matlab\locationPy\evalprotocol-release
git add CITATION.cff
git commit -m "Add real author and DOI metadata"
git push
```

（改完后记得在 GitHub 上再点一次 Zenodo 的 "Publish new version"，让 DOI 元数据同步。）

### 3.2 更新论文

把下面两个值告诉我，我直接替换进论文并重新生成 Word：

1. GitHub 仓库地址（例如 `https://github.com/zhangsan/evalprotocol`）
2. Zenodo DOI（例如 `10.5281/zenodo.12345678`）

对应论文里的两处标记：

| 论文中的标记 | 替换成 |
|---|---|
| `CODE_REPOSITORY_URL_PLACEHOLDER` | `https://github.com/rainBro-max/evalprotocol` |
| `CODE_DOI_PLACEHOLDER` | `https://doi.org/10.5281/zenodo.你的DOI` |

---

## 常见坑

- **CITATION.cff 不生效**：检查文件是否在仓库根目录、YAML 缩进是否为空格（不能用 Tab）。
  正确时 GitHub 仓库首页右侧会出现 "Cite this repository" 按钮。
- **Zenodo 里看不到仓库**：确认用的是 GitHub 账号登录 Zenodo，且已在 GitHub 设置页开启该仓库。
- **push 被拒**：先 `git pull --rebase origin main` 再 push；或检查 token 权限是否包含 `repo`。
- **提交后才发现漏文件**：本地改完重新 `git add -A && git commit && git push` 即可，
  Zenodo 上点 "Publish new version" 会生成一个新版本号 DOI，但 concept DOI 不变。
- **作者署名**：现在 LICENSE 和 CITATION.cff 里都是占位作者，正式发布前务必改成真实信息。
