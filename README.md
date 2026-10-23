# ChipTest-AI · 晶圆智能制造分析与工艺调优平台

面向纯软件竞赛的晶圆制造分析平台：结合真实制造数据、真实 SEM 图像与明确标识的模拟工艺，演示异常发现、视觉复核、参数调整和反馈验证。

本仓库为 **2026-10-23 绿色完整版**。包含源代码、使用的数据、19 份任务模型版本、固定实验结果与来源记录；不包含个人运行历史、虚拟环境、服务器凭据或数据库备份。此前本机和云端部署已经过独立流程验证；这不代表实体产线工业验收。

## 功能

| 模块 | 用途 |
| --- | --- |
| 总览看板 | 数据与模型规模、检测历史概况、已完成的模拟闭环摘要 |
| 制造数据分析 | ST-AWFD D2/D1 批次异常研究、SECOM 质量研究、BOSCH 刻蚀软测量 |
| 视觉缺陷检测 | 真实 SEM 单张/批量分类、解释热图、专家掩膜对照与显式保存 |
| 模拟故障诊断 | 正常、低压、漏电、时序四分类；模型比较、错判分析和建议 |
| 工艺闭环驾驶舱 | 同片光刻→刻蚀→沉积；新测量、预测、审核、模拟执行、反馈验证和回退 |
| 生产过程回放 | 揭示已评分的历史批次/步骤，不冒充设备实时采集 |
| 仿真调优实验室 | 在假设薄膜响应模型内，对比受约束调参和不调参 |
| 帮助菜单 | 左上角问号内提供作品说明、教学电压练习与著作权说明 |

## 数据和模型

| 任务 | 数据身份 | 当前任务模型数 |
| --- | --- | ---: |
| ST-AWFD D2 | 真实制造过程；固定测试 604 批 | 4 |
| ST-AWFD D1 | 另一套真实制造过程；固定测试 1807 批 | 2 |
| SECOM | 1567 条真实测量，590 个匿名特征；保留测试 314 条 | 2 |
| BOSCH | 真实刻蚀轨迹与终测；75 片有 ID 配对数据 | 2 |
| Carinthia SEM | 4591 张真实图像；保留测试 688 张 | 2 |
| 模拟电气 | 1200 条模拟记录，800/200/200 训练/验证/测试 | 4 |
| 三工序虚拟机台 | 每工序 2880 条模拟训练实验记录 | 3 |
| **合计** | 按任务训练的版本计数，不是 19 种不同算法 | **19** |

Carinthia-S 的 4591 份掩膜对应同一批图像，不能当成新增独立样本；解释热图不是模型分割结果。完整清单见 [data_inventory.json](data_inventory.json)，来源与许可见 [THIRD_PARTY.md](THIRD_PARTY.md)。

## 下载

需要 Git 和 Git LFS。请使用克隆方式下载，**不要只下载 GitHub 的普通 ZIP**，否则大型数据/权重可能只有指针。

```shell
git lfs install
git clone https://github.com/Sunflower-Li001/ChipTest-AI.git
cd ChipTest-AI
git lfs pull
```

这是私有仓库，克隆者须获得仓库访问权限。使用自己的 GitHub 登录，不共享账户密码。LFS 占用仓库所有者的存储与下载额度，本项目不修改账户计费或开通付费服务。

## 安装与启动（Windows）

使用 **Python 3.12**。模型要求匹配锁定的 scikit-learn 版本，不要随意升级依赖。

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install setuptools==78.1.0
.venv\Scripts\python.exe -m pip install -r requirements-base-lock.txt
.venv\Scripts\python.exe -m pip install -r requirements-vision.txt --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -B verify_project.py
.venv\Scripts\python.exe -B run_local.py --check
.venv\Scripts\python.exe -B run_local.py
```

启动成功后打开 **http://127.0.0.1:18802/**。API 在本机 `127.0.0.1:18801`，运行记录保存在自动创建的 `runtime/`。保持启动窗口开启，按 `Ctrl+C` 正常停止。端口被其他程序占用时不要强行结束它，可指定其他端口：

```powershell
.venv\Scripts\python.exe -B run_local.py --api-port 18901 --web-port 18902
```

Linux 同样使用 Python 3.12，虚拟环境解释器改为 `.venv/bin/python`。Windows 和 Linux CPU 环境均有既有运行验证记录，但不同机器仍需核对依赖及完成健康检查。

首次运行没有历史记录是正常的：仓库不包含原电脑或服务器的日常数据库。保存检测或完成模拟实验后才会出现记录，不预填演示历史。

## 技术栈与结构

- 网页：Streamlit、定制 CSS/SVG、Altair/Vega-Lite 图表。
- 接口：FastAPI、Uvicorn；历史和模拟状态使用 SQLite。
- 数值分析：pandas、NumPy、SciPy、scikit-learn。
- 视觉：PyTorch、torchvision，ResNet18/MobileNetV3Small 冻结骨干特征与分类器。
- 真实刻蚀源数据：NetCDF；软件闭环使用独立虚拟机台与三份代理预测器。

```text
learn_app.py / learn_api.py    网页与 API 入口
run_local.py                  本地一键启动与健康检查
chiptest_*.py                  各业务模块
pages/ / assets/ / .streamlit/ 页面入口、样式和主题
data/                         真实来源、标注、模拟数据与预训练资源
results/                      权重、划分、固定指标和逐条实验结果
data_inventory.json           当前 19 份任务模型及指纹
release_manifest.json         此上传副本的文件完整性清单
runtime/                      首次启动后生成；不进入 Git
```

## 使用边界

真实研究与模拟结果分开统计。匿名制造特征不能直接解释成电压、漏电等电气含义。SECOM、D1 的研究基线有误报或样本稀缺问题，不能据此生产放行。软件闭环没有连接实体设备，模拟达标率不能称为实际工厂良率；专家规则为待核验建议。

更多实现细节见 [CLOSED_LOOP.md](CLOSED_LOOP.md)。[DELIVERY.md](DELIVERY.md) 保留早期开发阶段的历史记录，遇到状态差异以本 README 为当前仓库说明。

上传代码不会自动运行网站，也不会改变已部署的云端服务。当前仓库没有附带服务器地址、SSH 配置或云端数据库。

## 权利说明

原创项目代码暂未指定开源许可证；私有上传不等于对外授予开源使用权。第三方数据、预训练资源与依赖保留原许可，不能用统一的项目声明覆盖。公开发布或商业使用前请逐项核对 [THIRD_PARTY.md](THIRD_PARTY.md)。
