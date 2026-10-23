# 第三方数据与资源来源

本文件整理项目已有来源证据；不是将第三方资产重新许可为原创代码。模拟数据、固定研究指标和真实工业记录须保持身份区分。

## ST-AWFD D1 / D2

- 引用：Furnari G, Vattiato F, Allegra D, Milotta FLM, Orofino A, Rizzo R, De Palo RA, Stanco F. *An Ensembled Anomaly Detector for Wafer Fault Detection*. Sensors 2021, 21(16), 5465. https://doi.org/10.3390/s21165465
- 目录：`data/st_awfd/`，模型与实验：`results/st_awfd_*`。
- 原许可：**CC BY-NC-SA 4.0**。保留 [完整原许可](data/st_awfd/source_evidence/LICENSE) 与 [原作者说明](data/st_awfd/source_evidence/README.md)。本项目预处理、聚合特征与独立模型不冒充原作者的实验结果。
- 不将这些数据标为可任意商用；对数据改编、分享须遵守原署名、非商业和相同方式共享要求。

## SECOM

- 作者：Michael McCann、Adrian Johnston。
- 发布页：https://archive.ics.uci.edu/dataset/179/secom ，DOI：https://doi.org/10.24432/C54305 。
- 记录许可：CC BY 4.0；证据：[source.json](data/secom/source.json)。
- 处理：匿名测量的缺失值/特征预处理、按时间划分及独立研究模型。不是可命名的电气故障标签。

## Carinthia / Carinthia-S

- 当前使用的真实 SEM 图像为 Carinthia v2：https://zenodo.org/records/10715190 ，证据：[source.json](data/carinthia/source.json)。原始系列记录：https://zenodo.org/records/10696644 。
- 专家掩膜：https://zenodo.org/records/16895427 。Carinthia-S 记录作者为 Corinna Kofler、Vahidin Hasić。
- 发布元数据记录许可为 CC BY 4.0；原发布元数据与作者信息随 `data/carinthia/source.json`、`data/carinthia_s/source_metadata.json` 保留。
- 处理：图像去重检查、边缘裁剪、固定划分、特征分类训练。专家掩膜为公开标注，非本项目预测生成；Carinthia-S 图像不重复计入样本规模。

## BOSCH 刻蚀过程与终测

- 发布页：https://zenodo.org/records/17122442 ，DOI：https://doi.org/10.5281/zenodo.17122442 。
- 作者全表与标题见 `data/process_sources/bosch_17122442/record.json`，许可 CC BY 4.0。
- 下载及校验证据：[download_audit.json](data/process_sources/download_audit.json)。
- 当前只使用已归档的过程/终测文件，不声称拥有或使用全部 OES 光谱。配对、聚合及隔离记录位于 `data/bosch_v1/`，模型是本项目独立研究产物。

## 其他公开工艺资料

`data/process_sources/` 保留 ALD/ALE schema、光刻作者页等检索证据。采用/排除判断见 `research_decisions.json`，各来源元数据保留原许可。这些资料没有被包装成同片真实三工序配对数据。

## 预训练视觉资源与软件依赖

- torchvision 模型资源及权重入口：https://docs.pytorch.org/vision/stable/models.html 。下载资源位于 `data/pretrained/`；本项目不主张拥有原预训练权重的著作权。
- PyTorch / torchvision、scikit-learn、Streamlit、FastAPI 等软件依赖保留各自许可证。仓库提供版本清单，不打包虚拟环境或依赖的安装文件。
- `results/vision_carinthia_v1/` 包含本项目在固定图像划分上产生的分类器、特征和实验结果；不能因此抹去原数据与预训练资源的许可条件。

公开发布前应按每项资产的原始许可核查署名与再分发条件；不要给整个数据目录统一套用 MIT 等代码许可证。
