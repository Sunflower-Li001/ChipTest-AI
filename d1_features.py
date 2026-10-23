"""D1 专用批次聚合；固定依据实际文件的步骤，不借用 D2 特征或权重。"""
import numpy as np
import pandas as pd

from chiptest_service import InputError

CORE = [1, 2, 4, 6, 7]
OPTIONAL = [-2, -1]
FEATURES = [f"feature_{i}" for i in range(1, 16)]
COLUMNS = [f"{f}_step_{s}" for f in FEATURES for s in CORE]


def aggregate(frame, strict=True):
    required = ["MaterialID", "StepID", *FEATURES]
    if set(required) - set(frame):
        raise InputError("D1 缺少批次、步骤或 feature_1～feature_15；不能使用 D2/SECOM 模板。")
    unexpected = set(frame) - set(required + ["duration_ms", "is_test", "target"])
    if unexpected:
        raise InputError("D1 含未知字段：" + "、".join(sorted(unexpected)))
    if not 1 <= len(frame) <= 700000:
        raise InputError("D1 数据不能为空，且最多 700000 行。")
    data = frame[required].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(data.to_numpy(dtype=float)).all():
        raise InputError("批次、步骤和特征不能有空白、非数字或无穷值。")
    for column in ["MaterialID", "StepID"]:
        if (data[column] != np.floor(data[column])).any() or (data[column].abs() >= 2**63).any():
            raise InputError("批次和步骤编号必须为可表示的整数。")
        data[column] = data[column].astype("int64")
    if not set(data.StepID) <= set(CORE + OPTIONAL):
        raise InputError("D1 步骤不符合当前协议；原始文件使用 1/2/4/6/7 及可选 -1/-2。")
    if not 1 <= data.MaterialID.nunique() <= 6000:
        raise InputError("单次最多 6000 个 D1 批次。")
    core = data[data.StepID.isin(CORE)]
    means = core.groupby(["MaterialID", "StepID"], sort=True)[FEATURES].mean().unstack("StepID")
    means.columns = [f"{f}_step_{int(s)}" for f, s in means.columns]
    means = means.reindex(index=sorted(data.MaterialID.unique()), columns=COLUMNS)
    incomplete = means.index[means.isna().any(axis=1)].tolist()
    if incomplete and strict:
        raise InputError(f"有 {len(incomplete)} 个批次缺少必要步骤，不能将不完整批次填补后冒充完整检测。")
    return means.drop(index=incomplete), [int(v) for v in incomplete]
