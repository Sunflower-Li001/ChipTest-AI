"""只读构建离线回放；真实模型只对完整批次评分，不写历史或控制设备。"""
import io

import pandas as pd

import chiptest_service as service


def prepare(family, name, expected_model_hash=None, expected_dataset_signature=None):
    service.family_check(family)
    signature = service.dataset_signature(family)
    if expected_dataset_signature and signature != expected_dataset_signature:
        raise service.ModelChanged("数据版本已变化，请重新准备回放。")
    raw = service.default_csv(family, signature)
    result = service.detect(family, name, raw, False, expected_model_hash)
    df = pd.read_csv(io.BytesIO(raw))
    events = []
    if family == "real":
        outcomes = {int(row["MaterialID"]): row for row in result["records"]}
        groups = df.groupby(["MaterialID", "StepID"], sort=True)
        means = groups[service.FEATURES].mean()
        counts = groups.size()
        steps = sorted(int(value) for value in df["StepID"].unique())
        for (material, step), row in means.iterrows():
            events.append({"identifier": str(int(material)), "step": int(step),
                "readings": {column: float(row[column]) for column in service.FEATURES},
                "raw_count": int(counts.loc[(material, step)]),
                "outcome": outcomes[int(material)] if int(step) == steps[-1] else None})
        order = "批次编号升序 → 步骤编号升序；步骤值为该步骤原始记录均值"
        source = "ST-AWFD D2 · 真实制造过程"
        features = service.FEATURES
    else:
        # 模拟样本按文件行序展示；不伪造与真实晶圆图像的配对。
        bundle, _ = service.bundle_for(family, name)
        features = bundle["columns"]
        steps = [1]
        for original, outcome in zip(service.records(df), result["records"]):
            events.append({"identifier": outcome["sample_id"], "step": 1,
                "readings": {column: float(original[column]) for column in features},
                "raw_count": 1, "outcome": outcome})
        order = "模拟测试文件原始行序；每个事件为一条完整电气样本"
        source = "模拟电气测试 · synthetic"
    if service.dataset_signature(family) != signature:
        raise service.ModelChanged("准备期间数据已变化，请重新准备回放。")
    if service.bundle_for(family, name)[1] != result["model_hash"]:
        raise service.ModelChanged("准备期间模型已变化，请重新准备回放。")
    for index, event in enumerate(events, 1):
        event["sequence"] = index
    return {"family": family, "source": source, "order": order, "steps": steps,
        "features": features, "events": events, "event_count": len(events),
        "item_count": result["count"], "model_name": name, "model_hash": result["model_hash"],
        "model_version": result["model_version"], "file_hash": result["file_hash"],
        "dataset_signature": signature, "saved": False,
        "threshold": float(service.bundle_for(family, name)[0]["threshold"]) if family == "real" else None}
