"""D1 独立推理与证据导出，不写原历史、不将原图/电气数据混合。"""
from functools import lru_cache
import hashlib
import io
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from chiptest_service import PROJECT, InputError, ModelChanged, records, LOCK, parse_csv
from d1_features import aggregate, COLUMNS
from train_d1 import score

RUN = PROJECT / "results/st_awfd_d1_v1"
NAMES = ("IsolationForest", "PCA")


def catalog():
    info = json.loads((RUN / "experiment.json").read_text(encoding="utf-8"))
    return {**info, "test_sha256": hashlib.sha256((RUN / "test.csv").read_bytes()).hexdigest()}


@lru_cache(maxsize=4)
def unpack(raw):
    return joblib.load(io.BytesIO(raw))


def model_for(name, expected_hash=None):
    if name not in NAMES:
        raise InputError("未知 D1 模型。")
    info = next(item for item in catalog()["models"] if item["name"] == name)
    raw = (RUN / (name + ".joblib")).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != info["sha256"] or expected_hash and expected_hash != digest:
        raise ModelChanged("D1 模型版本已变化，请重新加载。")
    bundle = unpack(raw)
    if bundle["data_source"] != "ST-AWFD-D1" or bundle["name"] != name or bundle["columns"] != COLUMNS:
        raise RuntimeError("D1 模型身份与特征不一致。")
    return bundle, digest


def evaluate(name, matrix, expected_hash=None, truth=None):
    with LOCK, threadpool_limits(limits=1):
        bundle, digest = model_for(name, expected_hash)
        scores = score(bundle, matrix)
        deviations = np.abs(bundle["scaler"].transform(matrix))
    if not np.isfinite(scores).all():
        raise RuntimeError("D1 评分出现无效值。")
    pred = scores > bundle["threshold"]
    frame = pd.DataFrame({"MaterialID": matrix.index.astype(int), "score": scores,
        "prediction": np.where(pred, "预测异常", "预测正常"), "model_name": name, "model_hash": digest,
        "deviation_clues": ["；".join(COLUMNS[i] for i in np.argsort(-row, kind="stable")[:3]) for row in deviations]})
    if truth is not None:
        frame["dataset_label"] = np.where(truth.to_numpy() == 1, "异常", "正常")
    return {"records": records(frame), "count": len(frame), "abnormal_count": int(pred.sum()),
        "threshold": bundle["threshold"], "model_hash": digest, "saved": False,
        "source": "ST-AWFD D1", "scope": "独立过程异常研究；偏离项不是物理根因，测试异常仅2例。"}


def detect_test(name, expected_hash=None, expected_data_hash=None):
    raw = (RUN / "test.csv").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_data_hash and expected_data_hash != digest:
        raise ModelChanged("D1 测试数据版本已变化。")
    frame = pd.read_csv(io.BytesIO(raw), index_col="MaterialID")
    result = evaluate(name, frame[COLUMNS], expected_hash, frame.target)
    return {**result, "file_hash": digest, "input_kind": "official_test"}


def detect_upload(name, raw, expected_hash=None):
    matrix, _ = aggregate(parse_csv(raw))
    return {**evaluate(name, matrix, expected_hash), "file_hash": hashlib.sha256(raw).hexdigest(), "input_kind": "upload"}


@lru_cache(maxsize=1)
def template():
    # 原始完整批次，不把汇总特征文件冒充原始制造测量。
    frame = pd.read_csv(PROJECT / "data/st_awfd/source_evidence/D1/D1.csv")
    ids = sorted(frame.loc[frame.is_test.eq(1), "MaterialID"].unique())[:2]
    return frame[frame.MaterialID.isin(ids)].to_csv(index=False).encode("utf-8-sig")
