"""SECOM 独立真实质量研究基线；匿名测量不得改称电压/温度，不写原历史库。"""
from functools import lru_cache
import hashlib
import io
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from chiptest_service import InputError, ModelChanged, LOCK, PROJECT, records

RUN = PROJECT / "results/secom_quality_v1"
NAMES = ("LogisticRegression", "RandomForest")
FEATURES = [f"measurement_{index:03d}" for index in range(1, 591)]
MAX_BYTES = 8 * 1024 * 1024


def catalog():
    experiment = json.loads((RUN / "experiment.json").read_text(encoding="utf-8"))
    return {**experiment, "test_sha256": hashlib.sha256((RUN / "test.csv").read_bytes()).hexdigest()}


@lru_cache(maxsize=4)
def unpack(raw):
    return joblib.load(io.BytesIO(raw))


def model_for(name, expected_hash=None):
    if name not in NAMES:
        raise InputError("未知的 SECOM 质量模型。")
    info = next(item for item in catalog()["models"] if item["name"] == name)
    raw = (RUN / (name + ".joblib")).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != info["sha256"] or (expected_hash and digest != expected_hash):
        raise ModelChanged("SECOM 模型版本不一致，请重新加载实验。")
    bundle = unpack(raw)
    if bundle["name"] != name or bundle["data_source"] != "UCI-SECOM" or bundle["input_columns"] != FEATURES:
        raise RuntimeError("SECOM 模型身份或结构错误。")
    return bundle, digest


def test_csv(expected_hash=None):
    raw = (RUN / "test.csv").read_bytes()
    if expected_hash and hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ModelChanged("SECOM 测试数据已改变，请重新加载。")
    return raw


def detect(name, raw, expected_hash=None):
    if not raw or len(raw) > MAX_BYTES:
        raise InputError("CSV 为空或超过 8 MiB。")
    try:
        frame = pd.read_csv(io.BytesIO(raw))
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise InputError("请使用 UTF-8 编码的 SECOM 模板 CSV。") from error
    if not 1 <= len(frame) <= 5000:
        raise InputError("单次支持 1～5000 条 SECOM 记录。")
    if set(FEATURES) - set(frame.columns) or set(frame.columns) - set(FEATURES + ["record_id", "timestamp", "quality_label"]):
        raise InputError("列结构不符，请使用本页 SECOM 模板；不接受 D2 或七项电气 CSV。")
    original = frame[FEATURES]
    numeric = original.apply(pd.to_numeric, errors="coerce")
    if (original.notna() & numeric.isna()).any().any() or np.isinf(numeric.to_numpy()).any():
        raise InputError("测量列只能包含有限数字或缺失值。")
    if numeric.isna().all(axis=1).any():
        raise InputError("不能对全部测量均缺失的记录作质量判断。")
    ids = frame["record_id"].astype("string").str.strip() if "record_id" in frame else pd.Series([f"UPLOAD_{i:04d}" for i in range(1, len(frame) + 1)])
    if ids.isna().any() or ids.str.strip().eq("").any() or ids.str.len().gt(80).any() or ids.duplicated().any():
        raise InputError("记录编号必须非空、唯一，且最多 80 字。")
    with LOCK, threadpool_limits(limits=1):
        bundle, digest = model_for(name, expected_hash)
        scores = bundle["model"].predict_proba(numeric[bundle["columns"]])[:, 1]
    if not np.isfinite(scores).all():
        raise RuntimeError("SECOM 评分出现无效值。")
    result = pd.DataFrame({"record_id": ids.astype(str), "failure_score": scores,
        "prediction": np.where(scores >= bundle["threshold"], "预测失败", "预测通过"),
        "missing_fraction": numeric.isna().mean(axis=1), "model_name": name, "model_hash": digest})
    if "timestamp" in frame:
        result["timestamp"] = frame.timestamp
    if "quality_label" in frame:
        if not frame.quality_label.isin([-1, 1]).all():
            raise InputError("提供标注时，quality_label 只能为 -1（通过）或 1（失败）。")
        result["provided_label"] = frame.quality_label.map({-1: "通过", 1: "失败"})
    return {"records": records(result), "count": len(result), "predicted_failures": int((scores >= bundle["threshold"]).sum()),
        "threshold": bundle["threshold"], "model_hash": digest, "file_hash": hashlib.sha256(raw).hexdigest(), "saved": False,
        "scope": "真实制造质量研究基线，误报较多，仅辅助复核；模型得分未经概率校准。"}
