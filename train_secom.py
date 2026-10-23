"""SECOM 独立质量判别基线；按时间划分，预处理只拟合训练集，阈值只用验证集。"""
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

PROJECT = Path(__file__).resolve().parent
RUN = PROJECT / "results/secom_quality_v1"
FEATURES = [f"measurement_{index:03d}" for index in range(1, 591)]


def load_data():
    folder = PROJECT / "data/secom/raw"
    x = pd.read_csv(folder / "secom.data", sep=r"\s+", header=None)
    labels = pd.read_csv(folder / "secom_labels.data", sep=" ", header=None, names=["label", "timestamp"])
    if x.shape != (1567, 590) or len(labels) != len(x) or set(labels.label) != {-1, 1}:
        raise ValueError("官方原始文件的实际结构与本适配器不一致。")
    x.columns = FEATURES
    frame = x.copy()
    frame.insert(0, "timestamp", pd.to_datetime(labels.timestamp, format="%d/%m/%Y %H:%M:%S"))
    frame.insert(0, "record_id", [f"SECOM_{i:04d}" for i in range(1, len(frame) + 1)])
    frame["quality_label"] = labels.label
    if x.duplicated().any() or np.isinf(x.to_numpy()).any():
        raise ValueError("需人工审计重复记录或无穷大后再建立数据划分。")
    return frame.sort_values(["timestamp", "record_id"], kind="stable").reset_index(drop=True)


def metrics(y, scores, threshold):
    pred = (scores >= threshold).astype(int)
    return {"accuracy": float(accuracy_score(y, pred)), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "failure_precision": float(precision_score(y, pred, zero_division=0)),
        "failure_recall": float(recall_score(y, pred, zero_division=0)),
        "failure_f1": float(f1_score(y, pred, zero_division=0)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "average_precision": float(average_precision_score(y, scores)),
        "confusion_matrix_pass_fail": confusion_matrix(y, pred, labels=[0, 1]).tolist()}


def main():
    if (RUN / "experiment.json").exists():
        raise ValueError("保留现有基线，不自动覆盖；新实验应使用独立目录。")
    frame = load_data()
    n = len(frame)
    a, b = int(n * .6), int(n * .8)
    while frame.loc[a, "timestamp"] == frame.loc[a - 1, "timestamp"]:
        a += 1
    while frame.loc[b, "timestamp"] == frame.loc[b - 1, "timestamp"]:
        b += 1
    splits = {"train": frame.iloc[:a].copy(), "validation": frame.iloc[a:b].copy(), "test": frame.iloc[b:].copy()}
    assert splits["train"].timestamp.max() < splits["validation"].timestamp.min() < splits["test"].timestamp.min()
    train = splits["train"]
    columns = [column for column in FEATURES if train[column].isna().mean() < .95 and train[column].nunique(dropna=True) > 1]
    RUN.mkdir(parents=True, exist_ok=True)
    protocol = {"split": "chronological 60/20/20, timestamp ties do not cross boundaries; no timestamp/id/label as model input",
        "selection": "predefined models; threshold maximizing validation balanced accuracy; test never used for selection",
        "raw_sha256": {name: hashlib.sha256((PROJECT / "data/secom/raw" / name).read_bytes()).hexdigest() for name in ("secom.data", "secom_labels.data")},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source": json.loads((PROJECT / "data/secom/source.json").read_text(encoding="utf-8")),
        "counts": {key: {"total": len(part), "fail": int(part.quality_label.eq(1).sum()),
            "pass": int(part.quality_label.eq(-1).sum()), "start": part.timestamp.min().isoformat(), "end": part.timestamp.max().isoformat()} for key, part in splits.items()},
        "features_original": 590, "features_retained_train_only": len(columns), "missing_cells": int(frame[FEATURES].isna().sum().sum()),
        "exact_duplicate_rows": 0, "note": "Official description says 591 features; raw file actually has 590 measurement columns. No invented extra variable."}
    (RUN / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    for key, part in splits.items():
        part.to_csv(RUN / (key + ".csv"), index=False)
    models = {
        "LogisticRegression": make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
            LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000, random_state=42)),
        "RandomForest": make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
            RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced_subsample", random_state=42, n_jobs=1)),
    }
    output = []
    y = train.quality_label.eq(1).astype(int)
    val_y = splits["validation"].quality_label.eq(1).astype(int)
    test_y = splits["test"].quality_label.eq(1).astype(int)
    for name, model in models.items():
        with threadpool_limits(limits=1):
            model.fit(train[columns], y)
            validation_scores = model.predict_proba(splits["validation"][columns])[:, 1]
            options = [(float(balanced_accuracy_score(val_y, validation_scores >= threshold)), -abs(float(threshold) - .5), float(threshold))
                       for threshold in np.linspace(.01, .99, 99)]
            threshold = max(options)[2]
            validation = metrics(val_y, validation_scores, threshold)
            # 两个模型与所有选择规则已预先确定；测试集只在这里评估。
            scores = model.predict_proba(splits["test"][columns])[:, 1]
        evaluation = metrics(test_y, scores, threshold)
        bundle = {"model": model, "name": name, "columns": columns, "input_columns": FEATURES,
            "threshold": threshold, "data_source": "UCI-SECOM", "version": "secom_quality_v1"}
        joblib.dump(bundle, RUN / (name + ".joblib"))
        rows = [{"record_id": row.record_id, "timestamp": row.timestamp.isoformat(), "true_label": int(label),
                 "failure_score": float(score), "prediction": int(score >= threshold)}
                for row, label, score in zip(splits["test"].itertuples(), test_y, scores)]
        (RUN / (name + "_test_predictions.json")).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        output.append({"name": name, "threshold": threshold, "validation": validation, "test": evaluation,
            "sha256": hashlib.sha256((RUN / (name + ".joblib")).read_bytes()).hexdigest()})
        print(name, "validation", validation, "test", evaluation, flush=True)
    selected = max(output, key=lambda item: (item["validation"]["balanced_accuracy"], item["validation"]["average_precision"], item["name"]))["name"]
    experiment = {**protocol, "models": output, "selected_model": selected,
        "majority_pass_test_accuracy": float((test_y == 0).mean()),
        "versions": {"python": sys.version.split()[0], "sklearn": sklearn.__version__, "numpy": np.__version__},
        "limitations": ["少数失败样本很少，尤其验证集仅十余例；阈值稳定性有限", "独立SECOM质量任务，不证明跨数据集直接泛化", "匿名测量不可命名为电压或温度；不是四类电气故障真值", "模型得分未做概率校准；仅辅助复核，不自动放行或报废"]}
    (RUN / "experiment.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SECOM trained; selected by validation:", selected, flush=True)


if __name__ == "__main__":
    main()
