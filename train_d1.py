"""D1 正常样本建模；固定方法与正常验证阈值，不用两例测试异常选模型。"""
import hashlib
import json
from pathlib import Path
import platform
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from d1_features import aggregate, COLUMNS, CORE

PROJECT = Path(__file__).resolve().parent
RUN = PROJECT / "results/st_awfd_d1_v1"
SOURCE = PROJECT / "data/st_awfd/source_evidence/D1/D1.csv"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(bundle, x):
    z = bundle["scaler"].transform(x)
    if bundle["name"] == "IsolationForest":
        return -bundle["model"].decision_function(z)
    model = bundle["model"]
    return np.mean((z - model.inverse_transform(model.transform(z))) ** 2, axis=1)


def main():
    if RUN.exists():
        raise ValueError("保留已有 D1 实验，不覆盖；后续实验须独立版本。")
    frame = pd.read_csv(SOURCE)
    assert frame.shape == (602108, 20) and not frame.duplicated().any()
    group = frame.groupby("MaterialID")
    assert group.target.nunique().eq(1).all() and group.is_test.nunique().eq(1).all()
    labels = group[["target", "is_test"]].first()
    assert labels.loc[labels.is_test.eq(0), "target"].eq(0).all()
    matrix, excluded = aggregate(frame, strict=False)
    # 协议只使用官方训练正常批次，缺步骤批次隔离保留，不修改原数据。
    official_train = matrix.index[labels.loc[matrix.index, "is_test"].eq(0)].to_numpy()
    rng = np.random.default_rng(42)
    shuffled = rng.permutation(official_train)
    n = int(len(shuffled) * .8)
    train_ids, val_ids = sorted(shuffled[:n].tolist()), sorted(shuffled[n:].tolist())
    test_ids = sorted(matrix.index[labels.loc[matrix.index, "is_test"].eq(1)].tolist())
    assert len(test_ids) == 1807 and len(excluded) == 3
    assert set(train_ids).isdisjoint(val_ids) and set(train_ids + val_ids).isdisjoint(test_ids)
    protocol = {"dataset": "ST-AWFD D1", "source_url": "https://github.com/STMicroelectronics/ST-AWFD",
        "license": "CC BY-NC-SA 4.0", "raw_sha256": sha(SOURCE), "raw_rows": len(frame),
        "raw_batches": len(labels), "features": 15, "aggregate_columns": COLUMNS, "core_steps": CORE,
        "optional_steps_excluded_from_model": [-2, -1], "quarantined_ids": excluded,
        "source_discrepancy": "README列必要步骤2/4/5/6/7，实际CSV为1/2/4/6/7；保留原值，不将1改写为5。",
        "quarantine_reason": "三个官方训练正常批次缺少步骤6，保留原始文件并隔离，不纳入拟合或验证",
        "split": "official train normal batches -> seeded 80/20 fit/normal-validation; official test untouched for fitting/thresholds",
        "train_ids": train_ids, "validation_ids": val_ids, "test_ids": test_ids,
        "threshold_rule": "normal-validation score 95th percentile, method=higher; score > threshold",
        "selection": "IsolationForest default predefined before evaluation; no model selection by two test anomalies",
        "counts": {"fit": len(train_ids), "validation_normal": len(val_ids), "test": len(test_ids),
            "test_normal": int(labels.loc[test_ids, "target"].eq(0).sum()), "test_abnormal": int(labels.loc[test_ids, "target"].eq(1).sum()),
            "quarantine": len(excluded)}, "source_preprocessing": "发布者提供已归一化匿名数据，无法回溯其原始缩放拟合范围；本项目追加缩放仅拟合训练集",
        "script_sha256": sha(Path(__file__)), "features_script_sha256": sha(PROJECT / "d1_features.py")}
    RUN.mkdir()
    (RUN / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    for part, ids in [("train", train_ids), ("validation", val_ids), ("test", test_ids)]:
        output = matrix.loc[ids].copy()
        output["target"] = labels.loc[ids, "target"]
        output.to_csv(RUN / (part + ".csv"))
    labels.loc[excluded].assign(reason="missing_step_6").to_csv(RUN / "quarantine.csv")
    scaler = StandardScaler().fit(matrix.loc[train_ids])
    options = {"IsolationForest": IsolationForest(n_estimators=256, random_state=42, n_jobs=1),
        "PCA": PCA(n_components=.95, svd_solver="full")}
    reports = []
    y = labels.loc[test_ids, "target"].to_numpy()
    with threadpool_limits(limits=1):
        for name, model in options.items():
            started = time.perf_counter()
            model.fit(scaler.transform(matrix.loc[train_ids]))
            bundle = {"name": name, "data_source": "ST-AWFD-D1", "version": "st_awfd_d1_v1",
                "columns": COLUMNS, "scaler": scaler, "model": model}
            validation = score(bundle, matrix.loc[val_ids])
            threshold = float(np.quantile(validation, .95, method="higher"))
            bundle["threshold"] = threshold
            scores = score(bundle, matrix.loc[test_ids])
            pred = (scores > threshold).astype(int)
            joblib.dump(bundle, RUN / (name + ".joblib"))
            predictions = pd.DataFrame({"MaterialID": test_ids, "target": y, "score": scores, "prediction": pred})
            predictions.to_csv(RUN / (name + "_test_predictions.csv"), index=False)
            report = {"name": name, "sha256": sha(RUN / (name + ".joblib")), "threshold": threshold,
                "normal_validation_alert_rate": float((validation > threshold).mean()),
                "accuracy": float(accuracy_score(y, pred)), "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
                "precision": float(precision_score(y, pred, zero_division=0)), "recall": float(recall_score(y, pred, zero_division=0)),
                "f1": float(f1_score(y, pred, zero_division=0)), "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
                "elapsed_training_and_evaluation_seconds": time.perf_counter() - started}
            reports.append(report)
            print(name, json.dumps(report), flush=True)
    experiment = {**protocol, "models": reports, "selected_model": "IsolationForest",
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__},
        "limitations": ["测试异常只有2个，不能据此宣称高召回率稳定或跨厂泛化", "D1、D2并非同一结构，不交叉直接套用权重", "匿名特征偏离不等于已确定物理根因"]}
    (RUN / "experiment.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=2), encoding="utf-8")
    print("D1 independent experiment completed; original models untouched", flush=True)


if __name__ == "__main__":
    main()
