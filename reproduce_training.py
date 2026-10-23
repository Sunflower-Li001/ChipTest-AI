"""从已接受的原实验配置重训八模型，另存结果，不覆盖原权重或用测试调参。"""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import pairwise_distances_argmin_min
from threadpoolctl import threadpool_limits

import chiptest_service as service

PROJECT = Path(__file__).resolve().parent
OUT = PROJECT / "results/reproduction_original_v1"


def real_scores(model, x, is_pca):
    if not is_pca:
        return -model.decision_function(x)
    z = model[:-1].transform(x)
    pca = model[-1]
    return np.mean((z - pca.inverse_transform(pca.transform(z))) ** 2, axis=1)


def main():
    if OUT.exists():
        raise ValueError("保留已有复现实验，不覆盖。")
    real = service.run_dir("real")
    split = json.loads((real / "split.json").read_text(encoding="utf-8"))
    raw = pd.read_csv(service.dataset_path("real"))
    lof, _ = service.bundle_for("real", "LOF")
    matrix = service.real_input(raw, lof["columns"])
    train_ids = split["train_ids"]
    val_frame = pd.read_csv(real / "validation_scores.csv")
    val_ids = val_frame.MaterialID.tolist()
    assert set(val_ids) == set(split["validation_ids"])
    test_ids = pd.read_csv(real / "batch_predictions.csv").MaterialID.tolist()
    assert set(train_ids).isdisjoint(val_ids) and set(train_ids + val_ids).isdisjoint(test_ids)
    # split.json保存的是成员集合；原LOF保存拟合矩阵，可无标签恢复精确训练顺序。
    transformed = lof["model"][:-1].transform(matrix.loc[train_ids])
    stored = lof["model"][-1]._fit_X
    matched, distances = pairwise_distances_argmin_min(stored, transformed)
    assert len(set(matched)) == len(train_ids) and distances.max() < 1e-5
    ordered_train = [train_ids[i] for i in matched]
    np.testing.assert_allclose(stored, lof["model"][:-1].transform(matrix.loc[ordered_train]), rtol=1e-10, atol=1e-10)
    OUT.mkdir()
    report = {"purpose": "重建已接受实验的训练流程；从原产物超参克隆，不执行新模型选择或盲测",
        "training_order": "由原LOF拟合矩阵与训练分区特征一一匹配恢复，未使用测试标签",
        "train_ids_in_fit_order": ordered_train, "normal_validation_ids": val_ids, "models": []}
    with threadpool_limits(limits=1):
        for name in service.NAMES["real"]:
            original, digest = service.bundle_for("real", name)
            model = clone(original["model"])
            model.fit(matrix.loc[ordered_train])
            validation = real_scores(model, matrix.loc[val_ids], name == "PCA")
            threshold = float(np.quantile(validation, .95, method="higher"))
            expected = real_scores(original["model"], matrix.loc[test_ids], name == "PCA")
            scores = real_scores(model, matrix.loc[test_ids], name == "PCA")
            np.testing.assert_allclose(scores, expected, rtol=1e-8, atol=1e-9)
            np.testing.assert_array_equal(scores > threshold, expected > original["threshold"])
            assert abs(threshold - original["threshold"]) < 1e-8
            joblib.dump({**original, "model": model, "threshold": threshold}, OUT / (name + ".joblib"))
            report["models"].append({"task": "D2", "name": name, "original_sha256": digest,
                "count": len(test_ids), "max_score_difference": float(np.abs(scores - expected).max()), "same_predictions": True})
            print("retrained", name, "same predictions", flush=True)
        training = pd.read_csv(PROJECT / "results" / service.SIM_RUN / "fault_sim_train.csv")
        test = pd.read_csv(service.dataset_path("fault"))
        for name in service.NAMES["fault"]:
            original, digest = service.bundle_for("fault", name)
            model = clone(original["model"])
            model.fit(training[original["columns"]], training.fault_type)
            actual, expected = model.predict(test[original["columns"]]), original["model"].predict(test[original["columns"]])
            np.testing.assert_array_equal(actual, expected)
            joblib.dump({**original, "model": model}, OUT / (name + ".joblib"))
            report["models"].append({"task": "synthetic", "name": name, "original_sha256": digest,
                "count": len(test), "same_predictions": True})
            print("retrained", name, "same predictions", flush=True)
    report["passed"] = True
    report["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Eight-model training reconstruction passed; serving weights unchanged", flush=True)


if __name__ == "__main__":
    main()
