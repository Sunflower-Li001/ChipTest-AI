"""真实图像核验、去重划分及冻结骨干的迁移学习；测试集不参与选型。"""
import csv
from collections import Counter, defaultdict
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader

from vision_models import CROP_BORDER, NAMES, VisionModel, preprocess

PROJECT = Path(__file__).resolve().parent
DATA = PROJECT / "data/carinthia"
OUTPUT = PROJECT / "results/vision_carinthia_v1"


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare():
    csv_paths = list((DATA / "extracted").rglob("carinthia.csv"))
    if len(csv_paths) != 1:
        raise ValueError("需要唯一的官方标签文件 carinthia.csv")
    label_file = csv_paths[0]
    with label_file.open(encoding="utf-8-sig", newline="") as source:
        raw = list(csv.DictReader(source, delimiter=";"))
    groups = defaultdict(list)
    dimensions = Counter()
    for image_index, record in enumerate(raw):
        if image_index % 500 == 0:
            print("Checking real images", image_index, "/", len(raw), flush=True)
        filename = record["file_name"]
        if Path(filename).name != filename:
            raise ValueError("标签引用了非法文件名")
        path = label_file.parent / "images" / filename
        if not path.is_file():
            raise ValueError(f"缺少图像 {filename}")
        label = int(record["label"])
        if label not in range(1, 7):
            raise ValueError("未知类别")
        with Image.open(path) as image:
            image.load()
            dimensions[str(image.size)] += 1
            w, h = image.size
            cropped = image.convert("RGB").crop((5, 5, w - 5, h - 5))
            pixel_hash = hashlib.sha256(str(cropped.size).encode() + cropped.tobytes()).hexdigest()
        groups[pixel_hash].append({"file_name": filename, "label": label,
            "path": path.relative_to(PROJECT).as_posix(), "pixel_hash": pixel_hash})
    by_class = defaultdict(list)
    conflicts = []
    for digest, members in sorted(groups.items()):
        if len({row["label"] for row in members}) > 1:
            conflicts.append(digest)
            continue
        by_class[members[0]["label"]].append(members[0])
    generator = np.random.default_rng(42)
    rows = []
    for label in range(1, 7):
        members = by_class[label]
        if len(members) < 3:
            raise ValueError(f"类别 {label} 少于三组独立图像，不能作三份划分")
        generator.shuffle(members)
        test_n = max(1, round(len(members) * .15))
        validation_n = max(1, round(len(members) * .15))
        for index, member in enumerate(members):
            split = "test" if index < test_n else "validation" if index < test_n + validation_n else "train"
            rows.append({**member, "split": split})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "split.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=["file_name", "label", "path", "pixel_hash", "split"])
        writer.writeheader()
        writer.writerows(rows)
    audit = {"original_count": len(raw), "usable_unique_count": len(rows),
        "duplicate_extra_images": sum(len(v) - 1 for v in groups.values()),
        "conflicting_groups_excluded": len(conflicts), "dimensions": dict(dimensions),
        "original_class_counts": dict(Counter(int(row["label"]) for row in raw)),
        "split_counts": {split: dict(Counter(row["label"] for row in rows if row["split"] == split)) for split in ["train", "validation", "test"]},
        "seed": 42, "crop_border_pixels": CROP_BORDER,
        "split_policy": "stratified image-level split after cropped RGB pixel deduplication; conflicting groups excluded",
        "limitations": ["没有晶圆/批次分组字段，不能证明跨晶圆或跨工厂泛化", "类别2和5样本极少，测试表现不稳定", "类别6表示图内无可见缺陷，不等于晶圆合格", "没有将可解释热图视为缺陷分割结果"],
        "source": json.loads((DATA / "source.json").read_text(encoding="utf-8"))}
    write_json(OUTPUT / "dataset_audit.json", audit)
    print("DATA AUDIT", json.dumps(audit, ensure_ascii=False), flush=True)
    return rows


class Images(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        with Image.open(PROJECT / self.rows[index]["path"]) as image:
            return preprocess(image)


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    os.environ["TORCH_HOME"] = str(PROJECT / "data/pretrained")
    rows = prepare()
    labels = np.array([row["label"] - 1 for row in rows])
    split = np.array([row["split"] for row in rows])
    indexes = {part: np.flatnonzero(split == part) for part in ["train", "validation", "test"]}
    summaries = []
    for name in NAMES:
        folder = OUTPUT / name
        folder.mkdir(exist_ok=True)
        model = VisionModel(name, pretrained=True).eval()
        for parameter in model.backbone.parameters():
            parameter.requires_grad = False
        cache = folder / "features.npy"
        signature = hashlib.sha256((OUTPUT / "split.csv").read_bytes() +
            (PROJECT / "vision_models.py").read_bytes()).hexdigest()
        cache_signature = folder / "features.sha256"
        start = time.monotonic()
        if cache.exists() and cache_signature.exists() and cache_signature.read_text(encoding="ascii").strip() == signature:
            features = np.load(cache, allow_pickle=False)
            if len(features) != len(rows):
                raise ValueError("特征缓存与划分不一致")
        else:
            blocks = []
            loader = DataLoader(Images(rows), batch_size=32, shuffle=False, num_workers=0)
            with torch.inference_mode():
                for i, batch in enumerate(loader):
                    blocks.append(model.backbone(batch).numpy())
                    if i % 10 == 0:
                        print(name, "features", min((i + 1) * 32, len(rows)), "/", len(rows), flush=True)
            features = np.concatenate(blocks)
            np.save(cache, features, allow_pickle=False)
            cache_signature.write_text(signature, encoding="ascii")
        scaler = StandardScaler().fit(features[indexes["train"]])
        x = scaler.transform(features)
        candidates = []
        fitted = []
        for strength in [.01, .1, 1.0, 10.0]:
            classifier = LogisticRegression(C=strength, class_weight="balanced", max_iter=2000, random_state=42)
            classifier.fit(x[indexes["train"]], labels[indexes["train"]])
            pred = classifier.predict(x[indexes["validation"]])
            score = f1_score(labels[indexes["validation"]], pred, labels=list(range(6)), average="macro", zero_division=0)
            candidates.append({"C": strength, "validation_macro_f1": float(score)})
            fitted.append(classifier)
        winner = int(np.argmax([row["validation_macro_f1"] for row in candidates]))
        classifier = fitted[winner]
        with torch.no_grad():
            model.feature_mean.copy_(torch.tensor(scaler.mean_, dtype=torch.float32))
            model.feature_scale.copy_(torch.tensor(scaler.scale_, dtype=torch.float32))
            model.head.weight.copy_(torch.tensor(classifier.coef_, dtype=torch.float32))
            model.head.bias.copy_(torch.tensor(classifier.intercept_, dtype=torch.float32))
        torch.save(model.state_dict(), folder / "model.pt")
        test = indexes["test"]
        probabilities = classifier.predict_proba(x[test])
        predictions = probabilities.argmax(axis=1)
        metrics = {"model_name": name, "train_count": int(len(indexes["train"])),
            "validation_count": int(len(indexes["validation"])), "test_count": int(len(test)),
            "accuracy": float(accuracy_score(labels[test], predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(labels[test], predictions)),
            "macro_f1": float(f1_score(labels[test], predictions, labels=list(range(6)), average="macro", zero_division=0)),
            "validation_macro_f1": candidates[winner]["validation_macro_f1"],
            "classifier_C": candidates[winner]["C"], "candidates": candidates,
            "classification_report": classification_report(labels[test], predictions, labels=list(range(6)), target_names=[str(i) for i in range(1, 7)], output_dict=True, zero_division=0),
            "confusion_matrix": confusion_matrix(labels[test], predictions, labels=list(range(6))).tolist(),
            "training_method": "ImageNet pretrained backbone frozen; train-only StandardScaler and balanced multinomial logistic head; C selected on validation macro-F1",
            "versions": {package: version(package) for package in ["torch", "torchvision", "scikit-learn", "Pillow"]},
            "elapsed_seconds": round(time.monotonic() - start, 2),
            "model_hash": hashlib.sha256((folder / "model.pt").read_bytes()).hexdigest()}
        sample = Images([rows[int(test[0])]])[0].unsqueeze(0)
        with torch.inference_mode():
            model(sample)
            times = []
            for _ in range(10):
                started = time.perf_counter()
                model(sample)
                times.append((time.perf_counter() - started) * 1000)
        metrics["median_model_inference_ms_cpu"] = float(np.median(times))
        predicted_rows = [{"file_name": rows[int(i)]["file_name"], "true_class": int(labels[i] + 1),
            "predicted_class": int(predictions[j] + 1), "score": float(probabilities[j].max()),
            "path": rows[int(i)]["path"]} for j, i in enumerate(test)]
        write_json(folder / "test_predictions.json", predicted_rows)
        write_json(folder / "metrics.json", metrics)
        summaries.append(metrics)
        print("RESULT", name, metrics["accuracy"], metrics["macro_f1"], flush=True)
    selected = max(summaries, key=lambda item: item["validation_macro_f1"])["model_name"]
    write_json(OUTPUT / "experiment.json", {"selected_model": selected,
        "selection_basis": "validation_macro_f1 only; held-out test not used for selection",
        "models": summaries, "class_labels": {str(i): f"类别 {i}" for i in range(1, 7)},
        "class_6_note": "图内无可见缺陷；可能存在采集位置偏移，不能判定整片晶圆合格。"})
    print("VISION TRAINING COMPLETE", selected, flush=True)


if __name__ == "__main__":
    main()
