"""真实 SEM 图像分类、关注热图和独立历史；只加载固定目录内权重。"""
from contextlib import closing
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import threading
import time

import numpy as np
from PIL import Image, UnidentifiedImageError

import chiptest_service as service

RUN = service.PROJECT / "results/vision_carinthia_v1"
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_BATCH_FILES = 16
MAX_BATCH_BYTES = 64 * 1024 * 1024
LOCK = threading.RLock()


def experiment():
    path = RUN / "experiment.json"
    if not path.exists():
        raise service.InputError("视觉模型正在准备，训练与验证完成后开放识别。")
    return json.loads(path.read_text(encoding="utf-8"))


def catalog():
    info = experiment()
    audit = json.loads((RUN / "dataset_audit.json").read_text(encoding="utf-8"))
    return {**info, "dataset": audit, "source_url": "https://zenodo.org/records/10715190",
        "expert_annotations": (service.PROJECT / "data/carinthia_s/mask_audit.json").is_file()}


def test_rows():
    return json.loads((RUN / experiment()["selected_model"] / "test_predictions.json").read_text(encoding="utf-8"))


def test_manifest():
    rows = [{"id": row["file_name"], "label": row["true_class"]} for row in test_rows()]
    signature = hashlib.sha256((RUN / "split.csv").read_bytes() +
        json.dumps(rows, sort_keys=True).encode()).hexdigest()
    return {"count": len(rows), "images": rows, "signature": signature}


def samples():
    representatives = {}
    for row in test_rows():
        representatives.setdefault(row["true_class"], {"id": row["file_name"], "label": row["true_class"]})
    return [representatives[label] for label in sorted(representatives)]


def sample_bytes(identifier):
    row = next((row for row in test_rows() if row["file_name"] == identifier), None)
    if row is None:
        raise service.InputError("未知测试图像。")
    path = (service.PROJECT / row["path"]).resolve()
    if not path.is_relative_to((service.PROJECT / "data/carinthia").resolve()):
        raise service.InputError("非法图像路径。")
    return path.read_bytes()


def expert_annotation(identifier):
    """仅既有保留测试图开放公开真值；不能把上传文件名当作真值身份。"""
    import base64
    raw = sample_bytes(identifier)
    audit = json.loads((service.PROJECT / "data/carinthia_s/mask_audit.json").read_text(encoding="utf-8"))
    if hashlib.sha256((RUN / "split.csv").read_bytes()).hexdigest() != audit["split_sha256"]:
        raise service.ModelChanged("图像划分已改变，请重新核验专家标注。")
    row = audit["images"].get(identifier)
    if not row or row["split"] != "test":
        raise service.InputError("该图片没有已核验的测试集专家标注。")
    path = (service.PROJECT / row["mask_path"]).resolve()
    if not path.is_relative_to((service.PROJECT / "data/carinthia_s/extracted/data/masks").resolve()):
        raise service.InputError("非法标注路径。")
    mask_raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["image_sha256"] or hashlib.sha256(mask_raw).hexdigest() != row["mask_sha256"]:
        raise service.ModelChanged("原图或标注版本已改变，请重新核验。")
    with Image.open(io.BytesIO(raw)) as source, Image.open(io.BytesIO(mask_raw)) as label:
        image = np.array(source.convert("RGB"), dtype=float)
        mask = np.array(label.convert("L"))
        if mask.shape != image.shape[:2]:
            raise service.InputError("标注尺寸错误。")
        # 公开文件部分含中间灰度；保留原文件，显示透明度随原灰度变化，不擅自二值化。
        opacity = (mask.astype(float) / 255 * .45)[..., None]
        image = image * (1 - opacity) + np.array([244, 114, 130]) * opacity
        overlay = io.BytesIO()
        Image.fromarray(image.astype(np.uint8)).save(overlay, format="PNG")
    return {"id": identifier, "kind": "public_expert_ground_truth", "model_prediction": False,
        "source_url": audit["source_url"], "license": audit["license"], "image_sha256": row["image_sha256"],
        "mask_sha256": row["mask_sha256"], "mask_empty": row["nonzero_pixels"] == 0,
        "has_intermediate_gray": row["has_intermediate_gray"],
        "class_mask_review": row["label"] == 6 and row["nonzero_pixels"] > 0,
        "mask_png": base64.b64encode(mask_raw).decode("ascii"),
        "overlay_png": base64.b64encode(overlay.getvalue()).decode("ascii")}


def image_from_bytes(raw):
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise service.InputError("图片为空或超过 8 MiB，请上传 JPG 或 PNG。")
    try:
        with Image.open(io.BytesIO(raw)) as source:
            if source.format not in ("JPEG", "PNG") or getattr(source, "n_frames", 1) != 1:
                raise service.InputError("仅支持单帧 JPG、PNG 图片。")
            w, h = source.size
            if min(w, h) < 32 or max(w, h) > 4096 or w * h > 16_000_000:
                raise service.InputError("图片尺寸需在 32～4096 像素范围内。")
            source.load()
            return source.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise service.InputError("无法读取图片，请确认它是完整的 JPG 或 PNG。") from error


@lru_cache(maxsize=2)
def load_model(name, digest):
    import torch
    from vision_models import VisionModel
    torch.set_num_threads(4)
    model = VisionModel(name)
    raw = (RUN / name / "model.pt").read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise service.ModelChanged("视觉模型版本已变化，请刷新后重试。")
    model.load_state_dict(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True))
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model


def model_info(name, expected_hash=None):
    from vision_models import NAMES
    if name not in NAMES:
        raise service.InputError("未知视觉模型。")
    info = next(row for row in experiment()["models"] if row["model_name"] == name)
    digest = hashlib.sha256((RUN / name / "model.pt").read_bytes()).hexdigest()
    if digest != info["model_hash"] or expected_hash and expected_hash != digest:
        raise service.ModelChanged("视觉模型版本已变化，请重新检测。")
    return info, digest


def attention(model, tensor, predicted):
    import torch
    import torch.nn.functional as functional
    values = []
    hook = model.cam_layer.register_forward_hook(lambda module, args, output: values.append(output))
    try:
        x = tensor.detach().clone().requires_grad_(True)
        score = model(x)[0, predicted]
        activation = values[0]
        gradients = torch.autograd.grad(score, activation)[0]
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activation).sum(dim=1, keepdim=True).relu()
        cam = functional.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
        peak = float(cam.detach().max())
        return (cam / peak).detach().numpy() if peak > 0 else np.zeros((224, 224), dtype=np.float32)
    finally:
        hook.remove()


def detect(name, raw, explain=False, save=False, expected_hash=None, filename="image"):
    import torch
    from vision_models import preprocess
    image = image_from_bytes(raw)
    info, digest = model_info(name, expected_hash)
    started = time.perf_counter()
    with LOCK:
        model = load_model(name, digest)
        tensor = preprocess(image).unsqueeze(0)
        with torch.inference_mode():
            scores = torch.softmax(model(tensor), dim=1)[0].numpy().astype(float)
        result = prediction_result(name, digest, image, scores)
        predicted = result["predicted_class"] - 1
        if explain:
            cam = attention(model, tensor, predicted)
            w, h = image.size
            image_array = np.array(image.crop((5, 5, w - 5, h - 5)).resize((224, 224), Image.Resampling.BILINEAR), dtype=float) / 255
            # 简单固定色阶；仅叠加关注程度，不作缺陷分割或像素面积统计。
            heat = np.stack([cam, .25 + .5 * cam, 1 - cam], axis=-1)
            overlay = Image.fromarray(np.uint8(np.clip(.6 * image_array + .4 * heat, 0, 1) * 255))
            target = io.BytesIO()
            overlay.save(target, format="PNG")
            import base64
            result["attention_png"] = base64.b64encode(target.getvalue()).decode("ascii")
        result["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 2)
        if save:
            added, created = save_result(result, image, filename)
            result.update(saved=True, added=added, created_at=created)
    return result


def prediction_result(name, digest, image, scores):
    predicted = int(scores.argmax()) + 1
    reasons = []
    if float(scores.max()) < .6:
        reasons.append("模型得分较低，建议人工复核。")
    if predicted in (2, 5):
        reasons.append("该类别训练样本极少，结果需人工复核。")
    if predicted == 6:
        reasons.append("图内无可见缺陷；不能据此判定整片晶圆合格。")
    return {"model_name": name, "model_hash": digest,
        "image_hash": hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest(),
        "image_width": image.width, "image_height": image.height,
        "predicted_class": predicted, "score": float(scores.max()),
        "scores": {str(i + 1): float(score) for i, score in enumerate(scores)},
        "review_reasons": reasons, "saved": False,
        "detected_at": service.datetime.now(service.BEIJING_TIME).isoformat(timespec="seconds")}


def detect_batch(name, inputs, save=False, expected_hash=None):
    import torch
    from vision_models import preprocess
    if not inputs or len(inputs) > MAX_BATCH_FILES:
        raise service.InputError(f"每组需有 1～{MAX_BATCH_FILES} 张图片。")
    if sum(len(item["raw"]) for item in inputs) > MAX_BATCH_BYTES:
        raise service.InputError("本组图片总大小超过 64 MiB。")
    _, digest = model_info(name, expected_hash)
    rows, images, tensors, positions = [], [], [], []
    for index, item in enumerate(inputs):
        row = {"input_index": index, "filename": Path(item.get("filename", "image").replace("\\", "/")).name[:200],
            "true_class": item.get("true_class"), "status": "error", "model_name": name, "model_hash": digest}
        try:
            image = image_from_bytes(item["raw"])
            tensors.append(preprocess(image))
            images.append(image)
            positions.append(index)
            row["status"] = "ok"
        except (service.InputError, ValueError) as error:
            row["error"] = str(error)
        rows.append(row)
    started = time.perf_counter()
    added = 0
    with LOCK:
        if tensors:
            model = load_model(name, digest)
            with torch.inference_mode():
                probabilities = torch.softmax(model(torch.stack(tensors)), dim=1).numpy().astype(float)
            for index, image, scores in zip(positions, images, probabilities):
                row = rows[index]
                result = prediction_result(name, digest, image, scores)
                if row["true_class"] is not None and result["predicted_class"] != row["true_class"]:
                    result["review_reasons"].append("预测与数据集标注不一致，建议人工复核。")
                result["needs_review"] = bool(result["review_reasons"])
                if save:
                    count, created = save_result(result, image, row["filename"])
                    result.update(saved=True, added=count, created_at=created)
                    added += count
                row.update(result)
    return {"model_name": name, "model_hash": digest, "count": len(rows),
        "success_count": len(positions), "error_count": len(rows) - len(positions),
        "added": added, "elapsed_ms": round((time.perf_counter() - started) * 1000, 2), "records": rows}


def detect_test_batch(name, offset, limit, expected_hash=None, expected_signature=None, save=False):
    manifest = test_manifest()
    if expected_signature and expected_signature != manifest["signature"]:
        raise service.ModelChanged("测试数据版本已变化，请刷新后重试。")
    if not 0 <= offset < manifest["count"] or not 1 <= limit <= MAX_BATCH_FILES:
        raise service.InputError("测试图像范围不符合要求。")
    chosen = manifest["images"][offset:offset + limit]
    inputs = []
    for item in chosen:
        try:
            raw = sample_bytes(item["id"])
        except OSError:
            raw = b""
        inputs.append({"raw": raw, "filename": item["id"], "true_class": item["label"]})
    result = detect_batch(name, inputs, save, expected_hash)
    for row in result["records"]:
        row["input_index"] += offset
    return {**result, "dataset_signature": manifest["signature"], "total": manifest["count"]}


def connection():
    service.STATE_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(service.STATE_DIR / "vision.sqlite3", timeout=15)
    conn.execute("CREATE TABLE IF NOT EXISTS vision_results (image_hash TEXT, model_hash TEXT, created_at TEXT, filename TEXT, payload TEXT, PRIMARY KEY(image_hash, model_hash))")
    return conn


def save_result(result, image, filename):
    directory = service.STATE_DIR / "vision_images"
    directory.mkdir(exist_ok=True)
    path = directory / (result["image_hash"] + ".png")
    if not path.exists():
        image.save(path, format="PNG")
    payload = {key: value for key, value in result.items() if key != "attention_png"}
    payload["saved"] = True
    with closing(connection()) as conn:
        with conn:
            cursor = conn.execute("INSERT OR IGNORE INTO vision_results VALUES (?,?,?,?,?)",
                (result["image_hash"], result["model_hash"], result["detected_at"],
                 Path(filename.replace("\\", "/")).name[:200], json.dumps(payload, ensure_ascii=False)))
            created = conn.execute("SELECT created_at FROM vision_results WHERE image_hash=? AND model_hash=?", (result["image_hash"], result["model_hash"])).fetchone()[0]
    return cursor.rowcount, created


def history(limit=100, offset=0):
    with closing(connection()) as conn:
        total = conn.execute("SELECT count(*) FROM vision_results").fetchone()[0]
        rows = conn.execute("SELECT created_at, filename, payload FROM vision_results ORDER BY created_at DESC, image_hash LIMIT ? OFFSET ?", (limit, offset)).fetchall()
    return {"total": total, "records": [{**json.loads(row[2]), "created_at": row[0], "filename": row[1]} for row in rows]}
