"""教学接口保持兼容；四种真实检测和四种模拟分类由同一个接口服务处理。"""
from contextlib import closing
from typing import Literal
import math
import sqlite3

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
import pandas as pd
from sklearn.ensemble import IsolationForest

import chiptest_service as service
import chiptest_simulation_service as simulation
import chiptest_loop_service as closed_loop

app = FastAPI()


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, error: RequestValidationError):
    if request.url.path.startswith(("/simulation/", "/loop/")):
        # 非标准 JSON 的 NaN/Infinity 不能再作为错误 input 字段序列化回 JSON。
        return JSONResponse(status_code=422, content={"detail": "仿真参数无效：请使用范围内的有限数字和正确的参数类型。"})
    return await request_validation_exception_handler(request, error)


DB_PATH = service.db_path("fault")
service.STATE_DIR.mkdir(parents=True, exist_ok=True)
train_df = pd.read_csv(service.PROJECT / "fault_train.csv", encoding="gbk")
normal_df = train_df[train_df["fault_type"] == "正常"]
model = IsolationForest(random_state=42)
model.fit(normal_df[["output_voltage"]])
print("接口模型训练完成")

with closing(sqlite3.connect(DB_PATH)) as conn:
    with conn:
        conn.execute("CREATE TABLE IF NOT EXISTS detections (output_voltage REAL, anomaly_label INTEGER, created_at TEXT)")
        columns = {row[1] for row in conn.execute("PRAGMA table_info(detections)")}
        if "created_at" not in columns:
            conn.execute("ALTER TABLE detections ADD COLUMN created_at TEXT")


@app.get("/health")
def health():
    return {"message": "接口复习成功", "api_version": "unified_v1"}


@app.get("/voltage")
def read_voltage(output_voltage: float):
    if not math.isfinite(output_voltage):
        raise HTTPException(400, "电压必须是有限数字。")
    with service.LOCK:
        label = int(model.predict(pd.DataFrame({"output_voltage": [output_voltage]}))[0])
        created_at = service.datetime.now(service.BEIJING_TIME).strftime("%Y-%m-%d %H:%M:%S")
        with closing(sqlite3.connect(DB_PATH, timeout=15)) as conn:
            with conn:
                conn.execute("INSERT INTO detections (output_voltage,anomaly_label,created_at) VALUES (?,?,?)",
                             (output_voltage, label, created_at))
    return {"output_voltage": output_voltage, "anomaly_label": label, "created_at": created_at}


@app.get("/records")
def read_records():
    with closing(sqlite3.connect(DB_PATH, timeout=15)) as conn:
        rows = conn.execute("SELECT output_voltage,anomaly_label,created_at FROM detections ORDER BY rowid").fetchall()
    return {"records": rows}


Family = Literal["real", "fault"]


def guarded(action):
    try:
        return action()
    except service.ModelChanged as error:
        raise HTTPException(409, str(error)) from error
    except service.InputError as error:
        raise HTTPException(400, str(error)) from error
    except Exception as error:
        # 完整错误写入本项目日志；网页显示简洁提示。
        import traceback
        traceback.print_exc()
        raise HTTPException(500, "接口处理失败，请检查 chiptest-api.log。") from error


@app.get("/v1/{family}/models")
def models(family: Family):
    return guarded(lambda: service.catalog(family))


@app.get("/v1/{family}/test.csv")
def test_csv(family: Family):
    raw = guarded(lambda: service.default_csv(family, service.dataset_signature(family)))
    return Response(raw, media_type="text/csv; charset=utf-8")


@app.post("/v1/{family}/detect")
def detect_csv(family: Family, file: UploadFile = File(...), model_name: str = Form(...),
               save: bool = Form(False), expected_model_hash: str | None = Form(None)):
    # 分段读取到应用允许的最大大小，避免评分时接收无限大的文件。
    try:
        raw = file.file.read(service.MAX_BYTES + 1)
    finally:
        file.file.close()
    return guarded(lambda: service.detect(family, model_name, raw, save, expected_model_hash))


@app.get("/v1/{family}/records")
def history(family: Family, limit: int = Query(1000, ge=1, le=5000), offset: int = Query(0, ge=0)):
    return guarded(lambda: service.history(family, limit, offset))


@app.get("/vision/catalog")
def vision_catalog():
    import chiptest_vision_service as vision
    return guarded(vision.catalog)


@app.get("/vision/samples")
def vision_samples():
    import chiptest_vision_service as vision
    return guarded(vision.samples)


@app.get("/vision/errors/{model_name}")
def vision_errors(model_name: str):
    import json
    import chiptest_vision_service as vision
    def read_errors():
        vision.model_info(model_name)
        rows = json.loads((vision.RUN / model_name / "test_predictions.json").read_text(encoding="utf-8"))
        errors = sorted((row for row in rows if row["true_class"] != row["predicted_class"]), key=lambda row: row["score"], reverse=True)
        return [{key: value for key, value in row.items() if key != "path"} for row in errors[:6]]
    return guarded(read_errors)


@app.get("/vision/sample/{identifier}")
def vision_sample(identifier: str):
    import chiptest_vision_service as vision
    return Response(guarded(lambda: vision.sample_bytes(identifier)), media_type="image/jpeg")


@app.get("/vision/annotation/{identifier}")
def vision_annotation(identifier: str):
    import chiptest_vision_service as vision
    return guarded(lambda: vision.expert_annotation(identifier))


@app.post("/vision/detect")
def vision_detect(file: UploadFile = File(...), model_name: str = Form(...),
                  explain: bool = Form(False), save: bool = Form(False), expected_model_hash: str | None = Form(None)):
    import chiptest_vision_service as vision
    try:
        raw = file.file.read(vision.MAX_IMAGE_BYTES + 1)
        filename = file.filename or "image"
    finally:
        file.file.close()
    return guarded(lambda: vision.detect(model_name, raw, explain, save, expected_model_hash, filename))


@app.get("/vision/records")
def vision_records(limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0)):
    import chiptest_vision_service as vision
    return guarded(lambda: vision.history(limit, offset))


@app.get("/vision/test-images")
def vision_test_images():
    import chiptest_vision_service as vision
    return guarded(vision.test_manifest)


@app.post("/vision/batch")
def vision_batch(files: list[UploadFile] = File(...), model_name: str = Form(...),
                 save: bool = Form(False), expected_model_hash: str | None = Form(None)):
    import chiptest_vision_service as vision
    try:
        if not 1 <= len(files) <= vision.MAX_BATCH_FILES:
            raise HTTPException(400, "每组最多 16 张图片。")
        inputs = []
        total = 0
        for file in files:
            raw = file.file.read(vision.MAX_IMAGE_BYTES + 1)
            total += len(raw)
            if total > vision.MAX_BATCH_BYTES:
                raise HTTPException(400, "本组图片超过 64 MiB。")
            inputs.append({"raw": raw, "filename": file.filename or "image"})
    finally:
        for file in files:
            file.file.close()
    return guarded(lambda: vision.detect_batch(model_name, inputs, save, expected_model_hash))


@app.post("/vision/test-batch")
def vision_test_batch(model_name: str = Form(...), offset: int = Form(0, ge=0),
                      limit: int = Form(16, ge=1, le=16), save: bool = Form(False),
                      expected_model_hash: str | None = Form(None), expected_dataset_signature: str | None = Form(None)):
    import chiptest_vision_service as vision
    return guarded(lambda: vision.detect_test_batch(model_name, offset, limit,
        expected_model_hash, expected_dataset_signature, save))


@app.post("/replay/prepare")
def replay_prepare(family: Family = Form(...), model_name: str = Form(...),
                   expected_model_hash: str | None = Form(None), expected_dataset_signature: str | None = Form(None)):
    import chiptest_replay_service as replay
    return guarded(lambda: replay.prepare(family, model_name, expected_model_hash, expected_dataset_signature))


@app.get("/simulation/spec")
def simulation_spec():
    return simulation.specification()


@app.post("/simulation/propose")
def simulation_propose(scenario: simulation.Scenario):
    return guarded(lambda: simulation.propose(scenario))


@app.post("/simulation/verify")
def simulation_verify(scenario: simulation.Verification):
    return guarded(lambda: simulation.verify(scenario))


@app.get("/quality/catalog")
def quality_catalog():
    import chiptest_quality_service as quality
    return guarded(quality.catalog)


@app.get("/quality/test.csv")
def quality_test(expected_hash: str | None = Query(None)):
    import chiptest_quality_service as quality
    return Response(guarded(lambda: quality.test_csv(expected_hash)), media_type="text/csv; charset=utf-8")


@app.post("/quality/detect")
def quality_detect(file: UploadFile = File(...), model_name: str = Form(...), expected_model_hash: str | None = Form(None)):
    import chiptest_quality_service as quality
    try:
        raw = file.file.read(quality.MAX_BYTES + 1)
    finally:
        file.file.close()
    return guarded(lambda: quality.detect(model_name, raw, expected_model_hash))


@app.get("/d1/catalog")
def d1_catalog():
    import chiptest_d1_service as d1
    return guarded(d1.catalog)


@app.get("/d1/template.csv")
def d1_template():
    import chiptest_d1_service as d1
    return Response(guarded(d1.template), media_type="text/csv; charset=utf-8")


@app.post("/d1/test-detect")
def d1_test(model_name: str = Form(...), expected_model_hash: str | None = Form(None), expected_data_hash: str | None = Form(None)):
    import chiptest_d1_service as d1
    return guarded(lambda: d1.detect_test(model_name, expected_model_hash, expected_data_hash))


@app.post("/d1/detect")
def d1_detect(file: UploadFile = File(...), model_name: str = Form(...), expected_model_hash: str | None = Form(None)):
    import chiptest_d1_service as d1
    try:
        raw = file.file.read(service.MAX_BYTES + 1)
    finally:
        file.file.close()
    return guarded(lambda: d1.detect_upload(model_name, raw, expected_model_hash))


@app.get("/loop/catalog")
def loop_catalog():
    return guarded(closed_loop.catalog)


@app.get('/bosch/catalog')
def bosch_catalog():
    import chiptest_bosch_service as bosch
    return guarded(bosch.catalog)


@app.get('/bosch/test-wafers')
def bosch_wafers():
    import chiptest_bosch_service as bosch
    return guarded(lambda:[row['experiment_key'] for row in bosch.detect(bosch.catalog()['default'])['records']])


@app.post('/bosch/test-detect')
def bosch_detect(model_name: str = Form(...)):
    import chiptest_bosch_service as bosch
    return guarded(lambda:bosch.detect(model_name))


@app.get('/bosch/trace')
def bosch_trace(wafer: str = Query(...)):
    import chiptest_bosch_service as bosch
    return guarded(lambda:bosch.trace(wafer))


@app.get("/loop/runs")
def loop_runs():
    return guarded(closed_loop.runs)


@app.post("/loop/runs")
def loop_create(config: closed_loop.Configuration):
    return guarded(lambda: closed_loop.create(config))


@app.get("/loop/runs/{run_id}")
def loop_read(run_id: str):
    return guarded(lambda: closed_loop.get(run_id))


@app.post("/loop/runs/{run_id}/command")
def loop_command(run_id: str, command: closed_loop.Command):
    return guarded(lambda: closed_loop.command(run_id, command))


@app.get("/loop/runs/{run_id}/evidence")
def loop_evidence(run_id: str):
    return guarded(lambda: closed_loop.evidence(run_id))


@app.get("/loop/runs/{run_id}/image/{sequence}")
def loop_image(run_id: str, sequence: int, branch: str = Query("closed")):
    return guarded(lambda: closed_loop.image(run_id, sequence, branch))
