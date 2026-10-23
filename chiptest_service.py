"""本项目的模型、CSV 检查和数据库操作；网页通过 FastAPI 使用它。"""
from contextlib import closing
from datetime import datetime, timezone, timedelta
from functools import lru_cache
from pathlib import Path
import hashlib
import io
import json
import os
import sqlite3
import threading

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

PROJECT = Path(__file__).resolve().parent
STATE_DIR = Path(os.environ.get("CHIPTEST_STATE_DIR", str(PROJECT))).resolve()
REAL_RUN = "st_awfd_compare4_20261011_103620_467091"
FAULT_RUN = "fault_compare4_20261011_105726_582718"
SIM_RUN = "fault_sim_20261009_121416_683121"
NAMES = {
    "real": ["IsolationForest", "OneClassSVM", "LOF", "PCA"],
    "fault": ["DecisionTree", "RandomForest", "SVC", "HistGradientBoosting"],
}
FEATURES = [f"feature_{i}" for i in range(1, 21)]

# ================= 新增：半导体 FDC 智能调优与工艺修正专家规则库 =================
EXPERT_RULES = {
    "正常": {
        "root": "无", 
        "advice": "本次模拟样本判为正常。真实产品仍需按对应规格复测；不据此自动放行或改动工艺配方。"
    },
    "低压异常": {
        "root": "output_voltage (输出电压), power_mw (功耗)", 
        "advice": "【人工复核清单】核对输出电压、负载与功耗及测试仪校准，按产品规格复测供电。现有模拟电气数据无法确定刻蚀或稳压模块根因，不给出固定补偿值。"
    },
    "漏电异常": {
        "root": "leakage_current_ua (漏电流), active_current_ma (工作电流)", 
        "advice": "【人工复核清单】核对漏电流与工作电流、测试温度及接触条件；如独立检测发现表面残留或介质异常，再由工艺人员评估清洗及膜层。不能从漏电类别直接断定存在残留或氧化层偏薄。"
    },
    "时序异常": {
        "root": "propagation_delay_ns (传输延迟), clock_frequency_mhz (时钟频率)", 
        "advice": "【人工复核清单】复测传播延迟、时钟频率和测试条件，检查供电、温度及测量稳定性。若需制造工艺溯源，应补充同片过程与计量证据，不能直接据此调整CVD或退火温度。"
    }
}
# =================================================================================

BEIJING_TIME = timezone(timedelta(hours=8))
MAX_BYTES = 64 * 1024 * 1024
LOCK = threading.RLock()


class InputError(ValueError):
    pass


class ModelChanged(InputError):
    pass


def records(df):
    # JSON 不支持 NaN；保留足够精度，不把模型分数先四舍五入。
    return json.loads(df.to_json(orient="records", force_ascii=False, double_precision=15))


def family_check(family):
    if family not in NAMES:
        raise InputError("未知检测类型。")


def run_dir(family):
    family_check(family)
    return PROJECT / "results" / (REAL_RUN if family == "real" else FAULT_RUN)


@lru_cache(maxsize=12)
def unpack_model(raw):
    # 只加载本项目固定目录内的模型，不接受用户上传的 joblib。
    return joblib.load(io.BytesIO(raw))


def bundle_for(family, name):
    if name not in NAMES.get(family, []):
        raise InputError("所选模型不属于此检测类型。")
    raw = (run_dir(family) / f"{name}.joblib").read_bytes()
    bundle = unpack_model(raw)
    if bundle["model_name"] != name:
        raise RuntimeError("模型身份与文件名不一致。")
    if family == "fault" and bundle.get("data_source") != "synthetic":
        raise RuntimeError("分类模型的数据来源不是模拟数据。")
    return bundle, hashlib.sha256(raw).hexdigest()


def dataset_path(family):
    family_check(family)
    if family == "real":
        return PROJECT / "data/st_awfd/D2_full.csv"
    return PROJECT / "results" / SIM_RUN / "fault_sim_test.csv"


def dataset_signature(family):
    status = dataset_path(family).stat()
    return f"{status.st_mtime_ns}:{status.st_size}"


@lru_cache(maxsize=4)
def default_csv(family, signature):
    path = dataset_path(family)
    if family == "fault":
        return path.read_bytes()
    df = pd.read_csv(path)
    # 与上一版网页完全相同的序列化方式，保持已有去重文件标识。
    return df[df["is_test"] == 1].copy().to_csv(index=False).encode("utf-8-sig")


def catalog(family):
    folder = run_dir(family)
    metrics = pd.read_csv(folder / "metrics.csv")
    if set(metrics["model"]) != set(NAMES[family]):
        raise RuntimeError("四模型实验成绩不完整。")
    models = []
    for name in NAMES[family]:
        bundle, model_hash = bundle_for(family, name)
        item = {"name": name, "hash": model_hash, "version": bundle["model_version"],
                "features": bundle["columns"]}
        if family == "real":
            item["threshold"] = float(bundle["threshold"])
        else:
            item["report"] = (folder / f"{name}_classification_report.txt").read_text(encoding="utf-8")
            matrix = pd.read_csv(folder / f"{name}_confusion_matrix.csv", index_col=0)
            item["matrix"] = {"index": matrix.index.tolist(), "columns": matrix.columns.tolist(),
                              "values": matrix.values.tolist()}
            model = bundle["model"]
            item["importance"] = dict(zip(bundle["columns"], map(float, model.feature_importances_))) \
                if hasattr(model, "feature_importances_") else None
        models.append(item)
    result = {"models": models, "metrics": records(metrics),
              "dataset_signature": dataset_signature(family)}
    if family == "fault":
        info = json.loads((folder / "experiment_info.json").read_text(encoding="utf-8"))
        result["selected_model"] = info["selected_model_by_validation"]
        result["validation"] = records(pd.read_csv(folder / "validation_metrics.csv"))
    return result


def parse_csv(raw):
    if len(raw) > MAX_BYTES:
        raise InputError("CSV 超过 64 MiB，请拆分后上传。")
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise InputError("CSV 为空、格式错误或不是 UTF-8 编码。") from error
    if df.empty:
        raise InputError("CSV 没有测试记录。")
    return df


def numeric(df, columns):
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise InputError("缺少列：" + "、".join(missing))
    X = df[columns].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise InputError("编号、步骤或特征存在空白、非数字或无穷大。")
    return X


def real_input(df, expected):
    df = numeric(df, ["MaterialID", "StepID"] + FEATURES)
    for column in ["MaterialID", "StepID"]:
        values = df[column]
        if not (values == np.floor(values)).all() or (np.abs(values) >= 2**63).any():
            raise InputError("批次编号和步骤编号必须是可保存的整数。")
        df[column] = values.astype("int64")
    X = df.groupby(["MaterialID", "StepID"])[FEATURES].mean().unstack("StepID")
    X.columns = [f"{feature}_step_{step:g}" for feature, step in X.columns]
    if set(X.columns) != set(expected):
        raise InputError("生产步骤与模型不一致，请使用完整批次记录。")
    X = X.reindex(columns=expected)
    if not np.isfinite(X.to_numpy()).all():
        raise InputError("部分批次缺少生产步骤，请补齐后检测。")
    return X


def fault_input(df, expected):
    X = numeric(df, expected)
    if "data_source" in df and not (df["data_source"] == "synthetic").all():
        raise InputError("本页仅用于模拟数据，data_source 应为 synthetic。")
    df = df.copy()
    if "sample_id" not in df:
        df["sample_id"] = [f"ROW_{i+1}" for i in range(len(df))]
    if df["sample_id"].isna().any():
        raise InputError("样本编号存在空白。")
    df["sample_id"] = df["sample_id"].astype(str).str.strip()
    if (df["sample_id"] == "").any() or df["sample_id"].duplicated().any():
        raise InputError("样本编号须非空，并且在同一文件内不重复。")
    return df, X


def db_path(family):
    return STATE_DIR / ("st_awfd.db" if family == "real" else "chiptest.db")


def backup_db(path):
    if not path.exists():
        return
    folder = STATE_DIR / "backups"
    folder.mkdir(exist_ok=True)
    target = folder / f"{path.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.db"
    try:
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as src:
            with closing(sqlite3.connect(target)) as dst:
                src.backup(dst)
                if dst.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise RuntimeError("备份完整性检查失败。")
    except Exception:
        target.unlink(missing_ok=True)
        raise
    for old in sorted(folder.glob(f"{path.stem}_*.db"))[:-7]:
        old.unlink(missing_ok=True)


def ensure_table(conn, family):
    if family == "real":
        conn.execute("""CREATE TABLE IF NOT EXISTS batch_detections (
            file_hash TEXT NOT NULL, model_hash TEXT NOT NULL,
            material_id TEXT NOT NULL, model_name TEXT NOT NULL,
            prediction TEXT NOT NULL, anomaly_score REAL NOT NULL,
            created_at TEXT NOT NULL, UNIQUE(file_hash, model_hash, material_id))""")
        columns = {row[1] for row in conn.execute("PRAGMA table_info(batch_detections)")}
        if "model_version" not in columns:
            conn.execute("ALTER TABLE batch_detections ADD COLUMN model_version TEXT")
    else:
        conn.execute("""CREATE TABLE IF NOT EXISTS fault_detections (
            file_hash TEXT NOT NULL, model_hash TEXT NOT NULL,
            sample_id TEXT NOT NULL, batch_id TEXT, model_name TEXT NOT NULL,
            model_version TEXT NOT NULL, fault_type_pred TEXT NOT NULL,
            prediction TEXT NOT NULL, created_at TEXT NOT NULL, data_source TEXT NOT NULL,
            UNIQUE(file_hash, model_hash, sample_id))""")


def save_result(family, result, file_hash, model_hash, name, version):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    path = db_path(family)
    # 保存前快照失败时中止；保存后失败时报告警告，不误报为没有保存。
    backup_db(path)
    now = datetime.now(BEIJING_TIME).strftime("%Y-%m-%d %H:%M:%S")
    with closing(sqlite3.connect(path, timeout=15)) as conn:
        with conn:
            ensure_table(conn, family)
            before = conn.total_changes
            if family == "real":
                data = [(file_hash, model_hash, str(row.MaterialID), name, row["检测结果"],
                         float(row["异常分数"]), now, version) for _, row in result.iterrows()]
                conn.executemany("""INSERT OR IGNORE INTO batch_detections
                    (file_hash,model_hash,material_id,model_name,prediction,anomaly_score,created_at,model_version)
                    VALUES (?,?,?,?,?,?,?,?)""", data)
                table, identifier = "batch_detections", "material_id"
            else:
                data = [(file_hash, model_hash, row.sample_id,
                         None if pd.isna(row.get("batch_id")) else str(row.get("batch_id")),
                         name, version, row.fault_type_pred, row["检测结果"], now, "synthetic")
                        for _, row in result.iterrows()]
                conn.executemany("""INSERT OR IGNORE INTO fault_detections
                    (file_hash,model_hash,sample_id,batch_id,model_name,model_version,fault_type_pred,
                     prediction,created_at,data_source) VALUES (?,?,?,?,?,?,?,?,?,?)""", data)
                table, identifier = "fault_detections", "sample_id"
            added = conn.total_changes - before
            times = dict(conn.execute(
                f"SELECT {identifier},created_at FROM {table} WHERE file_hash=? AND model_hash=?",
                (file_hash, model_hash)).fetchall())
    result = result.copy()
    result["入库时间"] = result["MaterialID" if family == "real" else "sample_id"].astype(str).map(times)
    warnings = []
    try:
        backup_db(path)
    except Exception:
        warnings.append("记录已经保存，但保存后的快照失败；请检查项目备份目录。")
    return result, added, warnings


def detect(family, name, raw, save=False, expected_model_hash=None):
    # 同一进程内串行评分与保存，限制数值运算线程，避免占满借用服务器。
    with LOCK, threadpool_limits(limits=1):
        bundle, model_hash = bundle_for(family, name)
        if expected_model_hash and expected_model_hash != model_hash:
            raise ModelChanged("模型文件已经改变，请重新检测再保存。")
        df = parse_csv(raw)
        if family == "real":
            X = real_input(df, bundle["columns"])
            model = bundle["model"]
            if bundle.get("score_method") == "pca_reconstruction_mse":
                scaled = model[:-1].transform(X)
                pca = model[-1]
                scores = np.mean((scaled - pca.inverse_transform(pca.transform(scaled))) ** 2, axis=1)
            else:
                scores = -model.decision_function(X)
            if not np.isfinite(scores).all():
                raise RuntimeError("模型评分出现无效数值。")
            result = pd.DataFrame({"MaterialID": X.index,
                "检测结果": np.where(scores > bundle["threshold"], "异常", "正常"), "异常分数": scores})
        else:
            result, X = fault_input(df, bundle["columns"])
            result["fault_type_pred"] = bundle["model"].predict(X)
            result["检测结果"] = np.where(result["fault_type_pred"] == "正常", "正常", "异常")
            
            # === 新增：将根因分析与调优建议注入到预测结果中 ===
            result["诊断根因特征"] = result["fault_type_pred"].map(lambda x: EXPERT_RULES.get(x, {}).get("root", "未知"))
            result["智能调优建议"] = result["fault_type_pred"].map(lambda x: EXPERT_RULES.get(x, {}).get("advice", "无"))

        result["模型"] = name
        result["模型版本"] = bundle["model_version"]
        file_hash = hashlib.sha256(raw).hexdigest()
        added, warnings = None, []
        if save:
            result, added, warnings = save_result(family, result, file_hash, model_hash, name, bundle["model_version"])
        return {"records": records(result), "file_hash": file_hash, "model_hash": model_hash,
                "model_version": bundle["model_version"], "count": len(result),
                "abnormal_count": int((result["检测结果"] == "异常").sum()),
                "saved": save, "added": added, "warnings": warnings}


def history(family, limit=1000, offset=0):
    family_check(family)
    path = db_path(family)
    if not path.exists():
        return {"records": [], "total": 0, "limit": limit, "offset": offset}
    table = "batch_detections" if family == "real" else "fault_detections"
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=15)) as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
            return {"records": [], "total": 0, "limit": limit, "offset": offset}
        total = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        if family == "real":
            columns = {row[1] for row in conn.execute("PRAGMA table_info(batch_detections)")}
            version = "COALESCE(model_version,'旧记录未记录版本')" if "model_version" in columns else "'旧记录未记录版本'"
            select = f"material_id AS 批次编号, model_name AS 模型, {version} AS 模型版本, prediction AS 检测结果, anomaly_score AS 异常分数, created_at AS 入库时间"
        else:
            select = "sample_id AS 样本编号,batch_id AS 模拟批次,model_name AS 模型,model_version AS 模型版本,fault_type_pred AS 预测故障类型,prediction AS 检测结果,created_at AS 入库时间,data_source AS 数据来源"
        df = pd.read_sql_query(f"SELECT {select} FROM {table} ORDER BY rowid DESC LIMIT ? OFFSET ?",
                               conn, params=(limit, offset))
    return {"records": records(df), "total": total, "limit": limit, "offset": offset}
