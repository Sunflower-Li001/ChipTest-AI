"""总看板只读数据整理；不同任务的单位、预测与实验成绩不混合。"""
from collections import Counter
from html import escape

import pandas as pd

from vision_labels import class_title

HISTORY_LIMIT = 200
FAMILIES = {"real": ("制造批次", "/v1/real/records", "批次记录"),
            "vision": ("显微图像", "/vision/records", "图像记录"),
            "fault": ("模拟电气", "/v1/fault/records", "样本记录")}
CATALOGS = {"real": "/v1/real/models", "fault": "/v1/fault/models", "d1": "/d1/catalog",
            "quality": "/quality/catalog", "vision": "/vision/catalog", "bosch": "/bosch/catalog",
            "loop": "/loop/catalog"}
MODEL_GROUPS = [("制造过程", ("real", "d1", "bosch"), "ST-AWFD D2 / D1 · BOSCH"),
                ("产线质量", ("quality",), "SECOM"), ("视觉识别", ("vision",), "Carinthia SEM"),
                ("模拟诊断", ("fault",), "四类电气状态"), ("工艺预测", ("loop",), "光刻 · 刻蚀 · 沉积")]
MODES = {"ready": "待开始", "running": "运行中", "paused": "已暂停", "awaiting_review": "待审核",
         "fault_hold": "测量待复核", "completed": "已完成", "stopped": "已停止"}


def load_overview(get_json, api_error):
    """不推理、不写库；任一接口失败只使对应区域缺失。"""
    data = {"catalogs": {}, "histories": {}, "unavailable": []}
    try:
        get_json("/health")
    except api_error:
        return {**data, "runs": None, "unavailable": ["service"]}
    for family, path in CATALOGS.items():
        try:
            result = get_json(path)
            if not isinstance(result.get("models"), list):
                raise ValueError("模型目录格式异常")
            data["catalogs"][family] = result
        except (api_error, ValueError, KeyError, TypeError):
            data["unavailable"].append(family + ":catalog")
    for family, (_, path, _) in FAMILIES.items():
        try:
            result = get_json(path, params={"limit": HISTORY_LIMIT, "offset": 0})
            total, rows = result["total"], result["records"]
            if not isinstance(total, int) or total < 0 or not isinstance(rows, list) or len(rows) > total:
                raise ValueError("历史统计格式异常")
            data["histories"][family] = {"total": total, "records": rows}
        except (api_error, ValueError, KeyError, TypeError):
            data["unavailable"].append(family + ":history")
    try:
        data["runs"] = get_json("/loop/runs")
        if not isinstance(data["runs"], list):
            raise ValueError("实验列表格式异常")
    except (api_error, ValueError, KeyError, TypeError):
        data["runs"] = None
        data["unavailable"].append("loop:runs")
    return data


def model_inventory(catalogs):
    groups = []
    for label, keys, note in MODEL_GROUPS:
        count = sum(len(catalogs[key]["models"]) for key in keys) if all(key in catalogs for key in keys) else None
        groups.append({"label": label, "count": count, "note": note})
    total = sum(row["count"] for row in groups) if all(row["count"] is not None for row in groups) else None
    return groups, total


def result_label(family, row):
    if family == "vision":
        try:
            return class_title(int(row["predicted_class"]))
        except (KeyError, TypeError, ValueError):
            return "类别未记录"
    if family == "fault":
        return str(row.get("预测故障类型") or row.get("检测结果") or "未记录")
    return str(row.get("检测结果") or "未记录")


def distribution(family, history):
    return Counter(result_label(family, row) for row in history["records"])


def history_time(value):
    try:
        parsed = pd.Timestamp(value)
        if pd.isna(parsed):
            return pd.NaT
        # 原D2/模拟历史由BEIJING_TIME写入，但字符串不带时区。
        return (parsed.tz_localize("Asia/Shanghai") if parsed.tzinfo is None else parsed).tz_convert("UTC")
    except (ValueError, TypeError, OverflowError):
        return pd.NaT


def recent_records(histories, family="all"):
    result = []
    for key, history in histories.items():
        if family not in ("all", key):
            continue
        for index, row in enumerate(history["records"]):
            result.append({"来源": FAMILIES[key][0],
                           "对象": str(row.get("filename") if key == "vision" else row.get("批次编号") if key == "real" else row.get("样本编号")),
                           "结果": result_label(key, row), "模型": str(row.get("model_name") if key == "vision" else row.get("模型", "未记录")),
                           "保存时间": row.get("created_at") if key == "vision" else row.get("入库时间"),
                           "_order": index})
    if not result:
        return []
    frame = pd.DataFrame(result)
    # 仅合并排序，不把不同任务的异常率和总记录数合算。
    frame["_time"] = pd.to_datetime(frame["保存时间"].map(history_time), utc=True)
    frame["保存时间"] = frame["_time"].map(lambda value: value.tz_convert("Asia/Shanghai").strftime("%m-%d %H:%M:%S") if pd.notna(value) else "未记录")
    return frame.sort_values(["_time", "_order"], ascending=[False, True], na_position="last", kind="stable").drop(columns=["_time", "_order"]).to_dict("records")


def html_table(rows, columns):
    """保存的文件名/模型名属于不可信输入，所有表格值均转义。"""
    header = "".join(f"<th>{escape(str(column))}</th>" for column in columns)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(row.get(column) if row.get(column) is not None else '未记录'))}</td>" for column in columns) + "</tr>" for row in rows)
    return f'<div class="ct-overview-table-scroll"><table class="ct-overview-table"><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def default_run(runs):
    """默认最近完成的实验；没有完成实验时明确展示最近未完成状态。"""
    return next((row for row in runs if row["mode"] == "completed"), runs[0] if runs else None)


def coverage_rows(catalogs):
    known = [("ST-AWFD D2", "real", "真实制造过程", "1,156批次", "604测试批次"),
             ("ST-AWFD D1", "d1", "独立真实过程", "5,104批次", "1,807测试批次；仅2例异常"),
             ("BOSCH", "bosch", "真实刻蚀软测量", "96片过程 / 75片终测匹配", "15片独立测试"),
             ("SECOM", "quality", "真实产线质量", "1,567条测量", "314条测试；当前误报较多"),
             ("Carinthia", "vision", "真实SEM图像", "4,591张", "688张测试；不是缺陷分割"),
             ("模拟电气", "fault", "生成的模拟数据", "1,200条 / 30批", "200条测试"),
             ("三工序机台", "loop", "可复现模拟", "每工序2,880条研究数据", "同片光刻→刻蚀→沉积")]
    return [{"数据来源": name, "身份": identity, "规模": size, "验证范围": scope,
             "模型": str(len(catalogs[key]["models"])) if key in catalogs else "暂不可用"}
            for name, key, identity, size, scope in known]
