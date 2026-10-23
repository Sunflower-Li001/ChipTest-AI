"""视觉批量检测：真实分组推理、部分结果保留、分页与选中图片详情。"""
import base64
import hashlib
import io
import json
import math

import pandas as pd
from PIL import Image
import streamlit as st

from chiptest_api_client import ApiError, get_json, request
from chiptest_ui import section_heading
from vision_labels import class_profile, class_title, LABEL_BASIS

GROUP_SIZE = 16
PAGE_SIZE = 16
UPLOAD_MAX_COUNT = 200
UPLOAD_MAX_BYTES = 64 * 1024 * 1024


def group_request(source, name, inputs, offset, count, model_hash, signature, save=False):
    data = {"model_name": name, "save": str(save).lower(), "expected_model_hash": model_hash}
    if source == "真实测试集":
        data.update(offset=str(offset), limit=str(count), expected_dataset_signature=signature)
        try:
            result = request("POST", "/vision/test-batch", data=data).json()
        except ValueError as error:
            raise ApiError("批量检测返回了无法读取的结果，请重试。") from error
        if not isinstance(result, dict) or result.get("dataset_signature") != signature:
            raise ApiError("测试数据版本已变化，请重新检测。")
    else:
        files = [("files", (item["filename"], item["raw"], "application/octet-stream"))
                 for item in inputs[offset:offset + count]]
        try:
            result = request("POST", "/vision/batch", data=data, files=files).json()
        except ValueError as error:
            raise ApiError("批量检测返回了无法读取的结果，请重试。") from error
        if not isinstance(result, dict) or not isinstance(result.get("records"), list):
            raise ApiError("批量检测返回的结果格式异常，请重试。")
        for row in result["records"]:
            row["input_index"] += offset
    if result.get("model_hash") != model_hash or len(result.get("records", [])) != count:
        raise ApiError("批量结果与当前任务不一致，请重新检测。")
    return result


def filter_rows(rows, status, label):
    result = rows
    if status == "待复核":
        result = [row for row in result if row.get("needs_review") or row["status"] == "error"]
    elif status == "有效结果":
        result = [row for row in result if row["status"] == "ok"]
    elif status == "读取失败":
        result = [row for row in result if row["status"] == "error"]
    elif status == "标注不一致":
        result = [row for row in result if row["status"] == "ok" and row.get("true_class") is not None
                  and row["predicted_class"] != row["true_class"]]
    if label:
        result = [row for row in result if row.get("predicted_class") == label]
    return result


def result_frame(rows, full=False):
    frame = pd.DataFrame([{"序号": row["input_index"] + 1, "图片": row["filename"],
        "预测外观": class_title(row["predicted_class"]) if row["status"] == "ok" else "—",
        "模型得分": row.get("score"),
        "数据集标注": class_title(row["true_class"]) if row.get("true_class") is not None else "—",
        "状态": "读取失败" if row["status"] == "error" else "待复核" if row.get("needs_review") else "已识别",
        "说明": row.get("error") or "；".join(row.get("review_reasons", [])),
        "保存时间": row.get("created_at", "未保存")} for row in rows])
    if full:
        for column, field in [("模型", "model_name"), ("模型版本", "model_hash"), ("检测时间", "detected_at")]:
            frame[column] = [row.get(field, "—") for row in rows]
    return frame


def change_page(delta, total):
    st.session_state["vision_batch_page"] = min(total, max(1, st.session_state.get("vision_batch_page", 1) + delta))


def detail(state, row, inputs):
    if state["source"] == "真实测试集":
        raw = request("GET", "/vision/sample/" + row["filename"]).content
    else:
        raw = inputs[row["input_index"]]["raw"]
    left, middle, right = st.columns(3, gap="large")
    with left:
        section_heading("选中图片", "SEM INPUT")
        try:
            with Image.open(io.BytesIO(raw)) as image:
                if max(image.size) <= 4096 and image.width * image.height <= 16_000_000:
                    st.image(raw, width="stretch")
                else:
                    st.warning("图片尺寸超出支持范围。")
        except (OSError, ValueError):
            st.warning("图片无法预览。")
        st.caption(f"第 {row['input_index'] + 1} 张 · {row['filename']}")
        if row.get("true_class") is not None:
            st.caption("数据集标注：" + class_title(row["true_class"]))
    with middle:
        section_heading("识别结果", "CLASSIFICATION")
        if row["status"] == "error":
            st.error(row["error"])
        else:
            profile = class_profile(row["predicted_class"])
            st.metric("预测外观类别", profile["name"])
            st.write(profile["description"])
            st.metric("模型得分", f"{row['score']:.1%}")
            st.caption("模型得分表示类别倾向，未经正确概率校准。")
            for reason in row.get("review_reasons", []):
                st.warning(reason)
    with right:
        section_heading("模型关注区域", "GRAD-CAM")
        if row["status"] == "ok":
            heat_key = state["key"] + ":" + str(row["input_index"])
            cache = st.session_state.setdefault("vision_batch_heat", {})
            if st.button("生成选中图片热图", key="vision_batch_heat_button"):
                with st.spinner("分析选中图片的关注区域……"):
                    data = request("POST", "/vision/detect", data={"model_name": state["model_name"],
                        "explain": "true", "save": "false", "expected_model_hash": state["model_hash"]},
                        files={"file": (row["filename"], raw, "application/octet-stream")}).json()
                    if data["image_hash"] != row["image_hash"] or data["predicted_class"] != row["predicted_class"]:
                        raise ApiError("图像或识别结果已变化，请重新检测。")
                    if len(cache) >= 8:
                        cache.clear()
                    cache[heat_key] = data["attention_png"]
            if heat_key in cache:
                st.image(base64.b64decode(cache[heat_key]), width="stretch")
        st.caption("暖色表示对当前分类影响较大的区域。热图不代表缺陷边界，不用于尺寸或面积测量。")
    if state["source"] == "真实测试集":
        from chiptest_annotations import show
        show(row["filename"], "vision_batch")


def completed(state, inputs):
    records = state["records"]
    success = [row for row in records if row["status"] == "ok"]
    review = sum(bool(row.get("needs_review")) for row in success) + len(records) - len(success)
    cols = st.columns(4)
    for column, label, value in zip(cols, ["待检测图片", "已处理图片", "有效结果", "待复核"],
                                     [state["total"] - state["done"], state["done"], len(success), review]):
        column.metric(label, value)
    st.progress(state["done"] / state["total"], text=f"检测进度：{state['done']:,}/{state['total']:,}")
    if len(records) != len(success):
        st.caption(f"读取失败：{len(records) - len(success):,} 张，可在结果筛选中查看原因。")
    if state.get("error"):
        st.warning(state["error"] + " 已完成结果保留，可继续未完成部分。")
    known = [row for row in success if row.get("true_class") is not None]
    if known:
        correct = sum(row["predicted_class"] == row["true_class"] for row in known)
        st.caption(f"与数据集标注一致：{correct:,}/{len(known):,} 张 · 不作为跨晶圆或跨工厂性能。")
    if not records:
        return
    left, right = st.columns(2)
    status = left.selectbox("筛选结果", ["全部结果", "待复核", "有效结果", "读取失败", "标注不一致"], key="vision_batch_filter")
    label = right.selectbox("筛选外观", list(range(7)), format_func=lambda value: "全部外观" if not value else class_title(value), key="vision_batch_class_filter")
    filtered = filter_rows(records, status, label)
    st.caption(f"当前筛选 {len(filtered):,} 张 · 每页 {PAGE_SIZE} 张")
    if filtered:
        total_pages = math.ceil(len(filtered) / PAGE_SIZE)
        page_key = "vision_batch_page"
        st.session_state[page_key] = min(total_pages, max(1, st.session_state.get(page_key, 1)))
        previous, selector, following = st.columns([1, 2, 1])
        previous.button("上一页", disabled=st.session_state[page_key] == 1, key="vision_batch_prev",
                        on_click=change_page, args=(-1, total_pages), width="stretch")
        page = selector.selectbox("结果页码", list(range(1, total_pages + 1)),
            format_func=lambda value: f"第 {value}/{total_pages} 页", key=page_key, label_visibility="collapsed")
        following.button("下一页", disabled=page == total_pages, key="vision_batch_next",
                         on_click=change_page, args=(1, total_pages), width="stretch")
        page_rows = filtered[(page - 1) * PAGE_SIZE:page * PAGE_SIZE]
        st.dataframe(result_frame(page_rows), hide_index=True, width="stretch",
                     column_config={"模型得分": st.column_config.NumberColumn(format="percent")})
        options = [row["input_index"] for row in page_rows]
        if st.session_state.get("vision_batch_detail") not in options:
            st.session_state["vision_batch_detail"] = options[0]
        selected = st.selectbox("查看当前页图片详情", options,
            format_func=lambda value: f"第 {value + 1} 张 · {next(row['filename'] for row in page_rows if row['input_index'] == value)}",
            key="vision_batch_detail")
        detail(state, next(row for row in page_rows if row["input_index"] == selected), inputs)
    else:
        st.info("没有符合当前筛选条件的图片。")
    st.download_button("导出已处理的全部结果", result_frame(records, full=True).to_csv(index=False).encode("utf-8-sig"),
                       "vision_batch_results.csv", "text/csv", key="vision_batch_export")
    if st.button("保存本批已识别结果", disabled=not success, key="vision_batch_save"):
        progress = st.progress(0, text="正在保存已识别结果……")
        added = 0
        try:
            for offset in range(0, state["done"], GROUP_SIZE):
                count = min(GROUP_SIZE, state["done"] - offset)
                response = group_request(state["source"], state["model_name"], inputs, offset, count,
                    state["model_hash"], state["signature"], save=True)
                state["records"][offset:offset + count] = response["records"]
                added += response["added"]
                progress.progress((offset + count) / state["done"], text=f"保存进度：{offset + count}/{state['done']}")
            st.success(f"保存完成 · 新增 {added:,} 条；重复图像与模型版本不重复入库，读取失败的图片不保存。")
        except ApiError as error:
            st.error(str(error) + f" 本次已新增 {added} 条，请查看历史后重试；重复保存不会重复入库。")


def main(catalog):
    with st.container(border=True):
        left, right = st.columns(2)
        source = left.selectbox("批量图像来源", ["真实测试集", "上传多张图片"], key="vision_batch_source")
        names = [item["model_name"] for item in catalog["models"]]
        name = right.selectbox("批量视觉模型", names, index=names.index(catalog["selected_model"]), key="vision_batch_model")
        info = next(item for item in catalog["models"] if item["model_name"] == name)
        inputs, total, signature = [], 0, ""
        if source == "真实测试集":
            manifest = get_json("/vision/test-images")
            total, signature = manifest["count"], manifest["signature"]
            st.caption(f"保留测试集：{total:,} 张真实 SEM 图像 · 六类图像 · 未参与训练或参数选择")
        else:
            uploads = st.file_uploader("选择多张 SEM 图片", type=["jpg", "jpeg", "png"],
                accept_multiple_files=True, key="vision_batch_upload")
            if len(uploads) > UPLOAD_MAX_COUNT:
                st.error(f"单批最多 {UPLOAD_MAX_COUNT} 张，请分批上传。")
                return
            inputs = [{"filename": item.name, "raw": item.getvalue()} for item in uploads]
            if sum(len(item["raw"]) for item in inputs) > UPLOAD_MAX_BYTES:
                st.error("本批图片超过 64 MiB，请分批上传。")
                return
            total = len(inputs)
            hasher = hashlib.sha256()
            for item in inputs:
                hasher.update(json.dumps([item["filename"], len(item["raw"])], ensure_ascii=False).encode())
                hasher.update(hashlib.sha256(item["raw"]).digest())
            signature = hasher.hexdigest()
            st.caption(f"已选择 {total:,} 张 · 单张最大 8 MiB，单批最多 200 张、64 MiB")
        st.caption("适用范围：与 Carinthia 相似的 SEM 局部图像。类别 2、5 样本少；图内无可见缺陷不代表晶圆合格。")
        key = source + ":" + signature + ":" + info["model_hash"]
        state = st.session_state.get("vision_batch_result")
        valid = state is not None and state["key"] == key
        resume = valid and 0 < state["done"] < total
        title = "继续未完成检测" if resume else "重新批量检测" if valid and state["done"] == total else "开始批量检测"
        run = st.button(title, type="primary", disabled=total == 0, key="vision_batch_run")
    if run:
        if not resume:
            state = {"key": key, "source": source, "signature": signature, "model_name": name,
                "model_hash": info["model_hash"], "total": total, "done": 0, "records": []}
            st.session_state["vision_batch_result"] = state
            st.session_state.pop("vision_batch_page", None)
            st.session_state.pop("vision_batch_detail", None)
            st.session_state.pop("vision_batch_heat", None)
            st.session_state.pop("vision_batch_filter", None)
            st.session_state.pop("vision_batch_class_filter", None)
        state.pop("error", None)
        progress = st.progress(state["done"] / total, text=f"检测进度：{state['done']}/{total}")
        try:
            for offset in range(state["done"], total, GROUP_SIZE):
                count = min(GROUP_SIZE, total - offset)
                response = group_request(source, name, inputs, offset, count, info["model_hash"], signature)
                state["records"].extend(response["records"])
                state["done"] += len(response["records"])
                progress.progress(state["done"] / total, text=f"检测进度：{state['done']}/{total}")
        except ApiError as error:
            state["error"] = str(error)
        st.rerun()
    with st.expander("六类图像分别是什么？"):
        st.caption(LABEL_BASIS)
        st.dataframe(pd.DataFrame([{"外观类别": class_title(label), "具体外观": class_profile(label)["description"]}
            for label in range(1, 7)]), hide_index=True, width="stretch")
    if valid:
        completed(state, inputs)
    elif total:
        st.info("图片准备完成，开始批量检测后显示结果。")
