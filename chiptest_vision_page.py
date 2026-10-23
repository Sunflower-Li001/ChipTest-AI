"""评委可直接使用的真实 SEM 图片分类页；推理和保存由接口完成。"""
import base64
import hashlib
import io
import json

import pandas as pd
from PIL import Image
import streamlit as st

from chiptest_api_client import ApiError, get_json, request
from chiptest_ui import hero, section_heading
from vision_labels import CLASS_PROFILES, LABEL_BASIS, class_profile, class_title


def classify(name, raw, explain, save=False, model_hash=None, filename="image.jpg"):
    return request("POST", "/vision/detect", data={"model_name": name, "explain": str(explain).lower(),
        "save": str(save).lower(), **({"expected_model_hash": model_hash} if model_hash else {})},
        files={"file": (filename, raw, "application/octet-stream")}).json()


def experiments(catalog):
    audit = catalog["dataset"]
    st.write("Carinthia · 真实扫描电镜图像 · 六类图像分类")
    st.caption("中文名称说明真实样例的外观，编号沿用原始标注。图内无可见缺陷不代表整片晶圆合格。")
    comparison = [{"模型": item["model_name"], "测试准确率": item["accuracy"],
        "宏平均 F1": item["macro_f1"], "平均类别召回率": item["balanced_accuracy"],
        "单张模型推理(ms)": round(item["median_model_inference_ms_cpu"], 1)} for item in catalog["models"]]
    st.dataframe(pd.DataFrame(comparison), hide_index=True, width="stretch", column_config={
        key: st.column_config.NumberColumn(format="percent") for key in ["测试准确率", "宏平均 F1", "平均类别召回率"]})
    st.caption("默认模型由验证集宏平均 F1 选择。模型得分未经概率校准；测试集仅用于最终评估。")
    selected = st.selectbox("查看模型实验", [row["model_name"] for row in catalog["models"]], key="vision_experiment_model")
    item = next(row for row in catalog["models"] if row["model_name"] == selected)
    left, right = st.columns(2)
    with left:
        section_heading("各类别识别表现", "CLASS PERFORMANCE")
        report = item["classification_report"]
        st.dataframe(pd.DataFrame([{"类别": class_title(i), "精确率": report[str(i)]["precision"],
            "召回率": report[str(i)]["recall"], "F1": report[str(i)]["f1-score"],
            "测试图片数": int(report[str(i)]["support"])} for i in range(1, 7)]), hide_index=True, width="stretch")
    with right:
        section_heading("混淆矩阵", "TRUE / PREDICTED")
        labels = [class_title(i) for i in range(1, 7)]
        st.dataframe(pd.DataFrame(item["confusion_matrix"], index=labels, columns=labels), width="stretch")
        st.caption("行是真实类别，列是预测类别。")
    with st.expander("数据来源与验证范围"):
        st.link_button("查看官方数据集", catalog["source_url"])
        st.write(f"原始图像 {audit['original_count']:,} 张；去重与冲突检查后使用 {audit['usable_unique_count']:,} 张。")
        st.dataframe(pd.DataFrame([{"类别": class_title(i), **{part: audit["split_counts"][part].get(str(i), 0)
            for part in ["train", "validation", "test"]}} for i in range(1, 7)]).rename(
            columns={"train": "训练", "validation": "验证", "test": "测试"}), hide_index=True, width="stretch")
        st.write("统一裁去四周 5 像素以去除类别相关边框。使用预训练网络提取特征，训练新的分类部分。")
        for limitation in audit["limitations"]:
            st.caption(limitation)
        st.caption("来源：Kofler 等，Carinthia v2，DOI 10.5281/zenodo.10715190 · CC BY 4.0。")
        if catalog.get("expert_annotations"):
            st.caption("已核验 Carinthia-S 对应的 4591 份专家二值掩膜；原图逐像素一致，沿用原划分。仍为同一批图像，未增加稀有类别样本；掩膜仅供对照，尚未训练分割模型。")
    predictions = get_json("/vision/samples")
    st.caption(f"检测页提供 {len(predictions)} 个来自保留测试集的真实类别样例。")
    errors = get_json("/vision/errors/" + selected)
    if errors:
        section_heading("误判样例", "ERROR ANALYSIS")
        columns = st.columns(3)
        for index, row in enumerate(errors):
            with columns[index % 3]:
                st.image(request("GET", "/vision/sample/" + row["file_name"]).content, width="stretch")
                st.caption(f"标注：{class_title(row['true_class'])} → 预测：{class_title(row['predicted_class'])} · 得分 {row['score']:.1%}")
    report = {**catalog, "appearance_profiles": CLASS_PROFILES, "label_basis": LABEL_BASIS}
    st.download_button("导出实验报告", json.dumps(report, ensure_ascii=False, indent=2), "vision_experiment.json", "application/json")


def render():
    try:
        catalog = get_json("/vision/catalog")
    except ApiError as error:
        st.info("视觉检测正在准备，模型验证完成后开放识别。" if str(error) == "Not Found" else str(error))
        return
    detect_tab, experiment_tab, history_tab = st.tabs(["图像检测", "模型实验", "历史记录"])
    with detect_tab:
        with st.container(border=True):
            left, right = st.columns(2)
            source = left.selectbox("图像来源", ["真实测试样例", "上传检测图像"], key="vision_source")
            names = [row["model_name"] for row in catalog["models"]]
            name = right.selectbox("视觉模型", names, index=names.index(catalog["selected_model"]), key="vision_model")
            raw = None
            known = None
            filename = "image.jpg"
            if source == "真实测试样例":
                choices = get_json("/vision/samples")
                identifier = st.selectbox("选择样例", [row["id"] for row in choices],
                    format_func=lambda value: class_title(next(row['label'] for row in choices if row['id'] == value)),
                    key="vision_sample")
                raw = request("GET", "/vision/sample/" + identifier).content
                filename = identifier
                known = next(row["label"] for row in choices if row["id"] == identifier)
                st.caption(class_profile(known)["description"])
            else:
                upload = st.file_uploader("上传 SEM 检测图片", type=["jpg", "jpeg", "png"], key="vision_upload")
                if upload is not None:
                    raw = upload.getvalue()
                    filename = upload.name
            explain = st.checkbox("显示模型关注区域", value=True, key="vision_attention")
            st.caption("适用范围：与 Carinthia 相似的晶圆生产层 SEM 局部图像。普通照片和其他成像条件的效果尚未验证。")
            st.caption("类别 2、5 的样本极少，识别结果用于辅助复核。")
            run = st.button("开始图像识别", type="primary", disabled=raw is None, key="vision_detect")
        with st.expander("六类图像分别是什么？"):
            st.caption(LABEL_BASIS)
            st.dataframe(pd.DataFrame([{"类别": class_title(label), "具体外观": profile["description"]}
                for label, profile in CLASS_PROFILES.items()]), hide_index=True, width="stretch")
        if raw is not None:
            selected = next(row for row in catalog["models"] if row["model_name"] == name)
            key = hashlib.sha256(raw).hexdigest() + ":" + selected["model_hash"] + ":" + str(explain)
            if run:
                st.session_state.pop("vision_result", None)
                try:
                    with st.spinner("识别图像并分析关注区域……"):
                        data = classify(name, raw, explain, model_hash=selected["model_hash"], filename=filename)
                    st.session_state["vision_result"] = {"key": key, "data": data}
                except ApiError as error:
                    st.error(str(error))
            saved = st.session_state.get("vision_result")
            data = saved["data"] if saved and saved["key"] == key else None
            left, middle, right = st.columns([1, 1, 1], gap="large")
            with left:
                section_heading("原始检测图像", "SEM INPUT")
                try:
                    image = Image.open(io.BytesIO(raw))
                    if len(raw) <= 8 * 1024 * 1024 and max(image.size) <= 4096 and image.width * image.height <= 16_000_000:
                        st.image(raw, width="stretch")
                except (OSError, ValueError):
                    st.warning("图片无法预览，请确认格式。")
                if known is not None:
                    st.caption(f"数据集标注：{class_title(known)} · 保留测试集")
            with middle:
                section_heading("识别结果", "CLASSIFICATION")
                if data:
                    st.metric("预测外观类别", class_profile(data['predicted_class'])["name"])
                    st.caption(f"对应数据集类别 {data['predicted_class']}")
                    st.write(class_profile(data['predicted_class'])["description"])
                    st.caption("外观分类用于辅助复核；具体缺陷成因需要进一步检测确认。")
                    st.metric("模型得分", f"{data['score']:.1%}")
                    st.caption("得分表示模型的类别倾向，不代表经过验证的正确概率。")
                    st.caption(f"本次处理 {data['elapsed_ms']:.0f} ms · {data['model_name']}")
                    for reason in data["review_reasons"]:
                        st.warning(reason)
                    if known is not None and data["predicted_class"] != known:
                        st.warning(f"本样例预测与数据集标签不一致：标注为{class_title(known)}，请人工复核。")
                    st.dataframe(pd.DataFrame([{"类别": class_title(label), "模型得分": score}
                        for label, score in data["scores"].items()]), hide_index=True, width="stretch",
                        column_config={"模型得分": st.column_config.NumberColumn(format="percent")})
                else:
                    st.info("准备完成，开始识别后显示结果。")
            with right:
                section_heading("模型关注区域", "GRAD-CAM")
                if data and data.get("attention_png"):
                    st.image(base64.b64decode(data["attention_png"]), width="stretch")
                st.caption("暖色表示对当前分类影响较大的区域。热图不是缺陷边界，不用于尺寸或面积测量。")
            if known is not None and catalog.get("expert_annotations"):
                from chiptest_annotations import show
                show(identifier, "vision_single")
            if data:
                if st.button("保存视觉检测结果", key="vision_save"):
                    try:
                        result = classify(name, raw, False, True, data["model_hash"], filename)
                        data.update(saved=True, added=result["added"], created_at=result["created_at"])
                        st.success("检测结果已保存。" if result["added"] else "该图像与模型版本的结果已保存，无需重复入库。")
                    except ApiError as error:
                        st.error(str(error))
                report = {k: v for k, v in data.items() if k != "attention_png"}
                report.update(predicted_appearance=class_profile(data["predicted_class"])["name"],
                    appearance_description=class_profile(data["predicted_class"])["description"], label_basis=LABEL_BASIS)
                st.download_button("导出本次识别报告", json.dumps(report,
                    ensure_ascii=False, indent=2), "vision_detection.json", "application/json")
    with experiment_tab:
        experiments(catalog)
    with history_tab:
        show_history()


def show_history():
    page = st.number_input("历史页码", min_value=1, value=1, step=1, key="vision_history_page")
    if st.button("查看视觉历史", key="vision_history"):
        st.session_state["vision_history_data"] = get_json("/vision/records", params={"limit": 50, "offset": (page - 1) * 50})
    history = st.session_state.get("vision_history_data")
    if history:
        st.caption(f"共 {history['total']:,} 条 · 每页最多 50 条")
        frame = pd.DataFrame([{"文件": row["filename"], "模型": row["model_name"],
            "预测类别": class_title(row['predicted_class']), "模型得分": row["score"], "保存时间": row["created_at"]}
            for row in history["records"]])
        st.dataframe(frame, hide_index=True, width="stretch")
        st.download_button("导出本页历史", frame.to_csv(index=False).encode("utf-8-sig"), "vision_history.csv", "text/csv")


def main():
    hero("视觉缺陷检测", "批量识别真实 SEM 图像，筛选待复核结果并查看单张详情。", "CARINTHIA · 真实 SEM")
    mode = st.radio("检测方式", ["批量检测", "单张检测"], horizontal=True, key="vision_mode")
    try:
        if mode == "单张检测":
            render()
        else:
            from chiptest_vision_batch import main as batch_main
            catalog = get_json("/vision/catalog")
            detection, experiment, history = st.tabs(["批量检测", "模型实验", "历史记录"])
            with detection:
                batch_main(catalog)
            with experiment:
                experiments(catalog)
            with history:
                show_history()
    except ApiError as error:
        if str(error) == "Not Found":
            st.info("批量检测服务暂未就绪。")
        else:
            st.error(str(error))
