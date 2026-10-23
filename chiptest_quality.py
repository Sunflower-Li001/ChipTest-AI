"""真实 SECOM 质量研究页面，独立于 D2 与四类模拟电气诊断。"""
import math

import pandas as pd
import streamlit as st

from chiptest_api_client import ApiError, get_json, request
from chiptest_ui import hero, section_heading

DISPLAY = {"LogisticRegression": "逻辑回归", "RandomForest": "随机森林"}


def move_page(delta, pages):
    st.session_state["quality_page"] = max(1, min(pages, st.session_state.get("quality_page", 1) + delta))


def main():
    hero("真实生产质量研究", "UCI SECOM · 匿名制造测量与产线通过/失败标签 · 独立模型与独立验证。", "REAL DATA / RESEARCH")
    st.caption("本数据不含可命名的七项电气指标，不能判别低压、漏电、时序四类故障，也未与 SEM 图像逐片配对。")
    try:
        catalog = get_json("/quality/catalog")
    except ApiError:
        st.info("SECOM 研究数据服务暂未就绪。")
        return
    st.warning("当前基线误报较多，尚不适用于生产放行或报废判断。请同时查看失败召回率、精确率和误报，而不是只看准确率。")
    counts = catalog["counts"]
    for col, label, value in zip(st.columns(4), ["真实记录", "测量特征", "真实失败记录", "保留测试记录"],
        [sum(v["total"] for v in counts.values()), 590, sum(v["fail"] for v in counts.values()), counts["test"]["total"]]):
        col.metric(label, value)
    inspect_tab, experiment_tab, source_tab = st.tabs(["质量判别", "真实实验", "数据来源"])
    with inspect_tab:
        names = [item["name"] for item in catalog["models"]]
        name = st.selectbox("SECOM 模型", names, index=names.index(catalog["selected_model"]), format_func=lambda value: DISPLAY[value], key="quality_model")
        info = next(item for item in catalog["models"] if item["name"] == name)
        source = st.radio("质量数据来源", ["保留测试集", "上传 SECOM CSV"], horizontal=True, key="quality_source")
        raw = None
        try:
            if source == "保留测试集":
                raw = request("GET", "/quality/test.csv", params={"expected_hash": catalog["test_sha256"]}).content
                st.caption(f"{counts['test']['total']} 条 · 按时间保留的较晚记录，未用于拟合预处理、训练模型或选择阈值。")
            else:
                uploaded = st.file_uploader("上传符合 SECOM 字段的 CSV", type=["csv"], key="quality_upload")
                raw = uploaded.getvalue() if uploaded else None
                st.caption("590 项 measurement_001～measurement_590 测量列；缺失值允许，非数字与无穷大不允许；最多 8 MiB。")
            template = request("GET", "/quality/test.csv", params={"expected_hash": catalog["test_sha256"]}).content
            st.download_button("下载 SECOM 格式示例", template, "secom_test.csv", "text/csv", key="quality_template")
            if st.button("运行质量研究基线", type="primary", key="quality_run", disabled=raw is None):
                with st.spinner("按训练集预处理与固定验证阈值分析……"):
                    result = request("POST", "/quality/detect", data={"model_name": name, "expected_model_hash": info["sha256"]},
                        files={"file": ("secom.csv", raw, "text/csv")}).json()
                st.session_state["quality_result"] = {"model": name, "model_hash": info["sha256"], "source": source,
                    "raw": raw, "result": result}
                st.session_state.pop("quality_page", None)
        except (ApiError, ValueError) as error:
            st.error(str(error))
        task = st.session_state.get("quality_result")
        if task and task["model_hash"] == info["sha256"] and task["source"] == source and task["raw"] == raw:
            result = task["result"]
            st.caption(f"本次 {result['count']} 条 · 预测失败 {result['predicted_failures']} 条 · 固定阈值 {result['threshold']:.3f} · 结果仅保留本会话，可导出，不写原历史库。")
            frame = pd.DataFrame(result["records"]).rename(columns={"record_id": "记录编号", "timestamp": "数据集测试时间", "failure_score": "失败模型得分", "prediction": "预测", "provided_label": "文件提供标注", "missing_fraction": "缺失比例", "model_name": "模型", "model_hash": "模型版本"})
            frame = frame[[c for c in ["记录编号", "数据集测试时间", "文件提供标注", "预测", "失败模型得分", "缺失比例", "模型", "模型版本"] if c in frame]]
            pages = math.ceil(len(frame) / 25)
            previous, selector, following = st.columns([1, 2, 1])
            previous.button("上一页", key="quality_prev", disabled=st.session_state.get("quality_page", 1) == 1,
                on_click=move_page, args=(-1, pages))
            page = selector.selectbox("质量结果页码 · 每页25条", list(range(1, pages + 1)), key="quality_page")
            following.button("下一页", key="quality_next", disabled=page == pages, on_click=move_page, args=(1, pages))
            st.dataframe(frame.iloc[(page - 1) * 25:page * 25], hide_index=True, width="stretch", column_config={
                "失败模型得分": st.column_config.NumberColumn(format="percent"),
                "缺失比例": st.column_config.NumberColumn(format="percent"), "模型版本": None})
            st.caption("预测通过/失败不是工艺根因。上传文件提供的标注未经核实；缺失比例高的记录需要人工复核。")
            st.download_button("导出全部质量研究结果", frame.to_csv(index=False).encode("utf-8-sig"), "secom_predictions.csv", "text/csv", key="quality_export")
    with experiment_tab:
        section_heading("按时间保留的测试实验", "TEMPORAL HOLDOUT")
        st.dataframe(pd.DataFrame([{"模型": DISPLAY[item["name"]], "测试准确率": item["test"]["accuracy"],
            "平衡准确率": item["test"]["balanced_accuracy"], "失败精确率": item["test"]["failure_precision"],
            "失败召回率": item["test"]["failure_recall"], "失败F1": item["test"]["failure_f1"], "PR平均精确率": item["test"]["average_precision"]} for item in catalog["models"]]), hide_index=True, width="stretch",
            column_config={key: st.column_config.NumberColumn(format="percent") for key in ["测试准确率", "平衡准确率", "失败精确率", "失败召回率", "失败F1", "PR平均精确率"]})
        st.caption(f"测试集全部预测为通过也有 {catalog['majority_pass_test_accuracy']:.1%} 准确率，所以高总体准确率未必有检出失败的能力。默认模型与阈值只按验证集选择。")
        for item in catalog["models"]:
            with st.expander(DISPLAY[item["name"]] + " · 误报与漏报"):
                tn, fp = item["test"]["confusion_matrix_pass_fail"][0]
                fn, tp = item["test"]["confusion_matrix_pass_fail"][1]
                st.write(f"实际通过：预测通过 {tn}，误报失败 {fp}。实际失败：检出 {tp}，漏报 {fn}。")
        st.dataframe(pd.DataFrame([{"划分": {"train": "训练", "validation": "验证", "test": "测试"}[key],
            "记录数": values["total"], "通过": values["pass"], "失败": values["fail"], "开始": values["start"], "结束": values["end"]} for key, values in counts.items()]), hide_index=True, width="stretch")
        st.caption("仅训练集拟合缺失值填补、特征筛选与标准化；按时间划分且同一时间点不跨集合。验证集只有 11 个失败样本，阈值稳定性有限；不是新的独立工厂验证。")
    with source_tab:
        st.markdown("[UCI SECOM 官方来源](https://archive.ics.uci.edu/dataset/179/secom) · DOI 10.24432/C54305 · CC BY 4.0 · Michael McCann、Adrian Johnston")
        st.write("原始测量文件实际为 1567×590；原始标签中 -1 为通过、1 为失败，含测试时间。页面按原始文件核验结果适配，不凭官方简介的 591 字段描述虚构额外测量。")
        st.caption("匿名测量含缺失值与常量，未赋予电压、温度或气体含义。数据日期为 2008 年，不能代表当前工艺；记录编号由程序生成，不是厂内晶圆编号。")
