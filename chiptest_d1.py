"""D1 制造过程研究，完整批次评分、分页、核验与结果导出。"""
import json
import math

import pandas as pd
import streamlit as st

from chiptest_api_client import ApiError, get_json, request
from chiptest_ui import hero, section_heading


def move(delta, pages):
    st.session_state["d1_page"] = max(1, min(pages, st.session_state.get("d1_page", 1) + delta))


def main():
    hero("D1 制造过程研究", "另一套真实制造过程 · 独立特征、权重和批次划分，不直接套用 D2 模型。", "ST-AWFD D1 / RESEARCH")
    try:
        info = get_json("/d1/catalog")
        counts = info["counts"]
        st.warning("测试集只有两例异常，检出两例不代表稳定的100%召回率；当前误报较多，结果仅供复核。")
        for col, label, value in zip(st.columns(4), ["原始批次", "正常训练/验证批次", "保留测试批次", "缺步骤隔离批次"],
            [info["raw_batches"], counts["fit"] + counts["validation_normal"], counts["test"], counts["quarantine"]]):
            col.metric(label, value)
        detect_tab, experiments, source = st.tabs(["完整批次检测", "独立实验", "数据与隔离记录"])
        with detect_tab:
            name = st.selectbox("D1 检测模型", [m["name"] for m in info["models"]], key="d1_model")
            selected = next(m for m in info["models"] if m["name"] == name)
            origin = st.radio("D1 数据来源", ["官方保留测试集", "上传 D1 CSV"], horizontal=True, key="d1_source")
            raw = None
            if origin == "上传 D1 CSV":
                upload = st.file_uploader("上传含完整批次的 D1 原始测量 CSV", type=["csv"], key="d1_upload")
                raw = upload.getvalue() if upload else None
                st.caption("最多64 MiB、6000批次；必要步骤1/2/4/6/7，feature_1～feature_15；可选步骤-1/-2不用于模型。缺必要步骤拒绝评分。")
            else:
                st.caption("1807 个官方测试批次，1805 正常、2 异常；批次未参与拟合和阈值校准。")
            st.download_button("下载 D1 原始格式示例", request("GET", "/d1/template.csv").content, "d1_example.csv", "text/csv", key="d1_template")
            if st.button("检测 D1 完整批次", type="primary", disabled=origin == "上传 D1 CSV" and raw is None, key="d1_run"):
                st.session_state.pop("d1_result", None)
                with st.spinner("聚合步骤均值并使用独立 D1 权重评分……"):
                    if origin == "官方保留测试集":
                        result = request("POST", "/d1/test-detect", data={"model_name": name,
                            "expected_model_hash": selected["sha256"], "expected_data_hash": info["test_sha256"]}).json()
                    else:
                        result = request("POST", "/d1/detect", data={"model_name": name, "expected_model_hash": selected["sha256"]},
                            files={"file": ("d1.csv", raw, "text/csv")}).json()
                st.session_state["d1_result"] = {"result": result, "model_hash": selected["sha256"], "origin": origin, "raw": raw}
                st.session_state.pop("d1_page", None)
            saved = st.session_state.get("d1_result")
            if saved and saved["model_hash"] == selected["sha256"] and saved["origin"] == origin and saved["raw"] == raw:
                result = saved["result"]
                st.caption(f"本次 {result['count']} 批 · 预测异常 {result['abnormal_count']} 批 · 门槛 {result['threshold']:.6g} · 研究结果仅本会话保留，可导出。")
                frame = pd.DataFrame(result["records"]).rename(columns={"MaterialID": "生产批次", "score": "异常分数",
                    "prediction": "预测", "dataset_label": "数据集标注", "deviation_clues": "标准化偏离项（非因果）", "model_name": "模型", "model_hash": "模型版本"})
                pages = math.ceil(len(frame) / 25)
                a, b, c = st.columns([1, 2, 1])
                a.button("上一页", key="d1_prev", disabled=st.session_state.get("d1_page", 1) == 1, on_click=move, args=(-1, pages))
                page = b.selectbox("D1 结果页码 · 每页25批", list(range(1, pages + 1)), key="d1_page")
                c.button("下一页", key="d1_next", disabled=page == pages, on_click=move, args=(1, pages))
                st.dataframe(frame.iloc[(page - 1) * 25:page * 25], hide_index=True, width="stretch", column_config={"模型版本": None})
                st.caption("偏离项是相对正常训练均值的标准化差异，不是模型因果解释，更不能改称温度、压力或电压。")
                st.download_button("导出全部 D1 结果", frame.to_csv(index=False).encode("utf-8-sig"), "d1_results.csv", "text/csv", key="d1_export")
                st.download_button("导出 D1 检测证据", json.dumps({**result, "source_license": info["license"]}, ensure_ascii=False, indent=2), "d1_evidence.json", "application/json", key="d1_evidence")
        with experiments:
            section_heading("固定协议下的独立实验", "BATCH HOLDOUT")
            st.caption("默认孤立森林是测试前预先固定；不用两例异常的测试成绩选冠军。正常验证集95%分位数定门槛，严格大于才报警。")
            st.dataframe(pd.DataFrame([{"模型": m["name"], "准确率": m["accuracy"], "平衡准确率": m["balanced_accuracy"],
                "异常精确率": m["precision"], "异常召回率": m["recall"], "误报": m["confusion_matrix"][0][1],
                "漏报": m["confusion_matrix"][1][0]} for m in info["models"]]), hide_index=True, width="stretch",
                column_config={k: st.column_config.NumberColumn(format="percent") for k in ["准确率", "平衡准确率", "异常精确率", "异常召回率"]})
            st.write(f"拟合 {counts['fit']} 个正常批次，验证 {counts['validation_normal']} 个正常批次，测试 {counts['test']} 批。按批次隔离，追加缩放仅拟合训练批次。")
            st.caption("源数据已由发布者归一化，其上游预处理范围无法独立核验。异常极少导致精确率偏低；不能把本实验当成足够的工业泛化证据。")
            st.download_button("导出 D1 实验报告", json.dumps(info, ensure_ascii=False, indent=2), "d1_experiment.json", "application/json")
        with source:
            st.markdown("[ST-AWFD 官方来源](https://github.com/STMicroelectronics/ST-AWFD) · Furnari 等 · CC BY-NC-SA 4.0")
            st.write(info["source_discrepancy"])
            st.caption("602108行、5104批次、15匿名特征。MaterialID是生产批次，duration_ms是归一化经过时间，不是真实毫秒。")
            st.write(info["quarantine_reason"])
            st.write("隔离批次：" + "、".join(map(str, info["quarantined_ids"])))
            st.caption("原始文件不删除、不补造必要步骤；可选步骤未纳入均值模型。D1、D2、SECOM和图像不是逐片配对证据。")
    except ApiError as error:
        st.error(str(error))
