import requests
from pathlib import Path
from chiptest_api_client import BASE_URL
import streamlit as st
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
st.title("ChipTest-AI：教学电压检测")
st.caption("教学数据 · 单项电压异常检测")
session = requests.Session()
session.trust_env = False
try:
    response = session.get(BASE_URL + "/health", timeout=5)
    response.raise_for_status()
except requests.exceptions.RequestException:
    st.error("检测服务暂时不可用，请稍后重试。")
    st.stop()
voltage = st.number_input("请输入输出电压（V）", value=3.28)
if st.button("检测电压"):
    result = session.get(
        BASE_URL + "/voltage",
        params={"output_voltage": voltage}, timeout=5
    )
    data = result.json()
    if data["anomaly_label"] == -1:
        st.write("检测结果：异常")
    else:
        st.write("检测结果：正常")
if st.button("查看历史记录"):
    records_response = session.get(BASE_URL + "/records", timeout=5)
    records = records_response.json()["records"]
    history_df = pd.DataFrame(
        records, columns=["输出电压（V）", "检测标签", "入库时间"]
    )
    history_df["入库时间"] = history_df["入库时间"].fillna("未记录")
    history_df["检测结果"] = history_df["检测标签"].map({1: "正常", -1: "异常"})
    st.write(history_df)
    abnormal_count = (history_df["检测标签"] == -1).sum()
    st.write("历史异常记录数：", int(abnormal_count))
    counts = history_df["检测结果"].value_counts()
    st.bar_chart(counts)
uploaded_file = st.file_uploader("上传芯片测试 CSV", type="csv")

if uploaded_file is not None:
    # 1. 读取文件
    try:
        df = pd.read_csv(uploaded_file)
    except pd.errors.EmptyDataError:
        st.write("CSV 是空文件，请添加表头和测试记录。")
        st.stop()
    except UnicodeDecodeError:
        st.write("文件编码无法识别，请另存为 UTF-8 编码的 CSV。")
        st.stop()
    except pd.errors.ParserError:
        st.write("CSV 格式有误，请检查每行的列数和逗号。")
        st.stop()

    # 2. 检查数据
    if df.empty:
        st.write("CSV 没有测试记录，请添加数据后重新上传。")
        st.stop()

    if "output_voltage" not in df.columns:
        st.write("CSV 缺少 output_voltage 列，请检查表头。")
        st.stop()

    st.write("原始数据（前 10 条）")
    st.write(df.head(10))

    df["output_voltage"] = pd.to_numeric(
        df["output_voltage"], errors="coerce"
    )
    if df["output_voltage"].isna().any():
        st.write("电压列中有空白或非数字内容，请修改后重新上传。")
        st.stop()

    if df["output_voltage"].isin([float("inf"), float("-inf")]).any():
        st.write("电压不能是无穷大，请修改后重新上传。")
        st.stop()

    # 3. 点击按钮后才开始检测
    if not st.button("检测并保存 CSV"):
        st.stop()

    # 4. 准备故障类型模型
    train_df = pd.read_csv(
        Path(__file__).resolve().parent / "fault_train.csv", encoding="gbk"
    )
    train_X = train_df[["output_voltage"]]
    train_y = train_df["fault_type"]
    fault_model = RandomForestClassifier(random_state=42)
    fault_model.fit(train_X, train_y)

    X = df[["output_voltage"]]
    df["fault_type_pred"] = fault_model.predict(X)

    # 5. 逐条请求接口，检测并保存到数据库
    labels = []
    saved_times = []
    for value in df["output_voltage"]:
        try:
            result = session.get(
                BASE_URL + "/voltage",
                params={"output_voltage": float(value)}, timeout=5
            )
            result.raise_for_status()
            data = result.json()
            labels.append(data["anomaly_label"])
            saved_times.append(data["created_at"])
        except requests.exceptions.RequestException:
            st.write("检测中断，部分记录可能已保存。请先查看历史记录。")
            st.stop()

    # 6. 整理并展示结果
    df["anomaly_label"] = labels
    df["检测结果"] = df["anomaly_label"].map({1: "正常", -1: "异常"})
    df["入库时间"] = saved_times
    anomalies = df[df["anomaly_label"] == -1]

    st.write("检测完成，本次保存记录数：", len(df))
    st.write("本次异常记录数：", len(anomalies))

    st.write("全部检测结果")
    st.write(df)

    st.write("异常样本及预测故障类型")
    st.write(anomalies)

    st.write("本次正常与异常数量")
    st.bar_chart(df["检测结果"].value_counts())
