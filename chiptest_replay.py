"""离线回放驾驶舱：可暂停的时钟、趋势、完整批次告警及数据状态镜像。"""
from html import escape
import math
from time import monotonic

import altair as alt
import pandas as pd
import streamlit as st

from chiptest_api_client import ApiError, request
from chiptest_pages import model_catalog
from chiptest_ui import COLORS, DISPLAY, FEATURE_LABELS, hero, section_heading, themed_chart

MODES = {"ready": "准备就绪", "running": "回放中", "paused": "已暂停", "completed": "回放完成"}


def new_state():
    return {"cursor": 0, "mode": "ready", "last_tick": None}


def command(state, action, total, now):
    if action == "reset":
        state.update(new_state())
    elif action == "pause" and state["mode"] == "running":
        state.update(mode="paused", last_tick=None)
    elif action == "start" and state["cursor"] < total:
        state.update(mode="running", last_tick=now)
    elif action == "step" and state["mode"] != "running" and state["cursor"] < total:
        state["cursor"] += 1
        state.update(mode="completed" if state["cursor"] == total else "paused", last_tick=None)


def advance(state, total, stride, now):
    """每次到时只推进一组；不追赶暂停或离开页面的墙钟时间。"""
    if state["mode"] != "running" or state["last_tick"] is None or now - state["last_tick"] < 1:
        return
    state["cursor"] = min(total, state["cursor"] + stride)
    state["last_tick"] = now
    if state["cursor"] == total:
        state.update(mode="completed", last_tick=None)


def revealed(payload, cursor):
    return payload["events"][:cursor]


def outcomes(events):
    return [event for event in events if event["outcome"] is not None]


def alarms(events):
    return [event for event in outcomes(events) if event["outcome"]["检测结果"] == "异常"]


def event_frame(payload, events):
    rows = []
    for event in events:
        outcome = event["outcome"] or {}
        rows.append({"回放序号": event["sequence"], "批次或样本": event["identifier"],
            "步骤编号": event["step"] if payload["family"] == "real" else "—", "原始记录数": event["raw_count"], **event["readings"],
            "检测结果": outcome.get("检测结果", "等待完整批次"),
            "预测故障类型": outcome.get("fault_type_pred", "—"),
            "异常分数": outcome.get("异常分数"), "模型": payload["model_name"],
            "模型版本": payload["model_hash"], "数据版本": payload["file_hash"], "数据来源": payload["source"]})
    return pd.DataFrame(rows)


def mirror(payload, events):
    section_heading("数据状态镜像", "DATA-DRIVEN STATE MIRROR")
    identifiers = list(dict.fromkeys(event["identifier"] for event in events))
    if not identifiers:
        st.info("开始回放后显示当前批次或样本状态。")
        return
    follow = st.checkbox("跟随当前批次或样本", value=True, key="replay_follow")
    if follow or st.session_state.get("replay_detail") not in identifiers:
        st.session_state["replay_detail"] = identifiers[-1]
    selected = st.selectbox("查看已回放批次或样本", identifiers, key="replay_detail", disabled=follow)
    selected_events = [event for event in events if event["identifier"] == selected]
    latest = selected_events[-1]
    outcome = latest["outcome"]
    status = (outcome.get("fault_type_pred", outcome["检测结果"]) if outcome else "等待完整批次")
    color = COLORS.get(status, "#7cb2ff")
    available = {event["step"] for event in selected_events}
    cards = []
    for step in payload["steps"]:
        phase = "已回放" if step in available else "待回放"
        title = f"匿名步骤 {step}" if payload["family"] == "real" else "电气测量"
        cards.append(f'<div class="ct-replay-node {"seen" if step in available else ""}"><small>{title}</small><strong>{phase}</strong></div>')
    st.html(f'<div class="ct-replay-mirror" style="--mirror-color:{color}"><div class="ct-live-head"><strong>{escape(selected)}</strong><span>预测状态 · {escape(status)}</span></div><div class="ct-replay-path">{"".join(cards)}</div></div>')
    if payload["family"] == "real":
        st.caption("步骤编号来自原数据；状态判定在完整批次结束时显示，不能定位故障发生在哪个步骤。")
    else:
        st.caption("此处为模拟样本的一次电气测量，不代表真实制造步骤。")
    values = [{"测量特征": FEATURE_LABELS.get(key, (key, "匿名单位"))[0], "数值": value}
              for key, value in latest["readings"].items()]
    st.dataframe(pd.DataFrame(values), hide_index=True, width="stretch", height=235)


def page_move(delta, total):
    st.session_state["replay_alarm_page"] = max(1, min(total, st.session_state.get("replay_alarm_page", 1) + delta))


def render(payload, state):
    events = revealed(payload, state["cursor"])
    completed = outcomes(events)
    alerts = alarms(events)
    cols = st.columns(4)
    for col, label, value in zip(cols, ["回放进度", "完成批次" if payload["family"] == "real" else "完成样本", "异常告警", "运行状态"],
        [f"{len(events):,}/{payload['event_count']:,}", len(completed), len(alerts), MODES[state["mode"]]]):
        col.metric(label, value)
    st.progress(state["cursor"] / payload["event_count"], text="逻辑回放进度 · 非生产时间")
    trend_tab, mirror_tab, alert_tab = st.tabs(["趋势监控", "状态镜像", "异常告警"])
    with trend_tab:
        section_heading("测量趋势", "MEASUREMENT TREND")
        feature = st.selectbox("查看测量特征", payload["features"], key="replay_feature",
            format_func=lambda key: FEATURE_LABELS.get(key, (key + " · 匿名特征", ""))[0])
        if events:
            points = pd.DataFrame([{"回放序号": event["sequence"], "测量值": event["readings"][feature],
                "步骤": str(event["step"]), "编号": event["identifier"]} for event in events[-120:]])
            chart = alt.Chart(points).mark_line(point=True).encode(x="回放序号:Q", y=alt.Y("测量值:Q", scale=alt.Scale(zero=False)),
                color=alt.Color("步骤:N", scale=alt.Scale(range=["#4ee1c4", "#7cb2ff"])),
                tooltip=["回放序号:Q", "编号:N", "步骤:N", "测量值:Q"])
            st.altair_chart(themed_chart(chart.properties(height=280)), width="stretch", theme=None)
            st.caption("最近 120 个回放事件；不同匿名步骤分线显示，不使用未来数据。")
        else:
            st.info("等待回放测量数据。")
        if completed and payload["family"] == "real":
            scores = pd.DataFrame([{"回放序号": event["sequence"], "异常分数": event["outcome"]["异常分数"],
                "状态": event["outcome"]["检测结果"]} for event in completed[-120:]])
            chart = alt.Chart(scores).mark_circle(size=65).encode(x="回放序号:Q", y="异常分数:Q",
                color=alt.Color("状态:N", scale=alt.Scale(domain=["正常", "异常"], range=[COLORS["正常"], COLORS["异常"]])),
                tooltip=["回放序号:Q", "异常分数:Q", "状态:N"])
            limit = alt.Chart(pd.DataFrame({"阈值": [payload["threshold"]]})).mark_rule(color="#f5bb63", strokeDash=[6, 4]).encode(y="阈值:Q")
            st.altair_chart(themed_chart((chart + limit).properties(height=190)), width="stretch", theme=None)
            st.caption(f"完整批次异常分数 · 固定模型阈值 {payload['threshold']:.6g}；不由回放数据重新计算阈值。")
    with mirror_tab:
        mirror(payload, events)
    with alert_tab:
        section_heading("已发生的回放告警", "REPLAY ALERTS")
        if alerts:
            pages = math.ceil(len(alerts) / 20)
            st.session_state["replay_alarm_page"] = min(pages, st.session_state.get("replay_alarm_page", 1))
            a, b, c = st.columns([1, 2, 1])
            a.button("上一页", key="replay_alarm_prev", disabled=st.session_state["replay_alarm_page"] == 1,
                on_click=page_move, args=(-1, pages))
            page = b.selectbox("告警页码", list(range(1, pages + 1)), key="replay_alarm_page")
            c.button("下一页", key="replay_alarm_next", disabled=page == pages, on_click=page_move, args=(1, pages))
            rows = [{"回放序号": event["sequence"], "编号": event["identifier"],
                "预测状态": event["outcome"].get("fault_type_pred", "异常"),
                "异常分数": event["outcome"].get("异常分数")} for event in alerts[(page - 1) * 20:page * 20]]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption(f"共 {len(alerts):,} 条回放告警 · 第 {page}/{pages} 页 · 告警表示模型判定，不等于已确认工艺故障。")
        else:
            st.info("当前已回放范围内无异常告警。")
    if events:
        st.download_button("导出已回放事件", event_frame(payload, events).to_csv(index=False).encode("utf-8-sig"),
            "process_replay.csv", "text/csv", key="replay_export")


def main():
    hero("生产过程回放", "测量趋势、批次状态与异常告警同步推进，让离线数据的变化过程可见。", "DATA REPLAY")
    st.caption("离线数据回放 · 非设备实时采集 · 编号顺序不是生产时间；不连接机台，不修改工艺参数。")
    source_column, model_column = st.columns(2)
    family = source_column.selectbox("回放数据", ["real", "fault"], format_func=lambda value: "真实制造过程 · ST-AWFD D2" if value == "real" else "模拟电气测试", key="replay_family")
    try:
        catalog = model_catalog(family)
        names = [item["name"] for item in catalog["models"]]
        name = model_column.selectbox("回放分析模型", names, format_func=lambda value: DISPLAY[value], key=f"replay_model_{family}")
        selected = next(item for item in catalog["models"] if item["name"] == name)
        key = family + ":" + selected["hash"] + ":" + catalog["dataset_signature"]
        if st.button("准备回放数据", key="replay_prepare", type="primary"):
            with st.spinner("分析完整数据，建立回放序列……"):
                payload = request("POST", "/replay/prepare", data={"family": family, "model_name": name,
                    "expected_model_hash": selected["hash"], "expected_dataset_signature": catalog["dataset_signature"]}).json()
            if payload["model_hash"] != selected["hash"] or payload["dataset_signature"] != catalog["dataset_signature"] or payload["saved"]:
                raise ApiError("回放数据或模型版本不一致，请重新准备。")
            st.session_state["replay_task"] = {"key": key, "payload": payload, "state": new_state()}
            for widget in ["replay_feature", "replay_detail", "replay_alarm_page", "replay_follow"]:
                st.session_state.pop(widget, None)
    except (ApiError, ValueError, KeyError) as error:
        st.error(str(error))
        return
    task = st.session_state.get("replay_task")
    if task is None or task["key"] != key:
        st.info("准备数据后，开始或逐步查看生产过程。")
        return
    payload, state = task["payload"], task["state"]
    unit = "批次" if family == "real" else "样本"
    st.caption(f"{payload['source']} · {payload['item_count']:,} 个{unit} · {payload['event_count']:,} 个回放事件")
    with st.expander("回放数据说明"):
        st.caption(payload["order"] + "。预先对完整批次或样本评分，再按事件顺序展示结果。")
    stride = st.select_slider("播放速度 · 每秒事件数", options=[1, 5, 20], value=1, key="replay_stride")
    controls = st.columns(4)
    for column, action, title, disabled in [
        (controls[0], "start", "继续" if state["mode"] == "paused" else "开始", state["mode"] in ["running", "completed"]),
        (controls[1], "pause", "暂停", state["mode"] != "running"),
        (controls[2], "step", "下一步", state["mode"] in ["running", "completed"]),
        (controls[3], "reset", "重置", state["cursor"] == 0 and state["mode"] == "ready")]:
        if column.button(title, key="replay_" + action, disabled=disabled, width="stretch"):
            command(state, action, payload["event_count"], monotonic())
            if action == "reset":
                st.session_state.pop("replay_alarm_page", None)
                st.session_state.pop("replay_detail", None)
            st.rerun()

    @st.fragment(run_every=1 if state["mode"] == "running" else None)
    def tick():
        was_running = state["mode"] == "running"
        advance(state, payload["event_count"], stride, monotonic())
        if was_running and state["mode"] == "completed":
            st.rerun()  # 关闭自动时钟，并更新外层控制按钮。
        render(payload, state)

    tick()
