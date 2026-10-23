"""评委展示用虚拟调优实验室；候选生成、确认和重复仿真均由后端计算。"""
import json

import altair as alt
import pandas as pd
import streamlit as st

from chiptest_api_client import ApiError, get_json, request
from chiptest_ui import hero, section_heading, themed_chart

LABELS = {"time_adjust": "时长调节量", "flow_adjust": "流量调节量", "temperature_adjust": "温度调节量"}


def compare(proposal):
    panels = []
    for name, label, color in [("baseline", "基线", "#ff7b92"), ("candidate", "候选", "#4ee1c4")]:
        values = proposal[name]
        height = max(0, min(140, values["thickness_nm"])) * 0.7
        target_height = proposal["scenario"]["target_nm"] * 0.7
        panels.append(f'''<div class="ct-film-card" style="--film-height:{height:.4f}px;--target-height:{target_height:.4f}px;--film-color:{color}">
            <div class="ct-live-head"><strong>{label}</strong><span>目标偏差 {values['bias_nm']:+.3f} nm</span></div>
            <div class="ct-film-stage" role="img" aria-label="{label}虚拟薄膜厚度 {values['thickness_nm']:.3f} 纳米"><div class="ct-film-layer"></div><div class="ct-film-target"></div><div class="ct-film-substrate">虚拟基底</div></div>
            <div class="ct-film-number">{values['thickness_nm']:.3f}<small> nm</small></div></div>''')
    st.html('<div class="ct-film-pair">' + ''.join(panels) + '</div>')
    st.caption("虚拟截面示意 · 薄膜高度随模型厚度同比例变化，虚线为目标厚度；不是显微图像或真实设备状态。")
    rows = [{"比较项": label, "基线": proposal["baseline"]["controls"][key], "候选": proposal["candidate"]["controls"][key]}
        for key, label in LABELS.items()]
    rows += [{"比较项": label, "基线": proposal["baseline"][key], "候选": proposal["candidate"][key]}
        for key, label in [("thickness_nm", "厚度均值（nm）"), ("bias_nm", "目标偏差（nm）"),
                           ("uniformity_index", "均匀性指标 ≤ 5"), ("objective", "目标函数 J")]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def result_view(result):
    section_heading("调优前后验证", "PAIRED SIMULATION / REPEATABLE")
    before, after = result["summary"]["before"], result["summary"]["after"]
    for col, label, value in zip(st.columns(4), ["基线平均绝对偏差", "调优后平均绝对偏差", "基线仿真达标比例", "调优后仿真达标比例"],
        [f"{before['mae_nm']:.3f} nm", f"{after['mae_nm']:.3f} nm", f"{before['joint_pass_rate']:.1%}", f"{after['joint_pass_rate']:.1%}"]):
        col.metric(label, value)
    st.caption("同一响应模型内的 32 次配对重复仿真，每次 256 个虚拟测量值。达标要求同时满足厚度带和均匀性约束，不是工业良率或独立模型验证。")
    trace = pd.DataFrame(result["trace"])
    trace["阶段"] = trace["condition"].map({"before": "基线", "after": "调优后"})
    chart = alt.Chart(trace).mark_line().encode(x=alt.X("index:Q", title="虚拟测量序号"),
        y=alt.Y("thickness_nm:Q", title="仿真厚度（nm）", scale=alt.Scale(zero=False)),
        color=alt.Color("阶段:N", scale=alt.Scale(domain=["基线", "调优后"], range=["#ff7b92", "#4ee1c4"])),
        tooltip=["index:Q", "阶段:N", "thickness_nm:Q"])
    target = result["scenario"]["target_nm"]
    band = alt.Chart(pd.DataFrame({"下界": [target - 2], "上界": [target + 2]})).mark_rect(opacity=0.1, color="#4ee1c4").encode(y="下界:Q", y2="上界:Q")
    line = alt.Chart(pd.DataFrame({"目标": [target]})).mark_rule(color="#f5bb63", strokeDash=[5, 4]).encode(y="目标:Q")
    st.altair_chart(themed_chart((band + chart + line).properties(height=300)), width="stretch", theme=None)
    st.caption("展示种子 42 的前 128 个虚拟测量值；两条曲线使用相同噪声，绿色区间为目标 ±2 nm。")
    with st.expander("查看 32 次重复实验与复现信息"):
        st.dataframe(pd.DataFrame([{"随机种子": run["seed"], "基线偏差（nm）": run["before"]["mae_nm"],
            "调优后偏差（nm）": run["after"]["mae_nm"], "基线仿真达标比例": run["before"]["joint_pass_rate"],
            "调优后仿真达标比例": run["after"]["joint_pass_rate"]} for run in result["runs"]]), hide_index=True, width="stretch")
        st.caption(f"模型版本 {result['version']} · NumPy {result['numpy_version']} · 随机数算法 {result['rng']}")
    st.download_button("导出完整仿真实验", json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8"),
        "chiptest_simulation.json", "application/json", key="sim_export")


def main():
    hero("仿真调优实验室", "从偏差发现到候选参数，再到人工确认和重复验证，完整展示调优过程。", "SIMULATION ONLY")
    st.caption("虚拟薄膜响应模型 · 系数与参数边界为人为设定，未用真实工艺数据标定；不连接机台。")
    try:
        spec = get_json("/simulation/spec")
    except ApiError:
        st.info("仿真实验服务暂未就绪。")
        return
    section_heading("01 · 定义基线场景", "BASELINE SCENARIO")
    a, b = st.columns(2)
    target = a.number_input("目标厚度（nm）", min_value=90.0, max_value=110.0, value=100.0, step=1.0, key="sim_target")
    drift = b.slider("虚拟偏移（nm）", min_value=-15.0, max_value=15.0, value=8.0, step=0.5, key="sim_drift")
    controls = {}
    for column, (key, label) in zip(st.columns(3), LABELS.items()):
        controls[key] = column.slider(label, min_value=-10.0, max_value=10.0, value=0.0, step=0.5, key="sim_" + key)
    st.caption("三项调节量均为虚拟归一化单位，不是秒、实际流量或温度，也不能直接用于真实配方。")
    scenario = {"target_nm": target, "drift_nm": drift, **controls, "expected_model_hash": spec["model_hash"]}
    key = json.dumps(scenario, sort_keys=True)
    if st.button("分析基线并生成候选", type="primary", key="sim_propose"):
        try:
            with st.spinner("在参数边界内搜索候选……"):
                data = request("POST", "/simulation/propose", json=scenario).json()
            if data["model_hash"] != spec["model_hash"] or data["executed"]:
                raise ApiError("仿真结果版本不一致，请重新生成。")
            st.session_state["sim_task"] = {"key": key, "proposal": data}
            st.session_state.pop("sim_approve_" + data["proposal_id"], None)
        except (ApiError, ValueError, KeyError) as error:
            st.error(str(error))
    task = st.session_state.get("sim_task")
    if task is not None and task["key"] == key:
        proposal = task["proposal"]
        section_heading("02 · 审核候选参数", "CONSTRAINED SEARCH")
        compare(proposal)
        st.caption(f"已评估 {proposal['grid_count']:,} 个网格点，其中 {proposal['feasible_grid_count']:,} 个满足约束，另比较当前参数；只表示此搜索范围内的结果。")
        if proposal["retained_baseline"]:
            st.info("当前参数已不劣于网格候选，保留基线；不会为展示效果强行制造改进。")
        if not proposal["candidate"]["target_met"]:
            st.warning("所选候选的名义厚度仍未进入达标带；约束下的搜索结果不保证达到目标。")
        approval = st.checkbox("确认仅在仿真环境应用本次候选参数", key="sim_approve_" + proposal["proposal_id"])
        if st.button("应用候选并重复仿真", disabled=not approval, key="sim_verify"):
            try:
                with st.spinner("执行配对重复实验……"):
                    task["result"] = request("POST", "/simulation/verify", json={**scenario,
                        "proposal_id": proposal["proposal_id"], "confirmed": True}).json()
            except (ApiError, ValueError) as error:
                st.error(str(error))
        if "result" in task:
            result_view(task["result"])
    else:
        st.info("先生成候选；输入变化后，需重新分析并确认。")
    with st.expander("模型假设、公式与约束"):
        st.write(spec["scope"])
        st.caption("t：时长调节量；f：流量调节量；h：温度调节量；d：虚拟偏移。")
        for label, formula in spec["formulas"].items():
            st.write(label)
            st.code(formula, language=None)
        st.caption(spec["method"])
