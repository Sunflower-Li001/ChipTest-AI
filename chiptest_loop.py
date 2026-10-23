"""纯软件工艺闭环驾驶舱；页面只操作本机虚拟机台接口。"""
import base64
from html import escape
import json
from uuid import uuid4

import altair as alt
import pandas as pd
import streamlit as st

from chiptest_api_client import ApiError,get_json,request
from chiptest_ui import hero,section_heading,themed_chart

MODES={"ready":"待开始","running":"运行中","paused":"已暂停","awaiting_review":"等待审核","fault_hold":"测量待复核","completed":"已完成","stopped":"已停止"}
ACTIONS={"created":"创建实验","measurement_received":"新测量到达","candidate_generated":"生成调整候选","approved":"审核通过",
    "execution_accepted":"虚拟机台接受命令","execution_rejected":"虚拟机台拒绝命令","feedback_verified":"新测量反馈验证",
    "rollback":"配方回退","verification_deferred":"验证暂缓","data_quality_hold":"测量一致性告警","alarm":"偏差告警",
    "candidate_not_better":"保留当前配方","outside_model_domain":"超出模型范围","candidate_rejected":"候选已拒绝","completed":"实验完成","command":"操作记录","measurement_reviewed":"测量复核完成"}


def operate(state,action,proposal_id=None):
    key="loop_pending_request"
    pending=st.session_state.get(key)
    if pending and pending["action"]!=action:
        raise ApiError("上一项操作回执待核对，请先刷新实验状态。")
    payload=pending or {"expected_revision":state["revision"],"command_id":uuid4().hex,"action":action,"proposal_id":proposal_id}
    st.session_state[key]=payload
    try:
        response=request("POST",f"/loop/runs/{state['id']}/command",json=payload).json()
    except ApiError as error:
        if error.status_code is not None and 400<=error.status_code<500:
            st.session_state.pop(key,None)
        raise
    st.session_state.pop(key,None)
    st.session_state["loop_current"]=response["run"]
    return response["run"]


def refresh(run_id):
    state=get_json(f"/loop/runs/{run_id}")
    pending=st.session_state.get("loop_pending_request")
    if pending and any(row["details"].get("command_id")==pending["command_id"] for row in state["audit"]):
        st.session_state.pop("loop_pending_request",None)
    elif pending and state["revision"]!=pending["expected_revision"]:
        # Failed/stale transaction cannot later apply against a newer revision.
        st.session_state.pop("loop_pending_request",None)
    st.session_state["loop_current"]=state
    return state


def frame(state,info):
    rows=[]
    for event in state["events"]:
        for branch,label in [("closed","闭环调整"),("control","不调整对照")]:
            values=event[branch]
            rows.append({"事件":event["sequence"],"晶圆":event["wafer_id"],"工序":info["profiles"][event["stage"]]["name"],
                "方案":label,"测量值nm":values["sensor_nm"],"模型预测nm":values["prediction_nm"],"目标偏差nm":values["error_nm"],
                "图像测量nm":values["vision"]["measured_nm"],"额外图像目标":values["vision"]["extra_objects"],
                "测量一致":values["trusted"],"本工序达标":values["passed"],"虚拟加工秒":values["virtual_seconds"],
                "参数":json.dumps(values["controls"],ensure_ascii=False),"来源":"模拟机台即时生成"})
    return pd.DataFrame(rows)


def pending_view(state,info):
    proposal=state["pending"]
    if not proposal:
        return
    profile=info["profiles"][proposal["stage"]]
    section_heading("参数候选待审核",profile["name"]+" / NEXT WAFER")
    st.dataframe(pd.DataFrame([{"参数":item["name"],"单位":item["unit"],"当前":proposal["old_controls"][item["key"]],
        "候选":proposal["controls"][item["key"]]} for item in profile["controls"]]),hide_index=True,width="stretch")
    st.write(f"预测结果：{proposal['predicted_before_nm']:.2f} → {proposal['predicted_after_nm']:.2f} nm；目标 {profile['target']:g}±{profile['tolerance']:g} nm。")
    st.caption("候选由已训练模型搜索得到；批准后作用于下一片同工序晶圆，之后用新测量验证。")
    approved=st.checkbox("我已核对候选，仅允许应用于本地模拟机台",key="loop_approve_"+proposal["id"])
    a,b=st.columns(2)
    if a.button("批准并发送虚拟机台",disabled=not approved,key="loop_approve"):
        operate(state,"approve",proposal["id"])
        st.rerun()
    if b.button("拒绝候选，保留配方",key="loop_reject"):
        operate(state,"reject",proposal["id"])
        st.rerun()


def result_view(state,info):
    profile=info["profiles"]
    total=state["config"]["wafers"]*3
    for col,label,value in zip(st.columns(4),["实验状态","工序事件","完成晶圆","待验证调整"],
        [MODES[state["mode"]],f"{state['cursor']}/{total}",state["cursor"]//3,len(state["awaiting"])]):
        col.metric(label,value)
    st.progress(state["cursor"]/total,text=state["note"])
    current=state["events"][-1] if state["events"] else None
    wafer=current["wafer_id"] if current else "等待第一片虚拟晶圆"
    cards=[]
    for key in profile:
        seen=next((event for event in reversed(state["events"]) if event["wafer_id"]==wafer and event["stage"]==key),None)
        status=("达标" if seen["closed"]["passed"] else "待复核") if seen else "待加工"
        color="#4ee1c4" if status=="达标" else "#f5bb63" if seen else "#91b0ca"
        cards.append(f'<div style="flex:1;min-width:150px;border:1px solid #293b53;border-top:2px solid {color};border-radius:12px;padding:16px;background:#101d2e"><small>{escape(profile[key]["name"])}</small><h3>{status}</h3><small>配方版本 {state["recipe_versions"][key]}</small></div>')
    st.write("当前虚拟晶圆："+wafer)
    st.html('<div style="display:flex;flex-wrap:wrap;gap:12px;margin:12px 0">'+''.join(cards)+'</div>')
    tabs=st.tabs(["在线监控","图像复核","参数与执行","效果对照","事件与导出"])
    data=frame(state,info)
    with tabs[0]:
        if data.empty:
            st.info("开始或单步推进后产生第一条新测量。")
        else:
            stage=st.selectbox("监控工序",list(profile),format_func=lambda key:profile[key]["name"],key="loop_monitor_stage")
            selected=data[data["工序"]==profile[stage]["name"]].tail(120)
            chart=alt.Chart(selected).mark_line(point=True).encode(x="事件:Q",y=alt.Y("测量值nm:Q",scale=alt.Scale(zero=False)),
                color=alt.Color("方案:N",scale=alt.Scale(domain=["闭环调整","不调整对照"],range=["#4ee1c4","#ff7b92"])),
                tooltip=["晶圆","方案","测量值nm","模型预测nm","目标偏差nm"])
            bounds=alt.Chart(pd.DataFrame({"下限":[profile[stage]["target"]-profile[stage]["tolerance"]],"上限":[profile[stage]["target"]+profile[stage]["tolerance"]]})).mark_rect(color="#4ee1c4",opacity=.08).encode(y="下限:Q",y2="上限:Q")
            st.altair_chart(themed_chart((bounds+chart).properties(height=290)),width="stretch",theme=None)
            st.dataframe(selected.tail(12),hide_index=True,width="stretch")
            st.caption("预测在执行前计算，测量在执行时新生成；两条线使用相同外部漂移和随机噪声，分别保留各自上下游状态。")
    with tabs[1]:
        from chiptest_process_review import review
        review(state,profile)
    with tabs[2]:
        for stage,values in state["recipes"].items():
            st.write(profile[stage]["name"]+f" · 配方版本 {state['recipe_versions'][stage]}")
            st.dataframe(pd.DataFrame([{"参数":item["name"],"数值":values[item["key"]],"单位":item["unit"],"允许范围":f"{item['low']:g}～{item['high']:g}"} for item in profile[stage]["controls"]]),hide_index=True,width="stretch")
        accepted=[row for row in state["audit"] if row["action"] in ["execution_accepted","execution_rejected","feedback_verified","rollback"]]
        st.dataframe(pd.DataFrame([{"时间":row["time"],"环节":ACTIONS[row["action"]],"详情":json.dumps(row["details"],ensure_ascii=False)} for row in accepted]),hide_index=True,width="stretch")
    with tabs[3]:
        evidence=get_json(f"/loop/runs/{state['id']}/evidence")
        summary=evidence["summary"]
        st.dataframe(pd.DataFrame([{"方案":label,"完成晶圆":summary[branch]["completed_wafers"],"三工序全部达标":summary[branch]["passed_wafers"],
            "虚拟一次达标率":summary[branch]["first_pass_rate"],"虚拟加工秒":summary[branch]["virtual_processing_seconds"],
            "达标晶圆/虚拟小时":summary[branch]["passed_per_virtual_hour"]} for branch,label in [("control","不调整对照"),("closed","闭环调整")]]),hide_index=True,width="stretch",
            column_config={"虚拟一次达标率":st.column_config.NumberColumn(format="percent")})
        st.caption("同一虚拟晶圆只有光刻、刻蚀、沉积均完成并达标才计入一次达标。效率使用模型设定的加工时长，不含人工审核等待；不是工厂实测良率或产能。")
        st.write(f"执行接受 {summary['accepted_commands']} 次 · 新反馈验证 {summary['verified_commands']} 次 · 回退 {summary['rollbacks']} 次")
    with tabs[4]:
        st.dataframe(pd.DataFrame([{"序号":row["index"],"时间":row["time"],"事件":ACTIONS[row["action"]],"说明":json.dumps(row["details"],ensure_ascii=False)} for row in state["audit"][-100:]]),hide_index=True,width="stretch")
        evidence=get_json(f"/loop/runs/{state['id']}/evidence")
        st.download_button("导出完整闭环证据",json.dumps(evidence,ensure_ascii=False,indent=2,allow_nan=False).encode("utf-8"),"process_closed_loop.json","application/json",key="loop_export")
        if not data.empty:
            st.download_button("导出全部工序测量",data.to_csv(index=False).encode("utf-8-sig"),"process_loop_measurements.csv","text/csv",key="loop_measurements_export")
        st.caption("实验、配方版本、命令回执和测量保存在本机闭环专用历史；关闭网页后可选择历史实验恢复。")


def main():
    hero("晶圆工艺闭环驾驶舱","同一虚拟晶圆贯穿光刻、刻蚀、沉积，预测与图像复核驱动参数调整和反馈验证。","SOFTWARE CLOSED LOOP")
    st.info("纯软件实验 · 本地虚拟机台即时产生测量；工艺范围、响应系数和图像均为明确标注的模拟。公开真实数据保留在独立研究任务。")
    try:
        info=get_json("/loop/catalog")
    except ApiError:
        st.warning("闭环服务尚未就绪，请重新启动本地应用以加载完整功能。")
        return
    with st.expander("创建新的闭环实验",expanded=not st.session_state.get("loop_run_id")):
        a,b=st.columns(2)
        wafers=a.number_input("虚拟晶圆数量",min_value=6,max_value=120,value=20,step=1,key="loop_wafer_count")
        seed=b.number_input("重复实验种子",min_value=0,max_value=2**31-1,value=42,step=1,key="loop_seed")
        scenario=st.selectbox("漂移场景",["step_drift","stable","oscillating"],format_func=lambda key:{"step_drift":"第4片开始出现持续漂移","stable":"稳定基线","oscillating":"缓慢周期漂移"}[key],key="loop_scenario")
        automatic=st.checkbox("允许在本地模拟机台自动审核并执行边界内候选",value=False,key="loop_automatic")
        if st.button("创建闭环实验",type="primary",key="loop_create"):
            state=request("POST","/loop/runs",json={"wafers":int(wafers),"seed":int(seed),"scenario":scenario,"automatic":automatic}).json()
            st.session_state["loop_run_id"]=state["id"]
            st.session_state.pop("loop_pending_request",None)
            st.session_state.pop("loop_image_event",None)
            st.rerun()
    history=get_json("/loop/runs")
    with st.expander("恢复历史实验"):
        if history:
            selected=st.selectbox("已保存实验",[row["id"] for row in history],format_func=lambda value:next(row["created_at"]+" · "+MODES[row["mode"]]+" · "+str(row["cursor"])+"事件" for row in history if row["id"]==value),key="loop_history")
            if st.button("恢复所选实验",key="loop_restore"):
                st.session_state["loop_run_id"]=selected
                st.session_state.pop("loop_pending_request",None)
                st.session_state.pop("loop_image_event",None)
                st.rerun()
    run_id=st.session_state.get("loop_run_id")
    if not run_id:
        st.caption("建议先用默认20片、种子42手动审核；确认流程后再创建自动实验进行对照。")
        return
    try:
        state=refresh(run_id)
        uncertain=st.session_state.get("loop_pending_request")
        if uncertain:
            st.warning("上一项操作的回执待确认。重试会沿用同一命令编号，不会重复执行。")
            if st.button("核对并重试上一操作",key="loop_retry"):
                operate(state,uncertain["action"],uncertain.get("proposal_id"))
                st.rerun()
            return
        terminal=state["mode"] in ["completed","stopped"]
        blocked=bool(state["pending"]) or state["mode"]=="fault_hold"
        controls=st.columns(5)
        for col,action,title,disabled in [
            (controls[0],"start","开始 / 继续",terminal or blocked or state["mode"]=="running"),
            (controls[1],"pause","暂停",state["mode"]!="running"),
            (controls[2],"step","单步推进",terminal or blocked or state["mode"]=="running"),
            (controls[3],"stop","停止实验",terminal)]:
            if col.button(title,key="loop_"+action,disabled=disabled,width="stretch"):
                operate(state,action)
                st.rerun()
        if controls[4].button("刷新状态",key="loop_refresh",width="stretch"):
            refresh(run_id)
            st.rerun()
        with st.expander("注入异常与回退测试"):
            st.caption("只作用于本次虚拟实验，用于检查告警、测量一致性保护、执行拒绝和配方回退。")
            for action,title in [("inject_drift","增加模拟漂移"),("inject_sensor","注入传感器偏移"),("inject_failure","下次执行返回拒绝"),("clear_fault","解除传感器/执行故障"),("rollback","回退待验证调整")]:
                if st.button(title,key="loop_"+action,disabled=terminal):
                    operate(state,action)
                    st.rerun()
        pending_view(state,info)
        @st.fragment(run_every=1 if state["mode"]=="running" else None)
        def tick():
            current=st.session_state["loop_current"]
            if current["mode"]=="running":
                current=operate(current,"advance")
                if current["mode"]!="running":
                    st.rerun()
            result_view(current,info)
        tick()
    except ApiError as error:
        st.error(str(error))
