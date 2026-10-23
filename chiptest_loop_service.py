"""持久化纯软件闭环：在线生成、预测、图像复核、审核、执行回执、反馈与回退。"""
from contextlib import closing
from datetime import datetime,timezone,timedelta
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from typing import Literal
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel,ConfigDict,Field

import chiptest_service as service
from process_twin import VERSION,PROFILES,STAGES,feature_names,feature_row,geometry,image_png,nominal,plant

OUT=service.PROJECT/"results/process_twin_v1"
SCHEMA={"extra":"forbid","allow_inf_nan":False,"strict":True}


class Configuration(BaseModel):
    model_config=ConfigDict(**SCHEMA)
    wafers:int=Field(20,ge=6,le=120)
    seed:int=Field(42,ge=0,le=2**31-1)
    automatic:bool=False
    scenario:Literal["step_drift","stable","oscillating"]="step_drift"


class Command(BaseModel):
    model_config=ConfigDict(**SCHEMA)
    expected_revision:int=Field(ge=0)
    command_id:str=Field(min_length=1,max_length=80,pattern=r"^[A-Za-z0-9_-]+$")
    action:Literal["start","pause","step","advance","approve","reject","stop","inject_drift","inject_sensor","inject_failure","clear_fault","rollback"]
    proposal_id:str|None=None


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()).hexdigest()


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="milliseconds")


@lru_cache(maxsize=3)
def _load_model(stage,expected,signature):
    path=OUT/f"{stage}.joblib"
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise service.ModelChanged("工艺预测模型已变化，请使用已核验的版本创建新实验。")
    bundle=joblib.load(path)
    if bundle["stage"]!=stage or bundle["data_source"]!="synthetic":
        raise service.InputError("工艺预测模型身份不一致。")
    return bundle


def load_model(stage,expected):
    stat=(OUT/f"{stage}.joblib").stat()
    return _load_model(stage,expected,(stat.st_mtime_ns,stat.st_size))


def catalog():
    report=json.loads((OUT/"experiment.json").read_text(encoding="utf-8"))
    return {"version":VERSION,"models":report["models"],"profiles":PROFILES,"experiment":report,
        "identity":"synthetic_closed_loop","adapter":"local_virtual_machine",
        "scope":"光刻→刻蚀→沉积的同一虚拟晶圆软件闭环；按请求即时生成新测量，非离线回放。系数、单位范围与配方是演示假设。",
        "vision_scope":"几何图来自虚拟机台输出，以阈值/连通域作图像测量；真实SEM分类仍在独立视觉页面，不伪装同片配对。",
        "source_research":"data/process_sources/ 中保留公开工艺检索、真实刻蚀资料及采用边界。"}


def prediction(stage,controls,drift,incoming,state):
    bundle=load_model(stage,state["model_hashes"][stage])
    x=pd.DataFrame([feature_row(stage,controls,drift,incoming)],columns=bundle["columns"])
    return float(bundle["model"].predict(x)[0])


def connect():
    service.STATE_DIR.mkdir(parents=True,exist_ok=True)
    connection=sqlite3.connect(service.STATE_DIR/"process_loop.db",timeout=15)
    connection.execute("CREATE TABLE IF NOT EXISTS loop_runs (id TEXT PRIMARY KEY, updated_at TEXT NOT NULL, state TEXT NOT NULL)")
    connection.execute("CREATE TABLE IF NOT EXISTS loop_commands (run_id TEXT NOT NULL, command_id TEXT NOT NULL, action TEXT NOT NULL, payload_hash TEXT, PRIMARY KEY(run_id,command_id))")
    if 'payload_hash' not in [row[1] for row in connection.execute('PRAGMA table_info(loop_commands)')]:
        connection.execute('ALTER TABLE loop_commands ADD COLUMN payload_hash TEXT')
    connection.commit()
    return connection


def check_id(run_id):
    if not re.fullmatch(r"[0-9a-f]{32}",run_id):
        raise service.InputError("实验编号无效。")


def audit(state,action,**details):
    previous=state["audit"][-1]["entry_hash"] if state["audit"] else "0"*64
    row={"index":len(state["audit"])+1,"time":now(),"action":action,"details":details,"previous_hash":previous}
    row["entry_hash"]=digest(row)
    state["audit"].append(row)


def save(connection,state):
    state["updated_at"]=now()
    connection.execute("INSERT OR REPLACE INTO loop_runs VALUES (?,?,?)",(state["id"],state["updated_at"],json.dumps(state,ensure_ascii=False,allow_nan=False)))


def create(config):
    info=catalog()
    state={"id":uuid4().hex,"version":VERSION,"identity":"synthetic_closed_loop","config":config.model_dump(),"revision":0,
        "created_at":now(),"updated_at":now(),"mode":"ready","cursor":0,"events":[],"audit":[],"pending":None,
        "recipes":{stage:nominal(stage) for stage in STAGES},"recipe_versions":{stage:0 for stage in STAGES},
        "model_hashes":{m["stage"]:m["model_sha256"] for m in info["models"]},"awaiting":{},
        "faults":{"drift":0.0,"sensor":False,"next_execution_failure":False},"note":"实验已创建，尚未生成测量。"}
    audit(state,"created",config=config.model_dump(),adapter="local_virtual_machine")
    with service.LOCK,closing(connect()) as connection:
        if connection.execute("SELECT COUNT(*) FROM loop_runs").fetchone()[0]>=200:
            raise service.InputError("本机已保存200个闭环实验，请先导出归档，不自动删除。")
        with connection:
            save(connection,state)
    return state


def get(run_id):
    check_id(run_id)
    with service.LOCK,closing(connect()) as connection:
        row=connection.execute("SELECT state FROM loop_runs WHERE id=?",(run_id,)).fetchone()
    if row is None:
        raise service.InputError("未找到这个闭环实验。")
    return json.loads(row[0])


def runs():
    with service.LOCK,closing(connect()) as connection:
        rows=connection.execute("SELECT state FROM loop_runs ORDER BY updated_at DESC LIMIT 30").fetchall()
    return [{key:state[key] for key in ["id","created_at","updated_at","mode","cursor","config"]} for state in [json.loads(row[0]) for row in rows]]


def propose(state,event):
    stage=event["stage"]
    profile=PROFILES[stage]
    current=state["recipes"][stage]
    axes=[]
    for item in profile["controls"]:
        radius=(item["high"]-item["low"])/4
        axes.append(np.linspace(max(item["low"],current[item["key"]]-radius),min(item["high"],current[item["key"]]+radius),9))
    controls=np.array(np.meshgrid(*axes,indexing="ij")).reshape(3,-1).T
    controls=np.vstack([controls,[current[item["key"]] for item in profile["controls"]]])
    drift=event["drift_indicator"]
    incoming=event["closed"]["incoming_error_nm"]
    if abs(drift)>15 or abs(incoming)>20:
        state["note"]="输入超出预测模型训练范围，请复核；不自动外推参数。"
        audit(state,"outside_model_domain",event=event["sequence"],stage=stage)
        return None
    bundle=load_model(stage,state["model_hashes"][stage])
    x=pd.DataFrame(np.column_stack([controls,np.full(len(controls),drift),np.full(len(controls),incoming)]),columns=feature_names(stage))
    predicted=bundle["model"].predict(x)
    spans=np.array([item["high"]-item["low"] for item in profile["controls"]])
    movement=np.sum(((controls-controls[-1])/spans)**2,axis=1)
    objective=((predicted-profile["target"])/profile["tolerance"])**2+.05*movement
    index=int(np.argmin(objective))
    if objective[index]>=objective[-1]-1e-8:
        state["note"]="当前允许调整范围内没有更好的预测候选，保留配方。"
        audit(state,"candidate_not_better",stage=stage,event=event["sequence"])
        return None
    proposal={"stage":stage,"event_sequence":event["sequence"],"recipe_version":state["recipe_versions"][stage],
        "old_controls":dict(current),"controls":dict(zip([i["key"] for i in profile["controls"]],map(float,controls[index]))),
        "predicted_before_nm":float(predicted[-1]),"predicted_after_nm":float(predicted[index]),"candidates":len(controls),
        "model_hash":state["model_hashes"][stage],"drift_indicator":drift,"incoming_error_nm":incoming}
    proposal["id"]=digest({"run_id":state["id"],**proposal})
    audit(state,"candidate_generated",proposal=proposal)
    return proposal


def apply_candidate(state,proposal,approver):
    stage=proposal["stage"]
    if state["recipe_versions"][stage]!=proposal["recipe_version"] or state["recipes"][stage]!=proposal["old_controls"]:
        raise service.ModelChanged("候选所依据的配方已变化，请重新审核。")
    audit(state,"approved",proposal_id=proposal["id"],approver=approver)
    if state["faults"]["next_execution_failure"]:
        state["faults"]["next_execution_failure"]=False
        state["mode"]="paused"
        state["note"]="虚拟机台拒绝本次命令，原配方保留；请复核后继续。"
        audit(state,"execution_rejected",proposal_id=proposal["id"],adapter="local_virtual_machine")
        return
    for item in PROFILES[stage]["controls"]:
        value=proposal["controls"][item["key"]]
        if not np.isfinite(value) or not item["low"]<=value<=item["high"]:
            raise service.InputError("候选参数超出虚拟机台边界。")
    state["recipes"][stage]=dict(proposal["controls"])
    state["recipe_versions"][stage]+=1
    state["awaiting"][stage]={**proposal,"applied_version":state["recipe_versions"][stage]}
    state["note"]="虚拟机台已接受配方，等待下一片晶圆同工序的测量验证。"
    audit(state,"execution_accepted",proposal_id=proposal["id"],stage=stage,recipe_version=state["recipe_versions"][stage],adapter="local_virtual_machine")


def revert(state,stage,reason):
    applied=state["awaiting"].pop(stage,None)
    if applied is None:
        raise service.InputError("这个工序没有待验证的调整可回退。")
    state["recipes"][stage]=dict(applied["old_controls"])
    state["recipe_versions"][stage]+=1
    audit(state,"rollback",stage=stage,proposal_id=applied["id"],reason=reason,recipe_version=state["recipe_versions"][stage])


def step(state):
    cursor=state["cursor"]
    wafer=cursor//3
    stage=STAGES[cursor%3]
    profile=PROFILES[stage]
    rng=np.random.default_rng(np.random.SeedSequence([state["config"]["seed"],wafer,cursor%3]))
    scenario=state["config"]["scenario"]
    drift=(0.0 if wafer<3 else 10.0) if scenario=="step_drift" else (6*np.sin(wafer/4) if scenario=="oscillating" else 0.0)
    drift+=state["faults"]["drift"]
    indicator=float(drift+rng.normal(0,.1))
    noise=float(rng.normal())
    particle=wafer>0 and wafer%17==0 and stage=="lithography"
    event={"sequence":cursor+1,"time":now(),"wafer_id":f"VIRTUAL_{wafer+1:04d}","wafer_index":wafer,
        "stage":stage,"source":"synthetic","drift_indicator":indicator,"particle":particle,"closed":{},"control":{}}
    for branch in ["closed","control"]:
        controls=state["recipes"][stage] if branch=="closed" else nominal(stage)
        previous=state["events"][-1][branch] if cursor%3 else None
        incoming=previous.get("reviewed_nm",previous["sensor_nm"])-PROFILES[STAGES[cursor%3-1]]["target"] if previous else 0.0
        incoming_actual=previous["plant_nm"]-PROFILES[STAGES[cursor%3-1]]["target"] if previous else 0.0
        predicted=prediction(stage,controls,indicator,incoming,state)
        realized=plant(stage,controls,drift,incoming_actual,noise)
        sensor=realized+(profile["tolerance"]*6 if state["faults"]["sensor"] else 0)
        _,vision=geometry(stage,realized,particle)
        trusted=abs(sensor-vision["measured_nm"])<=vision["pixel_size_nm"]+.1
        passed=abs(sensor-profile["target"])<=profile["tolerance"] and trusted and vision["extra_objects"]==0
        event[branch]={"controls":dict(controls),"incoming_error_nm":incoming,"incoming_actual_error_nm":incoming_actual,"prediction_nm":predicted,"sensor_nm":float(sensor),
            "plant_nm":realized,"error_nm":float(sensor-profile["target"]),"prediction_error_nm":float(sensor-predicted),
            "vision":vision,"trusted":bool(trusted),"passed":bool(passed),
            "virtual_seconds":float(controls.get("time",profile["duration"]))}
    state["events"].append(event)
    state["cursor"]+=1
    audit(state,"measurement_received",sequence=event["sequence"],wafer_id=event["wafer_id"],stage=stage,
        prediction=event["closed"]["prediction_nm"],measured=event["closed"]["sensor_nm"],passed=event["closed"]["passed"])
    rolled_back=False
    if stage in state["awaiting"]:
        applied=state["awaiting"][stage]
        reference=plant(stage,applied["old_controls"],drift,event["closed"]["incoming_actual_error_nm"],noise)
        # Extra virtual counterfactual: retain old recipe with the same current conditions.
        # Never fed to the optimizer; used only after the new measurement arrives.
        event["old_recipe_reference_nm"]=reference
        if not event["closed"]["trusted"]:
            audit(state,"verification_deferred",stage=stage,reason="图像测量与传感器不一致")
        elif abs(event["closed"]["error_nm"])>abs(reference-profile["target"])+profile["tolerance"]*.2:
            revert(state,stage,"新测量较同条件保留旧配方分支恶化，自动回退")
            rolled_back=True
        else:
            improvement=abs(reference-profile["target"])-abs(event["closed"]["error_nm"])
            audit(state,"feedback_verified",stage=stage,proposal_id=applied["id"],sequence=event["sequence"],
                paired_error_reduction_nm=improvement,within_tolerance=event["closed"]["passed"],old_recipe_reference_nm=reference)
            state["awaiting"].pop(stage)
    if not event["closed"]["trusted"]:
        state["mode"]="fault_hold"
        state["note"]="图像测量与传感器不一致，已暂停调参；解除模拟传感器故障后再继续。"
        audit(state,"data_quality_hold",sequence=event["sequence"])
    elif not event["closed"]["passed"]:
        audit(state,"alarm",stage=stage,sequence=event["sequence"],error_nm=event["closed"]["error_nm"])
        if not particle and not rolled_back and stage not in state["awaiting"] and wafer<state["config"]["wafers"]-1:
            proposal=propose(state,event)
            if proposal:
                if state["config"]["automatic"]:
                    apply_candidate(state,proposal,"confirmed_simulation_policy")
                else:
                    state["pending"]=proposal
                    state["mode"]="awaiting_review"
                    state["note"]="发现偏差，候选等待人工审核；批准后作用于下一片同工序晶圆。"
    if state["cursor"]>=state["config"]["wafers"]*3:
        state["mode"]="completed"
        state["pending"]=None
        state["note"]="本次三工序实验完成。未收到后续测量的调整仍标记待验证，不计作已验证成功。"
        audit(state,"completed",events=state["cursor"])


def command(run_id,request):
    check_id(run_id)
    with service.LOCK,closing(connect()) as connection:
        connection.execute("BEGIN IMMEDIATE")
        try:
            row=connection.execute("SELECT state FROM loop_runs WHERE id=?",(run_id,)).fetchone()
            if row is None:
                raise service.InputError("未找到闭环实验。")
            state=json.loads(row[0])
            payload_hash=digest(request.model_dump())
            old=connection.execute("SELECT action,payload_hash FROM loop_commands WHERE run_id=? AND command_id=?",(run_id,request.command_id)).fetchone()
            if old:
                if old[0]!=request.action or (old[1] is not None and old[1]!=payload_hash):
                    raise service.ModelChanged("命令编号已被其他动作使用。")
                return {"run":state,"duplicate":True}
            if request.expected_revision!=state["revision"]:
                raise service.ModelChanged("实验状态已更新，请读取最新状态后操作。")
            action=request.action
            if action not in ["stop","pause"]:
                current={m["stage"]:m["model_sha256"] for m in catalog()["models"]}
                if state["model_hashes"]!=current:
                    raise service.ModelChanged("模型版本已变化，请保留本次报告并创建新实验。")
            if state["mode"] in ["stopped","completed"]:
                raise service.InputError("实验已经停止或完成，请创建新实验。")
            if action=="start":
                if state["pending"] or state["mode"]=="fault_hold":
                    raise service.InputError("先处理待审核候选或传感器故障。")
                state["mode"]="running"
            elif action=="pause":
                if state["mode"]=="running":
                    state["mode"]="paused"
            elif action=="stop":
                state["mode"]="stopped"
                state["note"]="实验已停止，不再产生新测量；现有证据保留。"
            elif action in ["step","advance"]:
                if state["pending"] or state["mode"]=="fault_hold":
                    raise service.InputError("先处理待审核候选或传感器故障。")
                if action=="advance" and state["mode"]!="running":
                    raise service.InputError("只有运行中的实验可自动推进。")
                if action=="step" and state["mode"]=="running":
                    raise service.InputError("请先暂停，再单步推进。")
                if action=="step":
                    state["mode"]="paused"
                step(state)
            elif action in ["approve","reject"]:
                proposal=state["pending"]
                if not proposal or proposal["id"]!=request.proposal_id:
                    raise service.ModelChanged("候选已变化或已处理，请重新审核。")
                if action=="approve":
                    apply_candidate(state,proposal,"human")
                else:
                    audit(state,"candidate_rejected",proposal_id=proposal["id"])
                state["pending"]=None
                state["mode"]="paused"
            elif action=="inject_drift":
                state["faults"]["drift"]=min(12,state["faults"]["drift"]+3)
            elif action=="inject_sensor":
                state["faults"]["sensor"]=True
            elif action=="inject_failure":
                state["faults"]["next_execution_failure"]=True
            elif action=="clear_fault":
                state["faults"]["sensor"]=False
                state["faults"]["next_execution_failure"]=False
                if state["mode"]=="fault_hold":
                    for branch in ["closed","control"]:
                        state["events"][-1][branch]["reviewed_nm"]=state["events"][-1][branch]["vision"]["measured_nm"]
                    audit(state,"measurement_reviewed",sequence=state["cursor"],method="虚拟图像参考值；保留原传感器读数与告警")
                    state["mode"]="paused"
            elif action=="rollback":
                if not state["awaiting"]:
                    raise service.InputError("没有待验证的调整。")
                for stage in list(state["awaiting"]):
                    revert(state,stage,"人工回退")
            audit(state,"command",action_name=action,command_id=request.command_id)
            state["revision"]+=1
            save(connection,state)
            connection.execute("INSERT INTO loop_commands VALUES (?,?,?,?)",(run_id,request.command_id,action,payload_hash))
            connection.commit()
            return {"run":state,"duplicate":False}
        except Exception:
            connection.rollback()
            raise


def summary(state):
    result={}
    for branch in ["closed","control"]:
        events=state["events"]
        completed=len(events)//3
        good=sum(all(event[branch]["passed"] for event in events[i*3:i*3+3]) for i in range(completed))
        seconds=sum(event[branch]["virtual_seconds"] for event in events)
        result[branch]={"completed_wafers":completed,"passed_wafers":good,"first_pass_rate":good/completed if completed else None,
            "virtual_processing_seconds":seconds,"passed_per_virtual_hour":good*3600/seconds if seconds else None,
            "stage_mae_nm":{stage:float(np.mean([abs(event[branch]["error_nm"]) for event in events if event["stage"]==stage]))
                for stage in STAGES if any(event["stage"]==stage for event in events)}}
    result["accepted_commands"]=sum(row["action"]=="execution_accepted" for row in state["audit"])
    result["verified_commands"]=sum(row["action"]=="feedback_verified" for row in state["audit"])
    result["rollbacks"]=sum(row["action"]=="rollback" for row in state["audit"])
    return result


def evidence(run_id):
    state=get(run_id)
    return {"run":state,"summary":summary(state),"catalog":catalog(),"audit_note":"本地哈希链用于一致性核对，不是第三方签名或真实工厂效果认证。"}


def image(run_id,sequence,branch):
    state=get(run_id)
    if branch not in ["closed","control"] or not 1<=sequence<=len(state["events"]):
        raise service.InputError("只能查看已产生事件的图像。")
    event=state["events"][sequence-1]
    return image_png(event["stage"],event[branch]["plant_nm"],event["particle"])
