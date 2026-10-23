"""评委展示用诊断看板；沿用当前 FastAPI 的检测、保存与历史接口。"""
import hashlib
import io
import csv
import math
import json
from datetime import datetime, timezone, timedelta
import altair as alt
import pandas as pd
import streamlit as st
from chiptest_api_client import ApiError, detect, get_json, request
from chiptest_ui import DISPLAY, FEATURE_LABELS, hero, kpis, distribution, chip_view, process_view, live_status, themed_chart


def detect_live(family,name,raw,preview,selected,update,group_size=None):
    """只读、串行检测；原 CSV 保留给完整核验与保存。"""
    real=family=="real"
    size=group_size or (50 if real else 20)
    rows=list(csv.reader(io.StringIO(raw.decode("utf-8-sig"),newline="")))
    header=rows.pop(0)
    rows=[row for row in rows if row and not (len(row)==1 and not row[0].strip())]
    if header!=preview.columns.tolist() or len(rows)!=len(preview) or any(len(row)!=len(header) for row in rows):
        raise ValueError("分组检测需要唯一表头和一致的 CSV 列数，请检查文件格式。")
    if real:
        if "MaterialID" not in preview:raise ValueError("缺少 MaterialID 列。")
        ids=pd.to_numeric(preview["MaterialID"],errors="coerce")
        if not all(math.isfinite(v) and v==math.floor(v) and abs(v)<2**63 for v in ids):
            raise ValueError("批次编号必须是非空、有限、可保存的整数。")
        ids=ids.astype("int64")
        identifiers=sorted(ids.unique().tolist())
        positions={identifier:[] for identifier in identifiers}
        for pos,identifier in enumerate(ids):positions[identifier].append(pos)
    else:
        ids=preview["sample_id"] if "sample_id" in preview else pd.Series([f"ROW_{i+1}" for i in range(len(preview))])
        if ids.isna().any():raise ValueError("样本编号存在空白。")
        identifiers=ids.astype(str).str.strip().tolist()
        if any(not value for value in identifiers) or len(set(identifiers))!=len(identifiers):
            raise ValueError("样本编号须非空，并且在同一文件内不重复。")
        positions={identifier:[pos] for pos,identifier in enumerate(identifiers)}
        if "sample_id" not in header:
            header.append("sample_id")
            for row in rows:row.append("")
        id_column=header.index("sample_id")
        # 临时编号避免各组的 pandas 类型推断改变原编号；不入库，返回后恢复原编号。
        for pos,row in enumerate(rows):row[id_column]=f"CT_LIVE_{pos+1}"
    completed=[]
    response=None
    try:
        for start in range(0,len(identifiers),size):
            current=identifiers[start:start+size]
            update(completed,len(identifiers),current,True)
            indexes=[pos for identifier in current for pos in positions[identifier]]
            stream=io.StringIO(newline="")
            writer=csv.writer(stream)
            writer.writerow(header);writer.writerows(rows[pos] for pos in indexes)
            part=detect(family,name,stream.getvalue().encode("utf-8-sig"),model_hash=selected["hash"])
            records=part["records"]
            expected=current if real else [f"CT_LIVE_{pos+1}" for pos in indexes]
            returned=[record["MaterialID" if real else "sample_id"] for record in records]
            if returned!=expected or part["count"]!=len(current) or part["saved"]:
                raise ValueError("接口返回的组内编号、数量或保存状态不一致，已停止检测。")
            if part["model_hash"]!=selected["hash"] or part["model_version"]!=selected["version"]:
                raise ValueError("检测期间模型版本改变，请刷新页面后重新检测。")
            if not real:
                originals=json.loads(preview.iloc[indexes].to_json(orient="records",force_ascii=False,double_precision=15))
                for record,original,identifier in zip(records,originals,current):
                    for derived in ("fault_type_pred","检测结果","模型","模型版本","诊断根因特征","智能调优建议"):original.pop(derived,None)
                    record.update(original);record["sample_id"]=identifier
            completed.extend(records)
            response=part
            update(completed,len(identifiers),current,False)
    except (ApiError,ValueError,KeyError) as error:
        raise ValueError(f"检测中断：已返回 {len(completed):,}/{len(identifiers):,} 个结果，本次没有保存记录。{error}") from error
    return {**response,"records":completed,"count":len(completed),
        "abnormal_count":sum(record["检测结果"]=="异常" for record in completed),
        "file_hash":hashlib.sha256(raw).hexdigest(),"saved":False,"added":None,"warnings":[]}


@st.cache_data(ttl=60,show_spinner=False)
def model_catalog(family):
    return get_json(f"/v1/{family}/models")


@st.cache_data(show_spinner=False,max_entries=4)
def test_data(family,signature):
    return request("GET",f"/v1/{family}/test.csv").content


def show_history(family):
    a,b=st.columns([2,1])
    with a:
        st.subheader("检测历史")
        st.caption("历史检测结果 · 按首次保存时间留存")
    with b:
        page=int(st.number_input("页码 · 每页 1000 条",min_value=1,value=1,step=1,key=f"{family}_history_page"))
    if st.button("查询 / 刷新",key=f"{family}_api_history"):
        st.session_state[f"{family}_history_open"]=True
    if not st.session_state.get(f"{family}_history_open"):
        st.info("等待历史查询")
        return
    try:
        data=get_json(f"/v1/{family}/records",params={"offset":(page-1)*1000,"limit":1000})
        st.caption(f"总记录 {data['total']:,} 条 · 第 {page} 页；同一输入在不同模型下可分别留存。")
        history=pd.DataFrame(data["records"])
        if history.empty:
            st.info("本页没有记录。")
        else:
            st.dataframe(history,hide_index=True,width="stretch",height=340)
            st.download_button("导出本页历史",history.to_csv(index=False).encode("utf-8-sig"),file_name=f"{family}_history_page_{page}.csv",mime="text/csv")
    except ApiError as error:
        st.error(str(error))


def classification_summary(matrix):
    """由原实验的整数混淆矩阵生成精确指标，避免解析已四舍五入的文本。"""
    values=pd.DataFrame(matrix["values"],index=matrix["index"],columns=matrix["columns"])
    total=int(values.to_numpy().sum())
    rows=[]
    for label in values.index:
        support=int(values.loc[label].sum())
        predicted=int(values[label].sum())
        correct=int(values.loc[label,label])
        precision=correct/predicted if predicted else 0.0
        recall=correct/support if support else 0.0
        f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
        rows.append({"类别":label,"查准率":precision,"召回率":recall,"F1分数":f1,"测试样本数":support})
    classes=pd.DataFrame(rows)
    averages=[]
    for title,weighted in [("类别平均 · 每类同等权重",False),("样本加权平均 · 按各类样本数",True)]:
        averages.append({"汇总方式":title,**{key:float((classes[key]*classes["测试样本数"]).sum()/total)
            if weighted and total else float(classes[key].mean()) for key in ["查准率","召回率","F1分数"]}})
    correct=sum(int(values.loc[label,label]) for label in values.index)
    return classes,pd.DataFrame(averages),total,correct


def classification_report_view(selected):
    classes,averages,total,correct=classification_summary(selected["matrix"])
    st.caption("当前模型在固定模拟测试集上的成绩，与本次上传预测分开统计。")
    for column,label,value in zip(st.columns(3),["测试样本","正确识别","总体准确率"],
        [f"{total:,} 条",f"{correct:,} 条",f"{correct/total:.1%}" if total else "—"]):
        column.metric(label,value)
    percent_columns={key:st.column_config.NumberColumn(format="percent") for key in ["查准率","召回率","F1分数"]}
    st.write("各类别识别表现")
    st.dataframe(classes,hide_index=True,width="stretch",column_config=percent_columns)
    st.write("整体平均表现")
    st.dataframe(averages,hide_index=True,width="stretch",column_config=percent_columns)
    st.caption("查准率：被预测为这一类的样本中，有多少确实属于这一类。召回率：实际属于这一类的样本中，有多少被找出。F1分数：综合衡量前两项。")
    st.caption("测试样本数是每类实际参与测试的数量。类别平均让每类同等重要；样本加权平均按各类样本数量计算。模拟成绩不代表真实工业检测效果。")
    st.download_button("下载原始分类报告",selected["report"],file_name=f"{selected['name']}_classification_report.txt",
        mime="text/plain",key="fault_classification_report_download")


def evaluation(family,catalog,selected):
    from chiptest_experiments import show_evaluation
    show_evaluation(family,catalog,selected,classification_report_view)


def detail(family,result,preview,selected,key):
    real=family=="real"
    identifier="MaterialID" if real else "sample_id"
    view=result.sort_values("异常分数",ascending=False) if real else result.sort_values("检测结果",ascending=True,kind="stable")
    options=view[identifier].tolist()
    chosen=st.selectbox("选择生产批次" if real else "选择模拟样本",options,
        format_func=lambda v:f"批次 {v}" if real else str(v),key=f"{family}_detail_{key[:12]}")
    row=result[result[identifier]==chosen].iloc[0]
    if real:
        st.write(f"批次 **{chosen}** · 模型预测 **{row['检测结果']}**")
        a,b=st.columns(2)
        a.metric("批次异常分数",f"{row['异常分数']:.6g}")
        b.metric("当前模型门槛",f"{selected['threshold']:.6g}")
        process_view(preview,chosen)
    else:
        chip_view(row)
        st.caption("模拟样本状态镜像 · 未连接实体设备")
        rule_view(row)
    st.caption("首次保存："+str(row["入库时间"]) if "入库时间" in row else "结果未保存")


def rule_view(row):
    st.subheader("待核验规则建议")
    st.caption("基于故障类别的专家规则，待工艺验证。")
    if "智能调优建议" not in row or pd.isna(row["智能调优建议"]):
        st.info("暂无专家规则建议")
        return
    with st.expander("查看选中样本的规则内容"):
        st.write("规则关联指标：")
        st.text(str(row.get("诊断根因特征","未提供")))
        st.write("专家规则建议：")
        st.text(str(row["智能调优建议"]))
        st.warning("仅供人工评估，未经工艺验证，不用于自动控制。")


def tuning_board(result):
    st.subheader("工艺调优建议 · 待核验")
    st.info("异常识别 → 专家规则 → 人工评估")
    links = st.session_state.get("_ct_page_links", {})
    if "simulation" in links:
        st.page_link(links["simulation"], label="另行体验仿真调优闭环", icon=":material/tune:")
        st.caption("仿真实验使用独立虚拟模型，不把下面的规则直接当作机台配方执行。")
    columns=["fault_type_pred","诊断根因特征","智能调优建议"]
    if not all(column in result for column in columns):
        st.warning("专家规则内容不完整，暂无可展示建议。")
        return
    anomalies=result[result["检测结果"]=="异常"]
    if anomalies.empty:
        st.success("本次没有预测异常，无异常调优建议。")
        return
    st.caption("规则关联指标不代表已验证根因 · 建议未执行，效果未验证")
    for (category,root,advice),group in anomalies.groupby(columns,dropna=False,sort=False):
        with st.container(border=True):
            st.write(f"{category} · 涉及 {len(group):,} 个模拟样本")
            st.write("规则关联指标："+("未提供" if pd.isna(root) else str(root)))
            st.info("专家规则建议："+("未提供" if pd.isna(advice) else str(advice)))
    st.warning("仅供人工评估，未经工艺验证，不用于自动控制。")
    st.download_button("导出调优建议（待核验）",anomalies[["sample_id",*columns]].to_csv(index=False).encode("utf-8-sig"),file_name="fault_rule_suggestions.csv",mime="text/csv")


def move_live_page(key,delta,pages):
    st.session_state[key]=max(1,min(pages,st.session_state[key]+delta))


def completed_live(family,data):
    pages=max(1,math.ceil(len(data["records"])/24))
    page_key=f"{family}_live_page"
    if not 1<=st.session_state.get(page_key,1)<=pages:st.session_state[page_key]=1
    previous,selector,next_page=st.columns([1,1.5,1])
    page=selector.selectbox("动态检测台页码",list(range(1,pages+1)),format_func=lambda value:f"第 {value} / {pages} 页",key=page_key)
    previous.button("← 前一页",key=f"{family}_live_previous",disabled=page==1,on_click=move_live_page,args=(page_key,-1,pages),width="stretch")
    next_page.button("后一页 →",key=f"{family}_live_next",disabled=page==pages,on_click=move_live_page,args=(page_key,1,pages),width="stretch")
    live_status(family,data["records"],data["count"],[],False,page=page)


def result_table(family,result):
    st.subheader("记录详情")
    status=st.radio("结果范围",["异常优先","全部","仅正常"],horizontal=True,key=f"{family}_table_filter")
    if status=="异常优先":
        table=result[result["检测结果"]=="异常"]
    elif status=="仅正常":
        table=result[result["检测结果"]=="正常"]
    else:
        table=result
    identifier="MaterialID" if family=="real" else "sample_id"
    first=[identifier,"检测结果","异常分数" if family=="real" else "fault_type_pred"]
    columns=first+[c for c in table if c not in first and c not in ["target","fault_type","is_anomaly","is_test"]]
    st.caption(f"当前筛选 {len(table):,} 条 / 本次结果 {len(result):,} 条")
    labels={"诊断根因特征":"规则关联指标（待核验）","智能调优建议":"规则建议（待核验）"}
    st.dataframe(table[columns].rename(columns=labels),hide_index=True,width="stretch",height=320)


def main(family):
    real=family=="real"
    hero("真实批次检测" if real else "模拟故障诊断",
         "按生产批次发现异常，查看工艺步骤与匿名特征。" if real else "从七项模拟电气测量值识别故障类型，联动查看样本状态。",
         "ST-AWFD · 真实制造过程" if real else "SYNTHETIC · 模拟数据")
    try:
        catalog=model_catalog(family)
    except ApiError as error:
        st.error(str(error));return
    if real:
        with st.expander("真实数据来源与使用范围"):
            st.markdown("[STMicroelectronics · ST-AWFD 官方来源](https://github.com/STMicroelectronics/ST-AWFD) · Furnari 等，2021 · DOI 10.3390/s21165465")
            st.caption("D2 原始文件已与官方版本逐表核验一致：126794 行、1156 批次。MaterialID 为生产批次，不是单片晶圆编号；duration_ms 为归一化经过时间，不按真实毫秒解释。")
            st.caption("许可证 CC BY-NC-SA 4.0，含非商业与相同方式共享条件。D1已使用不同步骤和特征训练独立研究模型，请在制造数据任务中切换；不套用D2权重。")
    names=[item["name"] for item in catalog["models"]]
    default=0 if real else names.index(catalog["selected_model"])
    with st.container(border=True):
        a,b=st.columns([1,1],gap="large")
        with a:
            source=st.selectbox("数据来源",["固定实验测试集","上传 CSV"],key=f"{family}_api_source")
        with b:
            name=st.selectbox("检测方法" if real else "分类方法",names,index=default,
                format_func=lambda n:f"{DISPLAY[n]} · {n}",key=f"{family}_api_model")
        selected=next(item for item in catalog["models"] if item["name"]==name)
        try:
            if source=="固定实验测试集":
                raw=test_data(family,catalog["dataset_signature"])
            else:
                uploaded=st.file_uploader("上传完整批次 CSV" if real else "上传模拟测量 CSV",type="csv",key=f"{family}_api_upload")
                if uploaded is None:
                    st.info("上传文件后即可开始检测。")
                    evaluation_tab,history_tab=st.tabs(["模型实验","历史记录"])
                    with evaluation_tab:evaluation(family,catalog,selected)
                    with history_tab:show_history(family)
                    return
                raw=uploaded.getvalue()
            if len(raw)>64*1024*1024:
                raise ValueError("CSV 超过 64 MiB，请拆分后上传。")
            preview=pd.read_csv(io.BytesIO(raw))
            if preview.empty:raise ValueError("文件没有记录。")
        except (ApiError,ValueError,pd.errors.EmptyDataError,pd.errors.ParserError) as error:
            st.error(f"读取数据失败：{error}");return
        key=hashlib.sha256(raw).hexdigest()+":"+selected["hash"]
        state_key=f"{family}_api_result"
        saved=st.session_state.get(state_key)
        valid=saved is not None and saved["key"]==key
        a,b=st.columns(2)
        run=a.button("开始批次检测" if real else "开始故障诊断",type="primary",width="stretch",key=f"{family}_api_detect")
        save=b.button("保存检测结果",disabled=not valid,width="stretch",key=f"{family}_api_save")
        st.caption(f"数据量：{len(preview):,} 条原始记录")
        if run:
            st.session_state.pop(state_key,None)
            st.session_state.pop(f"{family}_live_error",None)
            st.session_state.pop(f"{family}_live_page",None)
            saved=None;valid=False
            progress_panel=st.empty()
            def update(records,total,current,running):
                with progress_panel.container():
                    live_status(family,records,total,current,running)
            try:
                data=detect_live(family,name,raw,preview,selected,update)
                saved={"key":key,"data":data,"detected_at":datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")}
                st.session_state[state_key]=saved
                valid=True
                st.rerun()
            except (ApiError,ValueError,UnicodeDecodeError) as error:
                progress_panel.empty()
                st.session_state[f"{family}_live_error"]={"key":key,"message":str(error)}
                st.rerun()
        last_error=st.session_state.get(f"{family}_live_error")
        if last_error and last_error["key"]==key:st.error(last_error["message"])
        if save and valid:
            try:
                with st.spinner("保存检测结果……"):
                    data=detect(family,name,raw,save=True,model_hash=saved["data"]["model_hash"])
                saved["data"]=data
                st.session_state[state_key]=saved
                st.success(f"保存完成 · 新增 {data['added']:,} 条")
                for warning in data["warnings"]:st.warning(warning)
            except ApiError as error:st.error(str(error))
    if valid:
        data=saved["data"]
        result=pd.DataFrame(data["records"])
        kpis(data["count"],data["abnormal_count"],name)
        st.caption(f"检测时间：{saved.get('detected_at','未记录')} · "+("已保存" if data["saved"] else "未保存")+" · 模型预测结果")
        with st.expander("动态检测台",expanded=True):
            completed_live(family,data)
    else:
        result=None
        st.info("数据准备完成")
    if real:
        board,records_tab,raw_tab,history_tab,experiment_tab=st.tabs(["诊断看板","记录详情","原始数据","历史记录","模型实验"])
        tuning_tab=None
    else:
        board,tuning_tab,records_tab,raw_tab,history_tab,experiment_tab=st.tabs(["诊断看板","调优建议","记录详情","原始数据","历史记录","模型实验"])
    with board:
        if result is None:
            st.subheader("等待本次检测")
        else:
            left,right=st.columns([1.25,1],gap="large")
            with left:
                st.subheader("工艺过程镜像" if real else "仿真芯片状态视图")
                detail(family,result,preview,selected,key)
            with right:
                st.subheader("预测结果分布")
                distribution(result,"检测结果" if real else "fault_type_pred")
                st.subheader("结果说明")
                if real:
                    st.write("模型针对整个批次输出异常分数。步骤均值用于查看原始数据，不构成步骤故障定位。")
                else:
                    st.write("基于七项模拟电气特征，识别正常、低压、漏电和时序四类状态。")
                    st.caption("分类结果不代表已确认物理故障；专家规则需人工评估。")
                st.download_button("导出本次完整结果",result.to_csv(index=False).encode("utf-8-sig"),file_name=f"{'st_awfd' if real else 'fault_sim'}_{name}_detection.csv",mime="text/csv",key=f"{family}_result_download")
    if tuning_tab is not None:
        with tuning_tab:
            if result is None:st.info("等待故障诊断结果")
            else:tuning_board(result)
    with records_tab:
        if result is None:st.info("完成检测后查看结果明细。")
        else:result_table(family,result)
    with raw_tab:
        st.caption(f"{len(preview):,} 条原始记录 · 预览前 100 条。原始记录数量与生产批次数量不同。")
        st.dataframe(preview.head(100),hide_index=True,width="stretch",height=330)
    with history_tab:show_history(family)
    with experiment_tab:evaluation(family,catalog,selected)
