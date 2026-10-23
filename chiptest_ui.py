"""ChipTest-AI 的统一展示样式；不包含模型或数据库操作。"""
from html import escape
import altair as alt
import pandas as pd
import streamlit as st

DISPLAY = {"IsolationForest": "孤立森林", "OneClassSVM": "单类支持向量机",
           "LOF": "局部离群因子", "PCA": "PCA 重构误差", "DecisionTree": "决策树",
           "RandomForest": "随机森林", "SVC": "支持向量分类", "HistGradientBoosting": "梯度提升树"}
COLORS = {"正常": "#4ee1c4", "异常": "#ff7b92", "低压异常": "#f5bb63",
          "漏电异常": "#ff7b92", "时序异常": "#b6a0ff"}
FEATURE_LABELS = {"output_voltage": ("输出电压", "V"), "active_current_ma": ("工作电流", "mA"),
    "leakage_current_ua": ("漏电流", "µA"), "clock_frequency_mhz": ("时钟频率", "MHz"),
    "propagation_delay_ns": ("传播延迟", "ns"), "power_mw": ("功耗", "mW"),
    "temperature_c": ("温度", "°C")}


def style():
    from base64 import b64encode
    from pathlib import Path
    assets = Path(__file__).parent / "assets"
    css = (assets / "cockpit.css").read_text(encoding="utf-8")
    # 本地图案内嵌，无外部请求，也不依赖额外的静态文件服务。
    for marker, filename in (("__CT_CIRCUIT_PATTERN__", "circuit-board.svg"),
                             ("__CT_WAFER_PATTERN__", "wafer-blueprint.svg")):
        image = "data:image/svg+xml;base64," + b64encode((assets / filename).read_bytes()).decode("ascii")
        css = css.replace(marker, image)
    st.html("<style>" + css + "</style>")


def themed_chart(chart):
    return chart.configure(
        background="transparent",
        view={"stroke": None},
        axis={"labelColor": "#a5b8cf", "titleColor": "#b9cde1", "gridColor": "#263750",
              "domainColor": "#3a4d65", "tickColor": "#3a4d65", "labelFontSize": 11, "titleFontSize": 12},
        legend={"labelColor": "#b9cde1", "titleColor": "#b9cde1"},
        title={"color": "#edf3fb"})


def hero(title, subtitle, tag):
    st.html(f'<div class="ct-hero"><div><div class="ct-kicker">CHIPTEST-AI / INTELLIGENT TEST ANALYTICS</div><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div><span class="ct-pill">{escape(tag)}</span></div>')


def panel(title, text):
    st.html(f'<div class="ct-panel"><h3>{escape(title)}</h3><p>{escape(text)}</p></div>')


def section_heading(title, label):
    st.html(f'<div class="ct-section-heading"><strong>{escape(title)}</strong><small>{escape(label)}</small></div>')


def overview_hero():
    # 晶圆格子为装饰几何；使用 HTML/CSS，避免页面净化器移除内联 SVG。
    dies = '<i class="ct-wafer-die"></i>' * 100
    st.html(f'''<section class="ct-overview-hero">
      <div class="ct-overview-copy"><div class="ct-kicker">CHIPTEST-AI / ANALYTICS COCKPIT</div>
        <h1>芯片<em>智能分析</em><br>驾驶舱</h1>
        <p>从制造过程到显微图像，<br>让异常识别、状态查看与结果追溯融为一体。</p>
        <div class="ct-hero-tags"><span>真实制造过程</span><span>模拟故障诊断</span><span>真实视觉分类</span></div>
      </div>
      <div class="ct-wafer-visual"><div class="ct-wafer-scene" role="img" aria-label="装饰性晶圆示意，非检测结果">
        <div class="ct-wafer-orbit"></div><div class="ct-wafer-object"><div class="ct-wafer-dies">{dies}</div><div class="ct-wafer-notch"></div></div>
        <span class="ct-wafer-point point-a"></span><span class="ct-wafer-point point-b"></span>
      </div><div class="ct-wafer-caption">晶圆视觉示意 · 非检测结果</div></div>
    </section>''')


def channel_card(family, title, description, models, data):
    real = family == "real"
    count = int(data["count"]) if data is not None else None
    abnormal = int(data["abnormal_count"]) if data is not None else None
    if count is not None and (count < 0 or not 0 <= abnormal <= count):
        raise ValueError("检测统计不一致，无法展示结果。")
    percent = 100 * abnormal / count if count else None
    angle = 0 if percent is None else percent * 3.6
    total_text = "—" if count is None else f"{count:,}"
    status_text = "等待本次检测" if data is None else f"预测正常 {count-abnormal:,} · 预测异常 {abnormal:,}"
    percentage = "—" if percent is None else f"{percent:.1f}%"
    methods = "".join(f'<span>{escape(DISPLAY[item["name"]])}</span>' for item in models)
    st.html(f'''<div class="ct-channel-header"><div class="ct-channel-icon {'blue' if not real else ''}">{'◈' if real else '⌘'}</div>
        <div><small>{'01 / PROCESS INTELLIGENCE' if real else '02 / FAULT DIAGNOSIS'}</small><h3>{escape(title)}</h3></div></div>
        <div class="ct-channel-description">{escape(description)}</div>
        <div class="ct-channel-result"><div><small>本次检测{'批次' if real else '样本'}</small><strong>{total_text}</strong><p>{status_text}</p></div>
          <div class="ct-ring" role="img" aria-label="预测异常占比 {percentage}" style="--ct-ring-angle:{angle:.4f}deg"><div class="ct-ring-center"><strong>{percentage}</strong><small>预测异常占比</small></div></div></div>
        <div class="ct-model-tags">{methods}</div>''')


def kpis(count, abnormal, model):
    with st.container(key="ct_kpis"):
        columns = st.columns(4)
        for col, label, value in zip(columns[:3], ["本次检测", "预测正常", "预测异常"],
                                    [f"{count:,}", f"{count-abnormal:,}", f"{abnormal:,}"]):
            col.metric(label, value)
        with columns[3]:
            with st.container(key="ct_kpi_model"):
                st.metric("当前模型", DISPLAY.get(model, model))


def live_status(family,records,total,current,running,page=None,page_size=24):
    identifier="MaterialID" if family=="real" else "sample_id"
    unit="批次" if family=="real" else "样本"
    done=len(records)
    abnormal=sum(row["检测结果"]=="异常" for row in records)
    st.progress(done/total,text=f"检测进度 {done:,} / {total:,} 个{unit} · 预测异常 {abnormal:,} · 待检测 {total-done:,}")
    cells=[]
    start=(page-1)*page_size if page is not None else max(0,done-24)
    visible=records[-12:] if running else records[start:start+page_size]
    for row in visible:
        label=str(row.get("fault_type_pred",row["检测结果"]))
        color=COLORS.get(label,"#91b0ca")
        cells.append(f'<div class="ct-live-cell" style="--live-color:{color}"><strong>{escape(str(row[identifier]))}</strong><small>{escape(label)}</small></div>')
    if running:
        for value in current[:12] if records else current[:24]:
            cells.append(f'<div class="ct-live-cell pending" style="--live-color:#67bfd0"><strong>{escape(str(value))}</strong><small>检测中</small></div>')
    state="检测中" if running or done<total else "检测完成"
    st.html(f'''<div class="ct-live"><div class="ct-live-head"><strong>动态检测台</strong><span>{state} · {done:,}/{total:,} {unit}</span></div>
        <div class="ct-live-track {'running' if running else ''}"><span>① 数据输入</span><span>② 模型分析</span><span>③ 状态识别</span></div>
        <div class="ct-live-grid">{''.join(cells)}</div><p class="ct-live-foot">{('当前检测状态' if running else '最新检测结果') if page is None else f'第 {page} 页 · 第 {start+1:,}–{start+len(visible):,} 项 / 共 {done:,} 项'} · {unit}状态示意，非晶圆空间分布。</p></div>''')
    st.caption("离线数据检测 · 非设备实时采集")


def distribution(result, column):
    counts = result[column].value_counts().rename_axis("类别").reset_index(name="数量")
    domain = counts["类别"].tolist()
    chart = alt.Chart(counts).mark_bar(cornerRadiusEnd=5,size=25).encode(
        x=alt.X("数量:Q", title="预测记录数", axis=alt.Axis(tickMinStep=1)),
        y=alt.Y("类别:N",sort=None,title=None),
        color=alt.Color("类别:N",scale=alt.Scale(domain=domain,range=[COLORS.get(v,"#4487a6") for v in domain]),legend=None),
        tooltip=["类别:N", "数量:Q"])
    labels = chart.mark_text(align="left",dx=7,color="#dbe7f5").encode(text="数量:Q")
    st.altair_chart(themed_chart((chart+labels).properties(height=220)),width="stretch",theme=None)


def chip_view(row):
    fault = str(row.get("fault_type_pred", "未检测"))
    status = COLORS.get(fault,"#dc5368")
    st.html(f'<div class="ct-chip-stage"><div class="ct-chip" style="--chip-status:{status}"><small>VIRTUAL SAMPLE · 模拟样本</small><strong>{escape(str(row["sample_id"]))}</strong><small>{escape(str(row.get("batch_id","未提供模拟批次")))}</small><span class="ct-chip-tag">预测 · {escape(fault)}</span></div></div>')
    items=[]
    for key,(label,unit) in FEATURE_LABELS.items():
        if key in row and pd.notna(row[key]):
            value=f"{float(row[key]):.3g}"
            items.append(f'<div class="ct-reading"><span>{label}</span><strong>{value}</strong><small>{unit}</small></div>')
    st.html('<div class="ct-readings">'+''.join(items)+'</div>')


def process_view(preview, material_id):
    selected=preview[pd.to_numeric(preview["MaterialID"],errors="coerce")==int(material_id)]
    groups=selected.groupby("StepID",sort=True)
    cards=[]
    for step, frame in groups:
        cards.append(f'<div class="ct-step"><small>工艺步骤 · StepID</small><strong>{escape(str(step))}</strong><small>{len(frame):,} 条原始记录</small></div>')
    st.html('<div class="ct-flow">'+''.join(cards)+'</div>')
    features=[c for c in selected if c.startswith("feature_")]
    means=groups[features].mean().reset_index().melt("StepID",var_name="匿名特征",value_name="步骤均值")
    chart=alt.Chart(means).mark_rect().encode(
        x=alt.X("匿名特征:N",sort=features,title="匿名特征"),y=alt.Y("StepID:O",title="工艺步骤"),
        color=alt.Color("步骤均值:Q",scale=alt.Scale(scheme="tealblues")),
        tooltip=["StepID:O","匿名特征:N",alt.Tooltip("步骤均值:Q",format=".4g")])
    st.altair_chart(themed_chart(chart.properties(height=max(150,35*len(groups)))),width="stretch",theme=None)
    st.caption("色深表示当前批次的特征均值，不表示步骤故障。匿名特征不赋予电压、电流等物理含义。")
