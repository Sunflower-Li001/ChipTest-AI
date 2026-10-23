"""固定实验展示：按任务比较实际错误数量，不改变模型选择与测试数值。"""
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from chiptest_ui import DISPLAY, FEATURE_LABELS



def outcome_track(good, total, description):
    percent = 100 * good / total if total else 0
    return (f'<div class="ct-score-track" role="img" aria-label="{escape(description, quote=True)}">'
            f'<span style="width:{percent:.4f}%"></span></div>')


def score_sheet(family, metrics, selected):
    real = family == "real"
    headings = ('<span>正常批次 · 误报</span><span>异常批次 · 漏检</span><span>综合 F1</span>' if real else
                '<span>测试记录 · 答对 / 总数</span><span>错判</span><span>宏平均 F1</span>')
    body = []
    for row in metrics:
        name = row['model']
        current = name == selected
        badge = '<span class="ct-test-current">当前模型</span>' if current else ''
        label = f'<div class="ct-score-model"><strong>{escape(DISPLAY.get(name,name))}</strong>{badge}</div>'
        if real:
            normal = int(row['true_normals'] + row['false_alarms'])
            abnormal = int(row['true_anomalies'] + row['missed_anomalies'])
            false, missed = int(row['false_alarms']), int(row['missed_anomalies'])
            cells = ''
            for errors, total, word in ((false,normal,'误报'),(missed,abnormal,'漏检')):
                cells += (f'<div class="ct-score-outcome"><div><b class="{"ct-score-warn" if errors else "ct-score-clear"}">{errors}</b>'
                          f'<span> / {total} 批</span></div>'
                          + outcome_track(total-errors,total,f'{total}批中{word}{errors}批') + '</div>')
            score = row['f1']
        else:
            total, correct = int(row['records']), int(row['correct'])
            cells = (f'<div class="ct-score-outcome"><div><b>{correct}</b><span> / {total} 条</span>'
                     f'<em>{row["accuracy"]:.1%}</em></div>'
                     + outcome_track(correct,total,f'{total}条答对{correct}条') + '</div>'
                     f'<div class="ct-score-errors"><b>{total-correct}</b><span> 条</span></div>')
            score = row['macro_f1']
        body.append(f'<div class="ct-score-row {"selected" if current else ""}" role="listitem">{label}{cells}<div class="ct-score-f1">{score:.1%}</div></div>')
    return (f'<div class="ct-score-scroll"><div class="ct-score-sheet {"real" if real else "fault"}">'
            f'<div class="ct-score-head"><span>模型</span>{headings}</div>'
            f'<div role="list" aria-label="模型测试成绩">{"".join(body)}</div></div></div>')


def comparison_rows(family, metrics):
    rows = []
    for row in metrics:
        name = row["model"]
        item = {"model": name, "模型": DISPLAY.get(name, name)}
        if family == "real":
            item.update({"正常误报": int(row["false_alarms"]), "异常漏检": int(row["missed_anomalies"]), "F1": f"{row['f1']:.1%}"})
        else:
            total, correct = int(row["records"]), int(row["correct"])
            item.update({"答对": f"{correct}/{total}", "错判": total-correct,
                         "准确率": f"{row['accuracy']:.1%}", "宏平均F1": f"{row['macro_f1']:.1%}"})
        rows.append(item)
    return rows


def comparison_table(rows, selected, columns):
    header = "".join(f"<th>{escape(column)}</th>" for column in ["模型"] + columns)
    body = []
    for row in rows:
        current = row["model"] == selected
        badge = '<span class="ct-test-current">当前</span>' if current else ""
        label = f'<strong>{escape(row["模型"])}</strong>{badge}<small>{escape(row["model"])}</small>'
        cells = "".join(f'<td>{escape(str(row[column]))}</td>' for column in columns)
        body.append(f'<tr class="{"selected" if current else ""}"><td>{label}</td>{cells}</tr>')
    return f'<div class="ct-test-table-scroll"><table class="ct-test-table"><thead><tr>{header}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def matrix_table(matrix):
    columns = matrix["columns"]
    head = '<th>真实 ↓ / 预测 →</th>'+"".join(f'<th>{escape(str(label))}</th>' for label in columns)
    rows = []
    for label, values in zip(matrix["index"], matrix["values"]):
        cells = []
        for target, value in zip(columns, values):
            state = "correct" if label == target else "error" if value else "zero"
            cells.append(f'<td class="{state}">{int(value)}</td>')
        rows.append(f'<tr><th>{escape(str(label))}</th>{"".join(cells)}</tr>')
    return f'<div class="ct-test-table-scroll"><table class="ct-test-table ct-test-matrix"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def importance_rows(importance):
    return [{"测量指标": FEATURE_LABELS.get(key, (key, ""))[0], "模型使用权重": f"{float(value):.1%}"}
            for key, value in sorted(importance.items(), key=lambda pair: float(pair[1]), reverse=True)]


def importance_view(selected):
    st.markdown("#### 模型使用了哪些测量")
    if selected.get("importance"):
        rows = importance_rows(selected["importance"])
        body = "".join(f'<tr><td>{escape(row["测量指标"])}</td><td>{row["模型使用权重"]}</td></tr>' for row in rows)
        st.html('<div class="ct-test-table-scroll"><table class="ct-test-table"><thead><tr><th>测量指标</th><th>模型使用权重</th></tr></thead><tbody>'+body+'</tbody></table></div>')
        st.caption("树模型的特征使用程度，不代表物理故障原因。")
    else:
        reason = "支持向量机不提供树模型式的特征重要性。" if selected["name"] == "SVC" else "当前模型未提供可直接读取的特征重要性。"
        st.html(f'<div class="ct-test-empty"><strong>此模型不提供该项数据</strong><p>{reason}</p><small>不生成替代数值，也不据此推断故障成因。</small></div>')


import altair as alt


GREEN = "#56d9b2"
AMBER = "#e9b95f"


def ring_card(title, good, errors, total, center, center_label, good_label, error_label, note="", score=None):
    angle = 360 * good / total if total else 0
    ratio = good / total if total else 0
    extra = "" if score is None else f'<div class="ct-exp-inline-score"><small>模型识别效能 · 宏平均 F1</small><strong>{score*100:.2f}<em> / 100</em></strong></div>'
    return f'''<section class="ct-exp-card ct-exp-result"><h4>{escape(title)}</h4>
      <div class="ct-exp-ring-wrap"><div class="ct-exp-ring" style="--good-angle:{angle:.8f}deg"
        role="img" aria-label="{escape(good_label)}{good}，{escape(error_label)}{errors}，共{total}"
        data-good="{good}" data-errors="{errors}" data-total="{total}">
        <div class="ct-exp-ring-center"><strong class="{'warn' if errors and center_label!='识别正确率' else ''}">{escape(str(center))}</strong><span>{escape(center_label)}</span><small>/ {total} {'条' if score is not None else '批'}</small></div></div>{extra}</div>
      <div class="ct-exp-ring-legend"><span><i></i>{escape(good_label)} <b>{good}</b><small>{ratio:.1%}</small></span>
      <span><i class="warn"></i>{escape(error_label)} <b>{errors}</b><small>{errors/total if total else 0:.1%}</small></span></div>
      {f'<p class="ct-exp-note">{escape(note)}</p>' if note else ''}</section>'''


def gauge_card(current):
    import base64
    import math
    score = float(current["f1"])
    angle = math.pi * (1-score)
    x, y = 150+111*math.cos(angle), 140-111*math.sin(angle)
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 170">
      <path d="M30 140A120 120 0 0 1 270 140" fill="none" stroke="#25434e" stroke-width="14"/>
      <path d="M30 140A120 120 0 0 1 270 140" fill="none" stroke="{GREEN}" stroke-width="14" pathLength="100" stroke-dasharray="{score*100:.8f} 100"/>
      <path d="M150 140L{x:.5f} {y:.5f}" stroke="#d9eeea" stroke-width="2"/><circle cx="{x:.5f}" cy="{y:.5f}" r="4" fill="#d9eeea"/>
      <text x="150" y="105" fill="#edf5f3" text-anchor="middle" font-size="38" font-family="sans-serif">{score*100:.1f}</text>
      <text x="150" y="130" fill="#94b2bd" text-anchor="middle" font-size="13" font-family="sans-serif">F1 / 100</text>
      <text x="25" y="164" fill="#94b2bd" font-size="12">0</text><text x="255" y="164" fill="#94b2bd" font-size="12">100</text></svg>'''
    image = base64.b64encode(svg.encode()).decode()
    missed, false = int(current["missed_anomalies"]), int(current["false_alarms"])
    text = "异常全部检出" if missed==0 else f"异常漏检 {missed} 批"
    return f'''<section class="ct-exp-card ct-exp-gauge"><h4>模型识别效能</h4>
      <img src="data:image/svg+xml;base64,{image}" alt="模型识别效能 F1 {score:.1%}"/>
      <div class="ct-exp-verdict {'warn' if missed else ''}"><strong>{text}</strong><span>正常批次{'无误报' if false==0 else f'误报 {false} 批'}</span></div>
      <p class="ct-exp-note">F1 综合衡量查准率与召回率</p></section>'''


def plot_style(chart):
    return chart.configure(background="#0c222b",view={"stroke":None},
        axis={"labelColor":"#a4bdc6","titleColor":"#8eacb8","gridColor":"#27414d","domainColor":"#3a5662",
              "tickColor":"#3a5662","labelFontSize":11,"titleFontSize":11,"titleFontWeight":"normal"},
        legend={"labelColor":"#a4bdc6","titleColor":"#8eacb8","labelFontSize":11})


def comparison_plot(family, metrics, selected):
    real = family=="real"
    data = pd.DataFrame([{"模型":DISPLAY.get(row["model"],row["model"]),"起点":0,
        "指标":float(row["f1"] if real else row["accuracy"]),"当前":row["model"]==selected,
        "标注":f'{row["f1"]:.1%}' if real else f'{row["accuracy"]:.1%} · {int(row["correct"])}/{int(row["records"])}',
        "识别效能F1":float(row["f1"] if real else row["macro_f1"]),
        "误报或错判":int(row["false_alarms"] if real else row["records"]-row["correct"]),
        "漏检":int(row["missed_anomalies"]) if real else None} for row in metrics])
    order = data["模型"].tolist()
    base = alt.Chart(data).encode(
        y=alt.Y("模型:N",sort=order,title=None,axis=alt.Axis(labelLimit=170,ticks=False,domain=False,labelPadding=12)),
        x=alt.X("指标:Q",scale=alt.Scale(domain=[0,1]),axis=alt.Axis(format=".0%",values=[0,.25,.5,.75,1]),title="综合 F1" if real else "测试集识别正确率"),
        tooltip=[alt.Tooltip("模型:N"),alt.Tooltip("指标:Q",format=".2%"),alt.Tooltip("识别效能F1:Q",format=".2%"),"误报或错判:Q","漏检:Q"])
    # Secondary x2 needs a typed primary field in the bundled browser Vega compiler.
    rules = base.mark_rule(color="#2b4550").encode(
        x=alt.X("起点:Q",scale=alt.Scale(domain=[0,1]),axis=alt.Axis(format=".0%",values=[0,.25,.5,.75,1]),
                title="综合 F1" if real else "测试集识别正确率"),x2="指标:Q")
    points = base.mark_point(filled=True,opacity=1).encode(
        color=alt.condition(alt.datum["当前"],alt.value(GREEN),alt.value("#85a8bc")),
        size=alt.condition(alt.datum["当前"],alt.value(145),alt.value(95)))
    labels = base.mark_text(align="left",dx=12,fontSize=12,color="#d0e4e7").encode(text="标注:N")
    return plot_style((rules+points+labels).properties(height=215,padding={"left":0,"right":105 if not real else 50,"top":12,"bottom":0}))


def class_recall_rows(catalog):
    rows = []
    for model in catalog["models"]:
        matrix = model["matrix"]
        for index,(label,values) in enumerate(zip(matrix["index"],matrix["values"])):
            total = sum(values)
            correct = values[matrix["columns"].index(label)]
            rows.append({"模型":DISPLAY.get(model["name"],model["name"]),"模型键":model["name"],"类别":label,
                         "类别序号":index,"召回率":correct/total if total else 0.0,"成功识别":int(correct),"该类样本":int(total)})
    return rows


def recall_plot(catalog, selected):
    data = pd.DataFrame(class_recall_rows(catalog))
    order = catalog["models"][0]["matrix"]["index"]
    models = [model["name"] for model in catalog["models"]]
    others = iter(["#91abc1","#5d96cf","#b298cd"])
    colors = [GREEN if model==selected else next(others) for model in models]
    names = [DISPLAY.get(model,model) for model in models]
    base = alt.Chart(data).encode(
        x=alt.X("类别:N",sort=order,title=None,axis=alt.Axis(labelAngle=0,labelLimit=110,labelPadding=10)),
        y=alt.Y("召回率:Q",scale=alt.Scale(domain=[0,1]),title="各类召回率",axis=alt.Axis(format=".0%",values=[0,.25,.5,.75,1])),
        color=alt.Color("模型:N",scale=alt.Scale(domain=names,range=colors),legend=alt.Legend(title=None,orient="bottom")),
        order=alt.Order("类别序号:Q"),
        tooltip=["模型:N","类别:N",alt.Tooltip("召回率:Q",format=".1%"),"成功识别:Q","该类样本:Q"])
    lines = base.mark_line(point=True).encode(
        strokeWidth=alt.condition(alt.datum["模型键"]==selected,alt.value(3),alt.value(1.4)),
        opacity=alt.condition(alt.datum["模型键"]==selected,alt.value(1),alt.value(.7)))
    labels = base.transform_filter(alt.datum["模型键"]==selected).mark_text(dy=-13,fontSize=12).encode(text=alt.Text("召回率:Q",format=".0%"))
    return plot_style((lines+labels).properties(height=225,padding={"left":0,"right":18,"top":18,"bottom":0}))


def error_routes(family, current, selected):
    if family=="real":
        return [{"from":"正常","to":"异常","count":int(current["false_alarms"]),"total":int(current["true_normals"]+current["false_alarms"]),"kind":"误报"},
                {"from":"异常","to":"正常","count":int(current["missed_anomalies"]),"total":int(current["true_anomalies"]+current["missed_anomalies"]),"kind":"漏检"}]
    matrix = selected["matrix"]
    routes = [{"from":label,"to":target,"count":int(value),"total":int(sum(values)),"kind":"错判"}
              for label,values in zip(matrix["index"],matrix["values"])
              for target,value in zip(matrix["columns"],values) if label!=target and value]
    return sorted(routes,key=lambda row:-row["count"])


def error_flow(family, current, selected):
    routes = error_routes(family,current,selected)
    total = sum(row["count"] for row in routes)
    visible = routes if family=="real" else routes[:4]
    maximum = max((row["count"] for row in routes),default=1) or 1
    head = '<div class="ct-exp-flow-head"><span>真实类别</span><span></span><span>模型判断</span><span>数量</span></div>'
    lanes = []
    for row in visible:
        count = row["count"]
        weight = max(2,round(12*count/maximum,2))
        zero = count==0
        middle = f'<span class="ct-exp-no-error">无{row["kind"]}</span>' if zero else '<i aria-hidden="true"></i>'
        detail = (f'{row["kind"]} · {count/row["total"] if row["total"] else 0:.1%} / {row["total"]}批' if family=="real" else row["kind"])
        lanes.append(f'''<div class="ct-exp-flow-row {'clear' if zero else 'major' if count==maximum else ''}" style="--flow-weight:{weight}px"
          data-from="{escape(row['from'],quote=True)}" data-to="{escape(row['to'],quote=True)}" data-count="{count}">
          <span class="ct-exp-flow-node">{escape(row["from"])}</span><span class="ct-exp-arrow">{middle}</span>
          <span class="ct-exp-flow-node">{escape(row["to"])}</span><b>{count}<small>{'批' if family=='real' else '条'}</small></b>
          <span class="ct-exp-flow-detail">{detail}</span></div>''')
    if family=="real":
        false,missed = routes
        focus = ('真实异常均被检出' if not missed["count"] else f'仍有 {missed["count"]} 批真实异常未检出')
        subtitle = "误报与漏检分别统计，分母见各行"
        footer = f'<div class="ct-exp-flow-insight">{focus}<small>正常批次误报 {false["count"]} 批 · 异常批次漏检 {missed["count"]} 批</small></div>'
    else:
        subtitle = f'只看错判的 {total} 条记录'
        if routes:
            worst = routes[0]
            footer = f'<div class="ct-exp-flow-insight">重点复核：{worst["count"]} 条{escape(worst["from"])}被判断为{escape(worst["to"])}<small>占本组错判 {worst["count"]/total:.0%}，不是全体样本的占比</small></div>'
        else:
            footer = '<div class="ct-exp-flow-insight clear">本测试集中未出现错判</div>'
    more = routes[len(visible):]
    details = ''
    if more:
        chips = ''.join(f'<span>{escape(r["from"])} → {escape(r["to"])} <b>{r["count"]}</b></span>' for r in more)
        details = f'<details class="ct-exp-more"><summary>其他误判 {sum(r["count"] for r in more)} 条</summary><div>{chips}</div></details>'
    return f'<section class="ct-exp-card ct-exp-errors"><h4>误判去向</h4><p class="ct-exp-note">{subtitle}</p>{head}{"".join(lanes)}{footer}{details}</section>'


def real_matrix(current):
    return {"index":["正常","异常"],"columns":["正常","异常"],
            "values":[[int(current["true_normals"]),int(current["false_alarms"])],
                      [int(current["missed_anomalies"]),int(current["true_anomalies"])]]}


def show_evaluation(family, catalog, selected, report_view):
    real = family=="real"
    current = next(row for row in catalog["metrics"] if row["model"]==selected["name"])
    st.html("<style>"+(Path(__file__).parent/"assets/experiments.css").read_text(encoding="utf-8")+"</style>")
    with st.container(border=True,key=f"ct_evaluation_{family}"):
        st.subheader("模型测试结果")
        st.caption("固定留出测试 · 与本次检测分开" + (" · D2：442批拟合 / 110批正常验证 / 604批测试" if real else " · 模拟电气：800条训练 / 200条验证 / 200条测试"))
        st.html(f'<div class="ct-exp-current">当前模型 <strong>{escape(DISPLAY.get(selected["name"],selected["name"]))}</strong><span>{"真实制造过程" if real else "模拟电气数据"}</span></div>')
        if real:
            normal = int(current["true_normals"]+current["false_alarms"])
            abnormal = int(current["true_anomalies"]+current["missed_anomalies"])
            cards = ring_card("正常批次识别",int(current["true_normals"]),int(current["false_alarms"]),normal,
                              str(int(current["false_alarms"]))+" 批","正常误报","正确识别","误报","正常批次是否被报为异常")
            cards += ring_card("异常批次检出",int(current["true_anomalies"]),int(current["missed_anomalies"]),abnormal,
                              str(int(current["missed_anomalies"]))+" 批","异常漏检","成功检出","漏检","真实异常是否被找出")
            st.html('<div class="ct-exp-results">'+cards+gauge_card(current)+'</div>')
            compare_col, errors_col = st.columns([1.25,1],gap="medium")
        else:
            result_col, compare_col = st.columns([1,1.45],gap="medium")
            with result_col:
                correct,total = int(current["correct"]),int(current["records"])
                st.html(ring_card("本模型识别结果",correct,total-correct,total,f'{current["accuracy"]:.1%}',
                    "识别正确率","答对","错判",score=float(current["macro_f1"])))
        with compare_col:
            with st.container(border=True,key=f"ct_exp_comparison_{family}"):
                st.markdown("#### 四模型识别效能对比" if real else "#### 四模型对比")
                st.altair_chart(comparison_plot(family,catalog["metrics"],selected["name"]),width="stretch",theme=None)
                if real:
                    st.caption("综合 F1 越高越好；需同时关注误报与漏检。")
                else:
                    best = max(int(row["correct"]) for row in catalog["metrics"])
                    leaders = "、".join(DISPLAY.get(row["model"],row["model"]) for row in catalog["metrics"] if int(row["correct"])==best)
                    gap = best-int(current["correct"])
                    st.caption(f'{leaders}{"均" if "、" in leaders else ""}答对 {best} 条。'+(f'当前模型少答对 {gap} 条。' if gap else '当前模型已达到本组最高正确数量。'))
        if real:
            with errors_col:
                st.html(error_flow(family,current,selected))
        else:
            recall_col, errors_col = st.columns([1.2,1],gap="medium")
            with recall_col:
                with st.container(border=True,key="ct_exp_recall"):
                    st.markdown("#### 哪些类别容易漏掉？")
                    st.altair_chart(recall_plot(catalog,selected["name"]),width="stretch",theme=None)
                    st.caption("各类召回率：实际属于这一类的样本有多少被找出。按类别比较，并非时间变化。")
            with errors_col:
                st.html(error_flow(family,current,selected))
        with st.expander("完整分类矩阵与识别依据"):
            st.html(matrix_table(real_matrix(current) if real else selected["matrix"]))
            st.caption("行是真实类别，列是模型预测；对角线为正确数量。")
            if not real:
                importance_view(selected)
        with st.expander("完整实验数值与版本"):
            st.dataframe(pd.DataFrame(catalog["metrics"]),hide_index=True,width="stretch")
            st.caption("当前模型版本："+selected["version"])
            if real:
                st.caption("扩展比较使用过已查看的官方测试集，不作为全新盲测。不同模型的异常分数不可直接比较。")
            else:
                st.caption("默认模型依据验证集宏平均F1选择；模拟成绩不代表真实产线性能。")
                st.dataframe(pd.DataFrame(catalog["validation"]),hide_index=True,width="stretch")
        if not real:
            with st.expander("逐类精确率、召回率与原始报告"):
                report_view(selected)
