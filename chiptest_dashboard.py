"""总览只展示规模、结果概况与最近完成的闭环摘要；明细保留在业务页。"""
from datetime import datetime
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo

import streamlit as st

from chiptest_api_client import ApiError, get_json
from chiptest_ui import overview_hero, section_heading
from dashboard_overview import FAMILIES, distribution, load_overview, model_inventory


def history_card(family, history):
    label, _, unit = FAMILIES[family]
    value = f"{history['total']:,}" if history is not None else "—"
    known = history is not None
    count = len(history["records"]) if known else 0
    parts = distribution(family, history).most_common() if count else []
    details = []
    for name, quantity in parts:
        color = "teal" if name == "正常" else "amber" if name in ("异常", "低压异常", "漏电异常", "时序异常") else "blue"
        details.append(f'<div class="ct-overview-count"><span><i class="{color}"></i>{escape(name)}</span><strong>{quantity:,}</strong></div>')
    note = f"最近 {count:,} 条保存记录的预测分布" if count else "尚无已保存结果" if known else "历史暂不可用，请稍后刷新"
    content = "".join(details) if parts else '<p class="ct-overview-empty-inline">完成检测并保存后，在这里汇总。</p>' if known else '<p class="ct-overview-empty-inline">请稍后刷新。</p>'
    st.html(f'<div class="ct-overview-history"><div class="ct-overview-card-label">{label}<span>{"真实数据" if family != "fault" else "模拟数据"}</span></div><div class="ct-overview-big">{value}<small>{unit}</small></div><div class="ct-overview-history-note">{note}</div><div class="ct-overview-counts">{content}</div></div>')


def loop_summary(runs):
    section_heading("工艺闭环摘要", "SIMULATION SUMMARY")
    if runs is None:
        st.info("闭环实验暂不可读取。")
    else:
        latest = next((row for row in runs if row["mode"] == "completed"), None)
        if latest is None:
            st.html('<div class="ct-overview-summary-empty">暂无已完成的闭环实验，完成后将在这里显示效果摘要。</div>')
        else:
            try:
                evidence = get_json(f"/loop/runs/{latest['id']}/evidence")
                summary, run = evidence["summary"], evidence["run"]
                if run["mode"] != "completed":
                    raise ValueError("仅显示已完成实验")
                pairs = []
                for branch, title, classname in [("closed", "闭环调整", ""), ("control", "不调整对照", "control")]:
                    row = summary[branch]
                    completed, passed = row["completed_wafers"], row["passed_wafers"]
                    pairs.append(f'<div class="ct-overview-pair {classname}"><span>{title}</span><strong>{passed}<small> / {completed}片达标</small></strong></div>')
                date = escape(str(run["updated_at"])[:10])
                st.html(f'<div class="ct-overview-summary"><div class="ct-overview-summary-label"><span>最近完成的模拟实验</span><strong>光刻 → 刻蚀 → 沉积</strong><small>{date} · 三工序共同达标，非实厂良率</small></div>{"".join(pairs)}</div>')
            except (ApiError, KeyError, TypeError, ValueError):
                st.info("闭环摘要暂不可读取，请稍后刷新。")
    st.page_link(st.session_state["_ct_page_links"]["loop"], label="进入工艺闭环查看详情", icon=":material/arrow_forward:")


def main():
    st.html("<style>" + (Path(__file__).parent / "assets/overview.css").read_text(encoding="utf-8") + "</style>")
    with st.container(key="ct_dashboard"):
        overview_hero()
        with st.spinner("读取概览…"):
            data = load_overview(get_json, ApiError)
        left, right = st.columns([5, 1], vertical_alignment="center")
        with left:
            st.caption("保存数据概览 · " + datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%m-%d %H:%M") + " 更新")
        with right:
            if st.button("刷新数据", icon=":material/refresh:", key="dashboard_refresh", width="stretch"):
                st.rerun()
        groups, total = model_inventory(data["catalogs"])
        cells = "".join(f'<div><span>{row["label"]}</span><strong>{row["count"] if row["count"] is not None else "—"}</strong><small>{escape(row["note"])}</small></div>' for row in groups)
        total_text = f"{total}份任务模型" if total is not None else "模型目录部分不可用"
        st.html(f'<div class="ct-overview-inventory"><div class="ct-overview-inventory-title"><strong>{total_text}</strong><span>按任务版本计数</span></div><div class="ct-overview-inventory-items">{cells}</div></div>')
        section_heading("已保存检测", "RECORDED RESULTS")
        for col, family in zip(st.columns(3, gap="medium"), FAMILIES):
            with col:
                history_card(family, data["histories"].get(family))
                st.page_link(st.session_state["_ct_page_links"][family], label={"real": "进入制造分析", "vision": "进入图像复核", "fault": "进入模拟诊断"}[family], icon=":material/arrow_forward:")
        st.caption("各类记录独立统计；分布为最近最多200条保存记录，不代表整体良率。")
        with st.container(border=True, key="ct_dashboard_loop"):
            loop_summary(data["runs"])
        if data["unavailable"]:
            st.info("部分数据暂未读到，对应位置显示“—”；已读到的结果照常显示。")
