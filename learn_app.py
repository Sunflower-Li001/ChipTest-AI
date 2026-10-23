"""ChipTest-AI 看板入口。"""
from pathlib import Path
import os
import runpy
import streamlit as st

st.set_page_config(page_title="ChipTest-AI · 检测与诊断",page_icon="◈",layout="wide",initial_sidebar_state="auto")
if os.environ.get("CHIPTEST_LOCAL_MODE") == "1":
    # 本地开发的间接导入页面可能被缓存；刷新时读取当前源文件。
    import importlib
    for module in ("chiptest_ui", "chiptest_experiments", "chiptest_pages", "dashboard_overview", "chiptest_dashboard", "chiptest_vision_batch", "chiptest_vision_page", "chiptest_replay", "chiptest_simulation", "chiptest_quality", "chiptest_d1", "chiptest_project", "chiptest_process_review", "chiptest_loop"):
        importlib.reload(importlib.import_module(module))
from chiptest_ui import style
style()
st.html("<style>"+(Path(__file__).parent/"assets/sidebar_help.css").read_text(encoding="utf-8")+"</style>")


def overview():
    from chiptest_dashboard import main
    main()


def real_page():
    task = st.selectbox("制造数据任务", ["过程异常 · ST-AWFD D2", "独立过程研究 · ST-AWFD D1", "真实质量研究 · SECOM", "真实刻蚀研究 · BOSCH"], key="manufacturing_task")
    if task == "真实刻蚀研究 · BOSCH":
        from chiptest_bosch import main
        main()
    elif task == "真实质量研究 · SECOM":
        from chiptest_quality import main
        main()
    elif task == "独立过程研究 · ST-AWFD D1":
        from chiptest_d1 import main
        main()
    else:
        from chiptest_pages import main
        main("real")


def fault_page():
    from chiptest_pages import main
    main("fault")


def vision_page():
    from chiptest_vision_page import main
    main()


def replay_page():
    from chiptest_replay import main
    main()


def simulation_page():
    from chiptest_simulation import main
    main()


def loop_page():
    from chiptest_loop import main
    main()


def teaching_page():
    import chiptest_api_client as api
    demo=getattr(api,"_teaching_preview",None)
    if demo is not None:
        demo()
    else:
        runpy.run_path(str(Path(__file__).parent / "chiptest_teaching.py"),run_name="__main__")


def project_page():
    from chiptest_project import main
    main()


real_link=st.Page(real_page,title="制造数据分析",icon=":material/hub:",url_path="real_data")
fault_link=st.Page(fault_page,title="模拟故障诊断",icon=":material/memory:",url_path="fault_diagnosis")
vision_link=st.Page(vision_page,title="视觉缺陷检测",icon=":material/image_search:",url_path="vision")
replay_link=st.Page(replay_page,title="生产过程回放",icon=":material/play_circle:",url_path="replay")
simulation_link=st.Page(simulation_page,title="仿真调优实验室",icon=":material/tune:",url_path="simulation")
loop_link=st.Page(loop_page,title="工艺闭环驾驶舱",icon=":material/cycle:",url_path="closed_loop")
overview_link=st.Page(overview,title="总览看板",icon=":material/dashboard:",default=True)
project_link=st.Page(project_page,title="作品说明",icon=":material/description:",url_path="project")
teaching_link=st.Page(teaching_page,title="教学电压",icon=":material/school:",url_path="teaching")
st.session_state["_ct_page_links"]={"real":real_link,"fault":fault_link,"vision":vision_link,"replay":replay_link,"simulation":simulation_link,"loop":loop_link}
# 注册隐藏页面，保留旧URL与功能；侧栏只显示业务导航。
navigation=st.navigation([overview_link,real_link,fault_link,vision_link,loop_link,replay_link,simulation_link,project_link,teaching_link],position="hidden")

@st.dialog("著作权与第三方声明")
def copyright_info():
    st.write("© 2026 ChipTest-AI")
    st.write("本作品包含项目程序、界面设计与实验展示。公开数据、预训练权重和开源组件的权利归各原权利人，按各自许可使用。")
    st.caption("公开数据不作为本项目原创数据，详细来源与许可见作品说明。")
    st.page_link(project_link,label="查看作品说明与数据署名",icon=":material/description:")

with st.sidebar:
    with st.container(key="ct_brand_row"):
        st.html('<div class="ct-brand"><div class="ct-brand-line"><span class="ct-brand-mark">◈</span><strong>ChipTest-AI</strong></div></div>')
        with st.container(key="ct_brand_aux"):
            left,right=st.columns([.78,.22],gap="small",vertical_alignment="center")
            with left:
                st.html('<div class="ct-brand-subtitle">芯片测试与智能诊断</div>')
            with right:
                with st.popover("?",help="作品与帮助"):
                    st.page_link(project_link,label="作品说明",icon=":material/description:")
                    st.page_link(teaching_link,label="教学电压",icon=":material/school:")
                    if st.button("著作权",icon=":material/copyright:",key="ct_copyright"):
                        copyright_info()
    with st.container(key="ct_business_nav"):
        st.caption("检测分析")
        for link in [overview_link,real_link,vision_link,fault_link]:
            st.page_link(link)
        st.caption("过程与仿真")
        for link in [loop_link,replay_link,simulation_link]:
            st.page_link(link)
navigation.run()
