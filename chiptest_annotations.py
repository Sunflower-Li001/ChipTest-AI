"""公开专家标注按需对照，与模型热图、模型预测严格分开。"""
import base64

import streamlit as st

from chiptest_api_client import ApiError, get_json


def show(identifier, prefix):
    with st.expander("专家标注对照 · 公开真值"):
        st.caption("Carinthia-S 为同一批原图补充专家标注，不是新增独立图像。粉色区域来自公开标注，不是模型预测；当前仍为分类模型，尚未训练分割模型。")
        if st.checkbox("显示该测试图的专家标注", key=prefix + "_annotation_" + identifier):
            try:
                data = get_json("/vision/annotation/" + identifier)
                left, right = st.columns(2)
                left.image(base64.b64decode(data["overlay_png"]), caption="原图叠加公开专家标注", width="stretch")
                right.image(base64.b64decode(data["mask_png"]), caption="公开专家掩膜 · 保留原始灰度", width="stretch")
                if data["has_intermediate_gray"]:
                    st.caption("原始掩膜含中间灰度，按原值显示，没有擅自二值化。")
                if data["mask_empty"]:
                    st.caption("本图的专家掩膜为空；不等于整片晶圆合格。")
                if data.get("class_mask_review"):
                    st.warning("原始类别 6 与非空掩膜需人工复核；按来源保留，不自动更改类别或标注。")
                st.markdown("[Carinthia-S 官方来源](https://zenodo.org/records/16895427) · Kofler、Hasić · CC BY 4.0")
                st.caption("标注仅用于辅助复核；未计算模型分割成绩，也不换算物理尺寸。上传图片不自动匹配公开真值。")
            except ApiError as error:
                st.warning(str(error))
