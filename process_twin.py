"""三工序虚拟机台及几何图像测量；全部系数为软件实验假设，非真实配方。"""
import base64
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

VERSION="three-stage-twin-v1"
STAGES=("lithography","etching","deposition")
PROFILES={
    "lithography":{"name":"光刻","output":"关键线宽","unit":"nm","target":100.0,"tolerance":5.0,"noise":0.35,"duration":30.0,
        "controls":[{"key":"dose","name":"曝光剂量","unit":"mJ/cm²","low":15.0,"high":25.0,"nominal":20.0},
                    {"key":"focus","name":"焦距偏移","unit":"nm","low":-100.0,"high":100.0,"nominal":0.0},
                    {"key":"bake","name":"烘烤温度","unit":"°C","low":95.0,"high":115.0,"nominal":105.0}],
        "formula":"CD=100−1.8(D−20)+0.0012F²+0.25(B−105)+0.8d+0.015(D−20)(B−105)"},
    "etching":{"name":"刻蚀","output":"刻蚀深度","unit":"nm","target":500.0,"tolerance":20.0,"noise":1.5,"duration":60.0,
        "controls":[{"key":"power","name":"射频功率","unit":"W","low":500.0,"high":700.0,"nominal":600.0},
                    {"key":"pressure","name":"腔体压力","unit":"Pa","low":5.0,"high":9.0,"nominal":7.0},
                    {"key":"time","name":"刻蚀时长","unit":"s","low":45.0,"high":75.0,"nominal":60.0}],
        "formula":"depth=500+7(t−60)+0.4(P−600)−6(p−7)+4d+0.3incoming+0.012(P−600)(p−7)"},
    "deposition":{"name":"沉积","output":"薄膜厚度","unit":"nm","target":100.0,"tolerance":3.0,"noise":0.25,"duration":60.0,
        "controls":[{"key":"temperature","name":"沉积温度","unit":"°C","low":300.0,"high":400.0,"nominal":350.0},
                    {"key":"flow","name":"气体流量","unit":"sccm","low":80.0,"high":120.0,"nominal":100.0},
                    {"key":"time","name":"沉积时长","unit":"s","low":50.0,"high":70.0,"nominal":60.0}],
        "formula":"film=100+0.9(t−60)+0.10(Q−100)+0.05(T−350)+0.5d+0.08incoming+0.001(Q−100)(T−350)"}
}


def nominal(stage):
    return {item["key"]:item["nominal"] for item in PROFILES[stage]["controls"]}


def feature_names(stage):
    return [item["key"] for item in PROFILES[stage]["controls"]]+["drift_index","incoming_error_nm"]


def feature_row(stage,controls,drift,incoming):
    return [controls[item["key"]] for item in PROFILES[stage]["controls"]]+[drift,incoming]


def plant(stage,controls,drift,incoming,noise):
    """只供虚拟执行器/数据生成使用；候选搜索不调用该函数。"""
    if stage=="lithography":
        dose,focus,bake=(controls[key] for key in ["dose","focus","bake"])
        mean=100-1.8*(dose-20)+.0012*focus**2+.25*(bake-105)+.8*drift+.015*(dose-20)*(bake-105)
    elif stage=="etching":
        power,pressure,time=(controls[key] for key in ["power","pressure","time"])
        mean=500+7*(time-60)+.4*(power-600)-6*(pressure-7)+4*drift+.3*incoming+.012*(power-600)*(pressure-7)
    else:
        temp,flow,time=(controls[key] for key in ["temperature","flow","time"])
        mean=100+.9*(time-60)+.1*(flow-100)+.05*(temp-350)+.5*drift+.08*incoming+.001*(flow-100)*(temp-350)
    return float(mean+PROFILES[stage]["noise"]*noise)


def geometry(stage,value,particle=False):
    """由虚拟机台实际输出渲染已知标定的几何图，再从像素测量，不冒充SEM。"""
    image=Image.new("L",(320,320),0)
    draw=ImageDraw.Draw(image)
    scale=5.0 if stage=="etching" else 1.0
    pixels=max(1,min(250,round(value/scale)))
    if stage=="lithography":
        left=(320-pixels)//2
        draw.rectangle((left,35,left+pixels-1,284),fill=255)
    elif stage=="etching":
        draw.rectangle((120,30,199,30+pixels-1),fill=255)
    else:
        draw.rectangle((35,100,284,100+pixels-1),fill=255)
    if particle:
        draw.ellipse((10,10,17,17),fill=255)
    labels,count=ndimage.label(np.asarray(image)>127)
    sizes=np.bincount(labels.ravel())
    sizes[0]=0
    main=int(np.argmax(sizes))
    ys,xs=np.where(labels==main)
    observed=(xs.max()-xs.min()+1 if stage=="lithography" else ys.max()-ys.min()+1)*scale
    return image,{"measured_nm":float(observed),"components":int(count),"extra_objects":max(0,int(count)-1),
        "pixel_size_nm":scale,"identity":"synthetic_geometry","method":"固定阈值连通域与包围盒像素测量；不是深度分割模型或真实SEM"}


def image_png(stage,value,particle=False):
    image,measurement=geometry(stage,value,particle)
    colored=Image.new("RGB",image.size,"#0b1524")
    foreground=Image.new("RGB",image.size,"#4ee1c4")
    colored.paste(foreground,mask=image)
    output=BytesIO()
    colored.save(output,format="PNG")
    return {"png":base64.b64encode(output.getvalue()).decode(),"measurement":measurement}
