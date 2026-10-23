"""真实BOSCH九点深度软测量，独立保留集，不写原检测历史。"""
import hashlib,json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import chiptest_service as service

OUT=service.PROJECT/'results/bosch_v1'
DATA=service.PROJECT/'data/bosch_v1'
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def catalog():
    return json.loads((OUT/'experiment.json').read_text(encoding='utf-8'))

def detect(name):
    info=catalog()
    model=next((row for row in info['models'] if row['name']==name),None)
    if model is None: raise service.InputError('请选择当前BOSCH研究模型。')
    path=OUT/f'{name}.joblib'
    if sha(path)!=model['model_sha256'] or sha(DATA/'paired_wafers.csv')!=info['dataset_sha256']:
        raise service.ModelChanged('研究模型或数据已变化，请重新核验。')
    data=pd.read_csv(DATA/'paired_wafers.csv')
    selected=data[data.split=='test'].copy()
    bundle=joblib.load(path)
    predicted=bundle['model'].predict(selected[bundle['columns']])
    rows=selected[['experiment_key','date','lot','points','si_depth_um']].assign(prediction_um=predicted,error_um=predicted-selected.si_depth_um)
    return {'identity':info['identity'],'model':name,'count':len(rows),'mae_um':float(np.mean(np.abs(rows.error_um))),
        'records':rows.to_dict(orient='records'),'model_sha256':model['model_sha256'],'dataset_sha256':info['dataset_sha256']}

def trace(wafer):
    # netCDF/HDF5 handles are not shared across concurrent API worker threads.
    with service.LOCK:
        return _trace(wafer)

def _trace(wafer):
    from netCDF4 import Dataset
    import re
    if not re.fullmatch(r'2024-\d{2}-\d{2}_\d{2}',wafer): raise service.InputError('晶圆编号无效。')
    source=service.PROJECT/'data/process_sources/bosch_17122442'
    key='Day_'+wafer[:10].replace('-','_')+'_Wafer_'+wafer[-2:]
    names=['Pressure','Gas1Flow','SourceRFLoadPower','PlatenRFLoadPower','Heater1Temp']
    with Dataset(source/'Dictionary_process.nc') as dictionary,Dataset(source/'Process_data.nc') as data:
        if key not in data.groups: raise service.InputError('没有这片晶圆的过程轨迹。')
        group=data.groups[key]
        columns=list(group['feature'][:])
        values=np.asarray(dictionary['data'][:])[np.asarray(group['data'][:])].astype(float)
        times=np.asarray(group['times'][:],dtype=float)
        times=times-times[0]
        # Decimate only the displayed trace, never the training aggregates.
        indices=np.linspace(0,len(times)-1,min(500,len(times)),dtype=int)
        rows=[]
        for index in indices:
            for name in names:
                col='Stat3_Etch_MV_'+name
                rows.append({'elapsed_seconds':float(times[index]),'channel':name,'value':float(values[index,columns.index(col)])})
    return {'identity':'real_process_trace','wafer':wafer,'raw_rows':len(times),'shown_rows':len(indices),'records':rows,
        'units':'设备原数值；发布文件未提供各通道单位映射。时间轴按NetCDF时间戳计算。'}
