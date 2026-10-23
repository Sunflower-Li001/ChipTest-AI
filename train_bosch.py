"""真实BOSCH过程软测量；只使用可直接匹配的九点终测，整批时间隔离。"""
import hashlib,json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from netCDF4 import Dataset
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,r2_score

PROJECT=Path(__file__).resolve().parent
SOURCE=PROJECT/'data/process_sources/bosch_17122442'
OUT=PROJECT/'results/bosch_v1'
DATA=PROJECT/'data/bosch_v1'
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    if (OUT/'experiment.json').exists():
        raise ValueError('不覆盖已归档实验。')
    OUT.mkdir(parents=True,exist_ok=True)
    DATA.mkdir(parents=True,exist_ok=True)
    measurements=pd.read_csv(SOURCE/'Si_Oxide_etch_9_points.csv')
    rejected=measurements[measurements.experiment_key.isna()].copy()
    rejected.to_csv(DATA/'unidentified_measurements.csv',index=False)
    valid=measurements[measurements.experiment_key.notna()]
    assert valid.groupby('experiment_key').size().eq(9).all()
    assert np.isfinite(valid.si_etch).all()
    target=valid.groupby('experiment_key').agg(si_depth_um=('si_etch','median'),lot=('lot_number','first'),points=('si_etch','size'))
    features=[]
    traces=[]
    with Dataset(SOURCE/'Dictionary_process.nc') as dictionary,Dataset(SOURCE/'Process_data.nc') as source:
        decoder=np.asarray(dictionary['data'][:])
        for name,group in source.groups.items():
            wafer=name.removeprefix('Day_').replace('_Wafer_','_')
            date=wafer[:10].replace('_','-')
            key=date+wafer[10:]
            values=decoder[np.asarray(group['data'][:])].astype(float)
            columns=list(group['feature'][:])
            row={'experiment_key':key,'date':date,'process_rows':len(values),'matched_nine_points':key in target.index}
            for col,array in zip(columns,values.T):
                short=col.removeprefix('Stat3_Etch_MV_')
                for label,value in [('mean',np.mean(array)),('std',np.std(array)),('p10',np.percentile(array,10)),('p90',np.percentile(array,90))]:
                    row[short+'__'+label]=float(value)
            features.append(row)
            traces.append({'experiment_key':key,'process_rows':len(values),'channels':len(columns),'matched':key in target.index})
    all_features=pd.DataFrame(features)
    all_features.to_csv(DATA/'process_features_all.csv',index=False)
    paired=all_features.merge(target,on='experiment_key',validate='one_to_one')
    paired['split']=np.where(paired.lot<=5,'train',np.where(paired.lot==6,'validation','test'))
    paired.to_csv(DATA/'paired_wafers.csv',index=False)
    columns=[c for c in paired if '__' in c]
    train=paired[paired.split=='train']
    validation=paired[paired.split=='validation']
    test=paired[paired.split=='test']
    models={
        'Ridge':make_pipeline(SimpleImputer(strategy='median'),VarianceThreshold(),StandardScaler(),Ridge(alpha=10)),
        'RandomForest':make_pipeline(SimpleImputer(strategy='median'),VarianceThreshold(),RandomForestRegressor(n_estimators=256,min_samples_leaf=3,random_state=42,n_jobs=1))}
    reports=[]
    for name,model in models.items():
        model.fit(train[columns],train.si_depth_um)
        parts={}
        for label,selected in [('validation',validation),('test',test)]:
            predicted=model.predict(selected[columns])
            parts[label]={'count':len(selected),'mae_um':float(mean_absolute_error(selected.si_depth_um,predicted)),
                'r2':float(r2_score(selected.si_depth_um,predicted)),
                'train_mean_baseline_mae_um':float(mean_absolute_error(selected.si_depth_um,np.full(len(selected),train.si_depth_um.mean())))}
            selected[['experiment_key','date','lot','points','si_depth_um']].assign(prediction_um=predicted,error_um=predicted-selected.si_depth_um).to_csv(OUT/f'{name}_{label}.csv',index=False)
        path=OUT/f'{name}.joblib'
        joblib.dump({'model':model,'columns':columns,'identity':'real_bosch_process','target':'median_nine_point_si_etch_um'},path)
        reports.append({'name':name,'model_sha256':sha(path),**parts})
    default=min(reports,key=lambda row:row['validation']['mae_um'])['name']
    report={'identity':'real_bosch_process','source':'https://zenodo.org/records/17122442','doi':'10.5281/zenodo.17122442','license':'CC BY 4.0',
        'process_wafers':len(all_features),'paired_wafers':len(paired),'channels':44,'feature_count':len(columns),
        'measurement_rows_used':len(valid),'unidentified_rows_quarantined':len(rejected),
        'splits':paired.split.value_counts().to_dict(),'lots_by_split':{part:sorted(map(int,selected.lot.unique())) for part,selected in paired.groupby('split')},
        'default':default,'models':reports,'features':columns,
        'target':'每片9点真实测量计算的Si刻蚀深度中位数，单位µm；不是9倍独立晶圆样本。',
        'protocol':'全部过程轨迹聚合后估计终测深度（软测量），不是开工前预测；不使用任何终测字段作为特征。前5批训练，第6批验证，第7/9批测试，其他过程无可直接匹配9点标签。固定超参，仅验证MAE选默认模型。',
        'units':'原始过程通道缺少明确单位元数据，保留设备数值和原名，不擅自给Pressure/GasNFlow标注Pa/sccm或指定气体；终测µm由官方Readme确认。',
        'scope':'真实刻蚀研究数据，不与ST-AWFD/SECOM/SEM或生成的三工序按晶圆配对；不能由观察相关性推出已验证调参因果关系。',
        'source_audit':'96条过程轨迹；9点文件末尾9行缺晶圆ID，隔离不推测归属。89点资料含IDW插值，未作为本模型训练标签。OES大文件未下载未训练。',
        'training_script_sha256':sha(Path(__file__)),'dataset_sha256':sha(DATA/'paired_wafers.csv'),
        'source_hashes':{p.name:sha(p) for p in SOURCE.iterdir() if p.is_file()}}
    (OUT/'experiment.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__': main()
