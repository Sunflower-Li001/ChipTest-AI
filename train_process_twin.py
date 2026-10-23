"""生成三工序有字段/单位的模拟DOE数据，按批隔离训练三份质量预测模型。"""
import hashlib
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error,r2_score

from process_twin import PROFILES,STAGES,VERSION,feature_names,plant

PROJECT=Path(__file__).resolve().parent
OUT=PROJECT/"results/process_twin_v1"
DATA=PROJECT/"data/process_twin_v1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if (OUT/"experiment.json").exists():
        raise ValueError("已完成实验不覆盖，请使用新的版本目录。")
    OUT.mkdir(parents=True,exist_ok=True)
    DATA.mkdir(parents=True,exist_ok=True)
    reports=[]
    for index,stage in enumerate(STAGES):
        rng=np.random.default_rng(20261015+index)
        profile=PROFILES[stage]
        rows=[]
        for batch in range(120):
            drift=rng.uniform(-15,15)
            for sample in range(24):
                controls={item["key"]:float(rng.uniform(item["low"],item["high"])) for item in profile["controls"]}
                incoming=float(rng.uniform(-20,20)) if index else 0.0
                measured_drift=float(np.clip(drift+rng.normal(0,.12),-15,15))
                value=plant(stage,controls,drift,incoming,rng.normal())
                rows.append({"batch_id":f"{stage}_{batch:03d}","sample_id":sample,
                    "split":"train" if batch<80 else "validation" if batch<100 else "test",
                    **controls,"drift_index":measured_drift,"incoming_error_nm":incoming,"response_nm":value,"data_source":"synthetic"})
        frame=pd.DataFrame(rows)
        path=DATA/f"{stage}.csv"
        frame.to_csv(path,index=False)
        train=frame[frame["split"]=="train"]
        model=ExtraTreesRegressor(n_estimators=192,min_samples_leaf=2,random_state=42,n_jobs=1)
        columns=feature_names(stage)
        model.fit(train[columns],train["response_nm"])
        metrics={}
        for part in ["validation","test"]:
            selected=frame[frame["split"]==part]
            predicted=model.predict(selected[columns])
            metrics[part]={"count":len(selected),"mae_nm":float(mean_absolute_error(selected["response_nm"],predicted)),
                "r2":float(r2_score(selected["response_nm"],predicted)),
                "mean_baseline_mae_nm":float(mean_absolute_error(selected["response_nm"],np.full(len(selected),train["response_nm"].mean())))}
            selected.assign(prediction_nm=predicted).to_csv(OUT/f"{stage}_{part}_predictions.csv",index=False)
        model_path=OUT/f"{stage}.joblib"
        joblib.dump({"model":model,"columns":columns,"stage":stage,"version":VERSION,"data_source":"synthetic",
            "profile":profile,"dataset_sha256":digest(path)},model_path)
        reports.append({"stage":stage,"name":profile["name"]+"质量预测","algorithm":"ExtraTreesRegressor",
            "model_sha256":digest(model_path),"dataset_sha256":digest(path),"train_count":len(train),**metrics})
        print(stage,json.dumps(metrics),flush=True)
    report={"version":VERSION,"identity":"synthetic","seed":20261015,"samples_per_stage":2880,
        "split_batches":{"train":80,"validation":20,"test":20},"samples_per_batch":24,
        "protocol":"固定超参，不用测试集选择配置；批次不跨分区；机台反馈另取新噪声。数据来自同一假设模型，未证明真实工艺。",
        "models":reports,"plant_source_sha256":digest(PROJECT/"process_twin.py"),"training_script_sha256":digest(Path(__file__)),
        "python":platform.python_version(),"numpy":np.__version__}
    (OUT/"experiment.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print("three stage predictive models trained",flush=True)


if __name__=="__main__":
    main()
