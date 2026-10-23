"""只读检查完整本地项目所需文件；不加载模型、不启动接口、不写数据库。"""
import ast
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
CODE = ["learn_app.py", "learn_api.py", "chiptest_service.py", "chiptest_api_client.py",
        "chiptest_pages.py", "chiptest_ui.py", "chiptest_dashboard.py", "chiptest_teaching.py",
        "pages/real_data.py", "pages/fault_diagnosis.py", "chiptest_vision_page.py",
        "chiptest_vision_service.py", "vision_models.py", "vision_labels.py", "chiptest_vision_batch.py",
        "chiptest_replay.py", "chiptest_replay_service.py", "chiptest_simulation.py", "chiptest_simulation_service.py",
        "chiptest_quality.py", "chiptest_quality_service.py", "chiptest_annotations.py", "chiptest_d1.py", "chiptest_d1_service.py", "d1_features.py", "train_d1.py", "chiptest_project.py",
        "process_twin.py", "train_process_twin.py", "chiptest_loop.py", "chiptest_loop_service.py", "train_bosch.py", "chiptest_bosch.py", "chiptest_bosch_service.py", "prepare_process_sources.py"]


def required_files(project):
    tree = ast.parse((project / "chiptest_service.py").read_text(encoding="utf-8-sig"))
    constants = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ("REAL_RUN", "FAULT_RUN", "SIM_RUN", "NAMES"):
                    constants[target.id] = ast.literal_eval(node.value)
    required = [*CODE, "assets/cockpit.css", "assets/circuit-board.svg", "assets/wafer-blueprint.svg",
                ".streamlit/config.toml", "fault_train.csv", "data/st_awfd/D2_full.csv"]
    required.extend('results/process_twin_v1/'+name for name in ['experiment.json','lithography.joblib','etching.joblib','deposition.joblib'])
    required.extend('results/bosch_v1/'+name for name in ['experiment.json','Ridge.joblib','RandomForest.joblib'])
    required.extend('data/process_twin_v1/'+stage+'.csv' for stage in ['lithography','etching','deposition'])
    required.extend(['data/bosch_v1/paired_wafers.csv','data/process_sources/download_audit.json','data/process_sources/bosch_17122442/Process_data.nc','data/process_sources/bosch_17122442/Dictionary_process.nc'])
    for family, variable in [("real", "REAL_RUN"), ("fault", "FAULT_RUN")]:
        folder = Path("results") / constants[variable]
        required.append((folder / "metrics.csv").as_posix())
        for name in constants["NAMES"][family]:
            required.append((folder / (name + ".joblib")).as_posix())
            if family == "fault":
                required.extend((folder / (name + suffix)).as_posix()
                                for suffix in ("_classification_report.txt", "_confusion_matrix.csv"))
        if family == "fault":
            required.extend((folder / name).as_posix()
                            for name in ("experiment_info.json", "validation_metrics.csv"))
    for split in ("train", "validation", "test"):
        required.append((Path("results") / constants["SIM_RUN"] / ("fault_sim_" + split + ".csv")).as_posix())
    vision = Path("results/vision_carinthia_v1")
    if (project / vision / "experiment.json").is_file():
        required.extend((vision / name).as_posix() for name in ("experiment.json", "dataset_audit.json", "split.csv"))
        for model in ("ResNet18", "MobileNetV3Small"):
            required.extend((vision / model / name).as_posix() for name in ("model.pt", "metrics.json", "test_predictions.json"))
    quality = Path("results/secom_quality_v1")
    if (project / quality / "experiment.json").is_file():
        required.extend((quality / name).as_posix() for name in ("experiment.json", "protocol.json", "test.csv", "LogisticRegression.joblib", "RandomForest.joblib"))
        required.append("data/secom/source.json")
    if (project / "data/carinthia_s/mask_audit.json").is_file():
        required.extend(["data/carinthia_s/mask_audit.json", "data/carinthia_s/source_metadata.json"])
    if (project / "results/st_awfd_d1_v1/experiment.json").is_file():
        required.extend("results/st_awfd_d1_v1/" + name for name in ["protocol.json", "experiment.json", "test.csv", "quarantine.csv", "IsolationForest.joblib", "PCA.joblib"])
        required.extend(["data/st_awfd/source_evidence/D1/D1.csv", "data/st_awfd/source_evidence/LICENSE"])
    for name in required:
        if not (project / name).resolve().is_relative_to(project.resolve()):
            raise ValueError("代码配置引用了项目外文件：" + name)
    return required


def inspect(project):
    missing = []
    for name in required_files(project):
        path = project / name
        if not path.is_file() or path.stat().st_size == 0:
            missing.append(name)
    return missing


def main():
    try:
        missing = inspect(PROJECT)
    except (OSError, ValueError, KeyError, SyntaxError) as error:
        print("资产检查无法完成：", error)
        return 2
    if missing:
        print("当前是开发中的基础副本，尚不能作为完整项目运行。缺失或为空：")
        for name in missing:
            print(" -", name)
        print("不使用旧模型或示例模型填充缺口；不修改服务器。")
        return 2
    print("文件齐全。此检查不加载 joblib，不证明模型版本、评分和整套项目已验收；下一步执行真实后端联调。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
