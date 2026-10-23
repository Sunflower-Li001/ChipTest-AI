"""复制用户下载的当前实验资产；验证来源哈希，不覆盖不同内容，不反序列化模型。"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from check_assets import PROJECT, inspect

REAL_RUN = "st_awfd_compare4_20261011_103620_467091"
FAULT_RUN = "fault_compare4_20261011_105726_582718"
SIM_RUN = "fault_sim_20261009_121416_683121"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def import_assets(source, project=PROJECT):
    source = source.resolve()
    project = project.resolve()
    real = json.loads((source / REAL_RUN / "experiment_info.json").read_text(encoding="utf-8"))
    fault = json.loads((source / FAULT_RUN / "experiment_info.json").read_text(encoding="utf-8"))
    if real["status"] != "completed" or fault["status"] != "completed" or fault["data_source"] != "synthetic":
        raise ValueError("实验状态或模拟数据身份不一致。")
    if digest(source / "D2_full.csv") != real["source_sha256"]:
        raise ValueError("D2 数据与实验记录哈希不一致。")
    for split, expected in fault["source_sha256"].items():
        if digest(source / SIM_RUN / f"fault_sim_{split}.csv") != expected:
            raise ValueError("模拟数据哈希不一致：" + split)
    pairs = [(source / "fault_train.csv", project / "fault_train.csv"),
             (source / "D2_full.csv", project / "data/st_awfd/D2_full.csv")]
    for folder in (REAL_RUN, FAULT_RUN, SIM_RUN):
        for path in sorted((source / folder).rglob("*")):
            if path.is_file():
                pairs.append((path, project / "results" / folder / path.relative_to(source / folder)))
    hashes = {}
    for origin, target in pairs:
        if origin.is_symlink() or not origin.resolve().is_relative_to(source):
            raise ValueError("拒绝下载目录外的源文件。")
        if target.is_symlink() or not target.resolve().is_relative_to(project):
            raise ValueError("拒绝开发目录外的目标文件。")
        if not origin.is_file() or origin.stat().st_size == 0:
            raise ValueError("资产缺失或为空：" + str(origin))
        value = digest(origin)
        if target.exists() and (not target.is_file() or digest(target) != value):
            raise ValueError("目标内容不同，停止覆盖：" + str(target))
        hashes[target.relative_to(project).as_posix()] = value
    # 先核对所有目标，再复制；原下载文件始终保留。
    for origin, target in pairs:
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(origin, target)
        if digest(target) != hashes[target.relative_to(project).as_posix()]:
            raise ValueError("复制后哈希不一致：" + str(target))
    missing = inspect(project)
    if missing:
        raise ValueError("复制后仍缺资产：" + ", ".join(missing))
    return {"asset_files": hashes, "verified_dataset_sha256": {
        "D2_full.csv": real["source_sha256"], **fault["source_sha256"]}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    report = import_assets(args.source)
    print(json.dumps(report, ensure_ascii=False, indent=2))
