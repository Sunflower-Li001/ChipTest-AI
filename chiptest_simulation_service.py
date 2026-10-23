"""人为设定的薄膜响应仿真：受约束搜索与配对重复实验，不连接真实设备。"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from chiptest_service import InputError, ModelChanged

CONTROL_FIELDS = ("time_adjust", "flow_adjust", "temperature_adjust")
SCENARIO_FIELDS = ("target_nm", "drift_nm", *CONTROL_FIELDS)
VERSION = "virtual-film-v1"
SOURCE_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
FORMULAS = {
    "厚度均值 μ (nm)": "100 + d + 0.8t + 0.35f + 0.2h + 0.015tf",
    "均匀性指标 U (无量纲)": "2 + 0.025f² + 0.018h² + 0.015t² - 0.02fh + 0.025|d|",
    "目标函数 J": "((μ - target)/2)² + 0.01(t² + f² + h²)",
    "约束与达标": "t,f,h ∈ [-10,10]；U ≤ 5；厚度达标带为 target ± 2 nm",
    "重复实验": "x = μ + Normal(0, 0.6²)；32 次 × 每次 256 个虚拟测量值；PCG64 种子 42..73；前后采用相同噪声",
}


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    target_nm: float = Field(100.0, ge=90, le=110)
    drift_nm: float = Field(8.0, ge=-15, le=15)
    time_adjust: float = Field(0.0, ge=-10, le=10)
    flow_adjust: float = Field(0.0, ge=-10, le=10)
    temperature_adjust: float = Field(0.0, ge=-10, le=10)
    expected_model_hash: str | None = None


class Verification(Scenario):
    proposal_id: str = Field(min_length=64, max_length=64)
    confirmed: bool = False


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def specification():
    return {"version": VERSION, "model_hash": SOURCE_HASH,
        "formulas": FORMULAS, "control_unit": "虚拟归一化调节量；不是秒、流量单位或摄氏度",
        "method": "41³ = 68921 个固定网格点的受约束枚举，另比较当前参数；步长 0.5",
        "scope": "所有响应系数、噪声、容差和边界均为人为设定的演示假设，未由真实工艺数据标定。"}


def response(t, f, h, drift):
    mean = 100 + drift + 0.8 * t + 0.35 * f + 0.2 * h + 0.015 * t * f
    uniformity = 2 + 0.025 * f ** 2 + 0.018 * h ** 2 + 0.015 * t ** 2 - 0.02 * f * h + 0.025 * abs(drift)
    return mean, uniformity


def describe(controls, scenario):
    t, f, h = (controls[key] for key in CONTROL_FIELDS)
    mean, uniformity = response(t, f, h, scenario.drift_nm)
    objective = ((mean - scenario.target_nm) / 2) ** 2 + 0.01 * (t ** 2 + f ** 2 + h ** 2)
    feasible = all(-10 <= value <= 10 for value in (t, f, h)) and uniformity <= 5
    return {"controls": controls, "thickness_nm": float(mean), "bias_nm": float(mean - scenario.target_nm),
        "uniformity_index": float(uniformity), "objective": float(objective),
        "constraints_met": bool(feasible), "target_met": bool(feasible and abs(mean - scenario.target_nm) <= 2)}


@lru_cache(maxsize=1)
def grid():
    values = np.linspace(-10, 10, 41)
    return np.array(np.meshgrid(values, values, values, indexing="ij")).reshape(3, -1)


def propose(scenario):
    spec = specification()
    if scenario.expected_model_hash and scenario.expected_model_hash != spec["model_hash"]:
        raise ModelChanged("仿真模型版本已变化，请刷新并重新生成候选。")
    inputs = scenario.model_dump(include=set(SCENARIO_FIELDS))
    baseline = describe({key: inputs[key] for key in CONTROL_FIELDS}, scenario)
    t, f, h = grid()
    mean, uniformity = response(t, f, h, scenario.drift_nm)
    objective = ((mean - scenario.target_nm) / 2) ** 2 + 0.01 * (t ** 2 + f ** 2 + h ** 2)
    feasible = uniformity <= 5
    index = int(np.argmin(np.where(feasible, objective, np.inf)))
    candidate = describe(dict(zip(CONTROL_FIELDS, map(float, grid()[:, index]))), scenario)
    retained = baseline["constraints_met"] and baseline["objective"] <= candidate["objective"]
    if retained:
        candidate = baseline
    proposal_id = digest({"scenario": inputs, "model_hash": spec["model_hash"], "candidate": candidate})
    return {"scenario": inputs, "model_hash": spec["model_hash"], "version": VERSION,
        "proposal_id": proposal_id, "baseline": baseline, "candidate": candidate,
        "grid_count": int(len(t)), "feasible_grid_count": int(feasible.sum()),
        "retained_baseline": bool(retained), "source": "simulation", "executed": False}


def verify(scenario):
    if scenario.confirmed is not True:
        raise InputError("请先确认只在仿真环境中应用候选参数。")
    proposal = propose(scenario)
    if proposal["proposal_id"] != scenario.proposal_id:
        raise ModelChanged("输入或候选版本已变化，请重新生成并确认。")
    runs = []
    traces = []
    for seed in range(42, 74):
        noise = np.random.Generator(np.random.PCG64(seed)).normal(0, 0.6, 256)
        pair = {}
        for name, values in [("before", proposal["baseline"]), ("after", proposal["candidate"])]:
            samples = values["thickness_nm"] + noise
            pair[name] = {"mae_nm": float(np.abs(samples - scenario.target_nm).mean()),
                "within_band_rate": float((np.abs(samples - scenario.target_nm) <= 2).mean()),
                "joint_pass_rate": float(((np.abs(samples - scenario.target_nm) <= 2) & values["constraints_met"]).mean())}
            if seed == 42:
                traces.extend({"index": index, "condition": name, "thickness_nm": float(value)}
                              for index, value in enumerate(samples[:128], 1))
        runs.append({"seed": seed, **pair})
    summary = {name: {key: float(np.mean([run[name][key] for run in runs]))
        for key in ("mae_nm", "within_band_rate", "joint_pass_rate")} for name in ("before", "after")}
    return {**proposal, "executed": True, "confirmed": True, "replicates": 32, "samples_per_run": 256,
        "seeds": list(range(42, 74)), "rng": "PCG64", "numpy_version": np.__version__,
        "summary": summary, "runs": runs, "trace": traces, "specification": specification()}
