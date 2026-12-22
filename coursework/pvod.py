"""第一、二题。调用固定版本的万象示例，按原窗口增加预报辐照度回归。"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "065315cc5542dcdc6963332a47c5f21e691dbae8"
OUT = Path(__file__).resolve().parent / "results"
BASE = OUT / "pvod"
MODELS = ["SeasonalNaive", "AutoRidge", "WeightedEnsemble", "NwpRidge"]


def reproduce(repo):
    version = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True)
    if version.strip() != VERSION:
        raise ValueError(f"Please checkout {VERSION}")
    command = [
        sys.executable,
        "-X",
        "utf8",
        "examples/pvod_models_pipeline.py",
        "dataset/PVOD/station00.csv",
        "--models",
        *MODELS[:2],
        "--h",
        "96",
        "--step",
        "96",
        "--season-length",
        "96",
        "--num-samples",
        "3",
        "--top-k",
        "2",
        "--plot",
        "--output",
        str(BASE),
    ]
    env = dict(
        os.environ,
        PYTHONPATH=str(repo),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MPLBACKEND="Agg",
    )
    with (OUT / "route.log").open("w", encoding="utf-8") as log:
        subprocess.run(
            command, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
        )
    print((OUT / "route.log").read_text(encoding="utf-8"))


def add_forecast(station, frame, stage, prefix):
    # 固定单变量岭回归。每阶段只用该阶段起点之前的全部数据拟合一次。
    x = prefix.nwp_globalirrad.to_numpy() / 1000
    coef = (x @ prefix.y.to_numpy()) / (x @ x + 1)
    print(stage, "coefficient", coef)
    wide = frame.pivot(
        index=["origin", "lead", "ds", "y"], columns="model", values="y_pred"
    ).reset_index()
    weather = station.set_index("ds")[["lmd_totalirrad", "nwp_globalirrad"]]
    wide = wide.join(weather, on="ds")
    wide["NwpRidge"] = coef * wide.nwp_globalirrad / 1000
    wide["previous"] = wide.ds.sub(pd.Timedelta(days=1)).map(weather.lmd_totalirrad)
    assert wide.groupby("origin").size().eq(96).all() and not wide.isna().any().any()
    return wide


def compare(station):
    files = [pd.read_csv(BASE / f"validation_{name}.csv") for name in MODELS[:2]]
    val = pd.concat(files, ignore_index=True)
    test = pd.read_csv(BASE / "test_comparison_forecasts.csv")
    for frame in (val, test):
        for col in ("ds", "origin"):
            frame[col] = pd.to_datetime(frame[col])
    v = add_forecast(station, val, "validation", station[station.ds < val.ds.min()])
    t = add_forecast(station, test, "test", station[station.ds < test.ds.min()])
    assert np.allclose(
        t.SeasonalNaive, t.ds.sub(pd.Timedelta(days=1)).map(station.set_index("ds").y)
    )
    print("Validation MAE", (v.NwpRidge - v.y).abs().mean())

    # 按昨日与今日实测辐照曲线之间的距离做事后分层，阈值来自验证集。
    def change(x):
        return (x.lmd_totalirrad - x.previous).abs().groupby(x.origin).mean()

    threshold = change(v).median()
    print("threshold", threshold)
    t["change"] = t.origin.map(change(t))
    t["scene"] = np.where(t.change > threshold, "high", "low")
    rows = []

    # 替换成起点可用的辐照预报，检验分层结论对指标选择的敏感性。
    def expected_change(x):
        return (x.nwp_globalirrad - x.previous).abs().groupby(x.origin).mean()

    cutoff = expected_change(v).median()
    print("forecast threshold", cutoff)
    t["expected_change"] = t.origin.map(expected_change(t))
    t["forecast_scene"] = np.where(t.expected_change > cutoff, "nwp_high", "nwp_low")
    print(pd.crosstab(t.scene, t.forecast_scene) // 96)
    for scene, sub in [("all", t), *t.groupby("scene"), *t.groupby("forecast_scene")]:
        for method in MODELS:
            err = sub[method] - sub.y
            rows.append(
                [
                    scene,
                    sub.origin.nunique(),
                    method,
                    err.abs().mean(),
                    np.sqrt((err**2).mean()),
                    err.mean(),
                ]
            )
    scores = pd.DataFrame(
        rows, columns=["scene", "windows", "model", "mae", "rmse", "bias"]
    )
    print(scores.to_string(index=False))
    scores.to_csv(OUT / "scenes.csv", index=False)
    t.to_csv(OUT / "windows.csv", index=False)
    v.to_csv(OUT / "validation.csv", index=False)
    loss = t[MODELS].sub(t.y, axis=0).abs().groupby(t.origin).mean()
    print(loss.nlargest(3, "AutoRidge"))
    print(loss.iloc[(loss.AutoRidge - loss.AutoRidge.median()).abs().argmin()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("wanxiang", type=Path, help="Wanxiang 项目根目录")
    parser.add_argument("--reuse", action="store_true", help="复用第一题已有输出")
    args = parser.parse_args()
    root = args.wanxiang.resolve() / "packages/energy-expert"
    OUT.mkdir(exist_ok=True)
    if not args.reuse:
        reproduce(root)
    sys.path[:0] = [str(root), str(root / "examples")]
    from pvod_split_pipeline import load_station

    station = load_station(root / "dataset/PVOD/station00.csv")
    compare(station)
