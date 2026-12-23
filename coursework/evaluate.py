"""第三题逐日回放、消融实验与区组重抽样。若有前两题结果，同时绘制对应图表。"""

import pickle
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import solution

OUT = Path(__file__).resolve().parent / "results"
OPTIONS = {
    "yesterday_only": {"filtering": False},
    "interpolated": {"interpolate": True},
    "constant": {"strength": 0.65},
    "ungated": {"strength": 0.85},
    "no_history": {"prior": False, "temp": False},
    "no_transition": {"prior": False},
    "no_temperature_gap": {"temp": False},
    "no_texture": {"texture": False},
    "no_shape": {"shape": False},
}
FIT_OPTIONS = {
    "grid": {"continuous": False},
    "ols": {"robust": False},
    "single_slope": {"state_slopes": False},
    "no_temp_state": {"temp_state": False},
    "mean_target": {"share": 0.0},
}
METHODS = ["naive", "ridge", "hard", "local", *FIT_OPTIONS, *OPTIONS, "full"]


def check(df):
    assert df.shape[0] == 105120 and not df.isna().any().any()
    for _, site in df.groupby("site"):
        assert site.time.tolist() == list(
            pd.date_range("2025-01-01", periods=35040, freq="15min")
        )
        assert site.capacity_mw.nunique() == 1


def check_interface(df):
    """以公开数据模拟教师文件格式，只检查接口，不将这些预测用于计分。"""
    cases = {}
    for site, sample in df.groupby("site"):
        for i in range(12):
            block = sample.iloc[i * 768 : (i + 1) * 768]
            cases[f"{site}{i:02}"] = (block.iloc[:-96], block.iloc[-96:, :5])
    with TemporaryDirectory() as folder:
        path = Path(folder)
        for j, name in enumerate(["history", "forecast"]):
            data = [pair[j].assign(case_id=cid) for cid, pair in cases.items()]
            shuffled = pd.concat(data).sample(frac=1, random_state=42+j)
            shuffled.to_csv(path / f"{name}.csv", index=False)
        output = path / "predictions.csv"
        subprocess.run(
            [sys.executable, "run.py", path, output], cwd=OUT.parent, check=True
        )
        saved = pd.read_csv(output, parse_dates=["time"])
    assert len(saved) == 36 * 96
    models = solution.fit(df)
    snapshot = pickle.dumps(models)
    rng = np.random.default_rng(2025)
    for cid, (history, forecast) in reversed(cases.items()):
        rows = saved[saved.case_id == cid]
        pred = solution.predict(models, history, forecast)
        assert np.array_equal(rows.time.to_numpy(), shuffled[shuffled.case_id == cid].time.to_numpy())
        rows = rows.sort_values("time")
        assert np.array_equal(rows.time.to_numpy(), forecast.time.to_numpy())
        np.testing.assert_allclose(rows.prediction_mw, pred, rtol=0, atol=1e-10)
        assert np.isfinite(pred).all() and (pred >= 0).all()
        assert (pred <= forecast.capacity_mw.to_numpy()).all()
        ih, jf = np.arange(len(history)), np.arange(len(forecast))
        ph, pf = rng.permutation(ih), rng.permutation(jf)
        for hi, fi in [(ph, jf), (ih, pf), (ph, pf), (ih[::-1], jf[::-1])]:
            h, f = history.iloc[hi].copy(), forecast.iloc[fi].copy()
            h.index, f.index = np.zeros(len(h), int), np.zeros(len(f), int)
            h0, f0 = h.copy(), f.copy()
            np.testing.assert_allclose(solution.predict(models, h, f), pred[fi], atol=1e-12, rtol=0)
            assert h.equals(h0) and f.equals(f0)
        zero = solution.predict(models, history, forecast.assign(nwp_ghi=0.0))
        assert zero.shape == (96,) and np.all(zero == 0)
    assert pickle.dumps(models) == snapshot
    assert pickle.dumps(solution.fit(df.sample(frac=1, random_state=7))) == snapshot
    note = "36 cases x 96 passed. Times, bounds, shuffled file, four permutations, duplicate indices, zero irradiation, training shuffle and immutable model verified."
    (OUT / "interface.txt").write_text(note, encoding="utf-8")
    print(note)


def diagnostics(train):
    """导出报告的训练期统计，验证样本不参与转移概率估计。"""
    models, library, _, _ = solution.fit(train)
    records = []
    for site, sample in train.groupby("site"):
        sample = sample.sort_values("time")
        center = models[site][4]
        ref = solution._geometry(solution._days(sample, "nwp_ghi"), center)
        z = solution._membership(
            solution._days(sample, "lmd_ghi"),
            ref,
            solution._days(sample, "lmd_temp"),
        )
        assert (z >= 0).all() and np.allclose(z.sum(axis=1), 1)
        counts = z[:-1].T @ z[1:]
        prob, _ = solution._transition(z)
        assert np.allclose(prob.sum(axis=1), 1)
        for i in range(3):
            records.append([site, i, counts[i].sum(), *prob[i], models[site][2][i]])
    columns = ["site", "from", "effective_count", "low", "middle", "high", "shape_coef"]
    pd.DataFrame(records, columns=columns).to_csv(OUT / "transition.csv", index=False)
    low = library[library[:, 0] < 0.35]
    level = pd.Series(low[:, -1], name="level")
    summary = level.groupby(low[:, 1] > 0.12).agg(["size", "median"])
    summary.to_csv(OUT / "texture.csv", index_label="roughness_above_0.12")


def replay(df):
    records, traces, examples = [], [], []
    for end in (53, 93, 173, 253, 333):
        train = df[df.time.dt.dayofyear <= end]
        models = solution.fit(train)
        hard = solution._fit(train, soft=False, pooled=False)
        local_models = solution._fit(train, pooled=False)
        variants = {k: solution._fit(train, **kw) for k, kw in FIT_OPTIONS.items()}
        public = end == 333
        days = range(333, 365) if public else range(end, 93 if end == 53 else end + 80)
        for site, sample in df.groupby("site"):
            # 与原始 solution.py 的无截距岭回归保持一致。
            local = train[train.site == site]
            x = local.nwp_ghi.to_numpy() / 1000
            y = (local.power_mw / local.capacity_mw).to_numpy()
            coef = (x @ y) / (x @ x + 1.0)
            for j in days:
                history = sample.iloc[(j - 7) * 96 : j * 96]
                target = sample.iloc[j * 96 : (j + 1) * 96]
                forecast = target.iloc[:, :5]
                assert list(forecast.columns) == [
                    "site",
                    "time",
                    "capacity_mw",
                    "nwp_ghi",
                    "nwp_temp",
                ]
                assert (
                    len(history) == 672
                    and history.time.iloc[-1] < forecast.time.iloc[0]
                )
                assert forecast.time.iloc[0].dayofyear > end
                cap = forecast.capacity_mw.to_numpy()
                pred = {
                    "naive": history.power_mw.to_numpy()[-96:],
                    "ridge": np.clip(coef * forecast.nwp_ghi.to_numpy() / 1000, 0, 1)
                    * cap,
                    "full": solution.predict(models, history, forecast),
                    "hard": solution.predict(hard, history, forecast),
                    "local": solution.predict(local_models, history, forecast),
                }
                for name, variant in variants.items():
                    pred[name] = solution.predict(variant, history, forecast)
                for name, flags in OPTIONS.items():
                    pred[name] = solution._estimate(models, history, forecast, **flags)
                details = {}
                probe = solution._estimate(models, history, forecast, details=details)
                np.testing.assert_array_equal(pred["full"], probe)
                assert 0.10 - 1e-12 <= details["exponent"] <= 0.85 + 1e-12
                truth = target.power_mw.to_numpy()
                loss = {}
                for name, values in pred.items():
                    assert values.shape == (96,) and np.isfinite(values).all()
                    loss[name] = 100 * np.mean(np.abs(values - truth) / cap)
                assert ((pred["full"] >= 0) & (pred["full"] <= cap)).all()
                # 事后标记状态切换，仅用于分层统计。
                pair = sample.iloc[(j - 1) * 96 : (j + 1) * 96]
                ref = solution._geometry(solution._days(pair, "nwp_ghi"), models[0][site][4])
                k = solution._level(solution._days(pair, "lmd_ghi"), ref)
                prev, now = np.digitize(k, solution.EDGES)
                records.append(
                    dict(
                        site=site,
                        date=target.time.iloc[0],
                        train_days=end,
                        block_end=(j - end) % 8 == 7,
                        change=prev != now,
                        jump=abs(int(prev)-int(now)),
                        yesterday=k[0],
                        today=k[1],
                        **details,
                        **loss,
                    )
                )
                if 53 < end < 333 and prev != now:
                    examples.append(
                        target.assign(
                            **{
                                k: pred[k]
                                for k in ["no_transition", "constant", "ungated", "full"]
                            }
                        )
                    )
                if public and (j - end) % 8 == 7:
                    traces.append(target.assign(**pred))
    daily = pd.DataFrame(records)
    # 展示自适应指数相对相同特征、固定上限指数改善和退步最大的两个切换日。
    switched = daily[daily.change & daily.train_days.isin([93, 173, 253])]
    impact = (switched.ungated - switched.full).to_numpy()
    pd.concat([examples[impact.argmax()], examples[impact.argmin()]]).to_csv(
        OUT / "examples.csv", index=False
    )
    daily.to_csv(OUT / "daily.csv", index=False)
    pd.concat(traces).to_csv(OUT / "december.csv", index=False)
    return daily


def summarize(daily):
    dev = daily[daily.train_days.isin([93, 173, 253])]
    tail = daily[daily.train_days == 333]
    pub = tail[tail.block_end]
    assert len(dev) == 720 and len(pub) == 12 and len(tail) == 96
    assert not daily.duplicated(["site", "date"]).any()
    tables = {}
    for label, data in [
        ("early", daily[daily.train_days == 53]),
        ("tail", tail),
        ("daily", dev),
        ("eight", dev[dev.block_end]),
        ("default", pub),
        ("additional", tail[~tail.block_end]),
    ]:
        tables[label] = data
        for site, group in data.groupby("site"):
            tables[f"{label}_{site}"] = group
    for key, group in dev.groupby("train_days"):
        tables[str(key)] = group
    for key, group in dev.groupby("change"):
        tables["switch" if key else "stable"] = group
    for jump, group in dev.groupby("jump"):
        tables[f"jump_{jump}"] = group
    for label, data in [("early", tables["early"]), ("tail", tail)]:
        for key, group in data.groupby("change"):
            tables[label + ("_switch" if key else "_stable")] = group
    scores = pd.DataFrame(
        {k: dict(n=len(v), **v[METHODS].mean()) for k, v in tables.items()}
    ).T
    print(scores.round(4).to_string())
    scores.to_csv(OUT / "summary.csv")

    # 以互不重叠的预测日期切分，检查不同季节的切换日是否同向变化。
    switches = daily[daily.change].groupby("train_days")
    check = switches[["no_transition", "constant", "ungated", "full"]].mean()
    check["n"] = switches.size()
    check["gain"] = check.ungated - check.full
    check.to_csv(OUT / "by_period.csv")

    # 以固定指数对照 0.65 为界，统计事前降权和事后实测跨档的对应关系。
    # 分组只用于解释结果，实际预测始终使用连续指数。
    signal = dev.groupby((dev.exponent < 0.65).rename("below_065")).agg(
        n=("change", "size"),
        switches=("change", "sum"),
        switch_rate=("change", "mean"),
        fixed_085=("ungated", "mean"),
        adaptive=("full", "mean"),
    )
    signal.to_csv(OUT / "signal.csv")

    # 在同一折中每隔八日抽取一天，依次移动起点，检查结果对取样日期的依赖。
    phase = dev.groupby(["site", "train_days"]).cumcount() % 8 + 1
    by_phase = dev.groupby(phase.rename("position"))[METHODS].mean()
    assert phase.value_counts().eq(90).all()
    np.testing.assert_allclose(by_phase.loc[8], scores.loc["eight", METHODS])
    by_phase.to_csv(OUT / "offsets.csv")

    # 同一日期三站整体保留，在每折内有放回抽取 10 个连续八日区组。
    rng = np.random.default_rng(2025)
    blocks = (
        dev.groupby("date")[METHODS].mean().to_numpy().reshape(3, 10, 8, -1).mean(2)
    )
    draw = rng.integers(0, 10, size=(5000, 3, 10))
    means = blocks[np.arange(3)[None, :, None], draw].mean((1, 2))
    delta = means - means[:, [-1]]
    intervals = pd.DataFrame(
        np.percentile(delta, [2.5, 97.5], axis=0).T,
        columns=["low", "high"],
        index=METHODS,
    )
    print(intervals.round(4))
    intervals.to_csv(OUT / "intervals.csv")

    # 分组后区组内有效日数不同，分别累计差值和样本数，保留相同的抽样下标。
    rows = []
    for label, subset in [
        ("stable", ~dev.change),
        ("switch", dev.change),
        ("daily", dev.change | ~dev.change),
    ]:

        def total(values):
            block = values.groupby(dev.date).sum().to_numpy().reshape(3, 10, 8).sum(2)
            return block[np.arange(3)[None, :, None], draw].sum((1, 2))

        counts = total(subset)
        for method in ("no_transition", "constant", "ungated", "no_history"):
            diff = (dev[method] - dev.full).where(subset, 0)
            lo, hi = np.percentile(total(diff) / counts, [2.5, 97.5])
            rows.append([label, method, subset.sum(), diff[subset].mean(), lo, hi])
    grouped = pd.DataFrame(
        rows, columns=["group", "method", "n", "gain", "low", "high"]
    )
    grouped.to_csv(OUT / "change.csv", index=False)


def plot():
    plt.rcParams.update(
        {
            "font.family": ["Microsoft YaHei", "DejaVu Sans"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.unicode_minus": False,
            "font.size": 9,
            "axes.edgecolor": "#000000",
            "axes.linewidth": 0.7,
        }
    )
    dec = pd.read_csv(OUT / "examples.csv", parse_dates=["time"])
    styles = [
        ("-", 1.6, None),
        ("--", 1.0, "o"),
        ("-.", 1.1, "^"),
        (":", 1.4, "s"),
    ]

    def curves(ax, table, fields, labels, unit, clock="ds"):
        times = table[clock]
        for col, label, (line, width, mark) in zip(fields, labels, styles):
            ax.plot(
                times,
                table[col],
                line,
                lw=width,
                color="black",
                label=label,
                marker=mark,
                markevery=6,
                markersize=3.6,
                markerfacecolor="white",
                markeredgewidth=0.75,
            )
        ax.legend(
            ncol=len(fields),
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.23),
            handlelength=2.8,
            fontsize=8.5,
        )
        ax.set_ylabel(unit)

        ax.set_xlim(times.min(), times.max())
        ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 3)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.tick_params(length=3)

    def save(fig, name):
        fig.savefig(OUT / (name + ".png"), dpi=360, facecolor="white")
        plt.close(fig)

    if (OUT / "windows.csv").is_file():
        data = pd.read_csv(OUT / "windows.csv", parse_dates=["ds", "origin"])
        loss = (data.AutoRidge - data.y).abs().groupby(data.origin).mean()
        common = data[data.origin == (loss - loss.median()).abs().idxmin()]
        worst = data[data.origin == loss.idxmax()]
        fig, ax = plt.subplots(figsize=(6.65, 2.36), layout="constrained")
        curves(
            ax,
            common,
            ["y", "SeasonalNaive", "AutoRidge"],
            ["实测功率", "SeasonalNaive", "AutoRidge"],
            "功率（原始单位）",
        )
        save(fig, "comparison")

        # 使用项目固定种子抽取的五个窗口，从原始逐点结果重绘黑白附图。
        selection = OUT / "pvod" / "plotted_test_windows.csv"
        if selection.exists():
            origins = pd.read_csv(selection, parse_dates=["origin"]).origin
            fig, axes = plt.subplots(
                len(origins),
                1,
                figsize=(7, 2.15 * len(origins)),
                layout="constrained",
                squeeze=False,
            )
            for ax, origin in zip(axes[:, 0], origins):
                window = data[data.origin == origin]
                assert len(window) == 96
                curves(
                    ax,
                    window,
                    ["y", "SeasonalNaive", "AutoRidge"],
                    ["实测功率", "SeasonalNaive", "AutoRidge"],
                    origin.strftime("%m-%d") + " 窗口功率",
                )
            save(fig, "pvod/test_windows")

        fig, axes = plt.subplots(2, 1, figsize=(6.65, 4.1), layout="constrained")
        curves(
            axes[0],
            worst,
            ["y", "SeasonalNaive", "AutoRidge", "NwpRidge"],
            ["实测功率", "SeasonalNaive", "AutoRidge", "NwpRidge"],
            "功率（原始单位）",
        )
        curves(
            axes[1],
            worst,
            ["lmd_totalirrad", "previous", "nwp_globalirrad"],
            ["当日实测", "前日实测", "当日预报"],
            "总辐照度（原始单位）",
        )
        save(fig, "error")
    fig, axes = plt.subplots(2, 1, figsize=(6.65, 4.35), layout="constrained")
    for i, ax in enumerate(axes):
        sub = dec.iloc[i * 96 : (i + 1) * 96]
        title = sub.site.iloc[0] + " 站 " + sub.time.iloc[0].strftime("%m-%d")
        curves(
            ax,
            sub,
            ["power_mw", "ungated", "full"],
            ["实测功率", "固定指数 0.85", "自适应指数"],
            title + "（MW）",
            "time",
        )
    save(fig, "cases")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    data = pd.read_csv(OUT.parent / "train.csv", parse_dates=["time"])
    check(data)
    check_interface(data)
    diagnostics(data[data.time.dt.dayofyear <= 253])
    summarize(replay(data))
    plot()
