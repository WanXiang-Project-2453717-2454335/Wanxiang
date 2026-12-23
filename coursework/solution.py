"""次日光伏预测。日尺度估计透射水平，日内保留预报偏离日照模板的部分。"""

import numpy as np

SLOTS = 96
# 日照长度以 15 min 为单位。参考峰值为归一化尺度，非装机上限。
TIME = np.arange(SLOTS)
PHASE = 2 * np.pi * TIME / SLOTS
HARMONICS = np.column_stack((np.ones(SLOTS), np.sin(PHASE), np.cos(PHASE)))
PROJECT = np.linalg.pinv(HARMONICS)
EDGES = [0.40, 0.78]


def _days(frame, name):
    return frame[name].to_numpy(dtype=float).reshape(-1, SLOTS)


def _geometry(g):
    """按正辐照区间构造日照模板，避免日出日落时逐点求比值。"""
    light = g > 0
    width = light.sum(axis=1)
    center = (light.argmax(axis=1) + 95 - light[:, ::-1].argmax(axis=1)) / 2
    angle = np.pi * (TIME - center[:, None]) / np.maximum(width[:, None], 1)
    shape = np.maximum(np.cos(angle), 0) ** 1.2 * light
    peak = 750 + 18 * (width - 48)
    return shape * np.maximum(peak, 100)[:, None]


def _level(g, ref):
    return g.sum(axis=1) / np.maximum(ref.sum(axis=1), 1)


def _features(frame, ref):
    g = _days(frame, "nwp_ghi")
    t = _days(frame, "nwp_temp")
    k = _level(g, ref)
    # 二阶差分压低缓慢的温度日周期。辐照扰动按参考峰值归一。
    rough = np.diff(t, n=2, axis=1).std(axis=1)
    dev = g - k[:, None] * ref
    variability = np.diff(dev, axis=1).std(axis=1) / np.maximum(ref.max(axis=1), 1)
    # 去掉日均温和 24 小时谐波后，一阶差分保留比二阶差分更慢的起伏。
    residual = t - (t @ PROJECT.T) @ HARMONICS.T
    fluctuation = np.diff(residual, axis=1).std(axis=1)
    return np.column_stack((k, rough, variability, fluctuation))


def _membership(obs, ref, *, soft=True):
    """从实测日照水平和波动估计低、混合、高三种状态的隶属度。"""
    level = _level(obs, ref)
    if not soft:
        return np.eye(3)[np.digitize(level, EDGES)]
    # 分界线两侧各留 0.07 的过渡区，跨界时权重连续变化。
    ramps = np.clip(0.5 + (level[:, None] - EDGES) / 0.14, 0, 1)
    low, high = ramps.T
    z = np.column_stack((1 - low, low - high, high))
    fluct = np.diff(obs - level[:, None] * ref, axis=1).std(axis=1)
    fluct /= np.maximum(ref.max(axis=1), 1)
    # 同一辐照总量可由完全不同的曲线产生。剧烈波动时提高混合态权重。
    mix = np.clip((fluct - 0.03) / 0.02, 0, 1)
    z *= 1 - mix[:, None]
    z[:, 1] += mix
    return z


def _transition(z):
    counts = z[:-1].T @ z[1:] + 1.0
    return counts / counts.sum(axis=1, keepdims=True), counts.sum(axis=0) / counts.sum()


def _design(g, t):
    x = g.ravel() / 1000
    return np.column_stack((x, x * t.ravel(), x * x))


def _fit(train, *, soft=True, pooled=True):
    """场站内估计转换系数和转移频率，三站共同构造无量纲相似日库。"""
    sites, library, states = {}, [], []
    for site, df in train.groupby("site"):
        df = df.sort_values("time")
        g = _days(df, "nwp_ghi")
        lmd = _days(df, "lmd_ghi")
        ref = _geometry(g)
        level = _level(lmd, ref)
        x = _design(lmd, _days(df, "lmd_temp"))
        y = (df.power_mw / df.capacity_mw).to_numpy()
        coef = np.linalg.lstsq(x, y, rcond=None)[0]
        # 从两条曲线中分别扣除日总量，再估计预报扰动的保留比例。
        dev = g - _level(g, ref)[:, None] * ref
        obs = lmd - level[:, None] * ref
        slope = np.sum(dev * obs) / max(np.sum(dev**2), 1)
        z = _membership(lmd, ref, soft=soft)
        states.append(z[7:])
        trans, local = _transition(z)
        sites[site] = (coef, trans, np.clip(slope, 0, 1), local)
        # 当前日温度相对过去七天的偏差，弱化跨季节的基温差。
        daily = _days(df, "lmd_temp").mean(axis=1)
        past = np.lib.stride_tricks.sliding_window_view(daily, 7)[:-1].mean(axis=1)
        anomaly = _days(df, "nwp_temp")[7:].mean(axis=1) - past
        library.append(np.column_stack((_features(df, ref)[7:], anomaly, level[7:])))
    # 权重依赖查询日，按实测日水平的排序只依赖训练集，拟合时完成一次。
    lib = np.vstack(library)
    order = np.argsort(lib[:, -1])
    membership = np.vstack(states)[order]
    common = membership.mean(axis=0)
    ratios = {}
    for site, (coef, trans, slope, local) in sites.items():
        base = common if pooled else local
        ratios[site] = (coef, trans / np.maximum(base, 1e-12), slope)
    return ratios, lib[order], membership, soft


def fit(train):
    """每轮评测只拟合一次，仅使用传入的训练段。"""
    return _fit(train)


def _estimate(
    models,
    history,
    forecast,
    *,
    prior=True,
    texture=True,
    shape=True,
    temp=True,
    strength=None,
    details=None,
):
    sites, lib, membership, soft = models
    if not history["time"].is_monotonic_increasing:
        history = history.sort_values("time")
    forecast_order = None
    if not forecast["time"].is_monotonic_increasing:
        forecast_order = np.argsort(forecast["time"].to_numpy(), kind="mergesort")
        forecast = forecast.iloc[forecast_order]
    coef, ratio, slope = sites[forecast.site.iloc[0]]
    g = _days(forecast, "nwp_ghi")
    ref = _geometry(g)
    point = _features(forecast, ref)[0]
    scales = (0.06, 0.035, 0.0045, 0.02)
    dist = (lib[:, :4] - point) / scales
    if not texture:
        dist[:, 1:] = 0
    energy = np.sum(dist**2, axis=1)
    if temp:
        anomaly = forecast.nwp_temp.mean() - history.lmd_temp.mean()
        energy += ((lib[:, 4] - anomaly) / 10.0) ** 2
    weights = np.exp(-0.5 * (energy - energy.min()))
    if prior:
        yesterday = history.iloc[-SLOTS:]
        ref_old = _geometry(_days(yesterday, "nwp_ghi"))
        z = _membership(_days(yesterday, "lmd_ghi"), ref_old, soft=soft)[0]
        # 先用相似日估计天气构成，再决定昨日状态对预测的影响。
        if strength is None:
            composition = (weights @ membership) / weights.sum()
            conflict = np.clip(1.0 - composition @ z, 0.0, 1.0)
            risk = composition[1] * conflict
            strength = 0.85 - 0.75 * risk
            if details is not None:
                details.update(
                    mixed=composition[1], conflict=conflict, exponent=strength
                )
        relative = membership @ (z @ ratio)
        weights *= relative**strength

    # 加权中位数最小化相似日绝对偏差。
    cdf = np.cumsum(weights)
    median = lib[np.searchsorted(cdf, cdf[-1] / 2), -1]
    if details is not None:
        details["level"] = median
    estimate = median * ref
    if shape:
        estimate += slope * (g - point[0] * ref)
    x = _design(np.maximum(estimate, 0), _days(forecast, "nwp_temp"))
    pred = np.clip(x @ coef, 0, 1) * forecast.capacity_mw.to_numpy()
    if forecast_order is not None:
        restored = np.empty_like(pred)
        restored[forecast_order] = pred
        return restored
    return pred


def predict(models, history, forecast):
    """按预报行序一次返回 96 点功率（MW），所有样本共用同一规则。"""
    return _estimate(models, history, forecast)
