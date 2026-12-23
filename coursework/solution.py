"""次日光伏预测。连续日照模板、七日软状态滤波、相似日加权中位数及功率恢复。"""

import numpy as np

SLOTS = 96
TIME = np.arange(SLOTS, dtype=float)
PHASE = 2 * np.pi * TIME / SLOTS
HARMONICS = np.column_stack((np.ones(SLOTS), np.sin(PHASE), np.cos(PHASE)))
PROJECT = np.linalg.pinv(HARMONICS)
EDGES = [0.40, 0.78]
POWER_EXP = 1.16
L1_SHARE = 0.35


def _days(frame, name):
    return frame[name].to_numpy(dtype=float).reshape(-1, SLOTS)


def _solar_center(g):
    totals = g.sum(axis=1)
    top = totals > np.percentile(totals, 70)
    if not top.any() or (totals[top] <= 0).all():
        return 48.0
    return float(((g[top] * TIME).sum(axis=1) / np.maximum(totals[top], 1e-6)).mean())


def _geometry(g, center):
    """按连续太阳正午与首末亚格点外推日长构造晴空参考模板。"""
    light = g > 0
    n = len(g)
    if center is None:  # 仅供离散日照模板对照实验使用
        width = light.sum(axis=1)
        c = ((light.argmax(axis=1) + 95 - light[:, ::-1].argmax(axis=1)) / 2)[:, None]
        phase = np.pi * (TIME - c) / np.maximum(width[:, None], 1)
        peak = np.maximum(750 + 18 * (width - 48), 100)
        return np.maximum(np.cos(phase), 0) ** 1.2 * light * peak[:, None]
    c = center
    first = light.argmax(axis=1)
    last = 95 - light[:, ::-1].argmax(axis=1)
    idx = np.arange(n)
    gf0, gf1 = g[idx, first], g[idx, np.minimum(first + 1, 95)]
    gl0, gl1 = g[idx, last], g[idx, np.maximum(last - 1, 0)]
    ext_l = np.clip(gf0 / np.maximum(gf1 - gf0, 1e-3), 0.0, 1.0)
    ext_r = np.clip(gl0 / np.maximum(gl1 - gl0, 1e-3), 0.0, 1.0)
    width = np.where(light.any(axis=1), (last - first) + ext_l + ext_r, 0.0)
    angle = np.pi * (TIME - c) / np.maximum(width[:, None], 1.0)
    shape = (np.maximum(np.cos(angle), 0.0) ** POWER_EXP) * light
    peak = 750.0 + 18.0 * (width - 48.0)
    return shape * np.maximum(peak, 100.0)[:, None]


def _level(g, ref):
    return g.sum(axis=1) / np.maximum(ref.sum(axis=1), 1.0)


def _l1_level(obs, ref):
    """日内透过率的加权插值分位数，仅用于构造训练目标。"""
    out = np.zeros(len(obs))
    for d in range(len(obs)):
        r = ref[d]
        mask = r > 1.0
        if not mask.any():
            continue
        ratios = obs[d, mask] / r[mask]
        w = r[mask]
        order = np.argsort(ratios)
        cdf = np.cumsum(w[order])
        probs = (cdf - 0.5 * w[order]) / cdf[-1]
        out[d] = float(np.interp(0.5, probs, ratios[order]))
    return out


def _features(frame, ref):
    g = _days(frame, "nwp_ghi")
    t = _days(frame, "nwp_temp")
    k = _level(g, ref)
    rough = np.diff(t, n=2, axis=1).std(axis=1)
    dev = g - k[:, None] * ref
    variability = np.diff(dev, axis=1).std(axis=1) / np.maximum(ref.max(axis=1), 1.0)
    residual = t - (t @ PROJECT.T) @ HARMONICS.T
    fluctuation = np.diff(residual, axis=1).std(axis=1)
    return np.column_stack((k, rough, variability, fluctuation))


def _membership(obs, ref, lt=None, *, soft=True):
    """联合实测日照水平、辐照起伏与实测温度短时波动估计三态隶属度。"""
    level = _level(obs, ref)
    if not soft:
        return np.eye(3)[np.digitize(level, EDGES)]
    ramps = np.clip(0.5 + (level[:, None] - EDGES) / 0.14, 0.0, 1.0)
    low, high = ramps.T
    z = np.column_stack((1.0 - low, low - high, high))
    fluct = np.diff(obs - level[:, None] * ref, axis=1).std(axis=1)
    fluct /= np.maximum(ref.max(axis=1), 1.0)
    mix = np.clip((fluct - 0.03) / 0.02, 0.0, 1.0)
    if lt is not None:
        d2_lt = np.diff(lt, n=2, axis=1).std(axis=1)
        mix = np.maximum(mix, np.clip((d2_lt - 0.58) / 0.12, 0.0, 1.0))
    z *= 1.0 - mix[:, None]
    z[:, 1] += mix
    return z


def _transition(z):
    counts = z[:-1].T @ z[1:] + 1.0
    return counts / counts.sum(axis=1, keepdims=True), counts.sum(axis=0) / counts.sum()


def _design(g, t):
    x = g.ravel() / 1000.0
    return np.column_stack((x, x * t.ravel(), x * x))


def _irls_l1(x, y, iters=12):
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    for _ in range(iters):
        r = np.maximum(np.abs(y - x @ coef), 1e-4)
        w = 1.0 / np.sqrt(r)
        coef = np.linalg.lstsq(x * w[:, None], y * w, rcond=None)[0]
    return coef


def _fit(train, *, soft=True, pooled=True, continuous=True, robust=True,
         state_slopes=True, temp_state=True, share=L1_SHARE):
    """分站估计连续太阳相位、L1 功率系数、转移矩阵与分状态起伏系数，三站共建相似日库。"""
    sites, library, states = {}, [], []
    for site, df in train.groupby("site"):
        df = df.sort_values("time")
        g = _days(df, "nwp_ghi")
        lmd = _days(df, "lmd_ghi")
        lt = _days(df, "lmd_temp")
        center = _solar_center(g) if continuous else None
        ref = _geometry(g, center)
        level_sum = _level(lmd, ref)
        target_level = (1.0 - share) * level_sum + share * _l1_level(lmd, ref)
        x = _design(lmd, lt)
        y = (df.power_mw / df.capacity_mw).to_numpy()
        day_mask = lmd.ravel() > 0
        if robust:
            coef = _irls_l1(x[day_mask], y[day_mask])
        else:
            coef = np.linalg.lstsq(x[day_mask], y[day_mask], rcond=None)[0]
        dev = g - _level(g, ref)[:, None] * ref
        obs = lmd - level_sum[:, None] * ref
        z = _membership(lmd, ref, lt if temp_state else None, soft=soft)
        slopes = np.zeros(3)
        for st in range(3):
            w = z[:, st][:, None] if state_slopes else 1.0
            slopes[st] = np.clip(np.sum(w * dev * obs) / max(np.sum(w * dev**2), 1.0), 0.0, 1.0)
        states.append(z[7:])
        trans, local = _transition(z)
        sites[site] = (coef, trans, slopes, local, center)
        daily = lt.mean(axis=1)
        past = np.lib.stride_tricks.sliding_window_view(daily, 7)[:-1].mean(axis=1)
        anomaly = _days(df, "nwp_temp")[7:].mean(axis=1) - past
        library.append(np.column_stack((_features(df, ref)[7:], anomaly, target_level[7:])))
    lib = np.vstack(library)
    order = np.argsort(lib[:, -1])
    membership = np.vstack(states)[order]
    common = membership.mean(axis=0)
    ratios = {}
    for site, (coef, trans, slopes, local, center) in sites.items():
        base = common if pooled else local
        ratios[site] = (coef, trans / np.maximum(base, 1e-12), slopes, trans, center, temp_state)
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
    filtering=True,
    interpolate=False,
    details=None,
):
    sites, lib, membership, soft = models
    # 按时间构造日曲线和递推状态，再用位置逆置换恢复调用者的行序。
    if not history["time"].is_monotonic_increasing:
        history = history.sort_values("time", kind="stable")
    order = None
    if not forecast["time"].is_monotonic_increasing:
        order = np.argsort(forecast["time"].to_numpy(), kind="stable")
        forecast = forecast.iloc[order]
    coef, ratio, slopes, trans, center, temp_state = sites[forecast.site.iloc[0]]
    g = _days(forecast, "nwp_ghi")
    ref = _geometry(g, center)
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
        hg = _days(history, "nwp_ghi")
        hlmd = _days(history, "lmd_ghi")
        hlt = _days(history, "lmd_temp")
        href = _geometry(hg, center)
        zs = _membership(hlmd, href, hlt if temp_state else None, soft=soft)
        if soft and filtering:
            post = zs[0].copy()
            for idx_t in range(1, len(zs)):
                post = (post @ trans) * (zs[idx_t] + 0.02)
                post /= post.sum()
            z = post
        else:
            z = zs[-1]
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

    post_comp = (weights @ membership) / weights.sum()
    slope = float(post_comp @ slopes)
    cdf = np.cumsum(weights)
    if interpolate:  # 对照实验，原连续插值方案
        probs = (cdf - 0.5 * weights) / cdf[-1]
        median = float(np.interp(0.5, probs, lib[:, -1]))
    else:
        # lib 已按有效水平排序。首次达到总权重一半的值最小化加权绝对偏差。
        median = float(lib[np.searchsorted(cdf, cdf[-1] / 2), -1])
    if details is not None:
        details["level"] = median
    estimate = median * ref
    if shape:
        estimate += slope * (g - point[0] * ref)
    x = _design(np.maximum(estimate, 0.0), _days(forecast, "nwp_temp"))
    pred = np.clip(x @ coef, 0.0, 1.0) * forecast.capacity_mw.to_numpy()
    if order is not None:
        restored = np.empty_like(pred)
        restored[order] = pred
        return restored
    return pred


def predict(models, history, forecast):
    """按预报行序一次返回 96 点功率，所有样本共用同一规则。"""
    return _estimate(models, history, forecast)
