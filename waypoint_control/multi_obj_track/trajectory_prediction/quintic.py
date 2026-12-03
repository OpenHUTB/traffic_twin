"""五次多项式边界值问题的闭式解。

给定首尾两组位置、速度、加速度（共 6 个约束），唯一确定一个五次多项式：

    s(tau) = c0 + c1*tau + c2*tau^2 + c3*tau^3 + c4*tau^4 + c5*tau^5
    tau = (t - t0) / T,  T = t1 - t0

其中 c 是在归一化时间 tau 下的系数，速度为 ds/dt = (ds/dtau) / T。
整个求解是 O(1) 的闭式运算，适合在线逐事件调用。

符号约定（推导后与边界条件核对）：
    c0 = s0
    c1 = v0*T
    c2 = a0*T^2/2
    c3 =  10*ds - 6*v0*T - 4*v1*T - 1.5*a0*T^2 + 0.5*a1*T^2
    c4 = -15*ds + 8*v0*T + 7*v1*T + 1.5*a0*T^2 -     a1*T^2
    c5 =   6*ds - 3*v0*T - 3*v1*T - 0.5*a0*T^2 + 0.5*a1*T^2
    ds = s1 - s0
"""

from typing import Tuple

import numpy as np


def solve_quintic(
    s0: float,
    v0: float,
    a0: float,
    s1: float,
    v1: float,
    a1: float,
    T: float,
) -> np.ndarray:
    """求解满足首尾位置/速度/加速度的归一化时间五次多项式系数。"""
    if not np.isfinite(T) or T <= 0.0:
        raise ValueError("五次多项式的时间跨度 T 必须为正")

    ds = float(s1) - float(s0)
    T2 = T * T
    c0 = float(s0)
    c1 = float(v0) * T
    c2 = 0.5 * float(a0) * T2
    c3 = 10.0 * ds - 6.0 * v0 * T - 4.0 * v1 * T - 1.5 * a0 * T2 + 0.5 * a1 * T2
    c4 = -15.0 * ds + 8.0 * v0 * T + 7.0 * v1 * T + 1.5 * a0 * T2 - a1 * T2
    c5 = 6.0 * ds - 3.0 * v0 * T - 3.0 * v1 * T - 0.5 * a0 * T2 + 0.5 * a1 * T2
    return np.array([c0, c1, c2, c3, c4, c5], dtype=float)


def evaluate(coeffs: np.ndarray, tau) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """在归一化时间 tau 处求值。

    返回 (s, ds/dtau, d2s/dtau2)，均为与 tau 同形状的数组。
    """
    c = np.asarray(coeffs, dtype=float).reshape(-1)
    if c.size != 6:
        raise ValueError("系数必须是 6 维")

    tau_arr = np.asarray(tau, dtype=float)
    s = np.zeros_like(tau_arr, dtype=float)
    ds = np.zeros_like(tau_arr, dtype=float)
    dds = np.zeros_like(tau_arr, dtype=float)
    for i in range(5, -1, -1):
        s = s * tau_arr + c[i]
        if i >= 1:
            ds = ds * tau_arr + i * c[i]
        if i >= 2:
            dds = dds * tau_arr + i * (i - 1) * c[i]
    return s, ds, dds


