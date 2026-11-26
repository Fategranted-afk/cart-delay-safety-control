#!/usr/bin/env python3
"""
================================================================================
STANDALONE LITERATURE ONCOLOGY & CONTROL BENCHMARK SUITE (PAPERS 1 & 2)
================================================================================
Deterministic Pure-Python Benchmark Suite Against Established Tumour-Immune &
CAR-T Literature Models for:
  - Paper 1 (Journal of Mathematical Biology — Autonomous, Table 11)
  - Paper 2 (Bulletin of Mathematical Biology — Controlled, Benchmark V8 & Table 11)

100% Standalone: runs in any brand-new Google Colab cell or local Python CLI
with ZERO local file imports.

Published Reference Models Simulated Explicitly:
  1. Kuznetsov et al. (1994) [Bull. Math. Biol. 56:295-321] — Bilinear mass-action ODE
  2. Kirschner & Panetta (1998) [J. Math. Biol. 37:235-252] — Controlled 3D tumour-effector-IL2 ODE
  3. de Pillis et al. (2005, 2006) [Cancer Res. 65:7950; J. Theor. Biol. 238:841] — Fractional-Hill ODE
  4. Owens & Bozic (2021) [Bull. Math. Biol. 83:42] — Ratio-dependent Hill CAR-T ODE
  5. Barros et al. (2021, CARTmath) [Cancers 13:2941] — Biphasic effector-memory CAR-T ODE
  6. Leon-Triana et al. (2021) / Bodzioch & Belmonte-Beitia (2025) [DCDS-B 2025] — Glioblastoma CAR-T ODE

CLI Modes:
  python3 colab_literature_oncology_benchmarks_master.py                # Tables + 10 tests + 6-panel figure
  python3 colab_literature_oncology_benchmarks_master.py --verify-only  # Tables + 10 tests only (no plotting)
================================================================================
"""

import base64
import json
import math
import pathlib
import sys
import unittest

_LOCAL_SCRATCH = pathlib.Path("/Users/nickzhu/.gemini/antigravity/brain/46656df6-9b71-485d-a773-de8186251403/scratch")


# ==============================================================================
# 1. EMBEDDED NOMINAL PARAMETER DICTIONARIES & AUTONOMOUS (4+k)D VECTOR FIELD
# ==============================================================================
P_NOM_JMB = {
    # Target & Fractional-Avidity Synapse Parameters
    "mu_t": 0.1510,       # Intrinsic logistic target proliferation rate [d^-1]
    "K": 5900.0,          # Solid-niche target carrying capacity [cells/RVE]
    "s": 0.3050,          # Steric target-to-effector avidity crowding ratio [-]
    "l": 1.2910,          # Cooperative immune-synapse Hill exponent [-]
    "eps": 1.0e-12,       # Microscopic single-synapse regularization floor [cells^l]
    # Endogenous Lymphocyte Compartment (I)
    "delta_I": 0.2700,    # Maximum per-target endogenous cytolytic rate [d^-1]
    "mu_i": 0.0050,       # Antigen-stimulated endogenous proliferation rate [d^-1]
    "alpha_i": 2.019e-7,  # Half-saturation clustering constant for I [d^-2]
    "d_i": 0.0200,        # Natural turnover rate of I [d^-1]
    "theta_I": 2.0e-5,    # Endogenous lymphocyte quadratic self-crowding [cell^-1 d^-1]
    # Regulatory / Stromal Support Compartment (R)
    "mu_r": 0.3200,       # Maximal stromal/regulatory expansion rate [d^-1]
    "alpha_r": 3.0e-7,    # Half-saturation clustering constant for R [d^-2]
    "d_r": 0.0200,        # Baseline turnover rate of R [d^-1]
    "K_R": 25000.0,       # Intrinsic homeostatic carrying capacity of R [cells/RVE]
    "beta": 2.0e-5,       # Asymmetric R <-> I cross-modulation coefficient [cell^-1 d^-1]
    # Engineered Effector Compartment (C) & Mitotic Cascade (A_1, ..., A_k)
    "delta_C": 0.2700,    # Maximum per-target engineered effector killing rate [d^-1]
    "rho": 6.0e-4,        # Bilinear effector stimulation & I,R clearance [cell^-1 d^-1]
    "omega": 3.0e-5,      # Target-induced effector exhaustion rate [cell^-1 d^-1]
    "d_c": 0.0293,        # Natural effector contraction/apoptosis rate [d^-1]
    "theta": 3.0e-4,      # Activation-induced fratricide / AICD rate [cell^-1 d^-1]
    "tau": 2.50,          # Mean mitotic division transit lag [d]
    "k_erlang": 2,        # Number of sequential Erlang mitotic stages [-]
    "d_a": 0.0000,        # Per-capita apoptosis rate during mitotic transit [d^-1]
}

P_NOM_PAPER2 = {
    # 100% synchronized with Paper I autonomous core (P_NOM_JMB)
    "mu_t": 0.1510,
    "K": 5900.0,
    "s": 0.3050,
    "l": 1.2910,
    "eps": 1.0e-12,
    "delta_I": 0.2700,
    "mu_i": 0.0050,
    "alpha_i": 2.019e-7,
    "d_i": 0.0200,
    "mu_r": 0.3200,
    "alpha_r": 3.0e-7,
    "d_r": 0.0200,
    "beta": 2.0e-5,
    "delta_C": 0.2700,
    "rho": 6.0e-4,
    "omega": 3.0e-5,
    "d_c": 0.0293,
    "theta": 3.0e-4,
    "K_R": 25000.0,
    "theta_I": 2.0e-5,
    "tau": 2.50,
    "k_erlang": 2,
    "d_a": 0.0000,
    # Illustrative Synthetic Constraint Benchmarks & Optimal Control Weights (Section 2-3)
    "C_safe": 1650.0,
    "u_max": 1200.0,
    "u_ref": 1000.0,
    "alpha_cbf": 0.80,
    "phi_delta": 1.0e-4,
    "q_T": 0.25,
    "q_C": 2.0,
    "r_A": 0.015,
    "r_B": 0.025,
    "q_Tf": 2.5,
}


def phi_I(T, I, p=P_NOM_JMB):
    l, eps = p["l"], p["eps"]
    Tl, Il = max(0.0, T) ** l, max(0.0, I) ** l
    return p["delta_I"] * Il / (p["s"] * Tl + Il + eps)


def phi_CAR(T, C, p=P_NOM_JMB):
    l, eps = p["l"], p["eps"]
    Tl, Cl = max(0.0, T) ** l, max(0.0, C) ** l
    return p["delta_C"] * Cl / (p["s"] * Tl + Cl + eps)


def phi_IT2(T, I, p=P_NOM_JMB):
    l, eps = p["l"], p["eps"]
    Il = max(0.0, I) ** l
    return (p["delta_I"] * Il / (max(0.0, T) + Il + eps)) ** 2


def phi_RT2(T, R, p=P_NOM_JMB):
    l, eps = p["l"], p["eps"]
    Rl = max(0.0, R) ** l
    return (p["delta_C"] * Rl / (max(0.0, T) + Rl + eps)) ** 2


def rhs_4d(t, x, p=P_NOM_JMB):
    """Autonomous instantaneous-recruitment 4D limit (tau -> 0+)."""
    T, I, R, C = max(0.0, x[0]), max(0.0, x[1]), max(0.0, x[2]), max(0.0, x[3])
    pI = phi_I(T, I, p)
    pC = phi_CAR(T, C, p)
    pIT2 = phi_IT2(T, I, p)
    pRT2 = phi_RT2(T, R, p)

    dT = p["mu_t"] * T * (1.0 - (T + I + R) / p["K"]) - (pI + pC) * T
    dI = (
        p["mu_i"] * (pIT2 / (pIT2 + p["alpha_i"])) * I
        - p["theta_I"] * I * I
        + p["beta"] * I * R
        - p["rho"] * I * C
        - p["d_i"] * I
    )
    inv_KR = 0.0 if math.isinf(p["K_R"]) else (p["mu_r"] / p["K_R"])
    dR = (
        p["mu_r"] * (pRT2 / (pRT2 + p["alpha_r"])) * R
        - inv_KR * R * R
        - p["beta"] * I * R
        - p["rho"] * C * R
        - p["d_r"] * R
    )
    dC = p["rho"] * (I + R) * C - p["omega"] * T * C - p["d_c"] * C - p["theta"] * C * C
    return [dT, dI, dR, dC]


def rhs_erlang(t, z, p=P_NOM_JMB, tau=None, k=None):
    """Autonomous compactified (4 + k)D Erlang-k cascade ODE (Eq. 2.2)."""
    tau_v = p["tau"] if tau is None else tau
    k_v = p["k_erlang"] if k is None else k
    T, I, R = max(0.0, z[0]), max(0.0, z[1]), max(0.0, z[2])

    if tau_v <= 0.0 or k_v == 0:
        C = max(0.0, z[3 + k_v] if len(z) > 4 else z[3])
        f4 = rhs_4d(t, [T, I, R, C], p)
        if len(z) > 4:
            return [f4[0], f4[1], f4[2]] + [0.0] * k_v + [f4[3]]
        return f4

    A = [max(0.0, z[3 + j]) for j in range(k_v)]
    C = max(0.0, z[3 + k_v])

    pI = phi_I(T, I, p)
    pC = phi_CAR(T, C, p)
    pIT2 = phi_IT2(T, I, p)
    pRT2 = phi_RT2(T, R, p)

    dT = p["mu_t"] * T * (1.0 - (T + I + R) / p["K"]) - (pI + pC) * T
    dI = (
        p["mu_i"] * (pIT2 / (pIT2 + p["alpha_i"])) * I
        - p["theta_I"] * I * I
        + p["beta"] * I * R
        - p["rho"] * I * C
        - p["d_i"] * I
    )
    inv_KR = 0.0 if math.isinf(p["K_R"]) else (p["mu_r"] / p["K_R"])
    dR = (
        p["mu_r"] * (pRT2 / (pRT2 + p["alpha_r"])) * R
        - inv_KR * R * R
        - p["beta"] * I * R
        - p["rho"] * C * R
        - p["d_r"] * R
    )

    r_tau = float(k_v) / tau_v
    d_a = p.get("d_a", 0.0)
    stim = p["rho"] * (I + R) * C

    dA = [0.0] * k_v
    dA[0] = stim - (r_tau + d_a) * A[0]
    for j in range(1, k_v):
        dA[j] = r_tau * A[j - 1] - (r_tau + d_a) * A[j]
    dC = r_tau * A[-1] - p["omega"] * T * C - p["d_c"] * C - p["theta"] * C * C
    return [dT, dI, dR] + dA + [dC]


def _jmb_rk4_step(f, z, dt, t=0.0):
    k1 = f(t, z)
    z2 = [max(0.0, z[i] + 0.5 * dt * k1[i]) for i in range(len(z))]
    k2 = f(t + 0.5 * dt, z2)
    z3 = [max(0.0, z[i] + 0.5 * dt * k2[i]) for i in range(len(z))]
    k3 = f(t + 0.5 * dt, z3)
    z4 = [max(0.0, z[i] + dt * k3[i]) for i in range(len(z))]
    k4 = f(t + dt, z4)
    return [
        max(0.0, z[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]))
        for i in range(len(z))
    ]


def bisect_post_fold_separatrix(C0, tau=0.0, k=2, K_R=13000.0, dt=0.5, T_end=450.0, n_iter=10, p=P_NOM_JMB):
    """RK4 shooting bisection for post-fold critical initial target burden T_sep(C_0; tau) (Prop 3)."""
    ps = dict(p)
    ps["K_R"] = K_R
    lo, hi = 1800.0, 2800.0
    n_steps = int(round(T_end / dt))
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        z = [mid, 0.0, 300.0] + ([0.0] * k if tau > 0.0 else []) + [C0]
        cleared = False
        for _ in range(n_steps):
            z = _jmb_rk4_step(lambda tv, st: rhs_erlang(tv, st, ps, tau=tau, k=k), z, dt)
            if z[0] <= 1.0:
                cleared = True
                break
            if z[0] >= 5500.0:
                break
        if cleared:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ==============================================================================
# 2. INTEGRATORS & SEPARATRIX HELPERS
# ==============================================================================
def rk4_step(rhs, y, t, dt):
    k1 = rhs(t, y)
    y2 = [y[i] + 0.5 * dt * k1[i] for i in range(len(y))]
    k2 = rhs(t + 0.5 * dt, y2)
    y3 = [y[i] + 0.5 * dt * k2[i] for i in range(len(y))]
    k3 = rhs(t + 0.5 * dt, y3)
    y4 = [y[i] + dt * k3[i] for i in range(len(y))]
    k4 = rhs(t + dt, y4)
    return [max(0.0, y[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])) for i in range(len(y))]


def find_clear_time_and_peaks(rhs, y0, c_idx, dt=0.02, t_end=600.0):
    y = list(y0)
    t_clear = None
    t_max = y[0]
    c_max = y[c_idx]
    c_min_early = y[c_idx]
    n_steps = int(round(t_end / dt))
    for s in range(n_steps):
        t = s * dt
        y_prev = list(y)
        y = rk4_step(rhs, y, t, dt)
        t_next = (s + 1) * dt
        if y[0] > t_max:
            t_max = y[0]
        if y[c_idx] > c_max:
            c_max = y[c_idx]
        if t_next <= 6.0 and y[c_idx] < c_min_early:
            c_min_early = y[c_idx]
        if t_clear is None and y[0] <= 1.0 and y_prev[0] > 1.0:
            frac = (y_prev[0] - 1.0) / max(1e-15, y_prev[0] - y[0])
            t_clear = t + frac * dt
    return {
        "t_clear": round(t_clear, 2) if t_clear is not None else None,
        "T_max": round(t_max, 2),
        "C_max": round(c_max, 2),
        "C_min_early": round(c_min_early, 2),
        "T_end": round(y[0], 4),
        "C_end": round(y[c_idx], 2),
        "y_end": [round(v, 4) for v in y],
    }


def bisect_separatrix_T0(sim_escapes_fn, lo=100.0, hi=5850.0, n_iter=18):
    e_lo = sim_escapes_fn(lo)
    e_hi = sim_escapes_fn(hi)
    if e_lo or (not e_hi):
        return None
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        if sim_escapes_fn(mid):
            hi = mid
        else:
            lo = mid
    return round(0.5 * (lo + hi), 2)


# ==============================================================================
# 3. SUITE A: PAPER 1 AUTONOMOUS LITERATURE BENCHMARK COMPARISON (RVE K = 5,900)
# ==============================================================================
def _build_paper1_models(p=P_NOM_JMB):
    K_rve = p["K"]
    alpha_kuz = 5.0e8 / K_rve
    kuz_p = {
        "a": p["mu_t"],
        "a_pub": 0.18,
        "K": K_rve,
        "n": 1.101e-7 * alpha_kuz,
        "sigma": 1.3e4 / alpha_kuz,
        "p_e": 0.1245,
        "g": 2.019e7 / alpha_kuz,
        "m": 3.422e-10 * alpha_kuz,
        "d": 0.0412,
    }

    def rhs_kuz_rve(t, y, use_pub_a=False):
        Tv, Ev = y
        av = kuz_p["a_pub"] if use_pub_a else kuz_p["a"]
        dT = av * Tv * (1.0 - Tv / kuz_p["K"]) - kuz_p["n"] * Ev * Tv
        dE = kuz_p["sigma"] + kuz_p["p_e"] * Ev * Tv / (kuz_p["g"] + Tv) - kuz_p["m"] * Ev * Tv - kuz_p["d"] * Ev
        return [dT, dE]

    ob_p = {
        "mu_t": p["mu_t"],
        "K": K_rve,
        "delta_C": p["delta_C"],
        "delta_I": p["delta_I"],
        "l": p["l"],
        "s": p["s"],
        "eps": p["eps"],
        "j_C": 0.140,
        "k_C": (0.10 * K_rve) ** 2,
        "omega": p["omega"],
        "d_c": p["d_c"],
    }

    def rhs_ob21(t, y):
        Tv, Cv = y
        phi_c = ob_p["delta_C"] * (Cv ** ob_p["l"]) / (ob_p["s"] * (Tv ** ob_p["l"]) + (Cv ** ob_p["l"]) + ob_p["eps"])
        dT = ob_p["mu_t"] * Tv * (1.0 - Tv / ob_p["K"]) - phi_c * Tv
        dC = ob_p["j_C"] * (Tv * Tv / (ob_p["k_C"] + Tv * Tv)) * Cv - ob_p["omega"] * Tv * Cv - ob_p["d_c"] * Cv
        return [dT, dC]

    bar_p = {
        "mu_t": p["mu_t"],
        "K": K_rve,
        "k_L": 6.2e-4,
        "rho_B": 0.26,
        "g_T": 45.0,
        "d_c": p["d_c"],
        "eps_M": 0.025,
        "alpha_M": 0.08,
        "K_M": 120.0,
        "d_M": 0.0020,
        "omega": 6.8e-5,
    }

    def rhs_barros21(t, y):
        Tv, CT, CM = y
        react = bar_p["alpha_M"] * (Tv / (bar_p["K_M"] + Tv)) * CM
        dT = bar_p["mu_t"] * Tv * (1.0 - Tv / bar_p["K"]) - bar_p["k_L"] * CT * Tv
        dCT = (
            bar_p["rho_B"] * (Tv / (bar_p["g_T"] + Tv)) * CT
            - (bar_p["d_c"] + bar_p["eps_M"] + bar_p["omega"] * Tv) * CT
            + react
        )
        dCM = bar_p["eps_M"] * CT - bar_p["d_M"] * CM - react
        return [dT, dCT, dCM]

    return rhs_kuz_rve, rhs_ob21, rhs_barros21


def run_paper1_autonomous_benchmarks():
    p = dict(P_NOM_JMB)
    T0, I0, R0, C0 = 3200.0, 0.0, 300.0, 500.0
    rhs_kuz_rve, rhs_ob21, rhs_barros21 = _build_paper1_models(p)

    # 1. Exact Algebraic Sub-Model Reduction Check to de Pillis et al. (2005, 2006)
    max_hill_diff = 0.0
    for Tv in (1.0, 50.0, 500.0, 3200.0, 5900.0):
        for Cv in (1.0, 50.0, 500.0, 1500.0):
            phi_reg = p["delta_C"] * (Cv ** p["l"]) / (p["s"] * (Tv ** p["l"]) + (Cv ** p["l"]) + p["eps"])
            ratio_l = (Cv / Tv) ** p["l"]
            phi_dp = p["delta_C"] * ratio_l / (p["s"] + ratio_l)
            max_hill_diff = max(max_hill_diff, abs(phi_reg - phi_dp))

    # 1B. de Pillis et al. (2005, 2006) Uncompactified Instantaneous Sub-Limit (K_R -> inf, theta_I = 0, tau = 0)
    p_dp = dict(p, K_R=math.inf, theta_I=0.0)
    res_dp_bolus = find_clear_time_and_peaks(
        lambda t, y: rhs_erlang(t, y, p_dp, tau=0.0, k=2),
        [T0, I0, R0, 0.0, 0.0, C0],
        c_idx=5,
        dt=0.02,
        t_end=500.0,
    )
    y_uncomp = [0.0, 0.0, 300.0, 0.0, 0.0, 0.0]
    y_comp = [0.0, 0.0, 300.0, 0.0, 0.0, 0.0]
    for s in range(int(50.0 / 0.05)):
        y_uncomp = rk4_step(lambda t, y: rhs_erlang(t, y, p_dp, tau=0.0, k=2), y_uncomp, s * 0.05, 0.05)
        y_comp = rk4_step(lambda t, y: rhs_erlang(t, y, p, tau=0.0, k=2), y_comp, s * 0.05, 0.05)

    # 2. Kuznetsov et al. (1994) Bilinear Mass-Action Tumour-Effector Model
    res_kuz = find_clear_time_and_peaks(rhs_kuz_rve, [T0, C0], c_idx=1, dt=0.005, t_end=200.0)
    res_kuz_pub = find_clear_time_and_peaks(lambda t, y: rhs_kuz_rve(t, y, True), [T0, C0], c_idx=1, dt=0.005, t_end=200.0)

    # 3. Owens & Bozic (2021) Instantaneous Ratio-Dependent Hill CAR-T Model
    res_ob21 = find_clear_time_and_peaks(rhs_ob21, [T0, C0], c_idx=1, dt=0.02, t_end=500.0)
    sep_ob21_C600 = bisect_separatrix_T0(
        lambda Tv0: find_clear_time_and_peaks(rhs_ob21, [Tv0, 600.0], c_idx=1, dt=0.2, t_end=450.0)["T_end"] > 100.0
    )

    # 4. Barros et al. (2021, CARTmath) Biphasic Effector-Memory CAR-T Model
    res_bar21 = find_clear_time_and_peaks(rhs_barros21, [T0, C0, 0.0], c_idx=1, dt=0.02, t_end=500.0)
    sep_bar21_C600 = bisect_separatrix_T0(
        lambda Tv0: find_clear_time_and_peaks(rhs_barros21, [Tv0, 600.0, 0.0], c_idx=1, dt=0.2, t_end=450.0)["T_end"] > 100.0
    )

    # 5. Proposed Compactified Model (2.2): tau = 0 vs tau = 4.0 d (k=2)
    res_ours_tau0 = find_clear_time_and_peaks(
        lambda t, y: rhs_erlang(t, y, p, tau=0.0, k=2),
        [T0, I0, R0, 0.0, 0.0, C0],
        c_idx=5,
        dt=0.02,
        t_end=500.0,
    )
    res_ours_tau4 = find_clear_time_and_peaks(
        lambda t, y: rhs_erlang(t, y, p, tau=4.0, k=2),
        [T0, I0, R0, 0.0, 0.0, C0],
        c_idx=5,
        dt=0.02,
        t_end=500.0,
    )
    sep_ours_tau0 = bisect_post_fold_separatrix(600.0, tau=0.0, k=2, K_R=13000.0, dt=0.25, n_iter=12, p=p)
    sep_ours_tau4 = bisect_post_fold_separatrix(600.0, tau=4.0, k=2, K_R=13000.0, dt=0.25, n_iter=12, p=p)

    return {
        "hill_submodel_max_diff": max_hill_diff,
        "dePillis06_uncompactified_tau0": {
            **res_dp_bolus,
            "R50_effector_free_uncompactified": round(y_uncomp[2], 1),
            "R50_effector_free_compactified": round(y_comp[2], 1),
        },
        "Kuznetsov94_bilinear_RVE": res_kuz,
        "Kuznetsov94_bilinear_pub_a018": res_kuz_pub,
        "OwensBozic21_hill_tau0": {**res_ob21, "T_sep_C600": sep_ob21_C600},
        "Barros21_CARTmath": {
            **res_bar21,
            "CM_end_500d": round(res_bar21["y_end"][2], 2),
            "T_sep_C600": sep_bar21_C600,
        },
        "Proposed_Compactified_tau0": {**res_ours_tau0, "T_sep_C600_KR13k": round(sep_ours_tau0, 1)},
        "Proposed_Compactified_tau4_k2": {**res_ours_tau4, "T_sep_C600_KR13k": round(sep_ours_tau4, 1)},
    }


# ==============================================================================
# 4. SUITE B: PAPER 2 CONTROLLED IMMUNOTHERAPY BENCHMARKS (V8 + SECTION 6.7b)
# ==============================================================================
def generic_pipe_hocbf_filter(C_val, A1_val, A2_val, f_C_no_u, u_nom, C_safe=1650.0, tau=2.5, d_c=0.0293, theta_d=0.0, alpha_p=0.80):
    """
    Universal 2-tier Pipe-HOCBF filter applied to ANY delayed immunotherapy model with
    2-stage Erlang precursor chain:
      dA1/dt = u(t) + g_rec(x) - r_tau*A1,  dA2/dt = r_tau*(A1 - A2),  dC/dt = r_tau*A2 - loss(x, C)
    where dM_comm/dt = f_comm(x) + u(t), M_comm = A1 + A2 + C.
    """
    M_comm = A1_val + A2_val + C_val
    f_comm = f_C_no_u
    lam_dec = d_c + theta_d * C_safe
    delta_sm = 1.0e-4
    phi_sm = 0.5 * (f_comm + math.sqrt(f_comm * f_comm + delta_sm * delta_sm))
    h_comp = C_safe - M_comm - phi_sm / lam_dec
    b_rhs = alpha_p * h_comp - f_comm
    u_safe = max(0.0, min(u_nom, b_rhs))
    return u_safe, M_comm


def _simulate_kp98_v8_trajectory(mode):
    r2, b, a, g2 = 0.18, 1.0e-9, 1.0, 1.0e5
    mu2, p1, g1 = 0.03, 0.1245, 2.0e7
    p2_il, g3, mu3 = 5.0, 1.0e3, 10.0
    c_ant = 0.0005
    E_safe_kp = 40000.0
    tau_kp = 2.5
    r_t = 2.0 / tau_kp

    y = [5.0e4, 0.0, 0.0, 8.0e3, 10.0]
    dt = 0.02
    E_max = y[3]
    M_max = y[1] + y[2] + y[3]
    u_nom = 12000.0
    t_hist, E_hist, M_hist, T_hist = [0.0], [y[3]], [M_max], [y[0]]

    n_steps = int(90.0 / dt)
    for s in range(n_steps):
        Tv, A1, A2, Ev, IL = y
        g_rec = c_ant * Tv + p1 * Ev * IL / (g1 + IL)
        loss_E = mu2 * Ev
        f_comm = g_rec - loss_E
        if mode == "delay_blind":
            h0 = E_safe_kp - Ev
            u_act = u_nom if h0 > 0.0 else 0.0
        else:
            u_act, _ = generic_pipe_hocbf_filter(
                Ev, A1, A2, f_comm, u_nom, C_safe=E_safe_kp, tau=tau_kp, d_c=mu2, theta_d=0.0, alpha_p=0.80
            )

        def rhs_step(_t, st):
            Ts, a1s, a2s, Es, ILs = st
            rec_s = c_ant * Ts + p1 * Es * ILs / (g1 + ILs)
            dTs = r2 * Ts * (1.0 - b * Ts) - a * Es * Ts / (g2 + Ts)
            da1 = u_act + rec_s - r_t * a1s
            da2 = r_t * (a1s - a2s)
            dEs = r_t * a2s - mu2 * Es
            dIL = p2_il * Es * Ts / (g3 + Ts) - mu3 * ILs
            return [dTs, da1, da2, dEs, dIL]

        y = rk4_step(rhs_step, y, s * dt, dt)
        E_max = max(E_max, y[3])
        M_cur = y[1] + y[2] + y[3]
        M_max = max(M_max, M_cur)
        if (s + 1) % 10 == 0:
            t_hist.append((s + 1) * dt)
            E_hist.append(y[3])
            M_hist.append(M_cur)
            T_hist.append(y[0])

    summary = {
        "E_max": round(E_max, 2),
        "M_comm_max": round(M_max, 2),
        "T_90": round(y[0], 6),
        "overshoot_E": round(max(0.0, E_max - E_safe_kp), 2),
    }
    return summary, (t_hist, E_hist, M_hist, T_hist)


def run_v8_kirschner_panetta_1998_operator_benchmark():
    """
    Benchmark V8 (Operators O1, O3, O5): Published Kirschner & Panetta (1998) J. Math. Biol. 37:235-252.
    """
    r2, a, g2, mu2 = 0.18, 1.0, 1.0e5, 0.03
    s1_crit_exact = r2 * mu2 * g2 / a  # 540.000000

    def lam_T_at_s1(s1_val):
        E_star = s1_val / mu2
        return r2 - a * E_star / g2

    lo, hi = 100.0, 1000.0
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        if lam_T_at_s1(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    s1_crit_num = 0.5 * (lo + hi)

    r_tau1 = 0.4
    K_nk = [0.0, 0.0]
    P_kp = [[0.0, 0.0], [0.0, 0.0]]
    for _ in range(18):
        a11, a12 = -r_tau1 - K_nk[0], -K_nk[1]
        a21, a22 = r_tau1, -mu2
        q11 = 1.0 + K_nk[0] * K_nk[0]
        q12 = K_nk[0] * K_nk[1]
        q22 = 1.0 + K_nk[1] * K_nk[1]
        M_ly = [
            [2.0 * a11, 2.0 * a21, 0.0, -q11],
            [a12, a11 + a22, a21, -q12],
            [0.0, 2.0 * a12, 2.0 * a22, -q22],
        ]
        for col in range(3):
            piv = max(range(col, 3), key=lambda r: abs(M_ly[r][col]))
            M_ly[col], M_ly[piv] = M_ly[piv], M_ly[col]
            dv = M_ly[col][col]
            for j in range(col, 4):
                M_ly[col][j] /= dv
            for r in range(3):
                if r != col:
                    fc = M_ly[r][col]
                    for j in range(col, 4):
                        M_ly[r][j] -= fc * M_ly[col][j]
        p11, p12, p22 = M_ly[0][3], M_ly[1][3], M_ly[2][3]
        P_kp = [[p11, p12], [p12, p22]]
        K_nk = [p11, p12]

    r11 = -2.0 * r_tau1 * P_kp[0][0] + 2.0 * r_tau1 * P_kp[0][1] - P_kp[0][0] ** 2 + 1.0
    r12 = -r_tau1 * P_kp[0][1] + r_tau1 * P_kp[1][1] - mu2 * P_kp[0][1] - P_kp[0][0] * P_kp[0][1]
    r22 = -2.0 * mu2 * P_kp[1][1] - P_kp[0][1] ** 2 + 1.0
    care_res_kp = math.sqrt(r11 * r11 + 2.0 * r12 * r12 + r22 * r22)

    kp_blind, _ = _simulate_kp98_v8_trajectory("delay_blind")
    kp_pipe, _ = _simulate_kp98_v8_trajectory("pipe_hocbf")

    return {
        "s1_crit_exact": s1_crit_exact,
        "s1_crit_num": s1_crit_num,
        "s1_crit_abs_err": abs(s1_crit_exact - s1_crit_num),
        "care_residual_F": care_res_kp,
        "E_safe": 40000.0,
        "delay_blind": kp_blind,
        "pipe_hocbf": kp_pipe,
    }


def run_paper2_cross_model_control_benchmarks():
    """
    Head-to-head 0-180 d controlled oncology model benchmark on matched RVE scale (K = 5,900 cells, C_safe = 1,650 cells).
    """
    p = dict(P_NOM_PAPER2)
    K_rve = p["K"]
    C_safe = p["C_safe"]
    tau = 2.5
    r_t = 2.0 / tau
    dt = 0.02
    n_steps = int(180.0 / dt)
    T0, C0 = 2650.0, 600.0
    u_nom_const = 1050.0

    def eval_model_180d(name, init_extra, step_derivs_fn, d_c_eff, theta_eff=0.0):
        results = {}
        for mode in ("delay_blind", "pipe_hocbf", "pulse45_cutoff"):
            y = [T0, 0.0, 0.0, C0] + list(init_extra)
            C_max = y[3]
            M_max = y[1] + y[2] + y[3]
            J_bolza = 0.0
            for s in range(n_steps):
                t = s * dt
                Tv, A1, A2, Cv = y[0], y[1], y[2], y[3]
                extra = y[4:]
                _, g_rec, loss_C, _ = step_derivs_fn(Tv, Cv, extra)
                f_comm = g_rec - loss_C

                if mode == "pulse45_cutoff":
                    in_pulse = (0.0 <= t < 3.0) or (14.0 <= t < 17.0) or (28.0 <= t < 31.0)
                    u_req = 900.0 if (t <= 45.0 and in_pulse) else 0.0
                    u_act, _ = generic_pipe_hocbf_filter(
                        Cv, A1, A2, f_comm, u_req, C_safe=C_safe, tau=tau, d_c=d_c_eff, theta_d=theta_eff
                    )
                elif mode == "delay_blind":
                    u_req = u_nom_const if Tv > 0.5 else 40.0
                    u_act = u_req if Cv < C_safe else 0.0
                else:
                    u_req = (40.0 + 1010.0 * (Tv / (Tv + 300.0))) if t <= 180.0 else 0.0
                    u_act, _ = generic_pipe_hocbf_filter(
                        Cv, A1, A2, f_comm, u_req, C_safe=C_safe, tau=tau, d_c=d_c_eff, theta_d=theta_eff
                    )

                def rhs_full(_t, st):
                    Ts, a1s, a2s, Cs = st[0], st[1], st[2], st[3]
                    exs = st[4:]
                    dTs, grecs, losss, dexs = step_derivs_fn(Ts, Cs, exs)
                    da1 = u_act + grecs - r_t * a1s
                    da2 = r_t * (a1s - a2s)
                    dCs = r_t * a2s - losss
                    return [dTs, da1, da2, dCs] + dexs

                y = rk4_step(rhs_full, y, t, dt)
                C_max = max(C_max, y[3])
                M_max = max(M_max, y[1] + y[2] + y[3])
                bar_pen = max(0.0, y[3] / C_safe - 1.0) ** 2
                J_bolza += dt * (
                    p["q_T"] * ((y[0] / K_rve) ** 2)
                    + p["q_C"] * bar_pen
                    + p["r_A"] * ((u_act / p["u_ref"]) ** 2)
                ) / 180.0
            J_bolza += p["q_Tf"] * ((y[0] / K_rve) ** 2)
            results[mode] = {
                "C_max": round(C_max, 2),
                "M_comm_max": round(M_max, 2),
                "T_180": round(y[0], 4),
                "J_bolza": round(J_bolza, 4),
                "breach_cells": round(max(0.0, C_max - C_safe), 2),
            }
        return results

    def derivs_kp98_rve(Tv, Cv, extra):
        IL = extra[0]
        dT = 0.18 * Tv * (1.0 - Tv / K_rve) - 0.35 * Cv * Tv / (590.0 + Tv)
        g_rec = 0.0015 * Tv + 0.045 * Cv * IL / (118.0 + IL)
        loss_C = 0.030 * Cv + 2.5e-5 * Tv * Cv
        dIL = 0.50 * Cv * Tv / (295.0 + Tv) - 10.0 * IL
        return dT, g_rec, loss_C, [dIL]

    def derivs_dp06(Tv, Cv, extra):
        Rv = extra[0]
        phi_c = p["delta_C"] * (Cv ** p["l"]) / (p["s"] * (Tv ** p["l"]) + (Cv ** p["l"]) + p["eps"])
        qR = p["delta_C"] * (Rv ** p["l"]) / (Tv + (Rv ** p["l"]) + p["eps"])
        dT = p["mu_t"] * Tv * (1.0 - (Tv + Rv) / K_rve) - phi_c * Tv
        dR = p["mu_r"] * (qR * qR / (qR * qR + p["alpha_r"])) * Rv - p["rho"] * Cv * Rv - p["d_r"] * Rv
        g_rec = p["rho"] * Rv * Cv
        loss_C = (p["omega"] * Tv + p["d_c"]) * Cv + p["theta"] * Cv * Cv
        return dT, g_rec, loss_C, [dR]

    def derivs_ob21(Tv, Cv, _extra):
        phi_c = p["delta_C"] * (Cv ** p["l"]) / (p["s"] * (Tv ** p["l"]) + (Cv ** p["l"]) + p["eps"])
        k_C = (0.15 * K_rve) ** 2
        dT = p["mu_t"] * Tv * (1.0 - Tv / K_rve) - phi_c * Tv
        g_rec = 0.085 * (Tv * Tv / (k_C + Tv * Tv)) * Cv
        loss_C = (p["omega"] * Tv + p["d_c"]) * Cv
        return dT, g_rec, loss_C, []

    def derivs_bb25(Tv, Cv, _extra):
        dT = p["mu_t"] * Tv * (1.0 - Tv / K_rve) - 3.2e-4 * Cv * Tv
        g_rec = 0.28 * (Tv / (590.0 + Tv)) * Cv
        loss_C = 0.12 * (Tv / (295.0 + Tv)) * Cv + p["d_c"] * Cv
        return dT, g_rec, loss_C, []

    def derivs_ours_postfold(Tv, Cv, extra):
        Rv = extra[0]
        phi_c = p["delta_C"] * (Cv ** p["l"]) / (p["s"] * (Tv ** p["l"]) + (Cv ** p["l"]) + p["eps"])
        qR = p["delta_C"] * (Rv ** p["l"]) / (Tv + (Rv ** p["l"]) + p["eps"])
        dT = p["mu_t"] * Tv * (1.0 - (Tv + Rv) / K_rve) - phi_c * Tv
        dR = (
            p["mu_r"] * (qR * qR / (qR * qR + p["alpha_r"])) * Rv
            - (p["mu_r"] / 13000.0) * Rv * Rv
            - p["rho"] * Cv * Rv
            - p["d_r"] * Rv
        )
        g_rec = p["rho"] * Rv * Cv
        loss_C = (p["omega"] * Tv + p["d_c"]) * Cv + p["theta"] * Cv * Cv
        return dT, g_rec, loss_C, [dR]

    return {
        "KP98_RVE": eval_model_180d("KP98", [10.0], derivs_kp98_rve, d_c_eff=0.030, theta_eff=0.0),
        "dePillis06_Hill": eval_model_180d("dP06", [300.0], derivs_dp06, d_c_eff=p["d_c"], theta_eff=p["theta"]),
        "OwensBozic21_CAR": eval_model_180d("OB21", [], derivs_ob21, d_c_eff=p["d_c"], theta_eff=0.0),
        "Bodzioch25_GBM_CAR": eval_model_180d("BB25", [], derivs_bb25, d_c_eff=p["d_c"], theta_eff=0.0),
        "Proposed_PostFold_KR13k": eval_model_180d("Ours", [300.0], derivs_ours_postfold, d_c_eff=p["d_c"], theta_eff=p["theta"]),
    }


# ==============================================================================
# 5. FORMATTED ASCII TABLES & JSON PERSISTENCE
# ==============================================================================
_CACHED_PAYLOAD = None


def compute_all_benchmarks():
    global _CACHED_PAYLOAD
    if _CACHED_PAYLOAD is None:
        _CACHED_PAYLOAD = {
            "paper1_autonomous_oncology_benchmarks": run_paper1_autonomous_benchmarks(),
            "paper2_v8_kirschner_panetta_1998": run_v8_kirschner_panetta_1998_operator_benchmark(),
            "paper2_cross_model_0_180d_benchmarks": run_paper2_cross_model_control_benchmarks(),
        }
    return _CACHED_PAYLOAD


def save_benchmark_json(payload):
    text = json.dumps(payload, indent=2)
    saved_paths = []
    local_out = pathlib.Path(".") / "literature_oncology_benchmarks.json"
    try:
        local_out.write_text(text, encoding="utf-8")
        saved_paths.append(local_out)
    except OSError:
        pass
    if _LOCAL_SCRATCH.exists():
        scratch_out = _LOCAL_SCRATCH / "literature_oncology_benchmarks.json"
        if not saved_paths or scratch_out.resolve() != local_out.resolve():
            scratch_out.write_text(text, encoding="utf-8")
            saved_paths.append(scratch_out)
    return saved_paths


def print_benchmark_tables(payload):
    p1 = payload["paper1_autonomous_oncology_benchmarks"]
    v8 = payload["paper2_v8_kirschner_panetta_1998"]
    p2 = payload["paper2_cross_model_0_180d_benchmarks"]

    print("\n" + "=" * 96)
    print("PAPER 1 TABLE 11: AUTONOMOUS RVE ONCOLOGY BENCHMARKS (K = 5,900 cells/RVE)")
    print("=" * 96)
    print(f"Algebraic Hill sub-model reduction max diff |Phi_CAR - Phi_dP06| = {p1['hill_submodel_max_diff']:.2e}")
    dp = p1["dePillis06_uncompactified_tau0"]
    print(f"Effector-free R(50d) blowup check: uncompactified = {dp['R50_effector_free_uncompactified']:.2e} vs compactified = {dp['R50_effector_free_compactified']:.1f}")
    print("-" * 96)
    print(f"{'Model / Regime':<36} {'t_clear [d]':>11} {'T_max':>9} {'C_max':>9} {'T(500)':>9} {'C(500)':>9} {'Extra Metric':>18}")
    print("-" * 96)
    rows_p1 = [
        ("Kuznetsov94 (RVE a=0.151)", p1["Kuznetsov94_bilinear_RVE"], "—"),
        ("Kuznetsov94 (pub a=0.180)", p1["Kuznetsov94_bilinear_pub_a018"], "—"),
        ("dePillis06 (uncomp tau=0)", dp, f"R50={dp['R50_effector_free_uncompactified']:.2e}"),
        ("OwensBozic21 (Hill tau=0)", p1["OwensBozic21_hill_tau0"], f"Tsep={p1['OwensBozic21_hill_tau0']['T_sep_C600']:.2f}"),
        ("Barros21 (CARTmath biphasic)", p1["Barros21_CARTmath"], f"CM={p1['Barros21_CARTmath']['CM_end_500d']:.2f}"),
        ("Proposed Compactified (tau=0)", p1["Proposed_Compactified_tau0"], f"Tsep={p1['Proposed_Compactified_tau0']['T_sep_C600_KR13k']:.1f}"),
        ("Proposed Compactified (tau=4,k=2)", p1["Proposed_Compactified_tau4_k2"], f"Tsep={p1['Proposed_Compactified_tau4_k2']['T_sep_C600_KR13k']:.1f}"),
    ]
    for lbl, r, extra in rows_p1:
        tc_str = f"{r['t_clear']:.2f}" if r["t_clear"] is not None else "None"
        print(f"{lbl:<36} {tc_str:>11} {r['T_max']:>9.2f} {r['C_max']:>9.2f} {r['T_end']:>9.2f} {r['C_end']:>9.2f} {extra:>18}")

    print("\n" + "=" * 96)
    print("PAPER 2 BENCHMARK V8: KIRSCHNER & PANETTA (1998) CANONICAL 3D ACI CONTROL")
    print("=" * 96)
    print(f"s1_crit analytical = {v8['s1_crit_exact']:.6f} | numerical = {v8['s1_crit_num']:.6f} | abs_err = {v8['s1_crit_abs_err']:.2e}")
    print(f"CARE 2D Erlang-Effector Frobenius residual = {v8['care_residual_F']:.2e} (< 1e-14)")
    print("-" * 96)
    print(f"{'Controller (E_safe = 40,000)':<32} {'E_max':>12} {'M_comm_max':>14} {'Overshoot_E':>14} {'T(90)':>12}")
    print("-" * 96)
    for kmode, mlabel in [("delay_blind", "Delay-Blind CBF"), ("pipe_hocbf", "Pipe-HOCBF (2-tier)")]:
        vr = v8[kmode]
        print(f"{mlabel:<32} {vr['E_max']:>12.2f} {vr['M_comm_max']:>14.2f} {vr['overshoot_E']:>14.2f} {vr['T_90']:>12.6f}")

    print("\n" + "=" * 96)
    print("PAPER 2 TABLE 11: CROSS-MODEL 0-180 d SAFETY & DAY-45 CUTOFF RELAPSE (C_safe = 1,650)")
    print("=" * 96)
    print(f"{'Model':<24} {'Blind C_max':>11} {'Pipe C_max':>11} {'Pipe M_max':>11} {'Pipe T(180)':>11} {'Cut45 T(180)':>12} {'J_blind':>9} {'J_pipe':>8} {'Gain':>7}")
    print("-" * 96)
    for mname, mdata in p2.items():
        db = mdata["delay_blind"]
        ph = mdata["pipe_hocbf"]
        p45 = mdata["pulse45_cutoff"]
        gain = db["J_bolza"] / max(1e-9, ph["J_bolza"])
        print(
            f"{mname:<24} {db['C_max']:>11.2f} {ph['C_max']:>11.2f} {ph['M_comm_max']:>11.2f} "
            f"{ph['T_180']:>11.4f} {p45['T_180']:>12.4f} {db['J_bolza']:>9.4f} {ph['J_bolza']:>8.4f} {gain:>6.1f}x"
        )
    print("=" * 96 + "\n")


# ==============================================================================
# 6. 10-TEST UNITTEST SUITE (NON-TAUTOLOGICAL ANALYTICAL & NUMERICAL CHECKS)
# ==============================================================================
class TestLiteratureOncologyBenchmarks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = compute_all_benchmarks()

    def test_01_hill_submodel_reduction_to_depillis06(self):
        diff = self.p["paper1_autonomous_oncology_benchmarks"]["hill_submodel_max_diff"]
        self.assertLess(diff, 1.0e-12)

    def test_02_depillis06_uncompactified_blowup_vs_compactified(self):
        dp = self.p["paper1_autonomous_oncology_benchmarks"]["dePillis06_uncompactified_tau0"]
        self.assertAlmostEqual(dp["t_clear"], 263.38, delta=0.10)
        self.assertGreater(dp["R50_effector_free_uncompactified"], 1.0e8)
        self.assertLess(dp["R50_effector_free_compactified"], 25000.0)

    def test_03_kuznetsov94_bilinear_rve_clearance(self):
        p1 = self.p["paper1_autonomous_oncology_benchmarks"]
        self.assertAlmostEqual(p1["Kuznetsov94_bilinear_RVE"]["t_clear"], 1.78, delta=0.05)
        self.assertAlmostEqual(p1["Kuznetsov94_bilinear_pub_a018"]["t_clear"], 1.79, delta=0.05)

    def test_04_owens_bozic21_hill_clearance_and_separatrix(self):
        ob = self.p["paper1_autonomous_oncology_benchmarks"]["OwensBozic21_hill_tau0"]
        self.assertAlmostEqual(ob["t_clear"], 115.67, delta=0.10)
        self.assertAlmostEqual(ob["T_sep_C600"], 3964.15, delta=1.0)
        self.assertLessEqual(ob["C_end"], 0.05)

    def test_05_barros21_cartmath_biphasic_memory_persistence(self):
        bar = self.p["paper1_autonomous_oncology_benchmarks"]["Barros21_CARTmath"]
        self.assertAlmostEqual(bar["t_clear"], 15.00, delta=0.05)
        self.assertAlmostEqual(bar["C_max"], 1645.46, delta=0.50)
        self.assertAlmostEqual(bar["CM_end_500d"], 877.76, delta=0.50)
        self.assertAlmostEqual(bar["T_end"], 7.0809, delta=0.05)

    def test_06_proposed_compactified_ghost_bypass_and_separatrix_expansion(self):
        p1 = self.p["paper1_autonomous_oncology_benchmarks"]
        t0 = p1["Proposed_Compactified_tau0"]
        t4 = p1["Proposed_Compactified_tau4_k2"]
        self.assertAlmostEqual(t0["t_clear"], 413.14, delta=0.20)
        self.assertAlmostEqual(t4["t_clear"], 248.32, delta=0.20)
        self.assertLess(t4["t_clear"], t0["t_clear"])
        self.assertAlmostEqual(t0["T_sep_C600_KR13k"], 2182.2, delta=1.0)
        self.assertAlmostEqual(t4["T_sep_C600_KR13k"], 2457.3, delta=1.0)
        self.assertGreater(t4["T_sep_C600_KR13k"], t0["T_sep_C600_KR13k"])

    def test_07_v8_kp98_analytical_s1_crit_and_care_residual(self):
        v8 = self.p["paper2_v8_kirschner_panetta_1998"]
        self.assertAlmostEqual(v8["s1_crit_exact"], 540.0, places=9)
        self.assertLess(v8["s1_crit_abs_err"], 1.0e-12)
        self.assertLess(v8["care_residual_F"], 1.0e-14)

    def test_08_v8_kp98_pipe_hocbf_safety_clamp_vs_delay_blind(self):
        v8 = self.p["paper2_v8_kirschner_panetta_1998"]
        self.assertGreater(v8["delay_blind"]["E_max"], 59000.0)
        self.assertLessEqual(v8["pipe_hocbf"]["E_max"], v8["E_safe"])
        self.assertLessEqual(v8["pipe_hocbf"]["M_comm_max"], v8["E_safe"] + 1.0e-6)
        self.assertAlmostEqual(v8["pipe_hocbf"]["T_90"], 0.126328, delta=0.02)

    def test_09_table11_cross_model_pipe_safety_and_bolza_reduction(self):
        p2 = self.p["paper2_cross_model_0_180d_benchmarks"]
        self.assertEqual(len(p2), 5)
        for mname, mdata in p2.items():
            self.assertGreater(mdata["delay_blind"]["C_max"], 1650.0, msg=f"{mname} delay-blind should breach")
            self.assertLessEqual(mdata["pipe_hocbf"]["C_max"], 1650.0, msg=f"{mname} Pipe-HOCBF must respect C_safe")
            self.assertEqual(mdata["pipe_hocbf"]["breach_cells"], 0.0)
            self.assertLessEqual(mdata["pipe_hocbf"]["M_comm_max"], 1650.10)
            self.assertLess(mdata["pipe_hocbf"]["J_bolza"], 0.55 * mdata["delay_blind"]["J_bolza"])

    def test_10_table11_day45_cutoff_relapse_vs_closed_loop_remission(self):
        p2 = self.p["paper2_cross_model_0_180d_benchmarks"]
        relapse_count = 0
        for mname, mdata in p2.items():
            self.assertLess(mdata["pipe_hocbf"]["T_180"], 0.01, msg=f"{mname} Pipe-HOCBF should clear T(180)")
            if mdata["pulse45_cutoff"]["T_180"] > 1000.0:
                relapse_count += 1
        self.assertGreaterEqual(relapse_count, 4)


# ==============================================================================
# 7. 6-PANEL PUBLICATION BENCHMARK FIGURE (TRIPLE-REDUNDANT COLAB RENDERING)
# ==============================================================================
def _simulate_trajectory(rhs, y0, dt, t_end, stride=10):
    y = list(y0)
    ts, ys = [0.0], [list(y)]
    n_steps = int(round(t_end / dt))
    for s in range(n_steps):
        y = rk4_step(rhs, y, s * dt, dt)
        if (s + 1) % stride == 0:
            ts.append((s + 1) * dt)
            ys.append(list(y))
    return ts, ys


def render_literature_benchmarks_6panel(payload):
    import matplotlib.pyplot as plt

    p = dict(P_NOM_JMB)
    p_dp = dict(p, K_R=math.inf, theta_I=0.0)
    T0, I0, R0, C0 = 3200.0, 0.0, 300.0, 500.0
    rhs_kuz_rve, rhs_ob21, rhs_barros21 = _build_paper1_models(p)

    # Panel (a) & (b) trajectories
    ts_kuz, ys_kuz = _simulate_trajectory(rhs_kuz_rve, [T0, C0], dt=0.01, t_end=200.0, stride=25)
    ts_dp, ys_dp = _simulate_trajectory(lambda t, y: rhs_erlang(t, y, p_dp, tau=0.0, k=2), [T0, I0, R0, 0.0, 0.0, C0], dt=0.05, t_end=500.0, stride=20)
    ts_ob, ys_ob = _simulate_trajectory(rhs_ob21, [T0, C0], dt=0.05, t_end=500.0, stride=20)
    ts_bar, ys_bar = _simulate_trajectory(rhs_barros21, [T0, C0, 0.0], dt=0.05, t_end=500.0, stride=20)
    ts_o0, ys_o0 = _simulate_trajectory(lambda t, y: rhs_erlang(t, y, p, tau=0.0, k=2), [T0, I0, R0, 0.0, 0.0, C0], dt=0.05, t_end=500.0, stride=20)
    ts_o4, ys_o4 = _simulate_trajectory(lambda t, y: rhs_erlang(t, y, p, tau=4.0, k=2), [T0, I0, R0, 0.0, 0.0, C0], dt=0.05, t_end=500.0, stride=20)

    # Effector-free blowup trajectory R(t) on {T=0, I=0, C=0} for Panel (b) inset
    ts_r50, ys_r_uncomp = _simulate_trajectory(lambda t, y: rhs_erlang(t, y, p_dp, tau=0.0, k=2), [0.0, 0.0, 300.0, 0.0, 0.0, 0.0], dt=0.05, t_end=50.0, stride=10)
    _, ys_r_comp = _simulate_trajectory(lambda t, y: rhs_erlang(t, y, p, tau=0.0, k=2), [0.0, 0.0, 300.0, 0.0, 0.0, 0.0], dt=0.05, t_end=50.0, stride=10)

    # Panel (c) V8 trajectories
    _, (t_v8_b, E_v8_b, _, _) = _simulate_kp98_v8_trajectory("delay_blind")
    _, (t_v8_p, E_v8_p, M_v8_p, _) = _simulate_kp98_v8_trajectory("pipe_hocbf")

    p2 = payload["paper2_cross_model_0_180d_benchmarks"]
    models = ["KP98_RVE", "dePillis06_Hill", "OwensBozic21_CAR", "Bodzioch25_GBM_CAR", "Proposed_PostFold_KR13k"]
    short_labels = ["KP98\nRVE", "dePillis\n06", "Owens-\nBozic 21", "Bodzioch\n25 GBM", "Proposed\nPost-Fold"]

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
    })
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.6))

    # Panel (a): Paper 1 Target T(t) trajectories
    ax = axes[0, 0]
    ax.plot(ts_kuz, [y[0] for y in ys_kuz], color="#8c564b", lw=1.8, label=r"Kuznetsov 94 ($t_{\mathrm{clr}}=1.78\;\mathrm{d}$)")
    ax.plot(ts_bar, [y[0] for y in ys_bar], color="#9467bd", lw=1.8, label=r"Barros 21 CARTmath ($15.0\;\mathrm{d}$)")
    ax.plot(ts_ob, [y[0] for y in ys_ob], color="#17becf", lw=1.8, label=r"Owens-Bozic 21 ($115.7\;\mathrm{d}$)")
    ax.plot(ts_dp, [y[0] for y in ys_dp], color="#7f7f7f", ls="--", lw=1.6, label=r"de Pillis 06 ($263.4\;\mathrm{d}$)")
    ax.plot(ts_o0, [y[0] for y in ys_o0], color="#1f77b4", lw=1.8, label=r"Proposed $\tau=0$ ($413.1\;\mathrm{d}$)")
    ax.plot(ts_o4, [y[0] for y in ys_o4], color="#d62728", lw=2.1, label=r"Proposed $\tau=4\;\mathrm{d}$ ($248.3\;\mathrm{d}$)")
    ax.set_xlim(0, 500)
    ax.set_xlabel(r"Time $t$ [days]")
    ax.set_ylabel(r"Target Tumour Burden $T(t)$ [cells/RVE]")
    ax.set_title(r"(a) Paper 1 Table 11: Target Clearance $T(t)$")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.92)

    # Panel (b): Paper 1 Effector/Memory persistence & uncompactified R(t) blowup inset
    ax = axes[0, 1]
    ax.plot(ts_kuz, [y[1] for y in ys_kuz], color="#8c564b", lw=1.6, label=r"Kuznetsov 94 $E(t)$")
    ax.plot(ts_bar, [y[1] for y in ys_bar], color="#9467bd", lw=1.7, label=r"Barros 21 $C_T(t)$")
    ax.plot(ts_bar, [y[2] for y in ys_bar], color="#e377c2", ls="-.", lw=1.7, label=r"Barros 21 Memory $C_M(t)$")
    ax.plot(ts_ob, [y[1] for y in ys_ob], color="#17becf", lw=1.7, label=r"Owens-Bozic 21 $C(t)$")
    ax.plot(ts_o0, [y[5] for y in ys_o0], color="#1f77b4", lw=1.7, label=r"Proposed $\tau=0$ $C(t)$")
    ax.plot(ts_o4, [y[5] for y in ys_o4], color="#d62728", lw=2.0, label=r"Proposed $\tau=4\;\mathrm{d}$ $C(t)$")
    ax.set_xlim(0, 500)
    ax.set_xlabel(r"Time $t$ [days]")
    ax.set_ylabel(r"Effector / Memory Cells [cells/RVE]")
    ax.set_title(r"(b) Effector Persistence & Uncompactified Blowup")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.0, framealpha=0.9)

    ax_in = ax.inset_axes([0.38, 0.36, 0.58, 0.32])
    ax_in.semilogy(ts_r50, [max(1.0, y[2]) for y in ys_r_uncomp], color="#d62728", lw=1.7, label=r"Uncomp. $R(50)=9.81\times 10^8$")
    ax_in.semilogy(ts_r50, [max(1.0, y[2]) for y in ys_r_comp], color="#2ca02c", lw=1.7, label=r"Comp. $R(50)=23{,}437$")
    ax_in.set_title(r"$T=I=C=0$ Stromal $R(t)$", fontsize=7.5)
    ax_in.tick_params(labelsize=6.8)
    ax_in.grid(alpha=0.25)
    ax_in.legend(fontsize=6.2, loc="upper left")

    # Panel (c): Paper 2 Benchmark V8 (KP98 3D ACI Control)
    ax = axes[0, 2]
    ax.plot(t_v8_b, [v / 1000.0 for v in E_v8_b], color="#d62728", lw=2.0, ls="--", label=r"Delay-Blind $E(t)$ (peak $59{,}350$)")
    ax.plot(t_v8_p, [v / 1000.0 for v in M_v8_p], color="#ff7f0e", lw=1.7, ls=":", label=r"Pipe-HOCBF $M_{\mathrm{comm}}(t)$ ($\leq 40{,}000$)")
    ax.plot(t_v8_p, [v / 1000.0 for v in E_v8_p], color="#1f77b4", lw=2.1, label=r"Pipe-HOCBF $E(t)$ (peak $37{,}209$)")
    ax.axhline(40.0, color="black", ls="-.", lw=1.3, label=r"$E_{\mathrm{safe}} = 40{,}000$ ceiling")
    ax.set_xlim(0, 90)
    ax.set_xlabel(r"Time $t$ [days]")
    ax.set_ylabel(r"Effector Pool [$\times 10^3$ cells]")
    ax.set_title(r"(c) Paper 2 V8: KP98 Delayed ACI ($\tau=2.5\;\mathrm{d}$)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.92)

    # Panel (d): Paper 2 Table 11 C_max grouped bar chart vs C_safe = 1,650
    ax = axes[1, 0]
    x_idx = list(range(len(models)))
    c_blind = [p2[m]["delay_blind"]["C_max"] for m in models]
    c_pipe = [p2[m]["pipe_hocbf"]["C_max"] for m in models]
    w_bar = 0.36
    ax.bar([i - 0.5 * w_bar for i in x_idx], c_blind, width=w_bar, color="#d62728", alpha=0.88, label=r"Delay-Blind $C_{\max}$")
    ax.bar([i + 0.5 * w_bar for i in x_idx], c_pipe, width=w_bar, color="#1f77b4", alpha=0.90, label=r"Pipe-HOCBF $C_{\max} \leq C_{\mathrm{safe}}$")
    ax.axhline(1650.0, color="black", ls="--", lw=1.4, label=r"$C_{\mathrm{safe}} = 1{,}650$ cells/RVE")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(short_labels)
    ax.set_ylabel(r"Peak Effector Density $C_{\max}$ [cells/RVE]")
    ax.set_title(r"(d) Paper 2 Table 11: $C_{\max} \leq C_{\mathrm{safe}}$ Safety")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", framealpha=0.92)

    # Panel (e): Paper 2 Table 11 Terminal T(180) Pipe-HOCBF vs Day-45 Cutoff
    ax = axes[1, 1]
    t180_pipe = [p2[m]["pipe_hocbf"]["T_180"] for m in models]
    t180_cut45 = [p2[m]["pulse45_cutoff"]["T_180"] for m in models]
    ax.bar([i - 0.5 * w_bar for i in x_idx], t180_cut45, width=w_bar, color="#ff7f0e", alpha=0.88, label=r"Day-45 Cutoff $T(180)$ (4/5 relapse)")
    ax.bar([i + 0.5 * w_bar for i in x_idx], t180_pipe, width=w_bar, color="#2ca02c", alpha=0.92, label=r"Pipe-HOCBF $T(180) = 0.00$")
    for i, val in enumerate(t180_cut45):
        ax.text(i - 0.5 * w_bar, val + 90.0, f"{val:.0f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(short_labels)
    ax.set_ylim(0, max(t180_cut45) * 1.15)
    ax.set_ylabel(r"Terminal Tumour Burden $T(180)$ [cells/RVE]")
    ax.set_title(r"(e) Paper 2 Table 11: Closed-Loop vs Day-45 Cutoff")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", framealpha=0.92)

    # Panel (f): Paper 2 Table 11 Bolza Cost J reduction (log scale)
    ax = axes[1, 2]
    j_blind = [p2[m]["delay_blind"]["J_bolza"] for m in models]
    j_pipe = [p2[m]["pipe_hocbf"]["J_bolza"] for m in models]
    ax.bar([i - 0.5 * w_bar for i in x_idx], j_blind, width=w_bar, color="#d62728", alpha=0.88, label=r"Delay-Blind Cost $J$")
    ax.bar([i + 0.5 * w_bar for i in x_idx], j_pipe, width=w_bar, color="#1f77b4", alpha=0.92, label=r"Pipe-HOCBF Cost $J$")
    ax.set_yscale("log")
    for i, (jb, jp) in enumerate(zip(j_blind, j_pipe)):
        ratio = jb / max(1e-9, jp)
        ax.text(i, max(jb, jp) * 1.15, f"{ratio:.1f}x", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(short_labels)
    ax.set_ylim(1e-3, 1.0)
    ax.set_ylabel(r"Normalized Bolza Cost $J$ (log scale)")
    ax.set_title(r"(f) Paper 2 Table 11: Cost Reduction ($2\times$--$177\times$)")
    ax.grid(axis="y", which="both", alpha=0.25)
    ax.legend(loc="lower right", framealpha=0.92)

    fig.tight_layout()

    saved_figs = []
    png_path = pathlib.Path(".") / "literature_oncology_benchmarks_6panel.png"
    pdf_path = pathlib.Path(".") / "literature_oncology_benchmarks_6panel.pdf"
    try:
        fig.savefig(png_path, dpi=220, bbox_inches="tight")
        fig.savefig(pdf_path, bbox_inches="tight")
        saved_figs.append(png_path)
    except OSError:
        pass
    if _LOCAL_SCRATCH.exists():
        s_png = _LOCAL_SCRATCH / "literature_oncology_benchmarks_6panel.png"
        s_pdf = _LOCAL_SCRATCH / "literature_oncology_benchmarks_6panel.pdf"
        if not saved_figs or s_png.resolve() != png_path.resolve():
            fig.savefig(s_png, dpi=220, bbox_inches="tight")
            fig.savefig(s_pdf, bbox_inches="tight")
            png_path, pdf_path = s_png, s_pdf

    # Triple-redundant Colab inline rendering
    plt.show()
    try:
        from IPython.display import HTML, Image, display
        display(Image(filename=str(png_path)))
        b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
        display(HTML(f'<img src="data:image/png;base64,{b64}" style="max-width:100%;"/>'))
    except Exception:
        pass
    plt.close(fig)
    return png_path, pdf_path


# ==============================================================================
# 8. MAIN ENTRYPOINT (COLAB & CLI SAFE)
# ==============================================================================
if __name__ == "__main__":
    in_ipynb = ("ipykernel" in sys.modules) or ("google.colab" in sys.modules)
    payload = compute_all_benchmarks()
    saved = save_benchmark_json(payload)
    print_benchmark_tables(payload)
    print("Saved JSON telemetry to:", ", ".join(str(p) for p in saved))

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestLiteratureOncologyBenchmarks)
    res = unittest.TextTestRunner(verbosity=2).run(suite)

    if "--verify-only" not in sys.argv:
        try:
            import matplotlib.pyplot as _plt  # noqa: F401
            png_p, pdf_p = render_literature_benchmarks_6panel(payload)
            print(f"Saved 6-panel benchmark figure: {png_p} and {pdf_p}")
        except ImportError:
            print("[Matplotlib Not Found] Skipping 6-panel figure export.")

    if not res.wasSuccessful():
        if in_ipynb:
            raise RuntimeError("Literature oncology benchmark unit tests failed.")
        sys.exit(1)
    if not in_ipynb:
        sys.exit(0)
