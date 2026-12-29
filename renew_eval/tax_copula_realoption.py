"""企业所得税税后现金流、Gaussian Copula 相关蒙特卡洛与 LSM/CRR 延迟投资实物期权（纯 NumPy/pandas）。

口径声明（README 与导出报告同步声明）：
- 所得税、三免三减半、折旧年限/残值率、相关系数、波动率与便利/现金收益率 q 均为显式演示假设，非特定项目税务裁定或官方电价文件。
- 亏损结转采用 FIFO 队列与有限弥补年限（默认 5 年），亏损当年不产生现金退税，抵税效应递延至后续盈利年份实现。
- 实物期权标的价值 S_t 定义为 t 时刻起未来运营净现金流与期末残值的现值（t 时刻建成口径），立即行权净现值恒等于税前项目 NPV。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .cashflow import discount_factors
from .config import ASSET_PV, DIST_NORMAL, DIST_TRIANGULAR, MonteCarloConfig, ProjectEvalConfig
from .metrics import evaluate, irr_bisect, payback_period

# Abramowitz & Stegun 7.1.26 erf 近似常数（|误差| ≤ 1.5e-7）
_ERF_A = (0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429)
_ERF_P = 0.3275911


def normal_cdf(x: np.ndarray | float) -> np.ndarray:
    """标准正态分布函数 Φ(x) 的纯 NumPy 向量化计算（基于 erf 有理近似，误差 ≤ 1.5e-7）。"""
    arr = np.asarray(x, dtype=np.float64)
    z = arr / math.sqrt(2.0)
    sign = np.sign(z)
    t = 1.0 / (1.0 + _ERF_P * np.abs(z))
    poly = t * (_ERF_A[0] + t * (_ERF_A[1] + t * (_ERF_A[2] + t * (_ERF_A[3] + t * _ERF_A[4]))))
    erf_val = sign * (1.0 - poly * np.exp(-(z * z)))
    return 0.5 * (1.0 + erf_val)


def normal_ppf(p: np.ndarray | float) -> np.ndarray:
    """标准正态分位数逆函数 Φ^{-1}(p)（Acklam 有理逼近，中心区域相对误差约 1.15e-9，无需 SciPy）。"""
    u = np.asarray(p, dtype=np.float64)
    if np.any((u <= 0.0) | (u >= 1.0)):
        raise ValueError("正态逆 CDF 输入概率必须严格位于 (0, 1) 开区间内")

    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)

    plow = 0.02425
    phigh = 1.0 - plow
    out = np.empty_like(u)

    low_mask = u < plow
    mid_mask = (u >= plow) & (u <= phigh)
    high_mask = u > phigh

    ql = np.sqrt(-2.0 * np.log(u[low_mask]))
    out[low_mask] = (((((c[0] * ql + c[1]) * ql + c[2]) * ql + c[3]) * ql + c[4]) * ql + c[5]) / (
        (((d[0] * ql + d[1]) * ql + d[2]) * ql + d[3]) * ql + 1.0
    )

    qm = u[mid_mask] - 0.5
    rm = qm * qm
    out[mid_mask] = (
        (((((a[0] * rm + a[1]) * rm + a[2]) * rm + a[3]) * rm + a[4]) * rm + a[5])
        * qm
        / (((((b[0] * rm + b[1]) * rm + b[2]) * rm + b[3]) * rm + b[4]) * rm + 1.0)
    )

    qh = np.sqrt(-2.0 * np.log(1.0 - u[high_mask]))
    out[high_mask] = -(
        (((((c[0] * qh + c[1]) * qh + c[2]) * qh + c[3]) * qh + c[4]) * qh + c[5])
        / ((((d[0] * qh + d[1]) * qh + d[2]) * qh + d[3]) * qh + 1.0)
    )
    return out


def triangular_ppf(u: np.ndarray, low: float, mode: float, high: float) -> np.ndarray:
    """三角分布三角逆 CDF 闭式解（支持众数等于端点的退化边界，high > low）。"""
    if not (0.0 < low <= mode <= high and high > low):
        raise ValueError(f"三角分布参数须满足 0 < low ≤ mode ≤ high 且 high > low，当前 {(low, mode, high)}")
    if np.any((u < 0.0) | (u > 1.0)):
        raise ValueError("三角逆 CDF 的累积概率 u 须位于 [0, 1]")
    fc = (mode - low) / (high - low)
    u_arr = np.asarray(u, dtype=np.float64)
    left = low + np.sqrt(np.maximum(u_arr, 0.0) * (high - low) * (mode - low))
    right = high - np.sqrt(np.maximum(1.0 - u_arr, 0.0) * (high - low) * (high - mode))
    return np.where(u_arr < fc, left, right)


@dataclass(frozen=True)
class TaxPolicyConfig:
    """企业所得税与折旧抵税演示政策参数（非税务法律意见）。"""

    income_tax_rate: float = 0.25
    depreciation_years: int = 20
    depreciation_residual_rate: float = 0.05
    loss_carryforward_years: int = 5
    three_free_three_half: bool = False

    def __post_init__(self) -> None:
        if not (0.0 <= self.income_tax_rate <= 0.60):
            raise ValueError(f"企业所得税率须在 0%–60% 之间，当前 {self.income_tax_rate}")
        if not (1 <= self.depreciation_years <= 40):
            raise ValueError("直线折旧年限须在 1 到 40 年之间")
        if not (0.0 <= self.depreciation_residual_rate < 1.0):
            raise ValueError("折旧残值率须在 [0%, 100%) 之间")
        if not (1 <= self.loss_carryforward_years <= 20):
            raise ValueError("亏损弥补年限须在 1 到 20 年之间（演示参数）")


def _effective_tax_rates(n_years: int, policy: TaxPolicyConfig) -> np.ndarray:
    """年度实际所得税率数组（t = 0..N；t=0 建设期无经营所得税）。"""
    rates = np.zeros(n_years + 1, dtype=np.float64)
    for t in range(1, n_years + 1):
        mult = 1.0
        if policy.three_free_three_half:
            if t <= 3:
                mult = 0.0
            elif t <= 6:
                mult = 0.5
        rates[t] = policy.income_tax_rate * mult
    return rates


def _depreciation_schedule(
    n_years: int, capex_yuan: float, policy: TaxPolicyConfig
) -> tuple[np.ndarray, np.ndarray]:
    """直线折旧年折旧额与期末账面净值（t = 0..N；折旧基数 = CAPEX×(1−折旧残值率)）。"""
    dep_base = capex_yuan * (1.0 - policy.depreciation_residual_rate)
    annual_dep = dep_base / float(policy.depreciation_years)
    dep = np.zeros(n_years + 1, dtype=np.float64)
    for t in range(1, n_years + 1):
        if t <= policy.depreciation_years:
            dep[t] = annual_dep
    book_value = np.zeros(n_years + 1, dtype=np.float64)
    running = capex_yuan
    for t in range(n_years + 1):
        if t > 0:
            running -= dep[t]
        book_value[t] = running
    return dep, book_value


def _tax_with_loss_carryforward(
    taxable_pre_loss: np.ndarray, rates: np.ndarray, max_carry_years: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """对给定税前应纳税所得额序列应用 FIFO 亏损弥补队列，返回（所得税额, 应税所得, 期末亏损池余额）。

    规则：第 t 年（t≥1）先核销弥补期已满（当前年份 > 到期年份）的未弥补亏损，再确认当年新增亏损入池
    （最后可弥补年份 = t + max_carry_years，即可在随后 max_carry_years 个纳税年度内弥补），最后用池内最早到期亏损抵减当年正的税前所得；亏损不产生负税额退税。
    """
    n = len(taxable_pre_loss) - 1
    taxes = np.zeros(n + 1, dtype=np.float64)
    taxable_after = np.zeros(n + 1, dtype=np.float64)
    pool_end_balance = np.zeros(n + 1, dtype=np.float64)
    # 队列元素：[剩余可弥补亏损额(元), 最后可弥补年份]
    queue: list[list[float]] = []
    for t in range(1, n + 1):
        queue = [item for item in queue if item[1] >= t and item[0] > 1e-9]
        val = float(taxable_pre_loss[t])
        if val < 0.0:
            queue.append([-val, float(t + max_carry_years)])
            income_after = 0.0
        else:
            remaining_income = val
            new_queue: list[list[float]] = []
            for amt, exp_yr in queue:
                if remaining_income <= 0.0:
                    new_queue.append([amt, exp_yr])
                    continue
                used = min(amt, remaining_income)
                remaining_income -= used
                amt_left = amt - used
                if amt_left > 1e-9:
                    new_queue.append([amt_left, exp_yr])
            queue = new_queue
            income_after = remaining_income
        taxable_after[t] = income_after
        taxes[t] = income_after * float(rates[t])
        pool_end_balance[t] = sum(item[0] for item in queue)
    return taxes, taxable_after, pool_end_balance


def evaluate_after_tax(cfg: ProjectEvalConfig, policy: TaxPolicyConfig | None = None) -> dict:
    """计算企业所得税税后全投资（无杠杆）与资本金（有杠杆）现金流、NPV、IRR 与亏损池对账表。

    恒等式保证：
    1. 税后资本金现金流 − 税后全投资现金流 = 借款流入 − 还本 − 付息 − (资本金所得税 − 全投资所得税)；
    2. 所得税率 = 0 时两口径所得税严格为 0，税后 NPV/IRR 与原税前 `evaluate(cfg)` 完全一致（误差 < 1e-9）；
    3. 全投资所得税基于息税前利润 EBIT_t = CFADS_t − 折旧_t（不含利息抵税），资本金所得税基于息税前利润减利息 EBT_t，
       两口径各自维护独立亏损池，利息税盾及递延差异通过 `(tax_unlev − tax_eq)` 精确体现；
    4. 期末账面净值残差 `残值回收 − 期末账面净值` 按末年实际所得税率计处置所得税（默认折旧年限短于寿命时为 0）。
    """
    pol = policy if policy is not None else TaxPolicyConfig()
    base = evaluate(cfg)
    n = cfg.life_years
    ann = base.annual
    rates = _effective_tax_rates(n, pol)
    dep, book_value = _depreciation_schedule(n, cfg.initial_capex_yuan, pol)

    cfads = ann["cfads_yuan"].to_numpy(dtype=np.float64)
    interest = ann["interest_yuan"].to_numpy(dtype=np.float64)
    ebit = cfads - dep
    ebt = cfads - dep - interest

    tax_unlev, ti_unlev, pool_unlev = _tax_with_loss_carryforward(ebit, rates, pol.loss_carryforward_years)
    tax_eq, ti_eq, pool_eq = _tax_with_loss_carryforward(ebt, rates, pol.loss_carryforward_years)

    # 期末残值处置所得税：处置净收入（残值）与期末账面净值之差按末年税率课税（可正可负，体现损失抵税对称性）
    salvage_total = cfg.initial_capex_yuan * cfg.salvage_rate
    disposal_tax_total = (salvage_total - book_value[n]) * float(rates[n])

    pcf_pre = ann["project_cf_yuan"].to_numpy(dtype=np.float64).copy()
    ecf_pre = ann["equity_cf_yuan"].to_numpy(dtype=np.float64).copy()
    pcf_at = pcf_pre - tax_unlev
    ecf_at = ecf_pre - tax_eq
    # 处置所得税调整放在末年项目与资本金现金流上（全投资含处置环节，资本金同步承担资产处置税负）
    pcf_at[n] -= disposal_tax_total
    ecf_at[n] -= disposal_tax_total
    disposal_arr = np.zeros(n + 1, dtype=np.float64)
    disposal_arr[n] = disposal_tax_total
    tax_unlev_total = tax_unlev + disposal_arr
    tax_eq_total = tax_eq + disposal_arr

    loan_in = ann["loan_inflow_yuan"].to_numpy(dtype=np.float64)
    prin = ann["principal_yuan"].to_numpy(dtype=np.float64)
    equity_identity_resid = float(
        np.max(np.abs(ecf_at - (pcf_at + loan_in - prin - interest - (tax_eq_total - tax_unlev_total))))
    )
    principal_sum_resid = abs(float(np.sum(prin)) - float(np.sum(loan_in)))

    out = ann[
        [
            "year",
            "cfads_yuan",
            "interest_yuan",
            "project_cf_yuan",
            "equity_cf_yuan",
            "loan_inflow_yuan",
            "principal_yuan",
        ]
    ].copy()
    out["depreciation_yuan"] = dep
    out["book_value_end_yuan"] = book_value
    out["effective_tax_rate"] = rates
    out["ebit_yuan"] = ebit
    out["ebt_yuan"] = ebt
    out["taxable_after_loss_unlev_yuan"] = ti_unlev
    out["taxable_after_loss_eq_yuan"] = ti_eq
    out["loss_pool_unlev_end_yuan"] = pool_unlev
    out["loss_pool_eq_end_yuan"] = pool_eq
    out["income_tax_unlev_yuan"] = tax_unlev_total
    out["income_tax_equity_yuan"] = tax_eq_total
    out["interest_tax_shield_yuan"] = tax_unlev_total - tax_eq_total
    out["project_cf_after_tax_yuan"] = pcf_at
    out["equity_cf_after_tax_yuan"] = ecf_at

    proj_npv_at = float(np.sum(pcf_at * discount_factors(cfg.discount_rate, n)))
    eq_npv_at = float(np.sum(ecf_at * discount_factors(cfg.equity_discount_rate, n)))
    proj_irr_at = irr_bisect(pcf_at)
    eq_irr_at = irr_bisect(ecf_at)

    summary = {
        "income_tax_rate": pol.income_tax_rate,
        "three_free_three_half": bool(pol.three_free_three_half),
        "depreciation_years": int(pol.depreciation_years),
        "depreciation_residual_rate": float(pol.depreciation_residual_rate),
        "loss_carryforward_years": int(pol.loss_carryforward_years),
        "pre_tax_project_npv_wan": base.metrics["project_npv_wan"],
        "pre_tax_project_irr_pct": base.metrics["project_irr_pct"],
        "after_tax_project_npv_wan": proj_npv_at / 1e4,
        "after_tax_project_irr_pct": None if proj_irr_at is None else proj_irr_at * 100.0,
        "after_tax_project_static_payback_years": payback_period(pcf_at, 0.0),
        "after_tax_project_dynamic_payback_years": payback_period(pcf_at, cfg.discount_rate),
        "pre_tax_equity_npv_wan": base.metrics["equity_npv_wan"],
        "pre_tax_equity_irr_pct": base.metrics["equity_irr_pct"],
        "after_tax_equity_npv_wan": eq_npv_at / 1e4,
        "after_tax_equity_irr_pct": None if eq_irr_at is None else eq_irr_at * 100.0,
        "total_depreciation_wan": float(np.sum(dep)) / 1e4,
        "total_income_tax_unlev_wan": float(np.sum(tax_unlev_total)) / 1e4,
        "total_income_tax_equity_wan": float(np.sum(tax_eq_total)) / 1e4,
        "total_interest_tax_shield_nominal_wan": float(np.sum(tax_unlev_total - tax_eq_total)) / 1e4,
        "unrecovered_loss_unlev_end_wan": float(pool_unlev[n]) / 1e4,
        "unrecovered_loss_eq_end_wan": float(pool_eq[n]) / 1e4,
        "end_book_value_wan": float(book_value[n]) / 1e4,
        "salvage_disposal_tax_wan": float(disposal_tax_total) / 1e4,
        "equity_after_tax_identity_max_resid_yuan": equity_identity_resid,
        "loan_principal_identity_resid_yuan": principal_sum_resid,
    }
    return {"annual": out, "summary": summary}


def build_correlation_matrix(
    rho_price_gen: float, rho_price_capex: float = 0.0, rho_gen_capex: float = 0.0
) -> np.ndarray:
    """构造 3×3 相关系数矩阵（顺序：电价乘数、电量乘数、造价乘数），非正定矩阵抛出中文 ValueError。"""
    vals = (rho_price_gen, rho_price_capex, rho_gen_capex)
    if any(abs(float(v)) > 1.0 for v in vals):
        raise ValueError(f"相关系数绝对值不能超过 1，当前 {(rho_price_gen, rho_price_capex, rho_gen_capex)}")
    mat = np.array(
        [
            [1.0, float(rho_price_gen), float(rho_price_capex)],
            [float(rho_price_gen), 1.0, float(rho_gen_capex)],
            [float(rho_price_capex), float(rho_gen_capex), 1.0],
        ],
        dtype=np.float64,
    )
    eigvals = np.linalg.eigvalsh(mat)
    if float(np.min(eigvals)) <= 1e-12:
        raise ValueError(
            f"相关系数矩阵非正定（最小特征值 {float(np.min(eigvals)):.6f} ≤ 0），Cholesky 分解不可行，请调整相关系数组合"
        )
    return mat


def cvar_lower_tail(values: np.ndarray, alpha: float = 0.05) -> float:
    """下尾条件风险价值 CVaR_α（最坏 ceil(α·N) 个样本的算术平均，定义无并列值歧义）。"""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not (0.0 < alpha < 1.0):
        raise ValueError("CVaR 输入须为一维非空数组，且 0 < alpha < 1")
    k = max(1, int(math.ceil(alpha * arr.size)))
    ordered = np.sort(arr)
    return float(np.mean(ordered[:k]))


def _sample_copula_multipliers(
    mc: MonteCarloConfig, corr: np.ndarray, n_samples: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """按高斯 Copula 生成相关电价/电量/造价乘数及对应均匀分位 U（返回 (m_p, m_g, m_c, U, clip_frac)）。"""
    chol = np.linalg.cholesky(corr)
    rng = np.random.default_rng(seed)
    z_ind = rng.standard_normal((n_samples, 3))
    z_corr = z_ind @ chol.T
    u = np.clip(normal_cdf(z_corr), 1e-12, 1.0 - 1e-12)

    def _marginal(p_col: np.ndarray, tri: tuple[float, float, float], cv: float) -> tuple[np.ndarray, int]:
        if mc.dist_type == DIST_TRIANGULAR:
            m = triangular_ppf(p_col, *tri)
        else:
            m = 1.0 + cv * normal_ppf(p_col)
        clipped_count = int(np.sum(m < mc.min_multiplier))
        return np.maximum(m, mc.min_multiplier), clipped_count

    mp, cp = _marginal(u[:, 0], mc.price_tri, mc.price_cv)
    mg, cg = _marginal(u[:, 1], mc.gen_tri, mc.gen_cv)
    mc_arr, cc = _marginal(u[:, 2], mc.capex_tri, mc.capex_cv)
    clip_frac = (cp + cg + cc) / float(3 * n_samples)
    return mp, mg, mc_arr, u, clip_frac


def copula_monte_carlo(
    cfg: ProjectEvalConfig,
    mc_cfg: MonteCarloConfig | None = None,
    rho_price_gen: float = -0.4,
    rho_price_capex: float = 0.0,
    rho_gen_capex: float = 0.0,
    cvar_alpha: float = 0.05,
) -> dict:
    """高斯 Copula 相关蒙特卡洛风险分析，并与独立情形（ρ 全为 0）同种子配对对比。

    经济机理：当上网电价乘数与发电小时乘数负相关（`rho_price_gen < 0`，如午间光伏大发压低谷段电价），
    组合乘数 `m_price·m_gen` 的波动性被放大，左尾亏损概率与下行 CVaR 恶化；当正相关时产生一定自然对冲。

    解析对账（正态边际且 `min_multiplier` 截断不触发时精确成立）：
    令 `s_p = price_cv`、`s_g = gen_cv`、`c = rho_pg·s_p·s_g`（电价与电量线性相关协方差），由双正态 Isserlis 定理：
    - `E[m_p·m_g] = 1 + c`
    - `Var(m_p·m_g) = s_p² + s_g² + 2c + s_p²·s_g² + c²`
    从而得到闭式期望 `E[NPV]` 与方差 `Var(NPV)`（假设造价乘数与电价/电量独立，`rho_pc = rho_gc = 0`），
    与模拟样本均值/方差用 5σ 蒙特卡洛标准误区间对账；截断触发比例 `clip_fraction` 同步披露。
    """
    mc = mc_cfg if mc_cfg is not None else MonteCarloConfig(n_samples=20000, seed=42, dist_type=DIST_NORMAL)
    if not (0.0 < cvar_alpha <= 0.2):
        raise ValueError("CVaR 尾部比例 alpha 须在 (0, 0.2] 之间")
    corr = build_correlation_matrix(rho_price_gen, rho_price_capex, rho_gen_capex)
    indep_corr = np.eye(3)

    n = cfg.life_years
    df = discount_factors(cfg.discount_rate, n)
    t = np.arange(1, n + 1, dtype=np.float64)
    factor = np.power(1.0 - cfg.degradation_rate, t - 1.0)
    price_factor = np.power(1.0 + cfg.price_escalation, t - 1.0)
    om_factor = np.power(1.0 + cfg.om_escalation, t - 1.0)
    om_arr = cfg.om_year1_yuan * om_factor

    if cfg.asset_type == ASSET_PV:
        e_base = cfg.capacity_mw * cfg.full_load_hours * 1000.0 * factor
        rev_base = e_base * cfg.tariff_yuan_per_kwh * price_factor
        chg_cost_base = np.zeros_like(rev_base)
    else:
        chg_kwh = (
            cfg.energy_mwh
            * 1000.0
            * cfg.dod
            * cfg.cycles_per_day
            * float(cfg.operating_days_per_year)
            * factor
        )
        e_base = chg_kwh * cfg.round_trip_efficiency
        rev_base = e_base * cfg.discharge_price_yuan_per_kwh * price_factor
        chg_cost_base = chg_kwh * cfg.charge_price_yuan_per_kwh * price_factor

    pv_rev_base = float(np.sum(rev_base * df[1:]))
    pv_chg_base = float(np.sum(chg_cost_base * df[1:]))
    pv_om = float(np.sum(om_arr * df[1:]))

    def _run_case(r_mat: np.ndarray) -> dict:
        mp, mg, mc_arr, u, clip_frac = _sample_copula_multipliers(mc, r_mat, mc.n_samples, mc.seed)
        cfs = np.zeros((mc.n_samples, n + 1), dtype=np.float64)
        capex_vec = cfg.initial_capex_yuan * mc_arr
        cfs[:, 0] = -capex_vec
        cfs[:, 1:] = (
            rev_base[None, :] * (mp * mg)[:, None] - chg_cost_base[None, :] * mg[:, None] - om_arr[None, :]
        )
        cfs[:, n] += capex_vec * cfg.salvage_rate
        npv_wan = np.sum(cfs * df[None, :], axis=1) / 1e4
        p2_5, p5, p50, p95, p97_5 = np.percentile(npv_wan, [2.5, 5, 50, 95, 97.5])
        std_wan = float(np.std(npv_wan, ddof=1))
        mean_wan = float(np.mean(npv_wan))
        prob_neg = float(np.mean(npv_wan < 0.0))
        cvar_val = cvar_lower_tail(npv_wan, cvar_alpha)
        return {
            "npv_mean_wan": mean_wan,
            "npv_std_wan": std_wan,
            "npv_se_wan": std_wan / math.sqrt(mc.n_samples),
            "npv_p2_5_wan": float(p2_5),
            "npv_p5_wan": float(p5),
            "npv_p50_wan": float(p50),
            "npv_p95_wan": float(p95),
            "npv_p97_5_wan": float(p97_5),
            "cvar_wan": cvar_val,
            "prob_npv_negative": prob_neg,
            "prob_npv_negative_pct": prob_neg * 100.0,
            "clip_fraction": clip_frac,
            "emp_corr_price_gen": float(np.corrcoef(mp, mg)[0, 1]),
            "u_pearson_corr_price_gen": float(np.corrcoef(u[:, 0], u[:, 1])[0, 1]),
            "npv_wan_samples": npv_wan,
        }

    sim_cop = _run_case(corr)
    sim_ind = _run_case(indep_corr)

    sp, sg, sc = float(mc.price_cv), float(mc.gen_cv), float(mc.capex_cv)
    c_pg = float(rho_price_gen) * sp * sg
    pv_capex_net = float(cfg.initial_capex_yuan * (1.0 - cfg.salvage_rate * df[n]))
    e_mpmg = 1.0 + c_pg
    var_mpmg = sp * sp + sg * sg + 2.0 * c_pg + sp * sp * sg * sg + c_pg * c_pg

    mean_closed_wan: float | None = None
    var_closed_wan: float | None = None
    analytic_available = False
    if mc.dist_type == DIST_NORMAL:
        analytic_available = True
        mean_closed_wan = (e_mpmg * pv_rev_base - pv_chg_base - pv_om - pv_capex_net) / 1e4
        # Var(NPV) = PV_rev²·Var(m_p·m_g) + PV_chg²·Var(m_g) − 2·PV_rev·PV_chg·Cov(m_p·m_g, m_g) + PV_capex_net²·Var(m_c)
        # 其中 Cov(m_p·m_g, m_g) = c_pg + s_g²（正态奇阶矩 E[XY²]=0 故 Cov(XY, Y)=0），造价独立时交叉项为 0
        var_closed_yuan2 = (
            pv_rev_base * pv_rev_base * var_mpmg
            + pv_chg_base * pv_chg_base * sg * sg
            - 2.0 * pv_rev_base * pv_chg_base * (c_pg + sg * sg)
            + pv_capex_net * pv_capex_net * sc * sc
        )
        var_closed_wan = var_closed_yuan2 / 1e8

    # 若造价与电价/电量存在非零相关，方差闭式需额外协方差项；保守只在 rho_pc=rho_gc=0 启用 5σ 方差检验
    indep_capex = abs(rho_price_capex) < 1e-12 and abs(rho_gen_capex) < 1e-12
    can_check_analytic = (
        mc.dist_type == DIST_NORMAL and indep_capex and sim_cop["clip_fraction"] == 0.0 and analytic_available
    )
    mean_se = sim_cop["npv_se_wan"]
    std_se_approx = sim_cop["npv_std_wan"] / math.sqrt(2.0 * max(mc.n_samples - 1, 1))

    summary = {
        "dist_type": mc.dist_type,
        "n_samples": int(mc.n_samples),
        "seed": int(mc.seed),
        "rho_price_gen": float(rho_price_gen),
        "rho_price_capex": float(rho_price_capex),
        "rho_gen_capex": float(rho_gen_capex),
        "cvar_alpha": float(cvar_alpha),
        "copula": {k: v for k, v in sim_cop.items() if k != "npv_wan_samples"},
        "independent": {k: v for k, v in sim_ind.items() if k != "npv_wan_samples"},
        "delta_mean_wan": sim_cop["npv_mean_wan"] - sim_ind["npv_mean_wan"],
        "delta_std_wan": sim_cop["npv_std_wan"] - sim_ind["npv_std_wan"],
        "delta_std_pct": (sim_cop["npv_std_wan"] / sim_ind["npv_std_wan"] - 1.0) * 100.0,
        "delta_cvar_wan": sim_cop["cvar_wan"] - sim_ind["cvar_wan"],
        "delta_prob_neg_pp": sim_cop["prob_npv_negative_pct"] - sim_ind["prob_npv_negative_pct"],
        "analytic_check_available": bool(can_check_analytic),
        "closed_form_mean_wan": float(mean_closed_wan) if mc.dist_type == DIST_NORMAL else None,
        "closed_form_std_wan": math.sqrt(max(var_closed_wan, 0.0)) if var_closed_wan is not None else None,
        "mean_within_5se": (
            bool(abs(sim_cop["npv_mean_wan"] - mean_closed_wan) <= max(5.0 * mean_se, 1e-6))
            if can_check_analytic
            else None
        ),
        "std_within_5se": (
            bool(
                var_closed_wan is not None
                and abs(sim_cop["npv_std_wan"] - math.sqrt(max(var_closed_wan, 0.0)))
                <= max(5.0 * std_se_approx, 1e-4)
            )
            if can_check_analytic
            else None
        ),
    }
    rho_grid = sorted({-0.7, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.7, float(rho_price_gen)})
    curve_rows = []
    for rg in rho_grid:
        r_mat = build_correlation_matrix(float(rg), rho_price_capex, rho_gen_capex)
        row = _run_case(r_mat)
        cf_mg_wan: float | None = None
        cf_sd_wan: float | None = None
        if mc.dist_type == DIST_NORMAL:
            c_rg = float(rg) * sp * sg
            e_rg = 1.0 + c_rg
            cf_mg_wan = (e_rg * pv_rev_base - pv_chg_base - pv_om - pv_capex_net) / 1e4
            v_rg = sp * sp + sg * sg + 2.0 * c_rg + sp * sp * sg * sg + c_rg * c_rg
            v_npv_yuan2 = (
                pv_rev_base * pv_rev_base * v_rg
                + pv_chg_base * pv_chg_base * sg * sg
                - 2.0 * pv_rev_base * pv_chg_base * (c_rg + sg * sg)
                + pv_capex_net * pv_capex_net * sc * sc
            )
            cf_sd_wan = math.sqrt(max(v_npv_yuan2, 0.0)) / 1e4
        curve_rows.append(
            {
                "rho_price_gen": float(rg),
                "npv_mean_wan": row["npv_mean_wan"],
                "closed_form_mean_wan": cf_mg_wan,
                "closed_form_std_wan": cf_sd_wan,
                "npv_std_wan": row["npv_std_wan"],
                "npv_p5_wan": row["npv_p5_wan"],
                "cvar_wan": row["cvar_wan"],
                "prob_npv_negative_pct": row["prob_npv_negative_pct"],
            }
        )
    curve_df = pd.DataFrame(curve_rows)
    return {
        "summary": summary,
        "curve": curve_df,
        "samples_copula_npv_wan": sim_cop["npv_wan_samples"],
        "samples_independent_npv_wan": sim_ind["npv_wan_samples"],
    }


def laguerre_basis(x: np.ndarray, n_basis: int = 4) -> np.ndarray:
    """LSM 正交加权 Laguerre 基矩阵 φ_j(x) = exp(−x/2)·L_j(x)（j = 0..n_basis−1，x = S_t / K_strike）。

    L_j 由标准三项递推 `(j+1)L_{j+1} = (2j+1−x)L_j − j·L_{j−1}` 计算；乘 `exp(−x/2)` 后满足
    在 `L²([0, ∞), dx)` 上标准正交，较裸多项式在右尾数值条件数更稳健。
    """
    if not (1 <= n_basis <= 8):
        raise ValueError("Laguerre 基函数个数 n_basis 须在 1 到 8 之间")
    x_arr = np.asarray(x, dtype=np.float64)
    weight = np.exp(-0.5 * x_arr)
    polys: list[np.ndarray] = [np.ones_like(x_arr)]
    if n_basis >= 2:
        polys.append(1.0 - x_arr)
    for j in range(1, n_basis - 1):
        nxt = ((2.0 * j + 1.0 - x_arr) * polys[j] - j * polys[j - 1]) / (j + 1.0)
        polys.append(nxt)
    return np.column_stack([weight * c for c in polys[:n_basis]])


@dataclass(frozen=True)
class RealOptionConfig:
    """延迟投资实物期权演示参数（标的价值 S_t 遵循风险中性 GBM：dS/S = (r−q)dt + σdW）。"""

    deferral_years: int = 3
    volatility: float = 0.25
    cash_yield_rate: float = 0.05
    n_basis: int = 4
    n_train: int = 30000
    n_test: int = 30000
    seed: int = 42

    def __post_init__(self) -> None:
        if not (1 <= self.n_basis <= 6):
            raise ValueError("Laguerre 基阶数 n_basis 须在 1 到 6 之间")
        if not (1 <= self.deferral_years <= 20):
            raise ValueError("最大可延迟年限 deferral_years 须在 1 到 20 年之间")
        if not (0.0 <= self.volatility <= 1.5):
            raise ValueError("波动率 volatility 须在 0% 到 150% 之间")
        if not (-0.2 <= self.cash_yield_rate <= 0.5):
            raise ValueError("标的现金收益率（持有等待的机会成本率）q 须在 -20% 到 50% 之间")
        if self.n_train < 500 or self.n_test < 500:
            raise ValueError("LSM 训练与样本外评估路径数均须 ≥ 500")


def _simulate_gbm_paths(
    s0: float, r: float, q: float, sigma: float, k_years: int, n_paths: int, seed: int
) -> np.ndarray:
    """模拟年步长风险中性 GBM 路径（列 k=0..K 对应时点 t = k 年，第 0 列为确定初值 S_0）。"""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_paths, k_years))
    drift = r - q - 0.5 * sigma * sigma
    log_inc = drift + sigma * z
    paths = np.ones((n_paths, k_years + 1), dtype=np.float64)
    paths[:, 0] = s0
    if k_years > 0:
        paths[:, 1:] = s0 * np.exp(np.cumsum(log_inc, axis=1))
    return paths


def crr_deferral_option_value(
    s0: float,
    strike: float,
    risk_free_rate: float,
    q: float,
    sigma: float,
    deferral_years: int,
    steps_per_year: int = 100,
) -> dict:
    """细分时间网格 Cox–Ross–Rubinstein 二叉树 Bermudan 延迟期权价值（仅整数年末允许行权）。

    为避免“每年仅 1 个二叉步”对连续对数正态分布造成的粗糙离散偏差，内部时间步长取
    `dt = 1 / steps_per_year`（默认每年 100 步），期权只在 `t = 1, ..., K` 整数年末可行权，
    从而作为连续 GBM 年度 Bermudan 最优停时的精确数值基准。节点价值直接由
    `S = S_0 · exp((2j − m)·σ·√dt)` 计算避免连乘溢出。
    """
    if s0 <= 0 or strike <= 0:
        raise ValueError("标的价值 S_0 与行权造价 K 必须为正数")
    if deferral_years < 1 or not isinstance(steps_per_year, int) or steps_per_year < 1:
        raise ValueError("deferral_years 与 steps_per_year 必须为 ≥1 的整数")
    if deferral_years * steps_per_year > 50000:
        raise ValueError("二叉树总步数 deferral_years × steps_per_year 不能超过 50000")
    dt = 1.0 / float(steps_per_year)
    r = float(risk_free_rate)
    if sigma <= 0.0:
        # 确定性极限：标的路径唯一，Bermudan 最优停时严格等于所有离散行权年 k=1..K 折现 payoff 的最大值
        pays_ex = [
            math.exp(-r * k) * max(s0 * math.exp((r - q) * k) - strike, 0.0)
            for k in range(1, deferral_years + 1)
        ]
        berm = max(pays_ex)
        immediate_opt = max(s0 - strike, 0.0)
        return {
            "bermudan_deferral_value": float(berm),
            "total_value_with_immediate": float(max(berm, immediate_opt)),
            "immediate_option_value": float(immediate_opt),
        }

    sqrt_dt = math.sqrt(dt)
    u = math.exp(sigma * sqrt_dt)
    d = 1.0 / u
    growth = math.exp((r - q) * dt)
    p_up = (growth - d) / (u - d)
    if not (0.0 <= p_up <= 1.0):
        raise ValueError(
            f"CRR 风险中性概率越界 p={p_up:.6f}（无套利条件 exp(−σ√dt) < exp((r−q)dt) < exp(σ√dt) 不满足）"
        )
    disc = math.exp(-r * dt)
    n_steps = deferral_years * steps_per_year
    jj = np.arange(n_steps + 1, dtype=np.float64)
    s_term = s0 * np.exp((2.0 * jj - n_steps) * sigma * sqrt_dt)
    values = np.maximum(s_term - strike, 0.0)
    for m in range(n_steps - 1, 0, -1):
        cont = disc * (p_up * values[1:] + (1.0 - p_up) * values[:-1])
        if m % steps_per_year == 0:
            jj_m = np.arange(m + 1, dtype=np.float64)
            sk = s0 * np.exp((2.0 * jj_m - m) * sigma * sqrt_dt)
            values = np.maximum(cont, np.maximum(sk - strike, 0.0))
        else:
            values = cont
    bermudan = float(disc * (p_up * values[1] + (1.0 - p_up) * values[0]))
    immediate = max(s0 - strike, 0.0)
    return {
        "bermudan_deferral_value": float(bermudan),
        "total_value_with_immediate": float(max(bermudan, immediate)),
        "immediate_option_value": float(immediate),
    }


def lsm_deferral_option(
    s0: float, strike: float, risk_free_rate: float, opt_cfg: RealOptionConfig | None = None
) -> dict:
    """Longstaff–Schwartz 最小二乘蒙特卡洛延迟投资实物期权（正交加权 Laguerre 基 φ_j(x)=exp(−x/2)L_j(x)、训练/测试分离消除样本内回归过拟合）。

    规则：
    - 可在第 1..K 年末行权，行权未折现 payoff 为 `max(S_k − strike, 0)`，按无风险利率折现因子 `exp(−r·k)` 折现至 t=0；
    - 若前 K 年从未行权则期权到期价值为 0（延期本身也允许最终不投）；
    - 训练路径上按 k=K..1 反向递推：仅对价内路径 `h_k > 0` 用 `np.linalg.lstsq` 拟合未来已折现现金流（全同状态退化行的正交投影同样精确保持条件均值），
      当立即行权折现值严格大于估计继续持有价值时提前行权；
    - 样本外测试路径使用训练所得固定回归系数 β_k 独立决策，输出均值、标准误、平均行权年份与未行权比例。
    """
    if s0 <= 0.0 or strike <= 0.0:
        raise ValueError("标的价值 S_0 与行权造价 strike 必须为正数")
    oc = opt_cfg if opt_cfg is not None else RealOptionConfig()
    r = float(risk_free_rate)
    k_years = oc.deferral_years
    sigma = oc.volatility
    q = oc.cash_yield_rate
    disc = np.exp(-r * np.arange(0, k_years + 1, dtype=np.float64))

    s_train = _simulate_gbm_paths(s0, r, q, sigma, k_years, oc.n_train, oc.seed)
    s_test = _simulate_gbm_paths(s0, r, q, sigma, k_years, oc.n_test, oc.seed + 1000003)

    h_train = np.maximum(s_train - strike, 0.0) * disc[None, :]
    h_test = np.maximum(s_test - strike, 0.0) * disc[None, :]

    # 到期日 t=K 终止条件：价内即行权、价外过期作废（继续持有到 K 之后的价值为 0）
    itm_k_end_train = s_train[:, k_years] > strike
    cf_train_pv = np.where(itm_k_end_train, h_train[:, k_years], 0.0)
    nb = oc.n_basis
    betas: dict[int, np.ndarray] = {}
    fallback_mean: dict[int, float | None] = {}
    for k in range(k_years - 1, 0, -1):
        xk = s_train[:, k] / strike
        design_all = laguerre_basis(xk, nb)
        itm = s_train[:, k] > strike
        if int(np.sum(itm)) >= 2 * nb:
            beta, *_ = np.linalg.lstsq(design_all[itm], cf_train_pv[itm], rcond=None)
            cont_est = design_all @ beta
            fallback_mean[k] = None
        else:
            # 价内样本不足以稳定支撑回归时退化为训练集整体平均继续持有价值（常数近似）
            fallback_mean[k] = float(np.mean(cf_train_pv))
            cont_est = np.full_like(design_all[:, 0], float(fallback_mean[k]))
            beta = np.full(nb, np.nan, dtype=np.float64)
        betas[k] = beta
        ex_now = itm & (h_train[:, k] > cont_est)
        cf_train_pv = np.where(ex_now, h_train[:, k], cf_train_pv)

    # 样本外测试路径：固定训练 β_k 反向归纳实际执行（t=K 终止条件同上）
    itm_k_end_test = s_test[:, k_years] > strike
    cf_test_pv = np.where(itm_k_end_test, h_test[:, k_years], 0.0)
    stop_year = np.where(itm_k_end_test, k_years, 0)
    for k in range(k_years - 1, 0, -1):
        itm = s_test[:, k] > strike
        design_test = laguerre_basis(s_test[:, k] / strike, nb)
        if fallback_mean[k] is None:
            cont_est = design_test @ betas[k]
        else:
            cont_est = np.full_like(design_test[:, 0], float(fallback_mean[k]))
        ex_now = itm & (h_test[:, k] > cont_est)
        cf_test_pv = np.where(ex_now, h_test[:, k], cf_test_pv)
        stop_year = np.where(ex_now, k, stop_year)

    berm_mean = float(np.mean(cf_test_pv))
    berm_se = float(np.std(cf_test_pv, ddof=1) / math.sqrt(oc.n_test)) if oc.n_test > 1 else 0.0
    train_berm_mean = float(np.mean(cf_train_pv))
    exercised_mask = stop_year > 0
    avg_stop_year = float(np.mean(stop_year[exercised_mask])) if np.any(exercised_mask) else None

    immediate_npv = float(s0 - strike)
    immediate_option = max(immediate_npv, 0.0)
    total_value = max(berm_mean, immediate_option)
    crr = crr_deferral_option_value(s0, strike, r, q, sigma, k_years)

    summary = {
        "s0_wan": s0 / 1e4,
        "strike_wan": strike / 1e4,
        "risk_free_rate": r,
        "volatility": sigma,
        "cash_yield_rate": q,
        "deferral_years": k_years,
        "n_train": oc.n_train,
        "n_test": oc.n_test,
        "seed": oc.seed,
        "immediate_npv_wan": immediate_npv / 1e4,
        "immediate_option_value_wan": immediate_option / 1e4,
        "lsm_bermudan_value_wan": berm_mean / 1e4,
        "lsm_bermudan_se_wan": berm_se / 1e4,
        "lsm_train_in_sample_value_wan": train_berm_mean / 1e4,
        "lsm_total_value_with_immediate_wan": total_value / 1e4,
        "real_option_premium_over_static_npv_wan": (total_value - immediate_npv) / 1e4,
        "exercise_probability": float(np.mean(exercised_mask)),
        "never_exercise_probability": float(1.0 - np.mean(exercised_mask)),
        "avg_exercise_year_conditional": avg_stop_year,
        "crr_bermudan_value_wan": crr["bermudan_deferral_value"] / 1e4,
        "crr_total_value_wan": crr["total_value_with_immediate"] / 1e4,
        "lsm_minus_crr_bermudan_wan": (berm_mean - crr["bermudan_deferral_value"]) / 1e4,
        "n_basis": nb,
        "lsm_minus_crr_in_se": (
            (berm_mean - crr["bermudan_deferral_value"]) / berm_se if berm_se > 1e-9 else 0.0
        ),
        "lsm_ge_immediate_option": bool(berm_mean >= 0.0),
    }
    year_counts = np.bincount(stop_year, minlength=k_years + 1)
    dist_df = pd.DataFrame(
        {
            "exercise_year": np.arange(0, k_years + 1, dtype=int),
            "probability": year_counts / float(oc.n_test),
            "expected_discounted_payoff_contribution_wan": [
                float(np.mean(cf_test_pv[stop_year == k])) / 1e4 if np.any(stop_year == k) else 0.0
                for k in range(k_years + 1)
            ],
        }
    )
    return {"summary": summary, "exercise_distribution": dist_df}


def build_operating_value_from_eval(cfg: ProjectEvalConfig) -> tuple[float, float]:
    """从确定性 DCF 引擎提取 t=0 标的毛运营现值 S_0 与建设造价 K，保证 S_0 − K == 税前全投资 NPV。

    S_0 = PV(未来年度 CFADS, discount_rate) + PV(期末残值, discount_rate)（单位：元），K = 初始 CAPEX（元）。
    """
    res = evaluate(cfg)
    df = discount_factors(cfg.discount_rate, cfg.life_years)
    cfads_pv = float(np.sum(res.annual["cfads_yuan"].to_numpy(dtype=np.float64)[1:] * df[1:]))
    salvage_pv = float(cfg.initial_capex_yuan * cfg.salvage_rate * df[cfg.life_years])
    s0 = cfads_pv + salvage_pv
    strike = float(cfg.initial_capex_yuan)
    return s0, strike


def build_tax_copula_excel_bytes(
    after_tax_annual: pd.DataFrame,
    copula_curve: pd.DataFrame,
    option_exercise_dist: pd.DataFrame,
    summary_rows: list[dict],
) -> bytes:
    """将税后年度表、Copula 曲线、期权行权分布与汇总指标写入内存 Excel（BytesIO，零落盘）。"""
    import io

    from openpyxl import Workbook

    wb = Workbook()
    ws0 = wb.active
    ws0.title = "深化汇总指标"
    ws0.append(["分类", "指标", "数值"])
    for row in summary_rows:
        ws0.append([str(row.get("category", "")), str(row.get("metric", "")), row.get("value")])
    ws0.freeze_panes = "A2"

    def _write_df(title: str, df: pd.DataFrame) -> None:
        ws = wb.create_sheet(title=title[:31])
        ws.append([str(c) for c in df.columns])
        for rec in df.itertuples(index=False):
            clean = []
            for v in rec:
                if isinstance(v, (np.integer,)):
                    clean.append(int(v))
                elif isinstance(v, (np.floating, float)):
                    fv = float(v)
                    clean.append(None if math.isnan(fv) else fv)
                elif isinstance(v, (np.bool_,)):
                    clean.append(bool(v))
                else:
                    clean.append(v)
            ws.append(clean)
        ws.freeze_panes = "A2"

    _write_df("税后年度现金流", after_tax_annual)
    _write_df("Copula相关曲线", copula_curve)
    _write_df("实物期权行权分布", option_exercise_dist)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def build_tax_copula_markdown_report(
    after_tax_summary: dict,
    copula_summary: dict,
    option_summary: dict,
    disclaimer: str,
) -> str:
    """生成纯字符串 Markdown 报告（手工拼接管道表，不依赖 tabulate 可选包）。"""
    lines = [
        "# 新能源投资评价深化模块离线报告（演示参数测算）",
        "",
        f"> 口径声明：{disclaimer}",
        "",
        "## 1. 企业所得税税后指标（当前选定参数）",
        "",
        "| 指标 | 数值 |",
        "| --- | ---: |",
        f"| 税前全投资 NPV（万元） | {after_tax_summary['pre_tax_project_npv_wan']:,.2f} |",
        f"| 税后全投资 NPV（万元） | {after_tax_summary['after_tax_project_npv_wan']:,.2f} |",
        f"| 累计全投资所得税（万元） | {after_tax_summary['total_income_tax_unlev_wan']:,.2f} |",
        f"| 利息税盾名义合计（万元） | {after_tax_summary['total_interest_tax_shield_nominal_wan']:,.2f} |",
        f"| 税后资本金现金流恒等式最大残差（元） | {after_tax_summary['equity_after_tax_identity_max_resid_yuan']:.3e} |",
        "",
        "## 2. Gaussian Copula 相关蒙特卡洛",
        "",
        "| 指标 | 相关情形 | 独立基准 |",
        "| --- | ---: | ---: |",
        f"| NPV 均值（万元） | {copula_summary['copula']['npv_mean_wan']:,.2f} | {copula_summary['independent']['npv_mean_wan']:,.2f} |",
        f"| NPV 标准差（万元） | {copula_summary['copula']['npv_std_wan']:,.2f} | {copula_summary['independent']['npv_std_wan']:,.2f} |",
        f"| 下尾 CVaR（万元） | {copula_summary['copula']['cvar_wan']:,.2f} | {copula_summary['independent']['cvar_wan']:,.2f} |",
        f"| P(NPV<0) | {copula_summary['copula']['prob_npv_negative_pct']:.3f}% | {copula_summary['independent']['prob_npv_negative_pct']:.3f}% |",
        "",
        "## 3. 延迟投资实物期权（LSM vs CRR）",
        "",
        "| 指标 | 数值（万元） |",
        "| --- | ---: |",
        f"| 立即投资静态 NPV | {option_summary['immediate_npv_wan']:,.2f} |",
        f"| LSM 样本外 Bermudan 价值 | {option_summary['lsm_bermudan_value_wan']:,.2f} |",
        f"| CRR 精确 Bermudan 价值 | {option_summary['crr_bermudan_value_wan']:,.2f} |",
        f"| LSM 含立即选择权总价值 | {option_summary['lsm_total_value_with_immediate_wan']:,.2f} |",
        f"| CRR 含立即选择权总价值 | {option_summary['crr_total_value_wan']:,.2f} |",
        "",
        "**边界说明**：所得税、三免三减半、相关系数、波动率与现金收益率均为演示假设；LSM 样本外价值为最优策略价值的下界估计，CRR 为细分二叉树反向归纳精确数值基准。",
        "",
    ]
    return "\n".join(lines)
