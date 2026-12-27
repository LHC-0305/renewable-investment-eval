"""Configuration dataclasses, preset scenarios and field metadata for investment evaluation."""

from __future__ import annotations

from dataclasses import dataclass, replace

ASSET_PV = "光伏"
ASSET_BESS = "储能"
REPAY_ANNUITY = "等额本息"
REPAY_EQUAL_PRINCIPAL = "等额本金"
REPAY_METHODS = (REPAY_ANNUITY, REPAY_EQUAL_PRINCIPAL)
DIST_TRIANGULAR = "三角分布"
DIST_NORMAL = "正态分布"
DIST_TYPES = (DIST_TRIANGULAR, DIST_NORMAL)

DEMO_PARAM_BADGE = "示例测算参数（非特定项目可研或官方电价文件）"
FINANCE_BADGE = "示例融资参数（非银行实时报价）"
BASELINE_DISCOUNT_NOTE = "全投资折现率与资本金折现率均为投资者要求收益率假设，非政策指导价"

# Unified color palette (consistent across matplotlib and Plotly)
C_NAVY = "#1E3A5F"
C_BLUE = "#2563EB"
C_TEAL = "#0D9488"
C_GREEN = "#16A34A"
C_AMBER = "#D97706"
C_ORANGE = "#EA580C"
C_RED = "#DC2626"
C_PURPLE = "#7C3AED"
C_GRAY = "#64748B"
C_GRAY_BG = "#F8FAFC"
C_GRID = "#E2E8F0"


@dataclass(frozen=True)
class ProjectEvalConfig:
    """Immutable input parameters for PV or BESS investment evaluation.

    Conventions (documented in README and exports):
    - All monetary cash flows are pre-income-tax, nominal RMB, evaluated in ten thousand yuan
      (万元) or yuan (元) explicitly named in each metric key.
    - Energy quantities in formulas are AC kWh; 1 万元 = 10,000 元, 1 MW = 1,000 kW,
      1 MW (power) = 1,000,000 W, 1 MWh = 1,000 kWh = 1,000,000 Wh.
    - Round-trip efficiency for BESS is applied ONCE: E_discharge_AC = E_charge_AC * eta_rt.
    """

    asset_type: str = ASSET_PV

    # Lifecycle and discount rates
    life_years: int = 25
    discount_rate: float = 0.06
    equity_discount_rate: float = 0.08
    salvage_rate: float = 0.0
    price_escalation: float = 0.0
    om_escalation: float = 0.0

    # PV scale, cost and generation
    capacity_mw: float = 50.0
    full_load_hours: float = 1250.0
    tariff_yuan_per_kwh: float = 0.32
    unit_capex_yuan_per_w: float = 3.20
    om_yuan_per_kw_year: float = 40.0
    degradation_rate: float = 0.005

    # BESS scale, operation, efficiency and cost
    power_mw: float = 10.0
    energy_mwh: float = 20.0
    unit_capex_yuan_per_wh: float = 1.20
    om_yuan_per_kwh_year: float = 10.0
    dod: float = 0.90
    cycles_per_day: float = 1.0
    operating_days_per_year: int = 330
    round_trip_efficiency: float = 0.88
    charge_price_yuan_per_kwh: float = 0.30
    discharge_price_yuan_per_kwh: float = 1.05

    # Debt financing
    debt_ratio: float = 0.70
    loan_annual_rate: float = 0.036
    loan_years: int = 10
    repay_method: str = REPAY_ANNUITY

    def __post_init__(self) -> None:
        if self.asset_type not in (ASSET_PV, ASSET_BESS):
            raise ValueError(f"项目类型必须是 '{ASSET_PV}' 或 '{ASSET_BESS}'，当前为 {self.asset_type!r}")
        if (
            not isinstance(self.life_years, int)
            or isinstance(self.life_years, bool)
            or not (1 <= self.life_years <= 40)
        ):
            raise ValueError("运营期寿命 life_years 必须是 1 到 40 的整数（年）")
        for name, label in (("discount_rate", "全投资折现率"), ("equity_discount_rate", "资本金折现率")):
            val = getattr(self, name)
            if not (-0.05 <= float(val) <= 0.50):
                raise ValueError(f"{label} {name} 超出合理范围 [-5%, 50%]：{val}")
        if not (0.0 <= float(self.loan_annual_rate) <= 0.50):
            raise ValueError(f"贷款年利率 loan_annual_rate 须在 0%–50% 之间，当前为 {self.loan_annual_rate}")
        if self.discount_rate <= -0.999 or self.equity_discount_rate <= -0.999:
            raise ValueError("折现率必须大于 -100% 才能使折现系数有效")
        if not (0.0 <= self.salvage_rate <= 0.50):
            raise ValueError(f"期末残值率须在 0%–50% 之间，当前为 {self.salvage_rate}")
        for name, label in (("price_escalation", "电价年变化率"), ("om_escalation", "运维费年变化率")):
            if not (-0.10 <= float(getattr(self, name)) <= 0.30):
                raise ValueError(f"{label} {name} 须在 -10% 到 30% 之间，当前为 {getattr(self, name)}")

        # Debt checks (loan term must not exceed project life to avoid unmodeled post-life tail debt)
        if not (0.0 <= self.debt_ratio <= 0.95):
            raise ValueError(f"贷款比例 debt_ratio 须在 0%–95% 之间，当前为 {self.debt_ratio}")
        if not isinstance(self.loan_years, int) or isinstance(self.loan_years, bool) or self.loan_years < 1:
            raise ValueError("贷款期限 loan_years 必须是 ≥1 的整数（年）")
        if self.loan_years > self.life_years:
            raise ValueError(
                f"贷款期限（{self.loan_years} 年）不能超过项目运营寿命（{self.life_years} 年）："
                "本模型不计运营期后的剩余债务尾款，请缩短贷款期限或延长寿命"
            )
        if self.repay_method not in REPAY_METHODS:
            raise ValueError(f"还款方式必须是 {REPAY_METHODS} 之一，当前为 {self.repay_method!r}")

        if self.degradation_rate < 0 or self.degradation_rate > 0.10:
            raise ValueError(f"年衰减率须在 0%–10% 之间，当前为 {self.degradation_rate}")

        if self.asset_type == ASSET_PV:
            if self.capacity_mw <= 0:
                raise ValueError("光伏装机容量 capacity_mw 必须大于 0")
            if self.full_load_hours <= 0 or self.full_load_hours > 3000:
                raise ValueError("首年等效满负荷利用小时 full_load_hours 须在 (0, 3000] 之间")
            if self.tariff_yuan_per_kwh < 0:
                raise ValueError("光伏上网电价不能为负数")
            if self.unit_capex_yuan_per_w <= 0 or self.om_yuan_per_kw_year < 0:
                raise ValueError("光伏单位造价必须大于 0，运维单价不能为负")
        else:
            if self.power_mw <= 0 or self.energy_mwh <= 0:
                raise ValueError("储能额定功率 power_mw 与额定容量 energy_mwh 必须均大于 0")
            if self.unit_capex_yuan_per_wh <= 0 or self.om_yuan_per_kwh_year < 0:
                raise ValueError("储能单位造价必须大于 0，运维单价不能为负")
            if not (0.05 <= self.dod <= 1.0):
                raise ValueError("放电深度 dod 须在 5%–100% 之间")
            if not (0.1 <= self.cycles_per_day <= 4.0):
                raise ValueError("日等效循环次数 cycles_per_day 须在 0.1–4.0 次之间")
            if not (50 <= int(self.operating_days_per_year) <= 365):
                raise ValueError("年运行天数 operating_days_per_year 须在 50–365 天之间")
            if not (0.50 < self.round_trip_efficiency <= 1.0):
                raise ValueError("往返效率 round_trip_efficiency 须在 (50%, 100%] 之间")
            if self.charge_price_yuan_per_kwh < 0 or self.discharge_price_yuan_per_kwh < 0:
                raise ValueError("充电电价与放电电价均不能为负")

    @property
    def initial_capex_yuan(self) -> float:
        """Initial capital expenditure in yuan.

        PV: 元/W × MW × 10^6 W/MW. BESS: 元/Wh × MWh × 10^6 Wh/MWh.
        (1 元/Wh = 1000 元/kWh, hence 0.85 元/Wh for 1000 kWh = 850,000 元.)
        """
        if self.asset_type == ASSET_PV:
            return float(self.unit_capex_yuan_per_w * self.capacity_mw * 1_000_000.0)
        return float(self.unit_capex_yuan_per_wh * self.energy_mwh * 1_000_000.0)

    @property
    def initial_capex_wan(self) -> float:
        """Initial CAPEX in ten thousand yuan (万元)."""
        return self.initial_capex_yuan / 10_000.0

    @property
    def om_year1_yuan(self) -> float:
        """First-year fixed O&M cost in yuan (PV per kW, BESS per kWh of rated capacity)."""
        if self.asset_type == ASSET_PV:
            return float(self.om_yuan_per_kw_year * self.capacity_mw * 1000.0)
        return float(self.om_yuan_per_kwh_year * self.energy_mwh * 1000.0)

    @property
    def levelized_cost_label(self) -> str:
        """LCOE for PV, LCOS for BESS (cost metric independent of discharge selling price)."""
        return "LCOE" if self.asset_type == ASSET_PV else "LCOS"

    @property
    def energy_output_label(self) -> str:
        """Chinese label for annual saleable energy output."""
        return "上网电量" if self.asset_type == ASSET_PV else "放电电量"

    def with_updates(self, **kwargs) -> ProjectEvalConfig:
        """Return a new validated config with selected fields replaced (used by sensitivity/UI)."""
        return replace(self, **kwargs)


@dataclass(frozen=True)
class MonteCarloConfig:
    """Monte Carlo sampling configuration for price, generation/output and CAPEX multipliers.

    Multiplier 1.00 corresponds to the deterministic base-case parameter. The three multipliers
    are drawn independently (documented assumption).
    """

    n_samples: int = 2000
    seed: int = 42
    dist_type: str = DIST_TRIANGULAR
    # Triangular parameters (P10-like low, mode, P90-like high): low <= mode <= high
    price_tri: tuple[float, float, float] = (0.85, 1.00, 1.15)
    gen_tri: tuple[float, float, float] = (0.90, 1.00, 1.10)
    capex_tri: tuple[float, float, float] = (0.90, 1.00, 1.12)
    # Normal distribution coefficient of variation (mean multiplier fixed at 1.00)
    price_cv: float = 0.08
    gen_cv: float = 0.06
    capex_cv: float = 0.05
    min_multiplier: float = 0.05

    def __post_init__(self) -> None:
        if (
            not isinstance(self.n_samples, int)
            or isinstance(self.n_samples, bool)
            or not (100 <= self.n_samples <= 100_000)
        ):
            raise ValueError("蒙特卡洛样本数 n_samples 必须是 100 到 100000 之间的整数")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError("随机种子 seed 必须是非负整数")
        if self.dist_type not in DIST_TYPES:
            raise ValueError(f"分布类型必须是 {DIST_TYPES} 之一，当前为 {self.dist_type!r}")
        for name, label in (
            ("price_tri", "电价"),
            ("gen_tri", "发电量/电量"),
            ("capex_tri", "初始造价"),
        ):
            low, mode, high = getattr(self, name)
            if not (0.05 <= low <= mode <= high <= 5.0) or low == high:
                raise ValueError(
                    f"{label}三角分布参数须满足 0.05 ≤ 下限 ≤ 众数 ≤ 上限 ≤ 5 且下限≠上限：{getattr(self, name)}"
                )
        for name, label in (("price_cv", "电价"), ("gen_cv", "发电量"), ("capex_cv", "造价")):
            cv = getattr(self, name)
            if not (0.0 <= cv <= 0.50):
                raise ValueError(f"{label}变异系数 CV 须在 0%–50% 之间，当前为 {cv}")
        if not (0.01 <= self.min_multiplier <= 0.50):
            raise ValueError("乘数下限 min_multiplier 须在 0.01–0.50 之间")


# Field metadata: field_name -> (Chinese label, unit, group)
FIELD_META: dict[str, tuple[str, str, str]] = {
    "asset_type": ("项目类型", "—", "基本"),
    "life_years": ("运营期寿命", "年", "基本"),
    "discount_rate": ("全投资折现率", "%", "基本"),
    "equity_discount_rate": ("资本金折现率", "%", "基本"),
    "salvage_rate": ("期末残值率（占初始CAPEX）", "%", "基本"),
    "price_escalation": ("电价年变化率", "%", "基本"),
    "om_escalation": ("运维费年变化率", "%", "基本"),
    "capacity_mw": ("光伏装机容量", "MW", "规模与发电"),
    "full_load_hours": ("首年等效满负荷利用小时", "h", "规模与发电"),
    "tariff_yuan_per_kwh": ("光伏上网电价", "元/kWh", "规模与发电"),
    "unit_capex_yuan_per_w": ("光伏单位造价（EPC）", "元/W", "成本"),
    "om_yuan_per_kw_year": ("光伏年运维费单价", "元/(kW·年)", "成本"),
    "degradation_rate": ("年电量/容量衰减率", "%", "规模与发电"),
    "power_mw": ("储能额定功率", "MW", "规模与发电"),
    "energy_mwh": ("储能额定容量", "MWh", "规模与发电"),
    "unit_capex_yuan_per_wh": ("储能单位造价（EPC）", "元/Wh", "成本"),
    "om_yuan_per_kwh_year": ("储能年运维费单价", "元/(kWh·年)", "成本"),
    "dod": ("放电深度 DoD", "%", "规模与发电"),
    "cycles_per_day": ("日等效循环次数", "次/天", "规模与发电"),
    "operating_days_per_year": ("年运行天数", "天", "规模与发电"),
    "round_trip_efficiency": ("交流侧往返效率", "%", "规模与发电"),
    "charge_price_yuan_per_kwh": ("充电购电价", "元/kWh", "规模与发电"),
    "discharge_price_yuan_per_kwh": ("放电收益单价（替代购电价或上网电价）", "元/kWh", "规模与发电"),
    "debt_ratio": ("贷款比例", "%", "融资"),
    "loan_annual_rate": ("贷款年利率", "%", "融资"),
    "loan_years": ("贷款期限", "年", "融资"),
    "repay_method": ("还款方式", "—", "融资"),
}


def default_pv_config() -> ProjectEvalConfig:
    """Default PV baseline: 50 MW, 1250 h, 0.32 元/kWh, 3.20 元/W (hand-verifiable round numbers)."""
    return ProjectEvalConfig()


def make_preset(name: str) -> ProjectEvalConfig:
    """Return a fresh validated config for one of the named benchmark presets."""
    if name == PRESET_PV_BASE:
        return default_pv_config()
    if name == PRESET_PV_STRESS:
        # Low-tariff stress scenario (illustrative): 0.24 元/kWh, higher EPC 3.50 元/W
        return replace(
            default_pv_config(),
            tariff_yuan_per_kwh=0.24,
            unit_capex_yuan_per_w=3.50,
            full_load_hours=1180.0,
        )
    if name == PRESET_BESS_BASE:
        # C&I BESS peak-valley self-use: 10 MW / 20 MWh, 1.20 元/Wh, charge valley 0.30, avoid peak purchase 1.05
        return replace(
            default_pv_config(),
            asset_type=ASSET_BESS,
            life_years=15,
            degradation_rate=0.02,
            om_yuan_per_kwh_year=10.0,
            power_mw=10.0,
            energy_mwh=20.0,
            unit_capex_yuan_per_wh=1.20,
            dod=0.90,
            cycles_per_day=1.0,
            operating_days_per_year=330,
            round_trip_efficiency=0.88,
            charge_price_yuan_per_kwh=0.30,
            discharge_price_yuan_per_kwh=1.05,
        )
    raise KeyError(f"未知预设：{name}")


PRESET_PV_BASE = "光伏·标准集中式（示例基准）"
PRESET_PV_STRESS = "光伏·低电价高造价压力情景（示例）"
PRESET_BESS_BASE = "储能·10MW/20MWh峰谷自用替代购电（示例）"
PRESET_NAMES = (PRESET_PV_BASE, PRESET_PV_STRESS, PRESET_BESS_BASE)
