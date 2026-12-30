"""Dated carbon price / CCER / green-certificate (GEC) scenarios and sensitivity bands.

All scenarios carry explicit dates/periods, source tier, derivation flags and units.
No scenario is used as a default model parameter or headline benchmark.
Pending-verification (待核验) items never enter any scenario function below.
CCER offset calculations enforce the statutory 5% cap of verified emissions.
"""

from __future__ import annotations

import re

# Statutory CCER offset cap ratio (不超过清缴碳排放配额的 5%)
CCER_OFFSET_LIMIT_RATIO = 0.05

# Verified dated point scenarios (all 1:1 mirrored in docs/data_sources.json)
OFFICIAL_PRICE_SCENARIOS = {
    "cea_close_2024_12_31": {
        "value": 97.49,
        "unit": "元/吨（收盘价）",
        "date_or_period": "2024-12-31",
        "price_kind": "时点收盘价",
        "source_tier": "L1",
        "derived": "",
        "url": "https://www.mee.gov.cn/ywgz/ydqhbh/syqhbh/202501/t20250105_1099975.shtml",
        "scope": "2024-12-31 全国碳市场 CEA 综合收盘时点价（时点盯市情景，禁作年度均价）",
    },
    "cea_vwap_2025": {
        "value": 62.36,
        "unit": "元/吨",
        "date_or_period": "2025-01-01 至 2025-12-31",
        "price_kind": "期间加权均价",
        "source_tier": "L1",
        "derived": "",
        "url": "https://www.mee.gov.cn/ywgz/ydqhbh/wsqtkz/202601/t20260101_1139528.shtml",
        "scope": "2025 年全年成交量加权均价（成交量 2.35 亿吨、成交额 146.30 亿元；核心历史年度情景）",
    },
    "cea_close_2025_12_31": {
        "value": 74.63,
        "unit": "元/吨（收盘价）",
        "date_or_period": "2025-12-31",
        "price_kind": "时点收盘价",
        "source_tier": "L1",
        "derived": "",
        "url": "https://www.mee.gov.cn/ywgz/ydqhbh/wsqtkz/202609/W020260920730894576289.pdf",
        "scope": "2025-12-31 综合收盘时点价（较 2024 年末 -23.45%）",
    },
    "cea_auction_2025_07_16": {
        "value": 75.17,
        "unit": "元/吨",
        "date_or_period": "2025-07-16",
        "price_kind": "方式竞价均价",
        "source_tier": "L1",
        "derived": "成交额/成交量",
        "url": "https://www.mee.gov.cn/ywgz/ydqhbh/wsqtkz/202509/W020250927515316322073.pdf",
        "scope": "2025-07-16 首批 3 场单向竞价推算均价（977.15 万元 ÷ 13 万吨；竞价方式折价样本）",
    },
    "cea_close_2025_08_31": {
        "value": 69.3,
        "unit": "元/吨（收盘价）",
        "date_or_period": "2025-08-31",
        "price_kind": "时点收盘价",
        "source_tier": "L1",
        "derived": "",
        "url": "https://www.mee.gov.cn/ywgz/ydqhbh/wsqtkz/202509/W020250927515316322073.pdf",
        "scope": "截至 2025 年 8 月底综合收盘时点价",
    },
    "cea_vwap_2025_12": {
        "value": 65.43,
        "unit": "元/吨",
        "date_or_period": "2025-12-01 至 2025-12-31",
        "price_kind": "期间加权均价",
        "source_tier": "L1",
        "derived": "",
        "url": "https://www.mee.gov.cn/ywgz/ydqhbh/wsqtkz/202609/W020260920730894576289.pdf",
        "scope": "2025 年 12 月履约月成交均价",
    },
    "cea_close_2026_08_31": {
        "value": 97.9,
        "unit": "元/吨（收盘价）",
        "date_or_period": "2026-08-31",
        "price_kind": "时点收盘价",
        "source_tier": "L1",
        "derived": "",
        "url": "https://www.mee.gov.cn/ywgz/ydqhbh/wsqtkz/202609/W020260920730894576289.pdf",
        "scope": "2026 年 8 月底综合收盘时点价（较 2025 年末 +31.18%）",
    },
    "cea_auction_cum_2026_08": {
        "value": 58.3,
        "unit": "元/吨",
        "date_or_period": "2025-07-16 至 2026-08-31",
        "price_kind": "方式竞价均价",
        "source_tier": "L1",
        "derived": "成交额/成交量",
        "url": "https://www.mee.gov.cn/ywgz/ydqhbh/wsqtkz/202609/W020260920730894576289.pdf",
        "scope": "2025-07-16 至 2026-08-31 累计 9 场单向竞价推算均价（1,970.53 万元 ÷ 33.80 万吨）",
    },
    "cea_vwap_2024": {
        "value": 96.02,
        "unit": "元/吨",
        "date_or_period": "2024-01-01 至 2024-12-31",
        "price_kind": "期间加权均价",
        "source_tier": "L2",
        "derived": "成交额/成交量",
        "url": "https://iigf.cufe.edu.cn/info/1012/10973.htm",
        "scope": "2024 全年成交均价（改标 L2 年报+精确量额复算值；原包约数伪影值已弃用）",
    },
    "ccer_vwap_2025": {
        "value": 70.76,
        "unit": "元/吨",
        "date_or_period": "2025-03-07 至 2025-12-31",
        "price_kind": "期间加权均价",
        "source_tier": "L1",
        "derived": "",
        "url": "https://www.ccer.com.cn/wcm/ccer/html/2307ptggc1/20260101/090113981.shtml",
        "scope": "2025 年 CCER 新项目全年成交均价（2025-03-07 至 12-31，884.41 万吨/6.26 亿元口径；区别于累计 "
        "921.94 万吨口径）",
    },
    "ccer_solar_thermal_2025": {
        "value": 81.58,
        "unit": "元/吨",
        "date_or_period": "2025-03-07 至 2025-12-31",
        "price_kind": "期间加权均价",
        "source_tier": "L1",
        "derived": "",
        "url": "https://www.ccer.com.cn/wcm/ccer/html/2307ptggc1/20260101/090113981.shtml",
        "scope": "并网光热（CCER-01-001-V01）2025 年成交均价（106.92 万吨/0.87 亿元；官方均价为准）",
    },
    "ccer_offshore_wind_2025": {
        "value": 69.27,
        "unit": "元/吨",
        "date_or_period": "2025-03-07 至 2025-12-31",
        "price_kind": "期间加权均价",
        "source_tier": "L1",
        "derived": "",
        "url": "https://www.ccer.com.cn/wcm/ccer/html/2307ptggc1/20260101/090113981.shtml",
        "scope": "并网海上风电（CCER-01-002-V01）2025 年成交均价（777.49 万吨/5.39 亿元）",
    },
    "ccer_day_2025_08_18": {
        "value": 78.0,
        "unit": "元/吨",
        "date_or_period": "2025-08-18",
        "price_kind": "时点成交均价",
        "source_tier": "L1",
        "derived": "",
        "url": "https://www.ccer.com.cn/wcm/ccer/html/2502lshq/20250818/150814787.shtml",
        "scope": "2025-08-18 单日成交均价（600 吨/46,800 元）",
    },
    "ccer_vwap_2025_12": {
        "value": 85.0,
        "unit": "元/吨",
        "date_or_period": "2025-12-01 至 2025-12-31",
        "price_kind": "期间加权均价",
        "source_tier": "L1",
        "derived": "",
        "url": "https://www.mee.gov.cn/ywgz/ydqhbh/wsqtkz/202609/W020260920730894576289.pdf",
        "scope": "2025 年 12 月月度成交均价（较 3 月 +5.66%）",
    },
    "ccer_listed_2026_12_22": {
        "value": 87.74,
        "unit": "元/吨（挂牌均价）",
        "date_or_period": "2026-12-22",
        "price_kind": "挂牌均价",
        "source_tier": "L1",
        "derived": "",
        "url": "https://www.ccer.com.cn/wcm/ccer/html/2502lshq/20261222/160819664.shtml",
        "scope": "2026-12-22 单日挂牌成交均价（21,508 吨/1,887,169.56 元；大宗无成交）",
    },
    "ccer_listed_2026_12_25": {
        "value": 88.59,
        "unit": "元/吨（挂牌均价）",
        "date_or_period": "2026-12-25",
        "price_kind": "挂牌均价",
        "source_tier": "L1",
        "derived": "",
        "url": "https://www.ccer.com.cn/wcm/ccer/html/2502lshq/20261225/171901598.shtml",
        "scope": "2026-12-25 单日挂牌均价（183,328 吨；另推算大宗 89.19、全市场推算 88.95 分开列于子字段）",
    },
    "gdea_snapshot_2026_12_15": {
        "value": 47.88,
        "unit": "元/吨",
        "date_or_period": "2026-12-15",
        "price_kind": "时点均价快照",
        "source_tier": "L3",
        "derived": "",
        "url": "https://iigf.cufe.edu.cn/info/1012/10973.htm",
        "scope": "广东 GDEA 2026-12-15 时点均价快照（仅时点盯市，非月/年均价）",
    },
}

# Sensitivity bands, qualitative reference centers, price index points and Fudan expectations
SENSITIVITY_BANDS = {
    "cea_2024_close_band": {
        "low": 69.0,
        "high": 106.0,
        "unit": "元/吨",
        "date_or_period": "2024-01-01 至 2024-12-31",
        "source_tier": "L1",
        "note": "2024 综合收盘区间（非均价）",
    },
    "cea_2025_q1_3_close_band": {
        "low": 57.0,
        "high": 98.0,
        "unit": "元/吨",
        "date_or_period": "2025-01-01 至 2025-09-30",
        "source_tier": "L1",
        "note": "2025 前三季度收盘区间",
    },
    "cea_ccer_2026_h1_qual": {
        "approx": 80.0,
        "unit": "元/吨",
        "date_or_period": "2026-01-01 至 2026-06-30",
        "source_tier": "L1",
        "note": "官方定性中枢约值，禁作精确 VWAP",
    },
    "ccer_2025_daily_avg_band": {
        "low": 50.84,
        "high": 107.36,
        "unit": "元/吨",
        "date_or_period": "2025-03-07 至 2025-12-31",
        "source_tier": "L1",
        "note": "日成交均价区间非单笔极值",
    },
    "ccer_2026_h1_qual": {
        "approx": 80.0,
        "unit": "元/吨",
        "date_or_period": "2026-01-01 至 2026-06-30",
        "source_tier": "L1",
        "note": "CCER 定性中枢约值",
    },
    "ccer_20261225_market_derived": {
        "value": 88.95,
        "unit": "元/吨",
        "date_or_period": "2026-12-25",
        "source_tier": "L1",
        "derived": "成交额/成交量",
        "note": "全市场单日推算均价（非挂牌均价）",
    },
    "gec_price_index_2026_10": {
        "points": 186.2,
        "unit": "点",
        "base_period": "2025-01=100",
        "date_or_period": "2026-10",
        "source_tier": "L1",
        "note": "趋势监测指数，不进收益结算",
    },
    "gec_price_index_2026_11": {
        "points": 226.7,
        "unit": "点",
        "base_period": "2025-01=100",
        "date_or_period": "2026-11",
        "source_tier": "L1",
        "note": "趋势监测指数，不进收益结算",
    },
    "b4p_fu_2025_11_cea": {
        "band_values": {"low": 47.59, "mid": 51.51, "high": 55.42},
        "unit": "元/吨",
        "date_or_period": "2025-11（预期指数月）",
        "source_tier": "L2",
        "kind": "复旦预期指数（非成交价）",
        "url": "https://rcsd.fudan.edu.cn/fdtjzs/zscx/a2026nfdtjzs.htm",
    },
    "b4p_fu_2026_07_11_cea": {
        "band_values": {
            "m2026_07": 81.42,
            "m2026_08": 91.04,
            "m2026_09": 95.16,
            "m2026_10": 94.27,
            "m2026_11": 95.66,
        },
        "unit": "元/吨",
        "date_or_period": "2026-07 至 2026-11",
        "source_tier": "L2",
        "kind": "复旦预期指数（非成交价）",
        "url": "https://rcsd.fudan.edu.cn/fdtjzs/zscx/a2026nfdtjzs.htm",
    },
    "b4p_fu_cea202612_track": {
        "band_values": {
            "rep2026_07": 87.59,
            "rep2026_08": 91.59,
            "rep2026_09": 96.82,
            "rep2026_10": 95.64,
            "rep2026_11": 95.0,
        },
        "unit": "元/吨",
        "date_or_period": "2026-07 至 2026-11（追踪 2026-12 交割）",
        "source_tier": "L2",
        "kind": "复旦预期指数（非成交价）",
        "url": "https://rcsd.fudan.edu.cn/fdtjzs/zscx/a2026nfdtjzs.htm",
    },
    "b4p_fu_2026_12_cea": {
        "band_values": {"low": 85.72, "mid": 90.62, "high": 95.53},
        "unit": "元/吨",
        "date_or_period": "2026-11-29 发布（2026 年 12 月预期）",
        "source_tier": "L2",
        "kind": "复旦预期指数（非成交价）",
        "url": "https://rcsd.fudan.edu.cn/fdtjzs/zscx/a2026nfdtjzs.htm",
    },
    "b4p_fu_2026_08_ccer": {
        "band_values": {"low": 87.33, "mid": 91.67, "high": 96.0},
        "unit": "元/吨",
        "date_or_period": "2026-08（预期指数月）",
        "source_tier": "L2",
        "kind": "复旦预期指数（非成交价）",
        "url": "https://rcsd.fudan.edu.cn/fdtjzs/zscx/a2026nfdtjzs.htm",
    },
    "b4p_fu_2026_11_ccer": {
        "band_values": {"low": 92.19, "mid": 94.97, "high": 97.75},
        "unit": "元/吨",
        "date_or_period": "2026-11（预期指数月）",
        "source_tier": "L2",
        "kind": "复旦预期指数（非成交价）",
        "url": "https://rcsd.fudan.edu.cn/fdtjzs/zscx/a2026nfdtjzs.htm",
    },
}

# GEC prices by production-vintage year (old certificates isolated from new-project revenue)
GEC_BY_VINTAGE = {
    "gec_2025_annual_vintage_2023": {
        "value": 0.72,
        "unit": "元/个",
        "month": "2025 全年均价",
        "energy_vintage": "2023 年及以前电量",
        "is_current_vintage": False,
        "source_tier": "L1",
        "url": "https://www.nea.gov.cn/20260522/a6cedbcbc2764b80abc85836ee862461/c.html",
        "boundary": "旧证/历史年份证折价情景（严禁用于新建项目当期收益测算）",
    },
    "gec_2025_annual_vintage_2024": {
        "value": 2.12,
        "unit": "元/个",
        "month": "2025 全年均价",
        "energy_vintage": "2024 年电量",
        "is_current_vintage": False,
        "source_tier": "L1",
        "url": "https://www.nea.gov.cn/20260522/a6cedbcbc2764b80abc85836ee862461/c.html",
        "boundary": "旧证/历史年份证折价情景（严禁用于新建项目当期收益测算）",
    },
    "gec_2025_annual_vintage_2025": {
        "value": 5.57,
        "unit": "元/个",
        "month": "2025 全年均价",
        "energy_vintage": "2025 年电量",
        "is_current_vintage": True,
        "source_tier": "L1",
        "url": "https://www.nea.gov.cn/20260522/a6cedbcbc2764b80abc85836ee862461/c.html",
        "boundary": "当期证情景（2025 年生产电量）",
    },
    "gec_2026_03_vintage_2024": {
        "value": 2.08,
        "unit": "元/个",
        "month": "2026-03",
        "energy_vintage": "2024",
        "is_current_vintage": False,
        "source_tier": "L1",
        "url": "https://www.nea.gov.cn/20260424/73af87686f2a4a088bb6075d57452717/c.html",
        "boundary": "2024 年电量旧证（仅用于存量证处置/跨年折价建模，严禁用于估新建项目绿证收益）",
    },
    "gec_2026_03_vintage_2025": {
        "value": 5.95,
        "unit": "元/个",
        "month": "2026-03",
        "energy_vintage": "2025",
        "is_current_vintage": False,
        "source_tier": "L1",
        "url": "https://www.nea.gov.cn/20260424/73af87686f2a4a088bb6075d57452717/c.html",
        "boundary": "2025 年电量旧证（仅用于存量证处置/跨年折价建模，严禁用于估新建项目绿证收益）",
    },
    "gec_2026_03_vintage_2026": {
        "value": 7.76,
        "unit": "元/个",
        "month": "2026-03",
        "energy_vintage": "2026",
        "is_current_vintage": True,
        "source_tier": "L1",
        "url": "https://www.nea.gov.cn/20260424/73af87686f2a4a088bb6075d57452717/c.html",
        "boundary": "2026 年电量当期证（可用于新建项目带日期绿证收益情景，须标月份）",
    },
    "gec_2026_04_vintage_2024": {
        "value": 1.12,
        "unit": "元/个",
        "month": "2026-04",
        "energy_vintage": "2024",
        "is_current_vintage": False,
        "source_tier": "L1",
        "url": "https://www.nea.gov.cn/20260602/a7e494c0ee274b839b9febc63b74d861/c.html",
        "boundary": "2024 年电量旧证（仅用于存量证处置/跨年折价建模，严禁用于估新建项目绿证收益）",
    },
    "gec_2026_04_vintage_2025": {
        "value": 4.63,
        "unit": "元/个",
        "month": "2026-04",
        "energy_vintage": "2025",
        "is_current_vintage": False,
        "source_tier": "L1",
        "url": "https://www.nea.gov.cn/20260602/a7e494c0ee274b839b9febc63b74d861/c.html",
        "boundary": "2025 年电量旧证（仅用于存量证处置/跨年折价建模，严禁用于估新建项目绿证收益）",
    },
    "gec_2026_04_vintage_2026": {
        "value": 5.84,
        "unit": "元/个",
        "month": "2026-04",
        "energy_vintage": "2026",
        "is_current_vintage": True,
        "source_tier": "L1",
        "url": "https://www.nea.gov.cn/20260602/a7e494c0ee274b839b9febc63b74d861/c.html",
        "boundary": "2026 年电量当期证（可用于新建项目带日期绿证收益情景，须标月份）",
    },
    "gec_2026_05_vintage_2024": {
        "value": 1.03,
        "unit": "元/个",
        "month": "2026-05",
        "energy_vintage": "2024",
        "is_current_vintage": False,
        "source_tier": "L1",
        "url": "https://www.nea.gov.cn/20260630/4d2258229b144a4a8634e3de78f7385a/c.html",
        "boundary": "2024 年电量旧证（仅用于存量证处置/跨年折价建模，严禁用于估新建项目绿证收益）",
    },
    "gec_2026_05_vintage_2025": {
        "value": 4.31,
        "unit": "元/个",
        "month": "2026-05",
        "energy_vintage": "2025",
        "is_current_vintage": False,
        "source_tier": "L1",
        "url": "https://www.nea.gov.cn/20260630/4d2258229b144a4a8634e3de78f7385a/c.html",
        "boundary": "2025 年电量旧证（仅用于存量证处置/跨年折价建模，严禁用于估新建项目绿证收益）",
    },
    "gec_2026_05_vintage_2026": {
        "value": 5.76,
        "unit": "元/个",
        "month": "2026-05",
        "energy_vintage": "2026",
        "is_current_vintage": True,
        "source_tier": "L1",
        "url": "https://www.nea.gov.cn/20260630/4d2258229b144a4a8634e3de78f7385a/c.html",
        "boundary": "2026 年电量当期证（可用于新建项目带日期绿证收益情景，须标月份）",
    },
    "gec_2026_06_vintage_2024": {
        "value": 1.29,
        "unit": "元/个",
        "month": "2026-06",
        "energy_vintage": "2024",
        "is_current_vintage": False,
        "source_tier": "L1",
        "url": "https://www.nea.gov.cn/20260724/d35b8a39fb724572b3d3ce3cbed9d4e9/c.html",
        "boundary": "2024 年电量旧证（仅用于存量证处置/跨年折价建模，严禁用于估新建项目绿证收益）",
    },
    "gec_2026_06_vintage_2025": {
        "value": 4.05,
        "unit": "元/个",
        "month": "2026-06",
        "energy_vintage": "2025",
        "is_current_vintage": False,
        "source_tier": "L1",
        "url": "https://www.nea.gov.cn/20260724/d35b8a39fb724572b3d3ce3cbed9d4e9/c.html",
        "boundary": "2025 年电量旧证（仅用于存量证处置/跨年折价建模，严禁用于估新建项目绿证收益）",
    },
    "gec_2026_06_vintage_2026": {
        "value": 5.96,
        "unit": "元/个",
        "month": "2026-06",
        "energy_vintage": "2026",
        "is_current_vintage": True,
        "source_tier": "L1",
        "url": "https://www.nea.gov.cn/20260724/d35b8a39fb724572b3d3ce3cbed9d4e9/c.html",
        "boundary": "2026 年电量当期证（可用于新建项目带日期绿证收益情景，须标月份）",
    },
    "gec_2026_07_vintage_2024": {
        "value": 0.83,
        "unit": "元/个",
        "month": "2026-07",
        "energy_vintage": "2024",
        "is_current_vintage": False,
        "source_tier": "L1",
        "url": "https://www.nea.gov.cn/20260826/ec18dac54d4f4e26a6a5e5fcca27e74f/c.html",
        "boundary": "2024 年电量旧证（仅用于存量证处置/跨年折价建模，严禁用于估新建项目绿证收益）",
    },
    "gec_2026_07_vintage_2025": {
        "value": 3.26,
        "unit": "元/个",
        "month": "2026-07",
        "energy_vintage": "2025",
        "is_current_vintage": False,
        "source_tier": "L1",
        "url": "https://www.nea.gov.cn/20260826/ec18dac54d4f4e26a6a5e5fcca27e74f/c.html",
        "boundary": "2025 年电量旧证（仅用于存量证处置/跨年折价建模，严禁用于估新建项目绿证收益）",
    },
    "gec_2026_07_vintage_2026": {
        "value": 6.1,
        "unit": "元/个",
        "month": "2026-07",
        "energy_vintage": "2026",
        "is_current_vintage": True,
        "source_tier": "L1",
        "url": "https://www.nea.gov.cn/20260826/ec18dac54d4f4e26a6a5e5fcca27e74f/c.html",
        "boundary": "2026 年电量当期证（可用于新建项目带日期绿证收益情景，须标月份）",
    },
    "gec_2026_08_vintage_2024": {
        "value": 0.61,
        "unit": "元/个",
        "month": "2026-08",
        "energy_vintage": "2024",
        "is_current_vintage": False,
        "source_tier": "L1",
        "url": "https://www.nea.gov.cn/20260930/8cee035ddfd7417fbea02b55cc386469/c.html",
        "boundary": "2024 年电量旧证（仅用于存量证处置/跨年折价建模，严禁用于估新建项目绿证收益）",
    },
    "gec_2026_08_vintage_2025": {
        "value": 3.21,
        "unit": "元/个",
        "month": "2026-08",
        "energy_vintage": "2025",
        "is_current_vintage": False,
        "source_tier": "L1",
        "url": "https://www.nea.gov.cn/20260930/8cee035ddfd7417fbea02b55cc386469/c.html",
        "boundary": "2025 年电量旧证（仅用于存量证处置/跨年折价建模，严禁用于估新建项目绿证收益）",
    },
    "gec_2026_08_vintage_2026": {
        "value": 6.32,
        "unit": "元/个",
        "month": "2026-08",
        "energy_vintage": "2026",
        "is_current_vintage": True,
        "source_tier": "L1",
        "url": "https://www.nea.gov.cn/20260930/8cee035ddfd7417fbea02b55cc386469/c.html",
        "boundary": "2026 年电量当期证（可用于新建项目带日期绿证收益情景，须标月份）",
    },
    "gec_2026_09_vintage_2024": {
        "value": 0.56,
        "unit": "元/个",
        "month": "2026-09",
        "energy_vintage": "2024",
        "is_current_vintage": False,
        "source_tier": "L1",
        "url": "https://www.nea.gov.cn/20261029/07750da8d7d641d0a50071cdccd3c7e5/c.html",
        "boundary": "2024 年电量旧证（仅用于存量证处置/跨年折价建模，严禁用于估新建项目绿证收益）",
    },
    "gec_2026_09_vintage_2025": {
        "value": 1.6,
        "unit": "元/个",
        "month": "2026-09",
        "energy_vintage": "2025",
        "is_current_vintage": False,
        "source_tier": "L1",
        "url": "https://www.nea.gov.cn/20261029/07750da8d7d641d0a50071cdccd3c7e5/c.html",
        "boundary": "2025 年电量旧证（仅用于存量证处置/跨年折价建模，严禁用于估新建项目绿证收益）",
    },
    "gec_2026_09_vintage_2026": {
        "value": 6.16,
        "unit": "元/个",
        "month": "2026-09",
        "energy_vintage": "2026",
        "is_current_vintage": True,
        "source_tier": "L1",
        "url": "https://www.nea.gov.cn/20261029/07750da8d7d641d0a50071cdccd3c7e5/c.html",
        "boundary": "2026 年电量当期证（可用于新建项目带日期绿证收益情景，须标月份）",
    },
    "gec_2026_10_vintage_2024": {
        "value": 0.59,
        "unit": "元/个",
        "month": "2026-10",
        "energy_vintage": "2024",
        "is_current_vintage": False,
        "source_tier": "L1",
        "url": "https://www.nea.gov.cn/20261127/c054112853d04c629c25bc1e998f5ee3/c.html",
        "boundary": "2024 年电量旧证（仅用于存量证处置/跨年折价建模，严禁用于估新建项目绿证收益）",
    },
    "gec_2026_10_vintage_2025": {
        "value": 2.34,
        "unit": "元/个",
        "month": "2026-10",
        "energy_vintage": "2025",
        "is_current_vintage": False,
        "source_tier": "L1",
        "url": "https://www.nea.gov.cn/20261127/c054112853d04c629c25bc1e998f5ee3/c.html",
        "boundary": "2025 年电量旧证（仅用于存量证处置/跨年折价建模，严禁用于估新建项目绿证收益）",
    },
    "gec_2026_10_vintage_2026": {
        "value": 5.92,
        "unit": "元/个",
        "month": "2026-10",
        "energy_vintage": "2026",
        "is_current_vintage": True,
        "source_tier": "L1",
        "url": "https://www.nea.gov.cn/20261127/c054112853d04c629c25bc1e998f5ee3/c.html",
        "boundary": "2026 年电量当期证（可用于新建项目带日期绿证收益情景，须标月份）",
    },
}


def list_official_scenarios() -> list[dict]:
    """Return all verified dated scenarios as a list of dicts (sorted by key)."""
    return [{"key": k, **v} for k, v in sorted(OFFICIAL_PRICE_SCENARIOS.items())]


def get_price_scenario(key: str) -> dict:
    """Return one verified dated price scenario by key (raises KeyError if unknown)."""
    if key not in OFFICIAL_PRICE_SCENARIOS:
        raise KeyError(f"Unknown verified price scenario key: {key!r}")
    return {"key": key, **OFFICIAL_PRICE_SCENARIOS[key]}


def max_ccer_offset_tco2(verified_emissions_tco2: float) -> float:
    """Return statutory max CCER offset in tCO2 (5% of verified emissions)."""
    if verified_emissions_tco2 < 0:
        raise ValueError("verified_emissions_tco2 must be non-negative")
    return float(verified_emissions_tco2) * CCER_OFFSET_LIMIT_RATIO


def ccer_offset_cost_yuan(
    verified_emissions_tco2: float,
    requested_ccer_t: float,
    ccer_price_yuan_per_t: float | None = None,
    scenario_key: str | None = None,
) -> dict:
    """Compute CCER offset volume & cost with hard 5% cap enforcement.

    Price priority: an explicit non-None ``ccer_price_yuan_per_t`` overrides the scenario
    price; when omitted/None, the dated scenario ``scenario_key`` (default ``ccer_vwap_2025``)
    supplies both unit price and period metadata. The statutory 5% cap is always enforced.
    """
    cap = max_ccer_offset_tco2(verified_emissions_tco2)
    if requested_ccer_t < 0 or requested_ccer_t > cap + 1e-9:
        raise ValueError(f"requested_ccer_t={requested_ccer_t} exceeds statutory 5% cap={cap}")
    if ccer_price_yuan_per_t is not None:
        if isinstance(ccer_price_yuan_per_t, bool) or not (0 <= float(ccer_price_yuan_per_t) < float("inf")):
            raise ValueError(f"Invalid explicit ccer_price_yuan_per_t: {ccer_price_yuan_per_t!r}")
        unit_price = float(ccer_price_yuan_per_t)
        if scenario_key is not None:
            scen = get_price_scenario(scenario_key)
            date_str = scen["date_or_period"]
        else:
            date_str = "调用方显式指定单价（无外部情景绑定）"
        eff_key = scenario_key
        price_source = "explicit_argument"
    else:
        scen = get_price_scenario(scenario_key or "ccer_vwap_2025")
        if scen["unit"].find("吨") < 0:
            raise ValueError(f"scenario {scenario_key} is not a tCO2 price")
        unit_price = float(scen["value"])
        date_str = scen["date_or_period"]
        eff_key = scenario_key or "ccer_vwap_2025"
        price_source = "dated_scenario"
    used_ccer = min(float(requested_ccer_t), cap)
    return {
        "scenario_key": eff_key,
        "price_source": price_source,
        "date_or_period": date_str,
        "cap_ratio": CCER_OFFSET_LIMIT_RATIO,
        "max_offset_tco2": cap,
        "used_ccer_t": used_ccer,
        "unit_price_yuan_per_t": unit_price,
        "offset_cost_yuan": used_ccer * unit_price,
    }


def gec_price_for_new_project(month: str, energy_vintage_year: int) -> dict:
    """Return GEC monthly (YYYY-MM) or annual (YYYY) price for a NEW project with matching vintage.

    Old vintage certificates (energy_vintage_year != target year of the month/year) are
    rejected for new-project revenue estimation to prevent cross-year discount leakage.
    """
    s_month = str(month).strip()
    if not re.fullmatch(r"\d{4}(-\d{2})?", s_month):
        raise ValueError(f"month 格式须为 YYYY 或 YYYY-MM，实际 {month!r}")
    m_year = int(s_month[:4])
    if int(energy_vintage_year) != m_year:
        raise ValueError(f"旧证（{energy_vintage_year} 年电量）不得用于 {m_year} 年新建项目绿证收益估算")
    if "-" not in s_month:
        key = f"gec_{m_year}_annual_vintage_{energy_vintage_year}"
    else:
        key = f"gec_{s_month.replace('-', '_')}_vintage_{energy_vintage_year}"
    if key not in GEC_BY_VINTAGE:
        raise KeyError(f"No verified GEC scenario for {s_month} vintage {energy_vintage_year}")
    return {"key": key, **GEC_BY_VINTAGE[key]}
