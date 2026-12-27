# 新能源项目投资评价模型：数学方法、推导与边界说明（methodology）

本文档是 `renew_eval` 核心计算包的数学说明书，与源码一一对应。所有数值示例均来自实跑结果，可用单元测试或 `python scripts/export_readme_figures.py --check` 复核。

---

## 1. 时间轴与折现约定

- **第 0 年（`t = 0`）**：投资时点（假设建设期简化为期初一次性投入）。无发电、无运维、无经营收入；仅发生初始投资 `CAPEX`、初始贷款流入 `LoanIn_0 = L_0 = CAPEX × debt_ratio`（计入资本金现金流，不计入全投资现金流）。
- **第 1..N 年（`t = 1..N`）**：运营年，年末现金流惯例（普通年金 ordinary annuity 约定）。折现因子：

$$DF_t(r) = \frac{1}{(1+r)^t}, \quad t = 0, 1, \dots, N$$

  其中 `r` 必须满足 `r > -1`（否则 `1/(1+r)^t` 发散或失去金融意义）。当前参数校验允许折现率范围 `-0.05 ≤ r ≤ 0.50`（用于极端低/负折现率压力测试），贷款利率 `loan_annual_rate ∈ [0.0, 0.50]`（贷款不存在负名义利率，且还款函数对负利率显式抛错，参数边界与之严格对齐，避免“配置通过但计算崩溃”）。

---

## 2. 物理能量与经营模型

### 2.1 光伏

首年等效利用小时 `H_1`（小时/年）、装机 `P`（MW）：

$$E_{1}(\mathrm{kWh}) = P_{\mathrm{MW}} \times 10^3 (\mathrm{kW/MW}) \times H_1 (\mathrm{h}) = P \times H_1 \times 10^3$$

第 `t` 年容量保持率 `k_t = (1 - d)^{t-1}`（`t=1` 时 `k_1 = 1`，即首年不发生当年内衰减折减，衰减从第 2 年相对首年体现）：

$$E_t = E_1 \cdot (1 - d)^{t-1}, \qquad \mathrm{Rev}_t = E_t \cdot p_1 \cdot (1 + g_p)^{t-1}, \qquad \mathrm{OM}_t = \mathrm{OM}_1 \cdot (1 + g_{OM})^{t-1}$$

光伏充电成本恒为 `0`：`CFADS_t = Rev_t - OM_t`。

### 2.2 储能（电表侧交流口径）

- 额定容量 `C`（MWh）、放电深度 `DoD`、日循环次数 `n_{cyc}`、年运行天数 `D_{yr}`、往返效率 `η_{rt} ∈ (0, 1]`：

$$E_{\mathrm{chg},t} = C \times 10^3 (\mathrm{kWh/MWh}) \times \mathrm{DoD} \times n_{cyc} \times D_{yr} \times (1 - d)^{t-1}$$
$$E_{\mathrm{dis},t} = E_{\mathrm{chg},t} \times \eta_{rt}$$

**能量守恒与效率检验**：单程效率乘积等于往返效率——若充电环节效率 `η_c`、放电环节效率 `η_d`，则严格守恒下 `E_dis = E_chg · η_c · η_d`。本模型用单一往返效率 `η_rt` 合并表征（等价于将 `η_c` 归并到充电侧度量），因此在任意年份 `t` 都有 `E_dis,t / E_chg,t = η_rt`（常数），损耗能量 `E_chg,t - E_dis,t = E_chg,t(1 - η_rt) ≥ 0`。测试断言 `η_rt = 1` 时 `E_dis == E_chg`（无损极限）。

- 充放电电价随价格增长率 `g_p` 同比例变化：`p_{chg,t} = p_{chg,1}(1+g_p)^{t-1}`，`p_{dis,t} = p_{dis,1}(1+g_p)^{t-1}`（若用户希望峰谷价差随时间拉大或缩小，可将 `g_p` 设为不同情景下的综合等效增长率，当前版本充放电共用 `price_escalation`）。
- 收入与充电成本：

$$\mathrm{Rev}_t = E_{\mathrm{dis},t} \cdot p_{\mathrm{dis},t}, \qquad \mathrm{Cost}_{\mathrm{chg},t} = E_{\mathrm{chg},t} \cdot p_{\mathrm{chg},t}$$
$$\mathrm{CFADS}_t = \mathrm{Rev}_t - \mathrm{Cost}_{\mathrm{chg},t} - \mathrm{OM}_t$$

**储能经济性判据（单位放电角度）**：忽略资金时间价值与固定成本时，每放出 `1 kWh` 需充入 `1/η_rt kWh`，边际度电毛利为 `p_{dis} - p_{chg}/η_rt`。以储能预设为例：`1.05 - 0.30/0.88 = 1.05 - 0.3409 = 0.7091 元/kWh` 的边际价差，需要足以摊薄折现后的单位投资与运维固定成本，这也是为何基准 LCOS 为 `0.9148 元/kWh` 而非简单的充电电价乘效率倒数——LCOS 包含了 CAPEX 和 OM 的摊薄。

---

## 3. 融资与还本付息计划（归纳闭合证明）

设初始贷款本金 `L_0`、年利率 `r_L ≥ 0`、贷款期限 `m`（`1 ≤ m ≤ N`）。在 `t = 1..m` 正常还款，`t > m` 时所有债务流量严格为 `0`，期末贷款余额 `B_m = 0` 并保持 `B_t = 0 (t > m)`。

### 3.1 等额本息（Annuity）

目标年本息 `A = L_0 / a_{m, r_L}`，其中年金现值系数：

$$a_{m, r_L} = \sum_{t=1}^{m} (1+r_L)^{-t} = \frac{1 - (1+r_L)^{-m}}{r_L} \quad (r_L > 0); \qquad a_{m,0} = m$$

递推关系：`B_t = B_{t-1} - P_t`，`I_t = B_{t-1} r_L`，`P_t = A - I_t`（第 `m` 期 `P_m` 强制取 `B_{m-1}` 吸收浮点尾差，尾差量级 `< 1e-8` 元）。标准归纳可证：若按精确公式偿还，`B_k = L_0 · (1 - (1+r_L)^{-k})/(1 - (1+r_L)^{-m})`，代入 `k = m` 得 `B_m = 0`。第 1 年利息 `I_1 = L_0 r_L` 与还款方式无关（光伏基准均为 `11,200 万 × 3.6% = 403.20 万元`）。

### 3.2 等额本金（Equal Principal）

每期本金 `P_t = L_0 / m`，期初余额 `B_{t-1} = L_0 · (m - t + 1)/m`，利息：

$$I_t = r_L \cdot L_0 \cdot \frac{m - t + 1}{m}, \qquad \mathrm{DS}_t = \frac{L_0}{m} + I_t$$

对 `t = 1..m` 求和得**总利息闭式公式**：

$$I_{\mathrm{total}} = \sum_{t=1}^{m} I_t = \frac{r_L L_0}{m} \sum_{k=1}^{m} k = \frac{r_L L_0 (m + 1)}{2}$$

代入光伏基准（`L_0 = 11,200` 万元，`r_L = 0.036`，`m = 10`）：`I_total = 0.036 × 11,200 × 11 / 2 = 2,217.60 万元`（与等额本息 `2,335.00 万元` 相差 `117.40 万元` 节省，单元测试以 `abs=1e-8` 元精度锁定此恒等式）。

### 3.3 DSCR 与无贷款边界

$$\mathrm{DSCR}_t = \frac{\mathrm{CFADS}_t}{P_t + I_t} \quad (t \in \{1,\dots,m\},\ \mathrm{DS}_t > 0)$$

不在还款期的年份 `DSCR` 记为 `NaN`（避免把无债年份的无穷大或占位值混入最小/平均 DSCR 统计），`min_dscr = min_{t=1..m} DSCR_t`，`avg_dscr` 为 `t=1..m` 的算术平均（注意：平均 DSCR 是逐年比值的平均，不等于 `ΣCFADS / ΣDS` 的加权平均口径，两者在等额本金还款前高后低时存在细微差异，README 与报告均标注为 `avg_dscr` 平均口径）。当 `debt_ratio = 0` 时所有 `DS_t = 0`，`min_dscr = None`，前端显示“不适用（无贷款）”。

---

## 4. 现金流双口径与桥接恒等式

残值总额 `Salvage = CAPEX × salvage_rate`（仅在 `t = N` 非零）。定义：

$$CF_{\mathrm{proj},t} = -\mathrm{CAPEX}_t + \mathrm{CFADS}_t + \mathrm{Salvage}_t$$
$$CF_{\mathrm{eq},t} = CF_{\mathrm{proj},t} + \mathrm{LoanIn}_t - P_t - I_t$$

展开即可验证 `t = 0` 时 `CF_eq,0 = -CAPEX + L_0 = -(CAPEX - L_0)`；`1 ≤ t < N` 时 `CF_eq,t = CFADS_t - P_t - I_t`；`t = N` 时含期末残值与最后一期本息（若 `N == m`）或纯 CFADS 加残值（若 `N > m`）。

**未折现总量恒等式**：两边对 `t = 0..N` 求和，由于 `Σ LoanIn_t = L_0` 且 `Σ P_t = L_0`（本金借多少还多少），两项精确抵消，得到：

$$\sum_{t=0}^{N} CF_{\mathrm{eq},t} = \sum_{t=0}^{N} CF_{\mathrm{proj},t} - \sum_{t=1}^{m} I_t$$

即股东全周期未折现累计净所得 = 项目全周期未折现净所得 − 银行利息总和。光伏基准 `26,111.90 − 2,335.00 = 23,776.90 万元`，完全吻合。

**MM 无税定理数值表现**：在统一折现率 `r`（忽略税盾与财务困境成本）下：

$$\mathrm{NPV}_{\mathrm{eq}}(r) = \sum_{t=0}^{N} \frac{CF_{\mathrm{proj},t} + \mathrm{LoanIn}_t - \mathrm{DS}_t}{(1+r)^t} = \mathrm{NPV}_{\mathrm{proj}}(r) + \mathrm{PV}(\text{净融资现金流}, r)$$

由标准债券定价性质：若贷款利率 `r_L = r`（折现率等于贷款利率），则贷款现金流的现值 `PV(LoanIn - DS, r) = L_0 - L_0 = 0`，因此 **`NPV_eq(r) == NPV_proj(r)` 严格成立**；若 `r_L < r`，低息负债创造正净融资现值（`NPV_eq(r) > NPV_proj(r)`）；若 `r_L > r` 则相反。代码测试与 README 表对 `3.6% / 6.0% / 10.0%` 三档贷款利率做了精确数值验证。

---

## 5. NPV、IRR 与回收期的数值算法

### 5.1 IRR 多重根拒答的数学原理

对现金流多项式 `f(x) = Σ_{t=0}^{T} CF_t x^t`（令 `x = 1/(1+r)`，则 `r > 0 ⇔ 0 < x < 1`）。例如三期流 `CF = [c_0, c_1, c_2]`（`c_0 < 0`），两个正实根对应 `x_1 = 1+r_1 > 1`、`x_2 = 1+r_2 > 1`（或负根对应 `0 < x < 1`）：

`NPV(r)` 作为 `x = 1/(1+r)` 的二次多项式 `g(x) = c_0 + c_1 x + c_2 x^2`，未折现总和即 `g(1) = NPV(0)`，而 `g(x) = c_2(x - x_a)(x - x_b)`（用 `r` 表示为 `NPV(r) = CF_0 (1 - x_1/(1+r))(1 - x_2/(1+r))`）。代入 `r = 0`（即 `1+r = 1`）：

$$NPV(0) = CF_0 \cdot (1 - x_1)(1 - x_2)$$

只要两个根都是正利率（`x_1 > 1` 且 `x_2 > 1`），因子 `(1 - x_1)` 与 `(1 - x_2)` 均为负、乘积为正；再乘以初始投资 `CF_0 < 0`，必有 **`NPV(0) < 0`**（未折现净回收为负）！这说明一个反直觉事实：**满足“初始投资为正支出、全周期账面回本（未折现净流入为正）”前提的项目，不可能恰好有两个正实 IRR 根**。要出现多根同时 `NPV(0) > 0`，根数必为奇数个，最少就是 **3 个正根**。

构造法：指定三个正根 `r_1 = 0.10, r_2 = 0.20, r_3 = 0.30`，令 `x_1 = 1.1, x_2 = 1.2, x_3 = 1.3`，取：

$$NPV(r) = CF_0 \prod_{j=1}^{3}\left(1 - \frac{x_j}{1+r}\right) = CF_0\left(1 - \frac{S_1}{1+r} + \frac{S_2}{(1+r)^2} - \frac{S_3}{(1+r)^3}\right)$$

其中 `S_1 = 3.6`、`S_2 = 4.31`、`S_3 = 1.716`，取 `CF_0 = -100` 得：

$$CF = [c_0, c_1, c_2, c_3] = [-100,\ +360,\ -431,\ +171.6]$$

验证：`NPV(0.10) = NPV(0.20) = NPV(0.30) = 0`（机器精度内），而未折现总和 `ΣCF = -100 + 360 - 431 + 171.6 = +0.6 > 0`！若用朴素二分（不查多根）求 `r ∈ (0, 1]` 的根，会得到 10%、20% 或 30% 中某一个看似合理的答案，而项目真实的收益含义完全不确定。

**`irr_bisect` 实现流程**：
1. 前置检查：`CF_0 ≥ 0` 或 `ΣCF ≤ 0` 或 `Σ_{t≥1} CF_t ≤ 0` → `None`。
2. 计算 `hi`：从 `hi = 1.0`（100% 收益率）开始倍增（最多 14 次至 `16384`），直到 `NPV(hi) ≤ 0` 或 `hi ≥ 16384`。同时允许支持大于 100% 的 IRR（如 `[-1, 100]` 的 IRR 为 `99.0` 即 9900%，对应 `hi` 扩展到 `128` 以上）。
3. 多根保护：在 `(0, hi]` 构造 600 个对数等距网格点 `np.geomspace(lo_eps, hi, 600)`，统计相邻点间 NPV 值由正变负（`npv[i] > 0 and npv[i+1] < 0`）的穿越次数 `crossings`。仅当 `crossings == 1` 才继续，否则返回 `None`。
4. 精化二分：在上述包含唯一正根穿越的区间内做纯区间宽度二分，终止条件为 `(hi - lo) ≤ tol · max(1, |mid|)`（默认 `tol = 1e-12`，上限 200 次迭代），避免按 `NPV` 绝对金额阈值提前退出导致小额现金流精度受损（`[-100, 110]` 可精确求得 `0.1` 至 `1e-14`）。
5. `irr_vectorized(cfs_2d)`：用于蒙特卡洛大规模样本（例如 20,000 × 26 矩阵），向量化执行 60 次固定二分（`2^{-60} ≈ 8.7e-19` 已达双精度极限），无逐样本 600 点网格扫描以保证毫秒级性能。README 明确说明这一工程取舍：样本级 IRR 用于风险分布与分位数统计（搭配 `有效 IRR 样本占比` 指标监控无解比例），正式披露的项目级 IRR 一律使用带多根保护的 `irr_bisect`。

### 5.2 回收期插值与 IEEE-754 浮点容差

累计折现流 `Cum_k = Σ_{j=0}^{k} CF_j (1+r)^{-j}`。若无容差直接判断 `Cum_k ≥ 0`，则对于数学上恰在第 1 年回本的 `CF = [-100, 110]`、`r = 0.10`：计算机中 `1.1` 的二进制表示略大于 1.1（`1.1000000000000000888`），导致 `110 / 1.1 = 99.99999999999999`，`Cum_1 = -1.421e-14 < 0`，从而被误判为“第 1 年未回本”甚至整个寿命未回本（若后续无现金流则返回 `None`）。

修复：定义相对尺度容差 `ε = 10^{-12} · max(1.0, max_k |Cum_k|)`，用 `Cum_k ≥ -ε` 判定首次非负年份 `k`（`k=0` 时若 `Cum_0 ≥ -ε` 返回 `0.0`），插值：

$$T_{pb} = (k - 1) + \frac{-Cum_{k-1}}{CF_k \cdot DF_k}$$

（分子严格使用 `-Cum_{k-1}`；当 `Cum_{k-1}` 仅差 `-ε` 级舍入残差时，额外贡献远小于 `10^{-11}` 年。）

---

## 6. LCOE / LCOS 与 NPV 桥接恒等式的证明

以光伏为例，`LC = LCOE` 的分子为 `Num = CAPEX + PV(OM, r) - Salvage·DF_N(r)`，分母为 `Den = PV(E_out, r)`。则：

$$\mathrm{LC}(r) \cdot \mathrm{Den} = \mathrm{CAPEX} + \mathrm{PV}(\mathrm{OM}, r) - \mathrm{Salvage}\cdot DF_N(r)$$

而光伏全投资 NPV 展开为：

$$\mathrm{NPV}_{\mathrm{proj}}(r) = -\mathrm{CAPEX} + \mathrm{PV}(\mathrm{Rev}, r) - \mathrm{PV}(\mathrm{OM}, r) + \mathrm{Salvage}\cdot DF_N(r) = \mathrm{PV}(\mathrm{Rev}, r) - \left[\mathrm{CAPEX} + \mathrm{PV}(\mathrm{OM}, r) - \mathrm{Salvage}\cdot DF_N(r)\right] = \mathrm{PV}(\mathrm{Rev}, r) - \mathrm{LCOE}\cdot \mathrm{Den}$$

对储能 `LCOS`，分子 `Num = CAPEX + PV(OM + Cost_chg, r) - PV(Salvage, r)` 恰包含充电成本，因此同一恒等式 **`NPV_proj(r) = PV(Rev, r) − LC(r)·PV(E_out, r)` 对光伏和储能同时精确成立**。这也意味着当且仅当实际收入单价（或平准化收入单价 `PV(Rev)/PV(E_out)`）高于 LC 时，`NPV_proj(r) > 0`——把“平准化成本低于电价”的直觉判断与严格的折现 NPV 判据统一为同一个充要条件（在收入单价恒等于常数电价 `p` 时，`PV(Rev) = p · PV(E_out)`，故 `NPV(r) = (p - LC) · PV(E_out)`，即“电价 > LCOE ⇔ NPV > 0”严格等价；储能收入单价为常数时同理 `NPV(r) = (p_{dis} - LCOS) · PV(E_dis)`，其中 LCOS 已计入充电成本！）。

---

## 7. 蒙特卡洛统计模型详解

### 7.1 抽样与样本指标精确定义

样本量 `N_{MC}`，伪随机数发生器为 `np.random.default_rng(seed)`（PCG64，跨平台固定种子可复现）。三个独立乘数序列 `m_{p,i}`（价格/放电收益单价）、`m_{g,i}`（电量/发电量）、`m_{c,i}`（初始造价）：

- **三角分布**：`Tri(low, mode, high)`（要求 `low ≤ mode ≤ high` 且 `high > low`），均值 `(low + mode + high)/3`。
- **截断正态**：`max(min_multiplier, Normal(1.0, CV))`（`CV ≥ 0`，负值或低于下限的值被截断为 `min_multiplier`，默认 `min_multiplier = 0.05` 保证乘数恒正，不产生负发电量/负电价非物理状态）。当 `CV = 0` 时所有样本乘数严格为 `1.0`，全部样本退化为确定性基准（此时样本标准差 `s = 0`）。

令基准序列（未加随机扰动时）：`pv_rev_base = PV(Rev_基准, r)`，`pv_chg_base = PV(Cost_chg,基准, r)`（光伏为 0），`pv_om = PV(OM, r)`，`pv_energy_base = PV(E_out,基准, r)`，`df_n = (1+r)^{-N}`，基础残值 `S_0 = CAPEX · salvage_rate`。代码逐样本构造（用标量广播为长度为 `N_{MC}` 的向量）：

- 样本初始 CAPEX `capex_i = m_{c,i} · CAPEX`，样本残值 `salvage_i = m_{c,i} · S_0`（残值率固定，随初始造价同步缩放）；
- 样本运维折现值不随电量乘数变化：`PV(OM)_i = pv_om`（当前 MC 三个乘数不含 OM 单价独立乘数，运维价格变动通过敏感性分析覆盖）；
- **样本全投资 NPV**（`capex_vec` 已含 `m_{c,i}`）：

$$\mathrm{NPV}_i = m_{p,i} m_{g,i} \cdot \mathrm{pv\_rev\_base} - m_{g,i} \cdot \mathrm{pv\_chg\_base} - \mathrm{pv\_om} - \mathrm{capex}_i + \mathrm{salvage}_i \cdot df_n$$

  可见电价与电量以乘积 `m_{p,i}·m_{g,i}` 进入收入项（因此即便电价与电量独立，样本 NPV 与单一乘数的相关系数也不为 1，且与两者均正相关），充电成本随电量乘数 `m_{g,i}` 缩放（发更多电需充更多电，符合物理逻辑）。
- **样本 LCOS**（光伏则为 LCOE，令 `pv_chg_base = 0`）：

$$\mathrm{LC}_i = \frac{\mathrm{capex}_i + \mathrm{pv\_om} + m_{g,i}\cdot \mathrm{pv\_chg\_base} - \mathrm{salvage}_i \cdot df_n}{m_{g,i} \cdot \mathrm{pv\_energy\_base}}$$

  **关键代数性质**：将分子拆开除以分母，含 `m_{g,i}` 的充电成本项与分母 `m_{g,i}` 精确约去，得到：

$$\mathrm{LC}_i = \frac{\mathrm{capex}_i + \mathrm{pv\_om} - \mathrm{salvage}_i \cdot df_n}{m_{g,i} \cdot \mathrm{pv\_energy\_base}} + \frac{\mathrm{pv\_chg\_base}}{\mathrm{pv\_energy\_base}}$$

  这说明：① 单位电量的变动充电成本摊薄额 `pv_chg_base / pv_energy_base` **不受电量随机波动影响**（因为电量变了，要充的电也等比例变）；② 真正被利用率（电量乘数 `m_{g,i}`）摊薄的是固定投资与运维净残值项 `(capex_i + pv_om - pv_salv,i)`！这就是本模型 LCOS 的随机波动仅由造价乘数 `m_{c,i}` 与电量乘数 `m_{g,i}` 共同决定、而价格乘数 `m_{p,i}` 对 LCOS 完全无影响的原因——LCOS 是纯粹成本指标，与售价无关，非常干净！（单元测试 `test_tornado_bess_lcos_cost_purity` 在敏感性侧也验证了同样的独立性。）

### 7.2 解析期望公式推导与 5σ 一致性检验

由于 `E[m_{p} m_{g}] = E[m_p] E[m_g] = μ_p μ_g`（**前提：独立抽样**），对样本 NPV 公式逐项取期望即得精确闭式期望：

$$E[\mathrm{NPV}] = \mu_p \mu_g \cdot \mathrm{pv\_rev\_base} - \mu_g \cdot \mathrm{pv\_chg\_base} - \mathrm{pv\_om} - \mu_c \left(\mathrm{CAPEX} - S_0 \cdot df_n\right)$$

注意当三角分布对称（均值 = 众数 = `1.0`，即 `μ_p = μ_g = μ_c = 1`）时，`E[NPV]` **精确等于**确定性基准 `NPV_base`（而非近似），测试用 `abs = 1e-8` 万元锁定。默认三角分布因造价分布 `(0.90, 1.00, 1.12)` 右偏使其均值 `μ_c = 1.0066667` 大于 1，导致期望 CAPEX 高于基准 CAPEX，于是：

$$E[\mathrm{NPV}] - \mathrm{NPV}_{\mathrm{base}} = -(\mu_c - 1)\cdot\left(\mathrm{CAPEX} - \mathrm{PV}(\mathrm{Salvage})\right) = -0.0066667 \times 16{,}000\text{ 万元} = -106.6667\text{ 万元}$$

**5σ 收敛一致性标志**：样本均值 `bar_x` 的标准误估计为 `SE = s / sqrt(N_{MC})`（`s` 为样本标准差，自由度 `ddof=1`）。一致性判据为：

$$\left|\bar{x} - E[\mathrm{NPV}]\right| \le \max\left(5 \cdot \mathrm{SE},\ 10^{-9} \cdot \max(1, |E[\mathrm{NPV}]|)\right)$$

- 在正常随机抽样下（`CV > 0`），第二项机器精度容差远小于 `5·SE`，判定标准严格就是 5σ（正态近似下 5σ 外的概率仅约 `5.7e-7`，且本仓库固定种子已实测在界内）。
- 当 `CV = 0` 时所有样本完全相等、`SE = 0`，第二项 `10^{-9}` 相对容差专门吸收“300 个相同浮点数连加再除以 300”带来的 `1e-6` 元级浮点求和舍入误差，防止将完全确定的样本误报为“模拟不收敛”。这一点在 `stress_cfg`（负 NPV 情景）的 `CV=0` 测试中被首次抓出并修复。

### 7.3 零亏损样本不等于真实零风险（Rule of Three）

当 `N` 次独立蒙特卡洛试验中没有观测到负 NPV（例如光伏基准 `0/2000`），不能据此宣称项目真实亏损概率为 `0%`。设真实亏损概率为 `p`，`N` 次试验全不亏损的概率为 `(1-p)^N`。令 `(1-p)^N ≤ α`（取 `α = 0.05` 得单侧 `95%` 置信上限），解得：

$$p_{95\%,\mathrm{upper}} = 1 - \alpha^{1/N} = 1 - 0.05^{1/N} \approx \frac{-\ln(0.05)}{N} = \frac{2.9957}{N} \quad (\text{即 Rule of Three } 3/N)$$

对 `N = 2000`：`1 - 0.05^{1/2000} ≈ 0.001498 = 0.15%`。这一推导同时给出了该收敛判据的统计学解释边界。

### 7.4 皮尔逊相关系数的零方差保护

样本乘数与 NPV 的 Pearson 相关系数 `corr(X, Y) = cov(X, Y) / (s_X · s_Y)` 在 `X` 或 `Y` 标准差为 `0`（如 `CV = 0` 时 `m_p ≡ 1`）时数学上无定义（`0/0`）。代码做显式保护：任一方标准差 `np.std(...) == 0`（代码条件 `np.std(...) > 0` 为假）时返回 `0.0` 而不产生 `NaN` 或警告，界面与摘要表始终干净可读。

---

## 8. 敏感性口径说明

- 单参数扰动：`field` 为 `discount_rate` 时 `low_val = max(0.0005, base - swing*0.05)`（下限保护在 `0.05%` 即 `0.0005`）、`high_val = base + swing*0.05`；其他非折现率物理参数 `low_val = max(0.0, base*(1-swing))`（基准非负时下限截断为 `0.0`）、`high_val = base*(1+swing)`。`swing` 允许范围 `[0.01, 0.50]`（即 ±1% 到 ±50%）。
- 指标增量统一以“低参数值结果 − 基准结果”（`low_delta`）和“高参数值结果 − 基准结果”（`high_delta`）表示，`impact_span = |high_delta - low_delta|`。因此造价、折现率等“高投入压低收益”的参数 `low_delta > 0 > high_delta`；电价、利用小时等正向参数相反。`compute_tornado` 核心函数按 `impact_span` **升序**（并列按 `label` 升序稳定排序）返回 DataFrame 供程序调用；展示层（README 龙卷风表、PNG 图 3 与 UI 图）统一调用 `sort_tornado_for_display` 按 `impact_span` **降序**、并列跨度按中文 `label` 升序排序，使表格自上而下与图中自上而下逐行严格一致。图 3 采用组中心距 1.25、组内偏移 ±0.20、条高 0.36（组内上条 = 高参数值、下条 = 低参数值，条色蓝/橙区分 Δ 正负），并由几何断言测试锁定组内间距 0.40、组间距 0.85。

---

## 9. 工程边界汇总

完整边界清单与 README 第 9 节完全一致，核心要点复述：税前口径（不计企业所得税、增值税与附加、折旧抵税与税收优惠）；期初一次性投资、不计建设期利息资本化与营运资金；无宽限期与 DSRA；常数往返效率、固定日循环与指数衰减（不含电芯更换投资）；融资固定利率、单一电价增长率 `price_escalation` 同向缩放充放电价；MC 三乘数独立抽样且不含充电电价独立乘数维度（充电电价通过 `price_escalation` 或确定性敏感性覆盖）；DSCR 1.2 为行业经验参考线而非监管强制值；Dockerfile 已提供但未在本机 Docker 环境实机构建验证。
