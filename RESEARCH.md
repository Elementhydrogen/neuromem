# NeuroMem v2.0 技术研究白皮书 / Technical Research Notes

## 1. 研究动机与问题定义

传统记忆软件在真实备考场景（尤其是高压医学/外语/通识混合备考）中存在四类结构性缺陷：

1. **固定阶梯僵化**：传统艾宾浩斯定时阶梯（如 5 分钟 → 30 分钟 → 12 小时 → 1 天 → 2 天 → 4 天…）无视词条难度差异与用户个体遗忘速度，导致简单题被过度重复（在 45 天仿真中高达 **1154.1 次/人**）。
2. **忽略作答潜伏期（Response Time）**：传统 4 键自评（Again / Hard / Good / Easy）存在主观漂移；相同评分下，$1.1\text{s}$ 脱口而出与 $7.5\text{s}$ 苦思冥想的记忆提取强度截然不同。
3. **固定考期失配**：开源 FSRS 默认追求长期稳态留存，但在有明确考试日（Exam Horizon）的场景下，临考前最后几天的超长间隔可能导致卡片刚好在考前跌破目标留存率（仿真中裸版 FSRS-6 第 45 天考前留存跌至 **85.03%**）。
4. **冷启动与小样本过拟合**：直接对单个用户拟合 21 个 FSRS 参数在 $< 100$ 条记录时极易发散，必须采用带先验收缩的经验贝叶斯低维重参数化。

---

## 2. 数学模型与六支柱架构

### 2.1 支柱一：FSRS-6 幂律 DSR 核心

对于经过 $t$ 天、当前稳定度为 $S$（天）、个人衰减指数为 $w_{20}$（默认 `0.1542`）的记忆痕迹，其可提取概率为：

$$R(t, S) = \left(1 + \text{factor} \cdot \frac{t}{S \cdot \alpha_S}\right)^{-w_{20}}, \quad \text{factor} = 0.9^{-1/w_{20}} - 1$$

其中 $\alpha_S$ 为个人稳定度缩放因子（`stability_scale`，先验均值 $1.0$）。目标留存率 $R_{\text{req}}$ 对应的最优复习间隔为：

$$I(S, R_{\text{req}}) = \frac{S \cdot \alpha_S}{\text{factor}} \left(R_{\text{req}}^{-1/w_{20}} - 1\right)$$

### 2.2 支柱二：ARTS / ACT-R 反应时流畅度调节

以用户在线中位反应时 $RT_{\text{med}}$（结合学科基线）为参照，计算标准化流畅度比率 $\rho = RT / RT_{\text{med}}$（在单次疲劳补偿之后）：

- $\rho < 0.70$（`秒杀流畅`）：对稳定度增量施加正向加成（最高 $+20\%$），并轻微下调难度 $D$；
- $0.70 \le \rho \le 1.80$（`正常提取`）：保持标准 DSR 更新；
- $\rho > 1.80$（`犹豫脆弱`）：抑制稳定度增长并轻微上调难度 $D$，防止高耗时“假认识”导致下次间隔过长。

### 2.3 支柱三：睡眠依赖系统巩固边界

当跨日复习（`last_local.date() < now_local.date()`，UTC+8）且成功回忆（`rating >= 3`）、卡片处于中短期巩固窗口（$0.1 < S_{\text{prev}} < 7.0$ 天）时，乘以学科睡眠巩固权重加成：

$$S_{\text{next}} \leftarrow S_{\text{next}} \cdot (1 + 0.10 \cdot w_{\text{sleep}})$$

### 2.4 支柱四：SSP-MMC 考期视野压缩

当存在未来考试时间 $T_{\text{exam}}$ 且常规最优下次复习时间 $T_{\text{now}} + I > T_{\text{exam}}$ 时，按考期压缩比（受学科 `deadline_weight` 调制，范围 $[0.50, 0.85]$）将间隔压缩至考试前：

$$I_{\text{compressed}} = \min\Big(T_{\text{exam}} - T_{\text{now}},\; \max\big(0.5,\; r_{\text{compress}} \cdot (T_{\text{exam}} - T_{\text{now}})\big)\Big)$$

### 2.5 支柱五：单次学习认知疲劳补偿

随着连续学习步数 `session_step` 增加，以温和对数/线性截断斜率对反应时与困难度更新进行微调，避免连续刷到第 40 题后因工作记忆疲劳而误判词条本身难度。

### 2.6 支柱六：抗干扰交错排队（`queue_engine.py`）

对候选卡片 $c$ 综合考虑逾期紧迫度、错误次数（leech）与近期已展示卡片集合 $\mathcal{H}_{5}$ 的词形相似度（Levenshtein 相似度 + 首尾 2 字符匹配惩罚）。高相似词形（如 `affect` 与 `effect`）会被施加显著负分，自动错开至少 5 张卡片，降低顺行/倒摄干扰。

---

## 3. 经验贝叶斯 / MAP 个人大脑校准（`personalizer.py`）

为解决小样本过拟合问题，我们在保持 21 个 FSRS-6 群体结构权重不变的前提下，构造 3 维低自由度个人大脑参数向量 $\theta = (w_{\text{decay}}, \alpha_S, b_D)$，优化带 L2 高斯先验的正则化二元交叉熵目标函数：

$$\mathcal{L}_{\text{MAP}}(\theta) = \frac{1}{N}\sum_{i=1}^{N} \Big[-y_i \log \hat{R}_i - (1 - y_i)\log(1 - \hat{R}_i)\Big] + \frac{\lambda_{\text{prior}}}{N}\left[\left(\frac{w_{\text{decay}} - 0.1542}{0.08}\right)^2 + \left(\frac{\alpha_S - 1.0}{0.25}\right)^2\right]$$

- **多轮坐标下降 + 黄金分割搜索**：在 $w_{\text{decay}} \in [0.06, 0.45]$ 与 $\alpha_S \in [0.55, 1.80]$ 上联合寻优，纯 Python 标准库即可在毫秒级完成单用户 1500 条日志校准。
- **难度偏置收缩**：$b_D = \text{clip}\big(3.0(\hat{e}_{\text{fail}} - \bar{e}_{\text{fail}}) \cdot \frac{N}{N + 15},\; -1.5,\; 1.5\big)$。
- **历史兼容**：对缺失 `stability_before` / `elapsed_days` 的旧复习日志，按 `card_id` 时间顺序自动重建近似先验轨迹。
- **分学科基线**：针对 `vocab`（2.4s / 90%）、`anatomy`（4.2s / 92%）、`physiology`（5.2s / 91%）、`politics`（6.5s / 93%）分别设定不同的提取耗时基线、目标留存率、睡眠权重与考期压缩权重。

---

## 4. 数据来源与仿真方法论

1. **群体先验参数来源**：`FSRS6_DEFAULT_WEIGHTS` 直接采用开源社区 `open-spaced-repetition` 基于大规模真实 Anki 复习日志训练发布的 FSRS-6 默认 21 权重。
2. **蒙特卡洛仿真设定（`benchmarks/benchmark_sim.py`）**：
   - 150 名具有异质遗忘率、难度偏置与反应时分布的合成考生；
   - 每人 120 张卡片，固定 45 天考试倒计时；
   - 统一以真实隐含遗忘模型采样回忆成败，在相同规则下对比 Legacy Ebbinghaus、SM-2、Vanilla FSRS-6 与 NeuroMem 的 `Log Loss`、第 45 天考前留存率与总复习次数。
3. **局限性声明**：合成仿真受限于模拟生成器的结构假设，不能替代真实人群的长期随机对照实验；真实个体化效果取决于用户持续记录真实复习与反应时数据。
