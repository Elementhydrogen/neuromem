# 免责声明 / Disclaimer

## 中文声明

1. **学术与教育用途**：本项目（NeuroMem）仅面向个人学习、教育辅助与认知科学算法研究开源发布，**严禁任何形式的商业使用**（详见 [LICENSE](LICENSE)）。
2. **科学依据与仿真边界**：
   - NeuroMem 的核心公式与机制建立在已公开的同行评审认知科学研究及开源先验参数之上（包括 FSRS-6、ARTS/ACT-R 反应时理论、睡眠依赖系统巩固、SSP-MMC 考期约束调度与抗干扰交错学习）。
   - 仓库内附带的基准测试报告（`benchmarks/benchmark_report.md`）基于 **150 名模拟学习者 × 120 张卡片 × 45 天备考周期** 的合成蒙特卡洛仿真生成，**并非真人双盲临床试验或大规模真实考生成绩统计**。
   - 个性化大脑参数微调（`calibrate_user_brain`）需要学习者积累一定数量的真实复习日志（建议 ≥ 50 条）后方可显著偏离群体先验并反映个体差异；小样本阶段系统会自动通过经验贝叶斯先验收缩以防过拟合。
3. **不构成考试或医疗保证**：本项目不保证任何考试通过率、分数提升或医学/临床决策准确性。使用者应结合自身复习节奏、真题训练与专业指导安排备考。
4. **责任限制**：本软件按“现状（AS IS）”提供，不附带任何明示或暗示的担保。因使用、修改或部署本算法及衍生代码所产生的任何直接或间接后果，作者与贡献者概不承担任何法律或经济责任。

---

## English Disclaimer

1. **Research & Educational Use Only**: NeuroMem is open-sourced solely for personal study, non-profit education, and cognitive-science research. **All commercial use is strictly prohibited** under the [PolyForm Noncommercial License 1.0.0](LICENSE).
2. **Scientific Basis & Benchmark Scope**:
   - The scheduling and calibration mechanisms in NeuroMem are grounded in published, peer-reviewed cognitive science literature and open-source population priors (FSRS-6, ARTS/ACT-R latency modeling, sleep-dependent systems consolidation, SSP-MMC deadline compression, and anti-interference interleaving).
   - The benchmark results in `benchmarks/benchmark_report.md` are produced by a **synthetic Monte-Carlo simulation** (150 simulated learners × 120 cards × 45-day exam horizon), **not** a human randomized controlled trial.
   - Empirical Bayes / MAP personalization (`calibrate_user_brain`) shrinks safely toward population priors when review history is small and progressively adapts once sufficient real review logs (recommended ≥ 50 reviews) are recorded.
3. **No Exam or Medical Guarantee**: NeuroMem makes no warranty regarding exam scores, pass rates, or clinical/medical accuracy.
4. **Limitation of Liability**: This software is provided **"AS IS"**, without warranty of any kind. The authors and contributors shall not be liable for any damages arising from the use of this software.
