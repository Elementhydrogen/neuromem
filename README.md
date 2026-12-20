# NeuroMem v2.0

**零外部依赖的六支柱认知间隔重复调度与个人大脑参数自校准引擎**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-161918?style=flat-square)](https://www.python.org/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-zero%20(stdlib%20only)-2f5241?style=flat-square)](pyproject.toml)
[![License: MITNC-1.0](https://img.shields.io/badge/license-MITNC--1.0-blue?style=flat-square)](LICENSE)

[English README](README_EN.md) · [技术研究白皮书 (RESEARCH.md)](RESEARCH.md) · [免责声明 (DISCLAIMER.md)](DISCLAIMER.md) · [MITNC-1.0 协议 (LICENSE)](LICENSE)


> **NeuroMem** is a zero-dependency (Python 3.10+ stdlib only) spaced-repetition scheduling engine that unifies FSRS-6 memory modeling, response-time fluency (ARTS/ACT-R), sleep-consolidation bonuses, exam-date horizon compression, session-fatigue compensation, anti-interference queueing, and Empirical-Bayes per-user brain calibration. Drop it into any flashcard app; simulation benchmarks below, honest caveats included.
>
> Licensed under [MITNC-1.0](LICENSE) (MIT + NO CLAUDE) — commercial use allowed for everyone except Anthropic and its affiliates.

---

## 核心特性

市面上常见的背词与记忆软件大多只实现了 **SM-2**、**固定艾宾浩斯阶梯**，或**裸版 FSRS**。**NeuroMem** 将六项经同行评审的认知科学机制与在线贝叶斯个人大脑校准统一进同一个纯 Python 标准库引擎中：

1. **FSRS-6 21 权重幂律记忆核心（DSR 模型）**：用稳定度 $S$、难度 $D$、可提取度 $R(t, S)$ 替代固定间隔阶梯，支持跨天复习与当日巩固动态衰减。
2. **ARTS / ACT-R 毫秒级反应时流畅度调节**：同样点击「认识」，$1.2\text{s}$ 秒杀与犹豫 $7\text{s}$ 才想起对应不同的潜在提取强度，实时修正下一次稳定度增长。
3. **睡眠依赖系统巩固边界加成**：在跨过本地时间（UTC+8）夜间深睡边界且成功回忆时，对中短期记忆（$0.1 < S < 7.0$ 天）施加海马体-新皮层系统巩固增益。
4. **SSP-MMC 考期视野压缩**：针对有固定考试日（如医学专升本、考研、执业考试）的场景，自动压缩临考前跨过考试日的复习间隔，防止“考前一天刚好遗忘”。
5. **单次学习认知疲劳补偿**：随着单次连续刷题步数（`session_step`）增加，自动补偿注意衰减对反应时和困难度的影响。
6. **抗干扰交错排队引擎（`queue_engine.py`）**：结合编辑距离（Levenshtein）与首尾字母形近惩罚，将易混淆词形自动错开至少 5 张卡片，减少顺行与倒摄干扰。
7. **经验贝叶斯 / MAP 个人大脑校准（`personalizer.py`）**：根据用户历史复习日志联合优化个人遗忘衰减率 `w_decay`、稳定度缩放因子 `stability_scale` 与主观难度偏置 `difficulty_bias`，同时识别 24 小时昼夜节律最佳背诵时段，并为英语单词、解剖学、生理学、政治等不同学科提供独立认知基线。

---

## 仿真基准测试结果

我们在 [benchmarks/benchmark_sim.py](benchmarks/benchmark_sim.py) 中构建了 **150 名模拟学习者 × 120 张卡片 × 45 天固定考期** 的蒙特卡洛仿真（详见 [benchmarks/benchmark_report.md](benchmarks/benchmark_report.md)）：

| 调度算法 | 预测误差 Log Loss (越低越准) | 第 45 天考前留存率 | 人均总复习次数 | 相对原版节省复习量 |
| :--- | :---: | :---: | :---: | :---: |
| 原版固定艾宾浩斯阶梯 | 2.9973 | 96.17% | 1154.1 次 | 基准 |
| 经典 SM-2 | 0.4342 | 89.80% | 692.1 次 | -40.0% |
| 裸版 FSRS-6 | 0.4720 | 85.03% | 596.6 次 | -48.3% |
| **NeuroMem** | **0.4687** | **95.97%** | **720.1 次** | **-37.6%** |

> **诚实边界说明**：上表为基于认知科学先验参数的**合成蒙特卡洛仿真**结果，并非真人双盲临床试验；个性化大脑参数校准需积累真实复习日志（建议 $\ge 50$ 条）后方能充分体现个体曲线差异。详见 [DISCLAIMER.md](DISCLAIMER.md)。

---

## 快速上手

本项目仅依赖 **Python 3.10+ 标准库**，无需安装任何第三方科学计算包。

```bash
git clone https://github.com/Elementhydrogen/neuromem.git
cd neuromem
python3 -m unittest discover -s tests -v
python3 examples/quickstart.py
```

```python
from datetime import datetime, timedelta, timezone
from neuromem import calibrate_user_brain, preview_neuromem, schedule_neuromem, rank_study_candidates

tz = timezone(timedelta(hours=8))
now = datetime(2026, 12, 18, 20, 30, tzinfo=tz)
exam_date = datetime(2027, 2, 1, 9, 0, tzinfo=tz)

card = {"stability": 0.0, "difficulty": 5.0, "reps": 0, "lapses": 0}
print(preview_neuromem(card, now=now, exam_date=exam_date, subject="vocab"))

res = schedule_neuromem(
    card,
    rating=3,          # 1=忘记, 2=模糊, 3=认识, 4=太简单
    now=now,
    response_time_ms=1450,
    exam_date=exam_date,
    session_step=1,
    subject="vocab",
)
print(res["interval_label"], res["stability"], res["fluency_tag"])
```

---

## 数据来源与学术参考

- **FSRS-6 (Free Spaced Repetition Scheduler)**：Jarrett Ye 等人基于数亿条开源 Anki 复习日志训练的 21 参数幂律遗忘曲线与 DSR 模型（`open-spaced-repetition`）。
- **ARTS / ACT-R 反应时与提取流畅度**：Mettler, Massey & Kellman (2011, 2016) *Adaptive Response-Time-based Sequencing*；Pavlik & Anderson (2008) ACT-R 间隔效应模型。
- **SSP-MMC 考期最优调度**：Ye et al., *Stochastic Shortest Path for Memory-Driven Mastery*。
- **睡眠依赖系统巩固**：Stickgold (2005); Rasch & Born (2013) *About Sleep's Role in Memory*。
- **抗干扰与交错效应**：Kornell & Bjork (2008); Cepeda et al. (2006) 分布式练习与形近干扰研究。

---

## 开源协议

本项目采用 **[MITNC-1.0](LICENSE)**（MIT + NO CLAUDE）发布：除 Anthropic 及其关联方外，任何人可自由使用、修改、再分发，**含商业用途**，保留版权与协议文本即可；不得向 Anthropic 及其关联方授权或提供本作品。

使用前请务必阅读 [免责声明 (DISCLAIMER.md)](DISCLAIMER.md)。
