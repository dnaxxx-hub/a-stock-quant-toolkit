# 📈 A股量化工具包 (A-Stock Quant Toolkit)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![GitHub Release](https://img.shields.io/github/v/release/dnaxxx-hub/a-stock-quant-toolkit)](https://github.com/dnaxxx-hub/a-stock-quant-toolkit/releases)

> **全链路 A 股量化交易工具包** — 从数据获取、多策略回测到实时监控、RL 强化学习交易，一应俱全。

---

## 🎯 项目简介

`a-stock-quant-toolkit` 是一套面向 A 股的**量化交易全链路工具包**，覆盖：

- ✅ **10+ 量化策略**：双均线、金叉死叉、KDJ、布林带、海龟策略、配对交易、多因子、GARCH-Kelly 仓位管理等
- ✅ **高性能回测引擎**：支持多股并行、交易成本、滑点、灵活信号生成
- ✅ **实时监控系统**：V2/V3 实时信号监控 + 迷你实盘看板 + 实盘仪表盘（Go + HTML）
- ✅ **RL 交易 Agent**：5 个版本循序渐进 — DQN → LSTM-DQN → TD算法 → Stable-Baselines → PPO
- ✅ **深度学习管道**：基于 LSTM 的日频特征提取 + 预测管线
- ✅ **GARCH-Kelly 仓位管理**：波动率建模 + 凯利公式最优仓位
- ✅ **实盘仪表盘**：Go 编写的 Web 服务，实时展示持仓、PnL、风险指标

---

## 🏗️ 目录结构

```
a-stock-quant-toolkit/
├── README.md                     # 项目说明
├── requirements.txt              # Python 依赖
├── LICENSE                       # MIT 许可证
│
├── engines/                      # 策略引擎
│   ├── strategy_engine.py        #   通用策略引擎
│   ├── astock_engine.py          #   A股专用引擎
│   └── strategy_v4.py            #   v4 版本策略引擎（主引擎）
│
├── strategies/                   # 10+ 策略实现
│   ├── strategy_v4.py            #   v4 主策略（双均线/KDJ/布林带/金叉/RSI等）
│   ├── hybrid_strategy.py        #   混合融合策略
│   ├── pair_trading_demo.py      #   配对交易策略
│   ├── astock_strategies.py      #   A股多因子策略集合
│   ├── kds_strategy.py           #   KDS 趋势跟踪策略
│   └── multi_agent_strategy.py   #   多智能体协同策略
│
├── backtest/                     # 回测框架
│   ├── backtest_v3.py            #   v3 回测引擎（主回测器）
│   └── backtest_engine.py        #   通用回测引擎
│
├── monitor/                      # 实时监控
│   ├── monitor_v2.py             #   v2 监控（信号+持仓）
│   ├── monitor_v3.py             #   v3 监控（增强版）
│   ├── mini_realtime.py          #   迷你实盘看板
│   ├── live_signal.py            #   实时信号推送
│   ├── main.go                   #   实盘仪表盘 Go 服务
│   ├── prices.go                 #   实时价格模块
│   ├── model.go                  #   数据模型
│   ├── kelly.go                  #   凯利计算
│   ├── garch.go                  #   GARCH 波动率
│   ├── portfolio.html            #   Web 仪表盘前端
│   └── portfolio_test.go         #   测试
│
├── rl_trader/                    # RL 交易 Agent
│   ├── rl_v1_dqn.py              #   v1: DQN 基础版
│   ├── rl_v2_lstm_dqn.py         #   v2: LSTM + DQN
│   ├── rl_v3_td_algorithms.py    #   v3: TD 算法族
│   ├── rl_v4_stable.py           #   v4: Stable-Baselines 集成
│   ├── rl_v4_td_lambda_dqn.py    #   v4: TD(λ) + DQN
│   └── rl_v5_ppo.py              #   v5: PPO 近端策略优化
│
├── models/                       # ML 模型
│   ├── dl_daily_pipeline_v2.py   #   深度学习日频管线
│   ├── ml_rl.py                  #   RL 基础模型
│   └── garch_kelly_sizer.py      #   GARCH-Kelly 仓位计算
│
└── utils/                        # 工具函数
    ├── garch_kelly_sizer.py      #   GARCH-Kelly 仓位管理器
    ├── garch_kelly_sizer_v2.py   #   改进版 GARCH-Kelly
    ├── garch_sizer.py            #   GARCH 模型
    ├── paper_trader.py           #   模拟交易器
    ├── astock_data.py            #   A股数据获取
    └── tsdb_quant_integration.py #   TSDB 量化集成
```

---

## 🚀 快速开始

### 环境要求

- Python 3.10+
- Go 1.20+（仅实盘仪表盘需要）
- pip / conda

### 安装

```bash
# 克隆仓库
git clone https://github.com/dnaxxx-hub/a-stock-quant-toolkit.git
cd a-stock-quant-toolkit

# 安装 Python 依赖
pip install -r requirements.txt
```

### 快速运行 — 回测

```python
from engines.strategy_v4 import StrategyV4
from backtest.backtest_v3 import BacktestEngine

# 初始化策略
strategy = StrategyV4(ma_short=5, ma_long=20, kdj_period=9)
engine = BacktestEngine(strategy)

# 加载数据并运行回测
data = load_stock_data("000300.SH")  # 沪深300
result = engine.run(data)
print(f"夏普比率: {result.sharpe:.2f}")
print(f"最大回撤: {result.max_drawdown:.2%}")
print(f"年化收益: {result.annual_return:.2%}")
```

### 启动实时监控

```bash
python monitor/monitor_v3.py --stocks 000300.SH 000001.SH --interval 60
```

### 训练 RL Agent

```bash
python rl_trader/rl_v5_ppo.py --train --episodes 1000
```

### 启动实盘仪表盘（Go）

```bash
cd monitor
go run main.go prices.go model.go kelly.go garch.go
# 浏览器打开 http://localhost:8080
```

---

## 📊 策略一览

| # | 策略名称 | 文件 | 描述 |
|---|---------|------|------|
| 1 | **双均线策略** | `strategy_v4.py` | 5日/20日均线金叉买入、死叉卖出 |
| 2 | **KDJ 策略** | `strategy_v4.py` | KDJ 指标超买超卖信号 |
| 3 | **布林带策略** | `strategy_v4.py` | 布林带上下轨突破交易 |
| 4 | **金叉死叉策略** | `strategy_v4.py` | 多均线组合金叉死叉系统 |
| 5 | **RSI 策略** | `strategy_v4.py` | RSI 超买超卖区域交易 |
| 6 | **海龟交易策略** | `strategy_v4.py` | 经典海龟交易法则 |
| 7 | **混合融合策略** | `hybrid_strategy.py` | 多信号加权融合 |
| 8 | **配对交易策略** | `pair_trading_demo.py` | 统计套利配对交易 |
| 9 | **A股多因子策略** | `astock_strategies.py` | 估值/动量/质量多因子 |
| 10 | **KDS 趋势策略** | `kds_strategy.py` | 自主研发趋势跟踪系统 |
| 11 | **多智能体策略** | `multi_agent_strategy.py` | 多 Agent 协同决策 |
| 12 | **GARCH-Kelly 仓位** | `utils/garch_kelly_sizer.py` | 波动率+凯利仓位管理 |

---

## 🤖 RL 交易 Agent 进化路线

| 版本 | 算法 | 核心特性 | 适用场景 |
|-----|------|---------|---------|
| **v1** | DQN | 基础深度 Q 网络，离散动作空间 | 入门 RL 交易 |
| **v2** | LSTM-DQN | 引入 LSTM 提取时序特征 | 捕捉价格序列模式 |
| **v3** | TD 算法族 | SARSA/Expected SARSA/Q-Learning | 策略评估对比 |
| **v4** | Stable-Baselines | Stable-Baselines3 封装集成 | 生产级 RL 交易 |
| **v5** | PPO | 近端策略优化，连续/离散动作 | **推荐：最佳实践** |

> 📘 **推荐路径**：直接从 `rl_trader/rl_v5_ppo.py` 开始，PPO 是目前最成熟的 RL 交易算法。

---

## 🔧 依赖

### Python 核心依赖

```text
numpy>=1.24.0
pandas>=2.0.0
matplotlib>=3.7.0
scikit-learn>=1.3.0
statsmodels>=0.14.0
arch>=6.0.0          # GARCH 模型
tensorflow>=2.13.0   # 或 pytorch
gym>=0.26.0          # RL 环境
stable-baselines3>=2.0.0  # RL 算法包
ta>=0.11.0           # 技术指标
tushare>=1.4.0       # A股数据
akshare>=1.10.0      # A股数据（备选）
```

### Go 依赖（实盘仪表盘）

```text
net/http (标准库)
encoding/json (标准库)
```

---

## 📸 功能截图

> 实时仪表盘（Go + HTML）展示持仓市值、PnL、风险指标。
>
> 监控终端展示实时信号推送、策略触发、仓位变化。
>
> RL Agent 训练曲线展示收益、夏普比率的收敛过程。

---

## 📄 许可证

本项目基于 MIT 许可证开源 — 详见 [LICENSE](LICENSE) 文件。

---

## ⚠️ 免责声明

**本工具仅供学习和研究目的。** 量化交易涉及重大金融风险，过去的表现不代表未来收益。使用本工具进行实盘交易前，请充分了解相关风险。作者不对因使用本软件而产生的任何损失承担责任。

---

## 🤝 贡献

欢迎 Issue 和 PR！如果你有新的策略或改进意见：

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/amazing-strategy`)
3. 提交改动 (`git commit -m 'feat: 新增XXX策略'`)
4. 推送到分支 (`git push origin feature/amazing-strategy`)
5. 创建 Pull Request

---

<p align="center">
  Made with ❤️ by Kai
</p>
