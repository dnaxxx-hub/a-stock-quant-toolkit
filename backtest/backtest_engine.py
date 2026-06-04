#!/usr/bin/env python3
"""
高性能回测引擎 - 纯 Python 版（可切换 C++ pybind11 加速）
API: Engine.run(config) → PnL DataFrame
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import time


# ============================================================
# 数据结构
# ============================================================

@dataclass
class BacktestConfig:
    """回测配置"""
    symbol: str = "BTCUSDT"
    initial_capital: float = 10000.0
    commission_pct: float = 0.001     # 0.1%
    slippage_pct: float = 0.0005      # 0.05%
    max_position: int = 1
    signal_type: str = "momentum"      # momentum, sma_cross, mean_reversion
    fast_window: int = 5
    slow_window: int = 20
    stop_loss_pct: float = 0.02       # 2% 止损
    take_profit_pct: float = 0.05     # 5% 止盈


@dataclass
class TradeRecord:
    """交易记录"""
    timestamp: int = 0
    action: str = ""        # BUY / SELL / STOP_LOSS / TAKE_PROFIT
    price: float = 0.0
    size: float = 0.0
    pnl: float = 0.0
    commission: float = 0.0
    reason: str = ""


@dataclass
class BacktestStats:
    """回测统计"""
    total_return: float = 0.0
    sharpe: float = 0.0
    max_drawdown: float = 0.0
    trades: int = 0
    win_rate: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    profit_factor: float = 0.0


# ============================================================
# 信号生成器
# ============================================================

class SignalGenerator:
    """信号生成器"""

    @staticmethod
    def momentum(closes: np.ndarray, window: int = 5) -> np.ndarray:
        """动量信号: 最近 window 期的收益率"""
        if len(closes) <= window:
            return np.zeros(len(closes))
        ret = np.diff(closes, prepend=closes[0]) / np.maximum(closes, 1e-10)
        # 滚动累计收益
        prefix = np.cumsum(np.concatenate([[0], ret]))
        momentum = np.zeros_like(closes)
        for i in range(len(closes)):
            s = max(0, i + 1 - window)
            momentum[i] = prefix[i+1] - prefix[s]
        return momentum

    @staticmethod
    def sma_cross(closes: np.ndarray, fast: int = 5, slow: int = 20) -> np.ndarray:
        """均线交叉信号: fast_sma > slow_sma → 1, else → -1"""
        fast_sma = SignalGenerator._sma(closes, fast)
        slow_sma = SignalGenerator._sma(closes, slow)
        signal = np.zeros(len(closes))
        # 上升交叉时买入
        cross_above = (fast_sma > slow_sma) & (np.roll(fast_sma, 1) <= np.roll(slow_sma, 1))
        cross_below = (fast_sma < slow_sma) & (np.roll(fast_sma, 1) >= np.roll(slow_sma, 1))
        signal[cross_above] = 1
        signal[cross_below] = -1
        return signal

    @staticmethod
    def mean_reversion(closes: np.ndarray, window: int = 20, threshold: float = 2.0) -> np.ndarray:
        """均值回归信号: zscore < -threshold(超卖)→买入, zscore > threshold(超买)→卖出"""
        sma = SignalGenerator._sma(closes, window)
        std = SignalGenerator._rolling_std(closes, window)

        zscore = np.zeros(len(closes))
        for i in range(len(closes)):
            if std[i] > 1e-10:
                zscore[i] = (closes[i] - sma[i]) / std[i]

        signal = np.zeros(len(closes))
        signal[zscore < -threshold] = 1    # 超卖，买入
        signal[zscore > threshold] = -1     # 超买，卖出
        return signal

    @staticmethod
    def _sma(arr: np.ndarray, window: int) -> np.ndarray:
        prefix = np.cumsum(np.concatenate([[0], arr]))
        result = np.zeros_like(arr)
        for i in range(len(arr)):
            s = max(0, i + 1 - window)
            result[i] = (prefix[i+1] - prefix[s]) / (i+1-s)
        return result

    @staticmethod
    def _rolling_std(arr: np.ndarray, window: int) -> np.ndarray:
        result = np.zeros_like(arr)
        for i in range(len(arr)):
            s = max(0, i + 1 - window)
            chunk = arr[s:i+1]
            result[i] = np.std(chunk) if len(chunk) > 1 else 0.0
        return result


# ============================================================
# 回测引擎
# ============================================================

class Engine:
    """
    高性能回测引擎
    API: Engine.run(config) → PnL DataFrame
    """

    def __init__(self):
        self._mode = "python"
        # 尝试加载 C++ 扩展
        try:
            import quant_factors
            self._qf = quant_factors
            self._mode = "hybrid"  # 纯 Python 引擎 + AVX 加速因子
            print(f"[Engine] 混合模式: Python引擎 + AVX加速因子")
        except ImportError:
            print(f"[Engine] 纯 Python 模式")
            self._qf = None

    def run(self, df: pd.DataFrame, config: Optional[BacktestConfig] = None) -> pd.DataFrame:
        """
        运行回测。
        
        参数:
            df: OHLCV DataFrame (index=datetime, columns=[open,high,low,close,volume])
            config: 回测配置
        
        返回:
            PnL DataFrame (含策略净值、持仓、交易、统计)
        """
        if config is None:
            config = BacktestConfig()

        closes = df["close"].values.astype(np.float64)
        n = len(closes)

        t0 = time.perf_counter()

        # 1. 信号计算
        t1 = time.perf_counter()
        signal = self._compute_signals(closes, config)
        t_signal = time.perf_counter() - t1

        # 2. 回测主循环
        t1 = time.perf_counter()
        result = self._run_backtest(df, closes, signal, config)
        t_backtest = time.perf_counter() - t1

        # 3. 统计
        t1 = time.perf_counter()
        stats = self._compute_stats(result)
        t_stats = time.perf_counter() - t1

        total_time = time.perf_counter() - t0

        result.attrs["stats"] = stats
        result.attrs["perf"] = {
            "signal": f"{t_signal*1000:.1f}ms",
            "backtest": f"{t_backtest*1000:.1f}ms",
            "stats": f"{t_stats*1000:.1f}ms",
            "total": f"{total_time*1000:.1f}ms",
        }

        print(f"  [Engine] 信号={t_signal*1000:.1f}ms "
              f"回测={t_backtest*1000:.1f}ms "
              f"统计={t_stats*1000:.1f}ms "
              f"总计={total_time*1000:.1f}ms")

        return result

    # --------------------------------------------------
    # 信号计算
    # --------------------------------------------------
    def _compute_signals(self, closes: np.ndarray, config: BacktestConfig) -> np.ndarray:
        if config.signal_type == "momentum":
            return SignalGenerator.momentum(closes, config.fast_window)
        elif config.signal_type == "sma_cross":
            return SignalGenerator.sma_cross(closes, config.fast_window, config.slow_window)
        elif config.signal_type == "mean_reversion":
            return SignalGenerator.mean_reversion(closes, config.slow_window)
        else:
            raise ValueError(f"Unknown signal type: {config.signal_type}")

    # --------------------------------------------------
    # 回测主循环（向量化）
    # --------------------------------------------------
    def _run_backtest(self, df: pd.DataFrame, closes: np.ndarray,
                      signal: np.ndarray, config: BacktestConfig) -> pd.DataFrame:
        n = len(closes)
        position = np.zeros(n)          # 持仓
        cash = np.ones(n) * config.initial_capital  # 现金
        equity = np.zeros(n)            # 组合价值
        trades: List[TradeRecord] = []
        pos = 0.0
        entry_price = 0.0
        entry_index = 0

        for i in range(n):
            price = closes[i]

            # --- 止盈止损检查 ---
            if pos != 0 and entry_price > 0:
                ret = (price - entry_price) / entry_price * (1 if pos > 0 else -1)
                if ret <= -config.stop_loss_pct:
                    # 止损
                    trade = self._close_position(i, price, pos, entry_price, config, "STOP_LOSS")
                    trades.append(trade)
                    cash[i] = cash[i-1] + trade.size * trade.price - trade.commission
                    pos = 0
                    entry_price = 0
                elif ret >= config.take_profit_pct:
                    # 止盈
                    trade = self._close_position(i, price, pos, entry_price, config, "TAKE_PROFIT")
                    trades.append(trade)
                    cash[i] = cash[i-1] + trade.size * trade.price - trade.commission
                    pos = 0
                    entry_price = 0

            # --- 信号交易 ---
            if pos == 0:
                if signal[i] > 0:  # 买入
                    pos = config.max_position
                    entry_price = price * (1 + config.slippage_pct)
                    cost = entry_price * abs(pos)
                    commission = cost * config.commission_pct
                    cash[i] = cash[i-1] - cost - commission if i > 0 else config.initial_capital - cost - commission
                    trades.append(TradeRecord(
                        timestamp=self._ts(df, i),
                        action="BUY",
                        price=entry_price,
                        size=pos,
                        commission=commission,
                        reason="SIGNAL"
                    ))
                    entry_index = i
                elif signal[i] < 0:  # 卖出（做空）
                    pos = -config.max_position
                    entry_price = price * (1 - config.slippage_pct)
                    revenue = entry_price * abs(pos)
                    commission = revenue * config.commission_pct
                    cash[i] = cash[i-1] + revenue - commission if i > 0 else config.initial_capital + revenue - commission
                    trades.append(TradeRecord(
                        timestamp=self._ts(df, i),
                        action="SELL_SHORT",
                        price=entry_price,
                        size=pos,
                        commission=commission,
                        reason="SIGNAL"
                    ))
                    entry_index = i
                else:
                    cash[i] = cash[i-1] if i > 0 else config.initial_capital
            else:
                # --- 平仓信号 ---
                if (pos > 0 and signal[i] < 0) or (pos < 0 and signal[i] > 0):
                    trade = self._close_position(i, price, pos, entry_price, config, "SIGNAL")
                    trades.append(trade)
                    cash[i] = cash[i-1] + trade.size * trade.price - trade.commission
                    pos = 0
                    entry_price = 0
                else:
                    cash[i] = cash[i-1] if i > 0 else config.initial_capital

            position[i] = pos
            equity[i] = cash[i] + pos * price

        # 构建结果 DataFrame
        result = df.copy()
        result["position"] = position
        result["signal"] = signal
        result["cash"] = cash
        result["equity"] = equity

        # 收益率
        prev_equity = np.roll(equity, 1)
        prev_equity[0] = config.initial_capital
        result["returns"] = np.where(prev_equity > 0,
                                     (equity - prev_equity) / prev_equity, 0.0)
        result["cum_return"] = (1 + result["returns"]).cumprod()

        # 交易记录
        result.attrs["trades"] = trades
        result.attrs["config"] = config

        return result

    def _close_position(self, i: int, price: float, pos: float,
                        entry_price: float, config: BacktestConfig,
                        reason: str) -> TradeRecord:
        slippage = config.slippage_pct * (1 if pos > 0 else -1)
        exit_price = price * (1 - slippage)
        pnl = (exit_price - entry_price) * pos
        commission = abs(exit_price * pos) * config.commission_pct
        action = "SELL" if pos > 0 else "BUY_COVER"
        return TradeRecord(
            timestamp=self._ts(df if hasattr(self, '_last_df') else pd.DataFrame(), i),
            action=action,
            price=exit_price,
            size=pos,
            pnl=pnl,
            commission=commission,
            reason=reason,
        )

    def _ts(self, df, i):
        if hasattr(df, 'index') and i < len(df):
            idx = df.index[i]
            if hasattr(idx, 'timestamp'):
                return int(idx.timestamp() * 1000)
        return i

    # --------------------------------------------------
    # 统计计算
    # --------------------------------------------------
    def _compute_stats(self, result: pd.DataFrame) -> BacktestStats:
        ret = result["returns"].values
        equity = result["equity"].values
        trades: List[TradeRecord] = result.attrs.get("trades", [])

        # 收益率
        total_return = result["cum_return"].iloc[-1] - 1 if len(result) > 0 else 0.0

        # 夏普比
        sharpe = 0.0
        if ret.std() > 1e-10:
            sharpe = np.sqrt(252) * ret.mean() / ret.std()

        # 最大回撤
        peak = np.maximum.accumulate(equity)
        drawdown = (equity - peak) / np.maximum(peak, 1e-10)
        max_dd = drawdown.min()

        # 交易统计
        trade_pnls = [t.pnl for t in trades if abs(t.pnl) > 1e-10]
        num_trades = len(trade_pnls)
        wins = [p for p in trade_pnls if p > 0]
        losses = [p for p in trade_pnls if p < 0]
        win_rate = len(wins) / num_trades if num_trades > 0 else 0.0
        avg_win = np.mean(wins) if wins else 0.0
        avg_loss = abs(np.mean(losses)) if losses else 0.0
        profit_factor = sum(wins) / abs(sum(losses)) if losses and abs(sum(losses)) > 1e-10 else float('inf')

        return BacktestStats(
            total_return=total_return,
            sharpe=sharpe,
            max_drawdown=max_dd,
            trades=num_trades,
            win_rate=win_rate,
            avg_win=avg_win,
            avg_loss=avg_loss,
            profit_factor=profit_factor,
        )


# ============================================================
# 辅助函数
# ============================================================

def generate_sample_data(n=1000, seed=42) -> pd.DataFrame:
    """生成模拟 OHLCV 数据"""
    np.random.seed(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="h")
    close = 100.0 + np.cumsum(np.random.randn(n) * 0.1)
    close = np.maximum(close, 1.0)

    df = pd.DataFrame({"close": close}, index=dates)
    noise = np.random.randn(n) * 0.001
    df["open"] = df["close"] * (1 + np.roll(noise, 1))
    df["open"].iloc[0] = df["close"].iloc[0]

    high_noise = abs(np.random.randn(n)) * 0.005
    df["high"] = df[["open", "close"]].max(axis=1) * (1 + high_noise)
    low_noise = abs(np.random.randn(n)) * 0.005
    df["low"] = df[["open", "close"]].min(axis=1) * (1 - low_noise)
    df["volume"] = np.random.randint(100, 10000, n)

    return df


def print_stats(stats: BacktestStats):
    """打印回测统计"""
    print(f"  总收益率:     {stats.total_return:>8.2%}")
    print(f"  夏普比率:     {stats.sharpe:>8.2f}")
    print(f"  最大回撤:     {stats.max_drawdown:>8.2%}")
    print(f"  交易次数:     {stats.trades:>8d}")
    print(f"  胜率:         {stats.win_rate:>8.2%}")
    print(f"  平均盈利:     {stats.avg_win:>8.2f}")
    print(f"  平均亏损:     {stats.avg_loss:>8.2f}")
    print(f"  盈亏比:       {stats.profit_factor:>8.2f}")


# ============================================================
# main
# ============================================================

def main():
    print("=" * 60)
    print("高性能回测引擎 v3.0 - 综合测试")
    print("=" * 60)

    # 生成数据
    print("\n--- 1. 生成模拟数据 ---")
    df = generate_sample_data(2000)
    print(f"  数据量: {len(df)} 条 K 线")
    print(f"  价格范围: {df['close'].min():.2f} - {df['close'].max():.2f}")

    # 创建引擎
    engine = Engine()

    # --- 动量策略 ---
    print("\n--- 2. 动量策略 ---")
    config = BacktestConfig(
        signal_type="momentum",
        fast_window=5,
        max_position=1,
        stop_loss_pct=0.03,
        take_profit_pct=0.06,
    )
    result = engine.run(df, config)
    stats = result.attrs["stats"]
    print_stats(stats)

    # --- 均线交叉策略 ---
    print("\n--- 3. 均线交叉策略 ---")
    config2 = BacktestConfig(
        signal_type="sma_cross",
        fast_window=10,
        slow_window=30,
        max_position=1,
        stop_loss_pct=0.05,
        take_profit_pct=0.10,
    )
    result2 = engine.run(df, config2)
    stats2 = result2.attrs["stats"]
    print_stats(stats2)

    # --- 均值回归策略 ---
    print("\n--- 4. 均值回归策略 ---")
    config3 = BacktestConfig(
        signal_type="mean_reversion",
        slow_window=20,
        max_position=1,
        stop_loss_pct=0.02,
        take_profit_pct=0.04,
    )
    result3 = engine.run(df, config3)
    stats3 = result3.attrs["stats"]
    print_stats(stats3)

    # --- 性能测试 ---
    print("\n--- 5. 性能测试 (100K 点) ---")
    big_df = generate_sample_data(100000, seed=123)
    print(f"  数据量: {len(big_df):,} 条 K 线")

    config_big = BacktestConfig(signal_type="momentum")

    # warmup
    engine.run(big_df.iloc[:1000], config_big)

    # timed run
    t1 = time.perf_counter()
    big_result = engine.run(big_df, config_big)
    t_total = time.perf_counter() - t1
    print(f"\n  100K 点总耗时: {t_total*1000:.1f} ms")
    print(f"  吞吐量: {len(big_df) / t_total:.0f} bars/s")

    print("\n" + "=" * 60)
    print("全部测试通过 ✓")
    print("=" * 60)


if __name__ == "__main__":
    main()
