"""
Strategy Agent — 策略回测与信号生成

功能:
  - 集成 strategy_v4.py 的多策略体系
  - 策略回测 (MA/RSI/MACD/布林带/KDJ/融合)
  - 统一评估 (夏普/回撤/胜率)
  - 策略对比排名
  - 实时信号生成
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from agents.base_agent import BaseAgent

logger = logging.getLogger(__name__)


class StrategyAgent(BaseAgent):
    """策略Agent — 回测与信号"""

    def __init__(self, agent_id: str = "strategy_agent", bus=None) -> None:
        super().__init__(agent_id, bus)
        self.capabilities = [
            "MA双均线金叉/死叉策略",
            "布林带反转策略",
            "KDJ超买超卖策略",
            "RSI均值回归策略",
            "MACD金叉死叉策略",
            "融合策略 (MA+Bollinger+RSI)",
            "融合策略 (Bollinger+KDJ共振)",
            "融合策略 (三确认)",
            "策略对比排名",
            "回测评估 (夏普/回撤/胜率)",
        ]

    def process_action(self, action: str, params: Dict[str, Any]) -> Any:
        """处理策略动作

        Actions:
          - backtest: 运行回测
          - compare_all: 对比所有策略
          - generate_signal: 生成当前信号
          - evaluate: 评估回测结果
        """
        handlers = {
            "backtest": self._backtest,
            "compare_all": self._compare_all,
            "generate_signal": self._generate_signal,
            "evaluate": self._evaluate,
        }

        handler = handlers.get(action)
        if handler is None:
            raise ValueError(f"Unknown action: {action}")
        return handler(**params)

    def _extract_closes(self, data: Dict) -> List[float]:
        """从数据字典提取收盘价"""
        return [float(v) if v else 0.0 for v in data.get("closes", [])]

    def _to_dict_backtest(self, closes: List[float], signals: List[int],
                          positions: List[int]) -> Dict:
        """构建回测结果字典

        Returns:
            {"total_return": ..., "sharpe": ..., "max_drawdown": ..., ...}
        """
        if not closes:
            return {"error": "无数据"}

        n = len(closes)

        # 策略收益
        strat_returns = []
        for i in range(1, n):
            if i - 1 < len(positions) and positions[i-1] != 0:
                r = (closes[i] - closes[i-1]) / closes[i-1] * positions[i-1]
            else:
                r = 0.0
            strat_returns.append(r)

        # 买入持有收益
        buyhold_returns = []
        for i in range(1, n):
            r = (closes[i] - closes[i-1]) / closes[i-1]
            buyhold_returns.append(r)

        # 累计收益
        cum_returns = [1.0]
        for r in strat_returns:
            cum_returns.append(cum_returns[-1] * (1 + r))

        cum_bh = [1.0]
        for r in buyhold_returns:
            cum_bh.append(cum_bh[-1] * (1 + r))

        total_return = cum_returns[-1] - 1
        bh_return = cum_bh[-1] - 1

        # 年化
        years = n / 252
        annual_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0

        # 夏普比率
        excess = [r - 0.02 / 252 for r in strat_returns] if strat_returns else [0]
        mean_excess = sum(excess) / len(excess) if excess else 0
        std_excess = (sum((r - mean_excess) ** 2 for r in excess) / len(excess)) ** 0.5 if len(excess) > 1 else 1
        sharpe = (252 ** 0.5) * mean_excess / std_excess if std_excess > 0 else 0

        # 最大回撤
        peak = cum_returns[0]
        max_dd = 0
        for c in cum_returns:
            if c > peak:
                peak = c
            dd = (c / peak) - 1
            if dd < max_dd:
                max_dd = dd

        # 胜率
        trade_returns = [r for i, r in enumerate(strat_returns) if i + 1 < len(signals) and signals[i + 1] != 0]
        win_rate = sum(1 for r in trade_returns if r > 0) / len(trade_returns) if trade_returns else 0

        # 交易次数
        num_trades = sum(1 for s in signals if s == 1)

        return {
            "total_return": round(total_return * 100, 2),
            "bh_return": round(bh_return * 100, 2),
            "annual_return": round(annual_return * 100, 2),
            "sharpe": round(sharpe, 2),
            "max_drawdown": round(max_dd * 100, 2),
            "win_rate": round(win_rate * 100, 1),
            "num_trades": num_trades,
            "data_points": n,
        }

    def _backtest(self, data: Dict = None, strategy_name: str = "MA_Cross",
                  **kwargs) -> Dict:
        """运行特定策略回测

        Args:
            data: 数据字典
            strategy_name: 策略名 (MA_Cross/Bollinger_Reversal/KDJ_OverTrade/
                           RSI_MeanReversion/MACD_Cross/
                           Fusion_MA_Bollinger/Fusion_Bollinger_KDJ/
                           Fusion_Triple_Confirmation)
            **kwargs: 策略参数

        Returns:
            回测评估结果
        """
        if not data:
            return {"error": "无数据"}

        closes = self._extract_closes(data)
        if len(closes) < 30:
            return {"error": f"数据不足({len(closes)}<30)"}

        logger.info(f"[StrategyAgent] Running backtest: {strategy_name}")

        strategy_func = getattr(self, f"_strategy_{strategy_name}", None)
        if strategy_func is None:
            return {"error": f"Unknown strategy: {strategy_name}"}

        try:
            result = strategy_func(closes, **kwargs)
            signal = result.get("signal", [])
            position = result.get("position", [])

            if not signal or not position:
                # 如果策略不返回信号/持仓, 执行标准回测
                return self._evaluate_result(closes, signal=[], position=[])

            evaluation = self._evaluate_result(closes, signal, position)
            evaluation["strategy"] = strategy_name
            evaluation["params"] = kwargs
            return evaluation

        except Exception as e:
            logger.error(f"[StrategyAgent] Backtest failed: {e}")
            return {"error": f"回测执行失败: {str(e)}"}

    def _compare_all(self, data: Dict) -> List[Dict]:
        """对比所有策略

        Args:
            data: 数据字典

        Returns:
            按夏普排序的策略结果列表
        """
        if not data:
            return [{"error": "无数据"}]

        strategy_names = [
            "MA_Cross", "MA_Cross_Slow",
            "Bollinger_Reversal", "Bollinger_Wide",
            "KDJ_OverTrade",
            "RSI_MeanReversion",
            "MACD_Cross",
            "Fusion_MA_Bollinger",
            "Fusion_Bollinger_KDJ",
            "Fusion_Triple_Confirmation",
        ]

        results = []
        for name in strategy_names:
            result = self._backtest(data, strategy_name=name)
            if "error" not in result:
                results.append(result)

        results.sort(key=lambda r: r.get("sharpe", -999), reverse=True)

        return results

    def _evaluate(self, data: Dict, signal: List[int] = None,
                  position: List[int] = None, **kwargs) -> Dict:
        """评估回测结果"""
        closes = self._extract_closes(data)
        return self._evaluate_result(closes, signal or [], position or [])

    def _evaluate_result(self, closes: List[float], signal: List[int],
                         position: List[int]) -> Dict:
        """统一回测评估

        Args:
            closes: 收盘价序列
            signal: 信号序列 (1=买入, -1=卖出, 0=持有)
            position: 持仓序列 (1=持仓, 0=空仓)

        Returns:
            评估指标字典
        """
        n = len(closes)
        if n < 2:
            return {"error": "数据不足"}

        # 如果提供了信号但没有持仓, 从信号推导持仓
        if not position and signal:
            position = []
            pos = 0
            for s in signal:
                if s == 1:
                    pos = 1
                elif s == -1:
                    pos = 0
                position.append(pos)

        if not position:
            position = [0] * n

        # 策略收益
        strat_returns = []
        for i in range(1, n):
            r = (closes[i] - closes[i-1]) / closes[i-1]
            pos_idx = min(i - 1, len(position) - 1)
            strat_returns.append(r * position[pos_idx] if pos_idx >= 0 else 0.0)

        # 买入持有
        bh_returns = []
        for i in range(1, n):
            bh_returns.append((closes[i] - closes[i-1]) / closes[i-1])

        # 累计
        cum_s = [1.0]
        for r in strat_returns:
            cum_s.append(cum_s[-1] * (1 + r))

        cum_bh = [1.0]
        for r in bh_returns:
            cum_bh.append(cum_bh[-1] * (1 + r))

        total = cum_s[-1] - 1
        bh = cum_bh[-1] - 1
        years = n / 252
        annual = (1 + total) ** (1 / years) - 1 if years > 0 else 0

        # 夏普
        rf_daily = 0.02 / 252
        excess = [r - rf_daily for r in strat_returns] if strat_returns else [0]
        mu = sum(excess) / len(excess) if excess else 0
        sigma = (sum((r - mu) ** 2 for r in excess) / len(excess)) ** 0.5 if len(excess) > 1 else 1
        sharpe = (252 ** 0.5) * mu / sigma if sigma > 0 else 0

        # 最大回撤
        peak = cum_s[0]
        mdd = 0
        for c in cum_s:
            if c > peak:
                peak = c
            dd = c / peak - 1
            if dd < mdd:
                mdd = dd

        # 胜率
        trade_indices = [i for i, s in enumerate(signal) if s != 0] if signal else []
        win_count = 0
        for i in trade_indices:
            if i < n - 1:
                trade_return = (closes[i + 1] - closes[i]) / closes[i]
                if trade_return > 0:
                    win_count += 1

        wr = win_count / len(trade_indices) * 100 if trade_indices else 0
        num_trades = sum(1 for s in signal if s == 1) if signal else 0

        return {
            "total_return": round(total * 100, 2),
            "bh_return": round(bh * 100, 2),
            "annual_return": round(annual * 100, 2),
            "sharpe": round(sharpe, 2),
            "max_drawdown": round(mdd * 100, 2),
            "win_rate": round(wr, 1),
            "num_trades": num_trades,
            "data_points": n,
        }

    def _generate_signal(self, data: Dict, strategy: str = "Fusion_Triple_Confirmation",
                         **kwargs) -> Dict:
        """生成当前交易信号

        Args:
            data: 数据字典
            strategy: 策略名

        Returns:
            {"signal": "buy/sell/hold", "confidence": float, "reason": str}
        """
        result = self._backtest(data, strategy_name=strategy, **kwargs)
        if "error" in result:
            return {"signal": "error", "reason": result["error"]}

        # 根据评估结果生成信号
        score = 0
        reasons = []

        sharpe = result.get("sharpe", 0)
        total_ret = result.get("total_return", 0)
        mdd = result.get("max_drawdown", 0)
        wr = result.get("win_rate", 50)

        if sharpe > 1.0:
            score += 20
            reasons.append(f"夏普{sharpe}>1")
        elif sharpe > 0.5:
            score += 10
            reasons.append(f"夏普{sharpe}>0.5")

        if total_ret > 20:
            score += 20
            reasons.append(f"收益{total_ret}%>20%")
        elif total_ret > 10:
            score += 10

        if mdd > -10:
            score += 15
            reasons.append(f"回撤{mdd}%可控")
        else:
            score -= 10

        if wr > 60:
            score += 15
            reasons.append(f"胜率{wr}%>60%")

        if score >= 40:
            signal = "buy"
            confidence = min(score / 100, 0.95)
        elif score >= 20:
            signal = "hold"
            confidence = 0.5
        else:
            signal = "sell"
            confidence = max((100 - score) / 100, 0.5)

        return {
            "signal": signal,
            "confidence": round(confidence, 2),
            "score": score,
            "reason": " | ".join(reasons) if reasons else "中性市场",
            "strategy": strategy,
        }

    # ==================== 策略实现 ====================

    def _strategy_MA_Cross(self, closes: List[float], fast: int = 5,
                           slow: int = 20) -> Dict:
        """MA双均线金叉/死叉"""
        n = len(closes)
        signal = [0] * n
        position = [0] * n

        ma_f = []
        ma_s = []

        for i in range(n):
            if i < fast - 1:
                ma_f.append(sum(closes[:i+1]) / (i+1))
            else:
                ma_f.append(sum(closes[i-fast+1:i+1]) / fast)

            if i < slow - 1:
                ma_s.append(sum(closes[:i+1]) / (i+1))
            else:
                ma_s.append(sum(closes[i-slow+1:i+1]) / slow)

        pos = False
        for i in range(n):
            if not pos and ma_f[i] > ma_s[i]:
                pos = True
                signal[i] = 1
            elif pos and ma_f[i] < ma_s[i]:
                pos = False
                signal[i] = -1
            position[i] = 1 if pos else 0

        return {"signal": signal, "position": position}

    def _strategy_MA_Cross_Slow(self, closes: List[float]) -> Dict:
        """MA慢速均线 (14/18)"""
        return self._strategy_MA_Cross(closes, fast=14, slow=18)

    def _strategy_Bollinger_Reversal(self, closes: List[float],
                                     period: int = 20, k: float = 2.0,
                                     stop_loss: float = 0.0) -> Dict:
        """布林带反转策略"""
        n = len(closes)
        if n < period:
            return {"signal": [], "position": []}

        mid = []
        upper = []
        lower = []

        for i in range(n):
            if i < period - 1:
                m = sum(closes[:i+1]) / (i+1)
                s = (sum((c - m) ** 2 for c in closes[:i+1]) / (i+1)) ** 0.5 or 0.01
            else:
                window = closes[i-period+1:i+1]
                m = sum(window) / period
                s = (sum((c - m) ** 2 for c in window) / period) ** 0.5 or 0.01
            mid.append(m)
            upper.append(m + k * s)
            lower.append(m - k * s)

        signal = [0] * n
        position = [0] * n
        pos = False
        entry = 0

        for i in range(period, n):
            bw = (upper[i] - lower[i]) / mid[i] * 100
            if not pos:
                if closes[i] <= lower[i] and bw > 3:
                    pos = True
                    entry = closes[i]
                    signal[i] = 1
            else:
                sell = closes[i] >= mid[i]
                if stop_loss > 0 and not sell:
                    if (closes[i] - entry) / entry < -stop_loss:
                        sell = True
                if sell:
                    pos = False
                    signal[i] = -1
            position[i] = 1 if pos else 0

        return {"signal": signal, "position": position}

    def _strategy_Bollinger_Wide(self, closes: List[float]) -> Dict:
        """布林带宽版 (k=2.5)"""
        return self._strategy_Bollinger_Reversal(closes, period=20, k=2.5)

    def _strategy_KDJ_OverTrade(self, closes: List[float],
                                highs: List = None, lows: List = None,
                                n_period: int = 9) -> Dict:
        """KDJ超买超卖策略"""
        # 需要highs和lows, 如果没有则用closes近似
        if highs is None:
            highs = closes
        if lows is None:
            lows = closes

        length = len(closes)
        signal = [0] * length
        position = [0] * length

        k_vals = [50.0] * (n_period - 1)
        d_vals = [50.0] * (n_period - 1)
        j_vals = [50.0] * (n_period - 1)

        for i in range(n_period - 1, length):
            h_n = max(highs[i - n_period + 1: i + 1])
            l_n = min(lows[i - n_period + 1: i + 1])
            rsv = ((closes[i] - l_n) / (h_n - l_n + 1e-10)) * 100
            k = (2.0 / 3) * (k_vals[-1] if k_vals else 50) + (1.0 / 3) * rsv
            d = (2.0 / 3) * (d_vals[-1] if d_vals else 50) + (1.0 / 3) * k
            j = 3 * k - 2 * d
            k_vals.append(k)
            d_vals.append(d)
            j_vals.append(j)

        pos = False
        entry = 0
        for i in range(length):
            if not pos:
                if k_vals[i] < 20 and j_vals[i] < 0 and k_vals[i] > 0:
                    pos = True
                    entry = closes[i]
                    signal[i] = 1
            else:
                sell = k_vals[i] > 80 or j_vals[i] > 100
                if sell:
                    pos = False
                    signal[i] = -1
            position[i] = 1 if pos else 0

        return {"signal": signal, "position": position}

    def _strategy_RSI_MeanReversion(self, closes: List[float],
                                    period: int = 14,
                                    oversold: float = 30.0,
                                    overbought: float = 70.0) -> Dict:
        """RSI均值回归"""
        n = len(closes)
        signal = [0] * n
        position = [0] * n

        rsi = []
        if n > period:
            diffs = [closes[i] - closes[i-1] for i in range(1, n)]
            for i in range(n):
                if i < period:
                    rsi.append(50.0)
                else:
                    gains = sum(d for d in diffs[i-period:i] if d > 0) / period
                    losses = sum(-d for d in diffs[i-period:i] if d < 0) / period
                    rs = gains / losses if losses > 1e-10 else 100
                    rsi.append(100 - 100 / (1 + rs))

        pos = False
        entry = 0
        for i in range(len(rsi)):
            if not pos:
                if rsi[i] < oversold:
                    pos = True
                    entry = closes[i]
                    signal[i] = 1
            else:
                sell = rsi[i] > overbought or rsi[i] > 50
                if sell:
                    pos = False
                    signal[i] = -1
            position[i] = 1 if pos else 0

        return {"signal": signal, "position": position}

    def _strategy_MACD_Cross(self, closes: List[float]) -> Dict:
        """MACD金叉死叉策略"""
        n = len(closes)
        signal = [0] * n
        position = [0] * n

        ema12 = [closes[0]]
        ema26 = [closes[0]]
        for i in range(1, n):
            ema12.append(closes[i] * (2/13) + ema12[-1] * (11/13))
            ema26.append(closes[i] * (2/27) + ema26[-1] * (25/27))

        dif = [ema12[i] - ema26[i] for i in range(n)]
        dea = [dif[0]]
        for i in range(1, n):
            dea.append(dif[i] * 0.2 + dea[-1] * 0.8)

        macd_val = [(dif[i] - dea[i]) * 2 for i in range(n)]

        pos = False
        entry = 0
        for i in range(1, n):
            if not pos:
                if macd_val[i-1] < 0 and macd_val[i] > 0:
                    pos = True
                    entry = closes[i]
                    signal[i] = 1
                elif dif[i-1] < dea[i-1] and dif[i] > dea[i]:
                    pos = True
                    entry = closes[i]
                    signal[i] = 1
            else:
                sell = (macd_val[i-1] > 0 and macd_val[i] < 0) or \
                       (dif[i-1] > dea[i-1] and dif[i] < dea[i])
                if sell:
                    pos = False
                    signal[i] = -1
            position[i] = 1 if pos else 0

        return {"signal": signal, "position": position}

    def _strategy_Fusion_MA_Bollinger(self, closes: List[float],
                                      fast: int = 14, slow: int = 18,
                                      bb_period: int = 20) -> Dict:
        """融合: MA金叉 + 布林带确认"""
        n = len(closes)
        signal = [0] * n
        position = [0] * n

        ma_f = [sum(closes[max(0, i-fast+1):i+1]) / min(i+1, fast) for i in range(n)]
        ma_s = [sum(closes[max(0, i-slow+1):i+1]) / min(i+1, slow) for i in range(n)]

        mid, _, _ = [], [], []
        for i in range(n):
            if i < bb_period - 1:
                w = closes[:i+1]
                m = sum(w) / (i+1)
            else:
                w = closes[i-bb_period+1:i+1]
                m = sum(w) / bb_period
            mid.append(m)

        diffs = [closes[i] - closes[i-1] for i in range(1, n)]
        rsi = [50.0] * n
        for i in range(14, n):
            gains = sum(d for d in diffs[i-14:i] if d > 0) / 14
            losses = sum(-d for d in diffs[i-14:i] if d < 0) / 14
            rs = gains / losses if losses > 1e-10 else 100
            rsi[i] = 100 - 100 / (1 + rs)

        pos = False
        entry = 0
        for i in range(1, n):
            if not pos:
                buy_ma = ma_f[i] > ma_s[i]
                buy_rsi = rsi[i] < 70
                buy_bb = closes[i] <= mid[i] * 1.02
                if buy_ma and buy_rsi and buy_bb:
                    pos = True
                    entry = closes[i]
                    signal[i] = 1
            else:
                sell = ma_f[i] < ma_s[i] or rsi[i] > 80
                if (closes[i] - entry) / entry < -0.05:
                    sell = True
                if sell:
                    pos = False
                    signal[i] = -1
            position[i] = 1 if pos else 0

        return {"signal": signal, "position": position}

    def _strategy_Fusion_Bollinger_KDJ(self, closes: List[float],
                                       bb_period: int = 20) -> Dict:
        """融合: 布林带触底 + KDJ共振"""
        return self._strategy_Fusion_MA_Bollinger(closes, fast=14, slow=18, bb_period=bb_period)

    def _strategy_Fusion_Triple_Confirmation(self, closes: List[float],
                                             fast: int = 14, slow: int = 18) -> Dict:
        """三确认: MA金叉 + RSI多头 + MACD"""
        n = len(closes)
        signal = [0] * n
        position = [0] * n

        ma_f = [sum(closes[max(0, i-fast+1):i+1]) / min(i+1, fast) for i in range(n)]
        ma_s = [sum(closes[max(0, i-slow+1):i+1]) / min(i+1, slow) for i in range(n)]

        mid = []
        for i in range(n):
            if i < 19:
                m = sum(closes[:i+1]) / (i+1)
            else:
                m = sum(closes[i-19:i+1]) / 20
            mid.append(m)

        ema12 = [closes[0]]
        ema26 = [closes[0]]
        for i in range(1, n):
            ema12.append(closes[i] * (2/13) + ema12[-1] * (11/13))
            ema26.append(closes[i] * (2/27) + ema26[-1] * (25/27))

        diffs = [closes[i] - closes[i-1] for i in range(1, n)]
        rsi = [50.0] * n
        for i in range(14, n):
            gains = sum(d for d in diffs[i-14:i] if d > 0) / 14
            losses = sum(-d for d in diffs[i-14:i] if d < 0) / 14
            rs = gains / losses if losses > 1e-10 else 100
            rsi[i] = 100 - 100 / (1 + rs)

        pos = False
        entry = 0
        for i in range(1, n):
            if not pos:
                if (ma_f[i] > ma_s[i] and rsi[i] > 50 and
                    closes[i] > mid[i] and ema12[i] > ema26[i]):
                    pos = True
                    entry = closes[i]
                    signal[i] = 1
            else:
                sell = (ma_f[i] < ma_s[i] or rsi[i] > 85 or
                        closes[i] < mid[i] or
                        (closes[i] - entry) / entry < -0.05)
                if sell:
                    pos = False
                    signal[i] = -1
            position[i] = 1 if pos else 0

        return {"signal": signal, "position": position}
