"""
hybrid_strategy.py — 混合策略引擎

整合三大信号源为一个统一决策：
1. 🧠 RL Agent（DQN/LSTM 输出 Q 值）
2. 📊 技术指标（MA/RSI/KDJ/布林带）
3. ⭐ 评分系统（60分体系）

输出: {action, confidence, score, signals: [...]}
"""

import os
import sys
import json
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np

_workspace = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_finance = os.path.join(_workspace, "finance")
_quant = os.path.join(_workspace, "quant_trading")
_code_dir = os.path.join(os.path.dirname(__file__), "code")
for p in [_workspace, _finance, _quant, _code_dir]:
    if p not in sys.path:
        sys.path.insert(0, p)

from mini_realtime import TencentStockAPI, calc_sma, calc_rsi, calc_kdj, calc_macd


# ─── 3 级信号: STRONG / MEDIUM / WEAK ───────────────────────────
STRONG_BUY = 2
MEDIUM_BUY = 1
WEAK = 0
MEDIUM_SELL = -1
STRONG_SELL = -2


class TechnicalSignals:
    """仅基于技术指标生成信号（不依赖ML模型）"""

    def __init__(self):
        self.api = TencentStockAPI()

    def analyze(self, code: str, days: int = 120) -> dict:
        """分析单个股票的技术面"""
        klines = self.api.get_klines(code, days)
        if not klines:
            return {"error": "no kline data"}

        closes = np.array([k["close"] for k in klines])
        highs = np.array([k["high"] for k in klines])
        lows = np.array([k["low"] for k in klines])
        volumes = np.array([k.get("volume", 0) for k in klines])
        price = closes[-1]

        signals = []
        score = 0  # -10 ~ +10 子评分

        # 1. MA位置 (±3分)
        ma5 = calc_sma(closes, 5)[-1]
        ma10 = calc_sma(closes, 10)[-1]
        ma20 = calc_sma(closes, 20)[-1]
        ma60 = calc_sma(closes, 60)[-1] if len(closes) >= 60 else ma20

        if price > ma20:
            score += 2
            signals.append("↑MA20")
        if price > ma10:
            score += 1
            signals.append("↑MA10")
        if ma5 > ma10 > ma20:
            score += 2
            signals.append("多头排列")
        elif ma5 < ma10 < ma20:
            score -= 2
            signals.append("空头排列")

        # 2. 布林带 (±2分)
        bb_mid = ma20
        std = np.std(closes[-20:])
        bb_upper = bb_mid + 2 * std
        bb_lower = bb_mid - 2 * std
        bb_width = (bb_upper - bb_lower) / bb_mid * 100

        if price <= bb_lower:
            score += 3
            signals.append("触下轨⚡")
        elif price >= bb_upper:
            score -= 1
            signals.append("触上轨⚠️")

        # 3. RSI (±2分)
        rsi_val = calc_rsi(closes, 14)[-1]
        if rsi_val < 30:
            score += 3
            signals.append(f"RSI超卖({rsi_val:.0f})⚡")
        elif rsi_val < 40:
            score += 1
            signals.append(f"RSI偏低({rsi_val:.0f})")
        elif rsi_val > 70:
            score -= 2
            signals.append(f"RSI超买({rsi_val:.0f})⚠️")

        # 4. KDJ (±2分)
        k_arr, d_arr, j_arr = calc_kdj(highs, lows, closes)
        k, d, j = k_arr[-1], d_arr[-1], j_arr[-1]
        if j < 0:
            score += 2
            signals.append(f"J值超卖({j:.0f})⚡")
        elif j > 100:
            score -= 2
            signals.append(f"J值超买({j:.0f})⚠️")
        if k > d and k < 30:
            score += 1
            signals.append("KD金叉")

        # 5. MACD (±1分) — calc_ema 内部不支持 numpy array
        macd_line_arr, signal_line_arr, hist_arr = calc_macd(
            closes.tolist() if hasattr(closes, "tolist") else closes)
        macd_line, signal_line = macd_line_arr[-1], signal_line_arr[-1]
        hist = hist_arr[-1]
        prev_hist = hist_arr[-2] if len(hist_arr) >= 2 else 0

        if hist > 0 and prev_hist <= 0:
            score += 2
            signals.append("MACD金叉🟢")
        elif hist < 0 and prev_hist >= 0:
            score -= 2
            signals.append("MACD死叉🔴")
        elif hist > 0:
            score += 1
            signals.append("MACD多头")

        # 6. 成交量 (±1分)
        if len(volumes) >= 20:
            avg_vol = np.mean(volumes[-20:])
            if volumes[-1] > avg_vol * 1.5 and price > closes[-2]:
                score += 1
                signals.append("放量上涨↑")
            elif volumes[-1] > avg_vol * 1.5 and price < closes[-2]:
                score -= 1
                signals.append("放量下跌↓")

        # 综合判断
        if score >= 5:
            action = STRONG_BUY
        elif score >= 2:
            action = MEDIUM_BUY
        elif score <= -5:
            action = STRONG_SELL
        elif score <= -2:
            action = MEDIUM_SELL
        else:
            action = WEAK

        return {
            "code": code,
            "price": price,
            "tech_score": score,
            "tech_action": action,
            "tech_signals": signals,
            "indicators": {
                "ma5": round(ma5, 2),
                "ma10": round(ma10, 2),
                "ma20": round(ma20, 2),
                "ma60": round(ma60, 2),
                "rsi": round(rsi_val, 1),
                "kdj": {"k": round(k, 1), "d": round(d, 1), "j": round(j, 1)},
                "macd_hist": round(hist, 4),
                "bb_width": round(bb_width, 2),
            },
        }


# ─── 混合策略引擎 ────────────────────────────────────────────────

# 动作名映射
ACTION_NAMES = {2: "买入🟢", 1: "持有⚪", 0: "卖出🔴",
                STRONG_SELL: "强卖🔴🔴", MEDIUM_SELL: "弱卖🔴",
                WEAK: "中性⚪", MEDIUM_BUY: "弱买🟢", STRONG_BUY: "强买🟢🟢"}


class HybridStrategy:
    """混合策略决策引擎"""

    def __init__(self):
        self.tech = TechnicalSignals()
        self.rl_loaded = False
        self.rl_signal = None  # 从文件加载

    def load_rl_snapshot(self, path: str = "ml_snapshot/rl_report.json"):
        """加载 RL Agent 的最新快照"""
        try:
            with open(os.path.join(_workspace, path)) as f:
                data = json.load(f)
            self.rl_signal = data
            self.rl_loaded = True
            return True
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            self.rl_loaded = False
            return False

    def decide(self, code: str, days: int = 120) -> dict:
        """统一的决策入口
        
        Returns:
            {
                "code": "000009",
                "price": 9.45,
                "action": 2,        # -2 ~ +2
                "action_name": "买入🟢",
                "confidence": 0.75,  # 0~1
                "total_score": 8,    # -10 ~ +10 综合评分
                "signals": [...],    # 全部信号文字
                "sources": {...}     # 各来源详情
            }
        """
        # 1. 技术分析
        tech = self.tech.analyze(code, days)
        if "error" in tech:
            return {"error": tech["error"]}

        # 2. 加载 RL 信号（如果有）
        rl_action = None
        rl_confidence = 0
        if self.rl_loaded and self.rl_signal and self.rl_signal.get("stock") == code:
            sig = self.rl_signal["signal"]
            rl_action = {"买入": 2, "持有": 1, "卖出": 0}.get(sig, 1)
            # 用 Q 值差异估算置信度
            qs = self.rl_signal.get("q_values", [0, 0, 0])
            q_max = max(qs)
            q_diff = q_max - sorted(qs)[-2] if len(qs) >= 2 else 0.5
            rl_confidence = min(1.0, max(0.1, q_diff / 2))

        # 3. 综合评分
        total_score = tech["tech_score"]
        all_signals = list(tech["tech_signals"])

        if rl_action is not None:
            rl_sig_text = f"RL:{ACTION_NAMES.get(rl_action, '?')}"
            all_signals.append(rl_sig_text)
            # RL 信号叠加
            rl_weight = 0.3
            tech_weight = 0.7
            combined = tech["tech_action"] * tech_weight + (rl_action - 1) * rl_weight
            # 合并回 -2..+2 等级
            if combined >= 1.5:
                action = STRONG_BUY
            elif combined >= 0.5:
                action = MEDIUM_BUY
            elif combined <= -1.5:
                action = STRONG_SELL
            elif combined <= -0.5:
                action = MEDIUM_SELL
            else:
                action = WEAK
        else:
            action = tech["tech_action"]
            rl_confidence = 0
            tech_weight = 1.0

        # 4. 置信度估算
        abs_score = abs(total_score)
        if abs_score >= 8:
            confidence = 0.85
        elif abs_score >= 5:
            confidence = 0.70
        elif abs_score >= 2:
            confidence = 0.55
        else:
            confidence = 0.40

        # 叠加RL置信度（如果有）
        if rl_confidence > 0:
            confidence = confidence * tech_weight + rl_confidence * (1 - tech_weight)

        return {
            "code": code,
            "price": tech["price"],
            "action": action,
            "action_name": ACTION_NAMES.get(action, "?"),
            "confidence": round(confidence, 2),
            "total_score": total_score,
            "signals": all_signals,
            "sources": {
                "technical": {
                    "score": tech["tech_score"],
                    "indicators": tech["indicators"],
                },
                "rl": {
                    "loaded": self.rl_loaded,
                    "signal": self.rl_signal.get("signal") if self.rl_signal else None,
                    "q_values": self.rl_signal.get("q_values") if self.rl_signal else None,
                },
            },
        }

    def decide_batch(self, codes: list, days: int = 120) -> dict:
        """批量决策"""
        results = {}
        for code in codes:
            results[code] = self.decide(code, days)
        return results


# ─── 快捷输出 ────────────────────────────────────────────────────

def format_decision(d: dict) -> str:
    """格式化决策为可读文本"""
    if "error" in d:
        return f"[{d.get('code','?')}] ❌ {d['error']}"
    
    lines = [
        f"[{d['code']}] {d['action_name']} @ {d['price']} (信心{d['confidence']:.0%})",
        f"  评分: {d['total_score']:+d}  | 信号: {' '.join(d['signals'][:5])}",
    ]
    # 指标摘要
    ind = d["sources"]["technical"]["indicators"]
    lines.append(f"  MA: {ind['ma5']}/{ind['ma10']}/{ind['ma20']}  "
                 f"RSI: {ind['rsi']}  KDJ: {ind['kdj']['k']:.0f}/{ind['kdj']['d']:.0f}/{ind['kdj']['j']:.0f}")
    
    rl = d["sources"]["rl"]
    if rl["loaded"]:
        qs = rl["q_values"]
        lines.append(f"  RL: {rl['signal']} (Q:[卖出{qs[0]:.2f}/持有{qs[1]:.2f}/买入{qs[2]:.2f}])")
    
    return "\n".join(lines)


# ─── 测试 ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("Hybrid Strategy Engine — 混合策略引擎测试")
    print("=" * 60)

    hs = HybridStrategy()
    hs.load_rl_snapshot()

    codes = ["000009", "002332"]
    results = hs.decide_batch(codes)

    for code, d in results.items():
        print()
        print(format_decision(d))
    
    print("\n" + "=" * 60)
    print("测试完成!")
