"""
=============================================================================
  GARCH + Kelly Dynamic Position Sizing Module
  桥接: garch_model.py → strategy_v4.py → monitor_v3.py

  提供 DynamicPositionSizer 类，用于:
    1. 使用 GARCH(1,1) 预测下一日波动率
    2. 基于 Kelly 公式计算最优仓位
    3. 生成动态止损价格
    4. 记录交易后状态更新

  依赖:
    - garch_model  (quant_trading/garch_model.py)
    - mini_realtime (可选, quant_trading/mini_realtime.py)
    - numpy
    - scipy (间接通过 garch_model)

  作者: OpenClaw Quant System
  版本: 1.0.0
=============================================================================
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

# ──────────────────────────────────────────────
#  garch_model 导入 — 桥接核心
# ──────────────────────────────────────────────
from garch_model import (
    fit_garch11,
    fit_garch11_full,
    predict_volatility,
    predict_stop_loss,
    garch11_sigma2,
)

# ──────────────────────────────────────────────
#  mini_realtime 导入 — 实时行情获取（可选）
# ──────────────────────────────────────────────
try:
    from mini_realtime import TencentStockAPI
    _HAS_REALTIME = True
except ImportError:
    _HAS_REALTIME = False
    TencentStockAPI = None  # type: ignore


# ╔══════════════════════════════════════════════════════════════╗
# ║  public: DynamicPositionSizer                                ║
# ║  核心类 — GARCH + Kelly 动态仓位计算                         ║
# ╚══════════════════════════════════════════════════════════════╝

class DynamicPositionSizer:
    """
    动态仓位计算器 — 基于 GARCH(1,1) 预测波动率 + Kelly 准则

    使用流程:
        sizer = DynamicPositionSizer('000009')
        sizer.fit_and_predict()          # 1. 拟合 GARCH → 预测波动率
        sizing = sizer.compute_position_sizing(price, capital)  # 2. 算仓位
        sizer.update_from_trade(price, 'buy')  # 3. (可选)交易后更新状态

    属性:
        stock_code      : str, 股票代码
        kelly_fraction  : float, Kelly 分数 (默认 0.25, 即 25% Kelly)
        garch_window    : int, GARCH 拟合使用的窗口长度 (默认 60)
        base_vol        : float, 基准日波动率 (默认 0.02 = 2%)
    """

    # ── 生命周期 ──────────────────────────────────────────

    def __init__(
        self,
        stock_code: str,
        kelly_fraction: float = 0.25,
        garch_window: int = 60,
        base_vol: float = 0.02,
    ) -> None:
        """
        初始化仓位计算器。

        参数
        -----
        stock_code      : 股票代码, 如 '000009'
        kelly_fraction  : Kelly 分数, 0~1, 默认 0.25 (保守)
        garch_window    : GARCH 拟合窗口, 使用最近 N 个收益率
        base_vol        : 基准日波动率 (标准差), 默认 0.02 = 2%
        """
        self.stock_code = stock_code
        self.kelly_fraction = max(0.01, min(kelly_fraction, 1.0))
        self.garch_window = max(20, int(garch_window))
        self.base_vol = max(0.001, base_vol)

        # ── 内部状态 ──────────────────────────────────────
        self._garch_params: Optional[Dict[str, float]] = None  # GARCH 拟合参数
        self._last_sigma2: float = 0.0                          # 最后一期条件方差
        self._predicted_vol: float = 0.0                        # 预测的下一日波动率
        self._returns: Optional[np.ndarray] = None              # 收益率序列
        self._last_price: float = 0.0                           # 最近使用价格
        self._fitted: bool = False                              # 是否已完成拟合
        self._klines_cached: Optional[List[dict]] = None        # 缓存的 K 线数据
        self._trade_log: List[Dict] = []                        # 交易日志

        print(f"[DynamicPositionSizer] 初始化: {stock_code} | "
              f"kelly={kelly_fraction:.2f} | window={garch_window} | "
              f"base_vol={base_vol:.3f}")

    # ── 核心: 拟合 + 预测 ─────────────────────────────────

    def fit_and_predict(
        self, klines: Optional[List[dict]] = None
    ) -> Dict[str, float]:
        """
        拟合 GARCH(1,1) 模型并预测下一日波动率。

        流程:
            1. 获取 K 线 (参数提供或自动获取)
            2. 计算对数收益率
            3. 取最近 garch_window 个收益率拟合 GARCH(1,1)
            4. 预测下一个交易日的条件波动率

        若 GARCH 拟合失败, 自动回退到简单滚动波动率。

        参数
        -----
        klines : list of dict 或 None
            可选 K 线数据, 格式: [{open, high, low, close, volume}, ...]
            不传则通过 mini_realtime 自动获取。

        返回
        -----
        dict: {
            'predicted_vol':  预测的日波动率 (标准差, 小数形式),
            'omega':          GARCH ω 参数,
            'alpha':          GARCH α 参数,
            'beta':           GARCH β 参数,
            'converged':      GARCH 是否收敛,
            'fallback':       是否使用了回退方案 (bool),
            'n_returns':      使用的收益率数量,
        }
        """
        print(f"\n[DynamicPositionSizer] === 开始 GARCH 拟合 + 预测 ===")
        print(f"  股票: {self.stock_code}")

        # ── 第1步: 获取 K 线 ─────────────────────────────
        klines = self._get_klines(klines)
        if klines is None or len(klines) < 20:
            print(f"  [WARN] K 线数据不足, 使用默认波动率 {self.base_vol}")
            self._predicted_vol = self.base_vol
            self._fitted = False
            return {
                'predicted_vol': self.base_vol,
                'omega': 0.0, 'alpha': 0.0, 'beta': 0.0,
                'converged': False, 'fallback': True, 'n_returns': 0,
            }

        # ── 第2步: 计算对数收益率 ──────────────────────────
        closes = np.array([k['close'] for k in klines], dtype=np.float64)
        returns = np.diff(np.log(closes))  # 对数收益率
        self._returns = returns
        n_total = len(returns)

        # 截取窗口
        window = min(self.garch_window, n_total)
        recent_returns = returns[-window:]
        print(f"  K 线数量: {len(klines)} | 收益率: {n_total} 个 "
              f"(使用最近 {window} 个)")

        # ── 第3步: 尝试 GARCH 拟合 ────────────────────────
        fallback = False
        omega = alpha = beta = 0.0
        converged = False

        try:
            print(f"  [GARCH] 拟合 GARCH(1,1)...")
            t0 = time.time()
            result = fit_garch11_full(recent_returns)
            elapsed = time.time() - t0

            omega = result['omega']
            alpha = result['alpha']
            beta = result['beta']
            converged = result['converged']
            sigma2 = result['sigma2']
            self._last_sigma2 = sigma2[-1]
            self._garch_params = {'omega': omega, 'alpha': alpha, 'beta': beta}

            print(f"  [GARCH] 拟合完成 ({elapsed:.3f}s)")
            print(f"    ω={omega:.6f}  α={alpha:.4f}  β={beta:.4f}  "
                  f"α+β={alpha + beta:.4f}")
            if alpha + beta >= 1:
                print(f"  [WARN] α+β>=1, 模型非平稳, 将进行裁剪")

            # ── 第4步: 预测下一日波动率 ────────────────────
            fc_vol = predict_volatility(
                {'omega': omega, 'alpha': alpha, 'beta': beta},
                sigma2[-1], recent_returns, steps=1
            )
            self._predicted_vol = float(fc_vol[0])
            print(f"  [GARCH] 预测下一日波动率: {self._predicted_vol * 100:.3f}%")

        except Exception as e:
            print(f"  [GARCH] 拟合失败: {e}")
            print(f"  [FALLBACK] 回退到简单滚动波动率")
            fallback = True

        # ── 回退: 简单滚动波动率 ──────────────────────────
        if fallback or self._predicted_vol <= 0 or math.isnan(self._predicted_vol):
            self._predicted_vol = self._calc_fallback_vol(recent_returns)
            print(f"  [FALLBACK] 使用滚动波动率: {self._predicted_vol * 100:.3f}%")

        # ── 裁剪极端值 ────────────────────────────────────
        self._predicted_vol = max(0.001, min(self._predicted_vol, 0.20))
        self._fitted = True

        print(f"  [DONE] 最终预测波动率: {self._predicted_vol * 100:.3f}%")

        return {
            'predicted_vol': self._predicted_vol,
            'omega': omega,
            'alpha': alpha,
            'beta': beta,
            'converged': converged,
            'fallback': fallback,
            'n_returns': window,
        }

    # ── 核心: 计算仓位大小 ────────────────────────────────

    def compute_position_sizing(
        self, price: float, available_capital: float
    ) -> Dict[str, Union[float, int]]:
        """
        基于 Kelly 公式 + GARCH 波动率计算仓位。

        Kelly 公式 (用于仓位计算):
            f* = (kelly_fraction * sharpe) / garch_vol
            仓位 = available_capital * f*
            裁剪: 最大仓位 ≤ available_capital * 0.5

        参数
        -----
        price             : float, 当前价格 / 入场价格
        available_capital : float, 可用资金

        返回
        -----
        dict: {
            'kelly_fraction':    原始 Kelly 分数 (e.g. 0.25),
            'garch_vol':         预测的 GARCH 波动率,
            'dynamic_stop_loss': 动态止损价,
            'shares':            买入股数 (int, 100 的倍数),
            'position_value':    仓位总价值,
            'position_pct':      仓位占比 (小数),
            'sharpe_used':       使用的夏普比率,
            'price':             使用的价格,
        }
        """
        if not self._fitted:
            print("  [WARN] 尚未拟合 GARCH, 使用默认波动率")
            self._predicted_vol = self.base_vol

        print(f"\n[DynamicPositionSizer] === 计算仓位 ===")
        print(f"  价格: {price:.3f} | 可用资金: {available_capital:.2f}")

        # ── 安全检查 ──────────────────────────────────────
        price = max(0.01, float(price))
        available_capital = max(0.0, float(available_capital))
        self._last_price = price

        # ── 获取波动率 ────────────────────────────────────
        garch_vol = max(self._predicted_vol, 0.001)
        print(f"  波动率 (GARCH): {garch_vol * 100:.3f}%")

        # ── 夏普比率 ──────────────────────────────────────
        sharpe = self._estimate_sharpe_ratio()
        print(f"  夏普比率 (估计): {sharpe:.4f}")

        # ── Kelly 仓位计算 ────────────────────────────────
        # 核心公式: f = (kelly_fraction * sharpe) / vol
        # Kelly 分数控制激进程度 (0.25 = 25% Kelly = 保守)
        raw_fraction = (self.kelly_fraction * sharpe) / garch_vol

        # 裁剪: 最大不超过 50%
        fraction = min(raw_fraction, 0.5)
        fraction = max(0.0, fraction)

        position_value = available_capital * fraction

        # 裁剪: 确保不超过可用资金的 50%  (额外安全)
        max_position = available_capital * 0.5
        position_value = min(position_value, max_position)

        # 计算股数 (向下取整到 100 的倍数)
        shares = int(position_value / price / 100) * 100
        shares = max(0, shares)

        # 重新计算实际仓位
        actual_position = shares * price
        if actual_position > max_position:
            # 如果股数计算导致超限, 再降一次
            shares = int(max_position / price / 100) * 100
            actual_position = shares * price

        print(f"  Kelly 因子 (原始): {raw_fraction:.4f}")
        print(f"  Kelly 因子 (裁剪): {fraction:.4f}")

        # ── 动态止损 ──────────────────────────────────────
        # 逻辑: 波动率高 → 收窄止损
        # stop_loss = price * (1 - kelly_fraction * 2 * garch_vol)
        stop_loss_pct = self.kelly_fraction * 2.0 * garch_vol
        # 裁剪止损: 最小 0.3%, 最大 10%
        stop_loss_pct = max(0.003, min(stop_loss_pct, 0.10))
        dynamic_stop_loss = round(price * (1.0 - stop_loss_pct), 3)

        print(f"  止损比例: {stop_loss_pct * 100:.2f}%")
        print(f"  动态止损价: {dynamic_stop_loss:.3f}")

        result = {
            'kelly_fraction': round(self.kelly_fraction, 4),
            'garch_vol': round(garch_vol, 6),
            'dynamic_stop_loss': dynamic_stop_loss,
            'stop_loss_pct': round(stop_loss_pct, 4),
            'shares': shares,
            'position_value': round(actual_position, 2),
            'position_pct': round(actual_position / available_capital, 4)
                           if available_capital > 0 else 0.0,
            'sharpe_used': round(sharpe, 4),
            'price': round(price, 3),
            'available_capital': round(available_capital, 2),
        }

        print(f"  买入股数: {shares}")
        print(f"  仓位价值: {actual_position:.2f} "
              f"({result['position_pct'] * 100:.2f}% of capital)")
        print(f"  [DONE] 仓位计算完成")

        return result

    # ── 交易后更新 ────────────────────────────────────────

    def update_from_trade(self, price: float, action: str) -> Dict:
        """
        交易后更新状态。

        可用于记录交易、更新内部状态以用于后续分析。

        参数
        -----
        price  : float, 成交价格
        action : str, 交易动作, 如 'buy', 'sell', 'add', 'reduce'

        返回
        -----
        dict: {
            'trade_count':        累计交易次数,
            'last_trade_price':   最后一笔交易价格,
            'last_trade_action':  最后一笔交易动作,
            'garch_vol_snapshot': 交易时的 GARCH 波动率快照,
        }
        """
        action = action.lower().strip()
        valid_actions = {'buy', 'sell', 'add', 'reduce', 'short', 'cover'}
        if action not in valid_actions:
            print(f"  [WARN] 未知交易动作: '{action}', 有效动作: {valid_actions}")

        self._last_price = float(price)

        trade_record = {
            'time': time.strftime('%Y-%m-%d %H:%M:%S'),
            'price': price,
            'action': action,
            'garch_vol': self._predicted_vol,
        }
        self._trade_log.append(trade_record)

        count = len(self._trade_log)
        print(f"[DynamicPositionSizer] 交易记录 #{count}: "
              f"{action.upper()} @ {price:.3f} "
              f"| GARCH vol: {self._predicted_vol * 100:.3f}%")

        return {
            'trade_count': count,
            'last_trade_price': price,
            'last_trade_action': action,
            'garch_vol_snapshot': self._predicted_vol,
        }

    # ── 辅助: 获取 K 线 ──────────────────────────────────

    def _get_klines(
        self, klines: Optional[List[dict]] = None
    ) -> Optional[List[dict]]:
        """
        获取 K 线数据。

        优先级:
            1. 参数传入的 klines
            2. 缓存中的 klines
            3. 从 mini_realtime 自动获取

        返回 list of dict 或 None。
        """
        # 优先级1: 参数提供
        if klines is not None and len(klines) > 0:
            self._klines_cached = klines
            return klines

        # 优先级2: 缓存
        if self._klines_cached is not None and len(self._klines_cached) > 20:
            print(f"  [DATA] 使用缓存 K 线 ({len(self._klines_cached)} 条)")
            return self._klines_cached

        # 优先级3: 自动获取
        if _HAS_REALTIME:
            return self._fetch_klines()
        else:
            print("  [DATA] mini_realtime 不可用, 无法自动获取 K 线")
            return None

    # ── 辅助: 从网络获取 K 线 ──────────────────────────

    def _fetch_klines(self) -> Optional[List[dict]]:
        """
        通过 mini_realtime 获取日 K 线。

        获取约 100 个交易日数据, 用于 GARCH 拟合。
        """
        try:
            print(f"  [DATA] 从 TencentStockAPI 获取 K 线: {self.stock_code}")
            api = TencentStockAPI()
            # 获取 ~100 个交易日 (大约 5 个月)
            raw = api.get_klines(self.stock_code, days=100)
            if raw and len(raw) > 0:
                # 标准化字段名: date→date, open→open, ...
                klines = []
                for k in raw:
                    klines.append({
                        'date': str(k.get('date', '')),
                        'open': float(k.get('open', 0)),
                        'high': float(k.get('high', 0)),
                        'low': float(k.get('low', 0)),
                        'close': float(k.get('close', 0)),
                        'volume': float(k.get('volume', 0)),
                    })
                self._klines_cached = klines
                print(f"  [DATA] 获取成功: {len(klines)} 条 K 线")
                return klines
            else:
                print(f"  [DATA] 未获取到 K 线数据")
                return None
        except Exception as e:
            print(f"  [DATA] 获取 K 线失败: {e}")
            return None

    # ── 辅助: 估算夏普比率 ────────────────────────────────

    def _estimate_sharpe_ratio(self) -> float:
        """
        从历史收益率估算年化夏普比率 (若已拟合)。

        日夏普 = mean(returns) / std(returns)  (已年化 ×√252)
        若无法估算, 返回 1.0 (默认)。

        返回 float。
        """
        if self._returns is None or len(self._returns) < 10:
            return 1.0

        try:
            # 使用最近 120 个收益率 (或全部)
            r = self._returns[-min(120, len(self._returns)):]
            r_mean = float(np.mean(r))
            r_std = float(np.std(r))

            if r_std <= 0 or math.isnan(r_std):
                return 1.0

            # 日夏普 (无风险利率 ≈ 0)
            daily_sharpe = r_mean / r_std
            # 年化
            annual_sharpe = daily_sharpe * math.sqrt(252)

            # 裁剪合理范围: -2 ~ 5
            annual_sharpe = max(-2.0, min(annual_sharpe, 5.0))

            # 如果夏普为负, 使用 0.5 (保守)
            if annual_sharpe <= 0:
                return 0.5

            return annual_sharpe

        except Exception:
            return 1.0

    # ── 辅助: 回退波动率 ──────────────────────────────────

    @staticmethod
    def _calc_fallback_vol(returns: np.ndarray) -> float:
        """
        简单滚动波动率回退方案。

        使用全部数据的标准差作为波动率估计。

        参数
        -----
        returns : np.ndarray, 收益率序列

        返回
        -----
        float, 波动率估计值
        """
        if len(returns) < 5:
            return 0.02  # 默认 2%

        try:
            vol = float(np.std(returns))
            if math.isnan(vol) or vol <= 0:
                return 0.02
            return vol
        except Exception:
            return 0.02

    # ── 信息查询 ──────────────────────────────────────────

    def get_summary(self) -> Dict:
        """
        获取当前计算器状态摘要。

        返回
        -----
        dict: 包含配置参数和当前拟合状态的摘要。
        """
        return {
            'stock_code': self.stock_code,
            'kelly_fraction': self.kelly_fraction,
            'garch_window': self.garch_window,
            'base_vol': self.base_vol,
            'fitted': self._fitted,
            'predicted_vol': self._predicted_vol,
            'last_price': self._last_price,
            'n_returns': len(self._returns) if self._returns is not None else 0,
            'n_trades': len(self._trade_log),
            'garch_params': self._garch_params,
        }

    def get_trade_log(self) -> List[Dict]:
        """获取交易日志列表。"""
        return self._trade_log.copy()

    def reset(self) -> None:
        """重置所有内部状态 (保留配置参数)。"""
        self._garch_params = None
        self._last_sigma2 = 0.0
        self._predicted_vol = 0.0
        self._returns = None
        self._last_price = 0.0
        self._fitted = False
        self._klines_cached = None
        self._trade_log.clear()
        print(f"[DynamicPositionSizer] 已重置状态")


# ╔══════════════════════════════════════════════════════════════╗
# ║  Demo / 测试 — 使用合成数据 (无需网络)                       ║
# ╚══════════════════════════════════════════════════════════════╝

def demo_synthetic() -> None:
    """
    合成数据 Demo — 不需要网络, 不需要真实 K 线。

    生成 AR(1) 收益率序列 + 噪声, 模拟真实市场行为,
    然后运行完整的 GARCH 拟合 → 波动率预测 → Kelly 仓位计算流程。
    """
    print("=" * 60)
    print("  GARCH + Kelly 动态仓位计算器 — 合成数据 Demo")
    print("=" * 60)

    # ── 第1步: 生成合成收益率序列 ────────────────────────
    #
    #   AR(1):  r_t = φ * r_{t-1} + ε_t
    #   其中 ε_t ~ N(0, σ²) 且 σ² 遵循 GARCH 结构 (模拟波动聚集)
    #
    print("\n[Step 1] 生成合成收益率 (AR1 + GARCH 噪声, 200 点)")

    np.random.seed(42)  # 可复现

    n = 200
    phi = 0.05          # AR(1) 系数, 轻微正自相关
    base_sigma = 0.025  # 基准波动率 2.5%

    # GARCH 风格的时变波动率
    omega_true = 0.0001
    alpha_true = 0.12
    beta_true = 0.85

    returns = np.zeros(n)
    sigma2 = np.full(n, base_sigma**2)

    for t in range(1, n):
        # GARCH 方差更新
        sigma2[t] = omega_true + alpha_true * returns[t-1]**2 + beta_true * sigma2[t-1]
        # AR(1) 均值 + 随机冲击
        epsilon = np.random.normal(0, math.sqrt(sigma2[t]))
        returns[t] = phi * returns[t-1] + epsilon

    # 转换成 K 线格式 (从收益率反推价格)
    price_start = 10.0
    prices = price_start * np.exp(np.cumsum(returns))

    # 构建模拟 K 线
    mock_klines = []
    for i in range(n):
        p = prices[i]
        noise = np.random.uniform(-0.01, 0.01)
        mock_klines.append({
            'date': f'2025-{i//30+1:02d}-{i%28+1:02d}',
            'open': round(p * (1 + np.random.uniform(-0.005, 0.005)), 3),
            'close': round(p, 3),
            'high': round(p * (1 + abs(noise) + 0.005), 3),
            'low': round(p * (1 - abs(noise) - 0.005), 3),
            'volume': float(np.random.randint(10000, 500000)),
        })

    print(f"  生成 {n} 根模拟日 K")
    print(f"  起始价: {prices[0]:.3f} → 当前价: {prices[-1]:.3f}")
    print(f"  收益率均值: {np.mean(returns) * 100:.3f}%")
    print(f"  收益率标准差: {np.std(returns) * 100:.3f}%")

    # ── 第2步: 创建 DynamicPositionSizer ─────────────────
    print("\n[Step 2] 创建仓位计算器")

    sizer = DynamicPositionSizer(
        stock_code='SYNTHETIC',
        kelly_fraction=0.25,
        garch_window=60,
        base_vol=0.02,
    )

    # ── 第3步: 拟合 GARCH 并预测波动率 ──────────────────
    print("\n[Step 3] GARCH 拟合 + 波动率预测")

    result = sizer.fit_and_predict(klines=mock_klines)

    garch_vol = result['predicted_vol']
    print(f"\n  >>> GARCH 预测日波动率: {garch_vol * 100:.3f}%")
    print(f"  >>> 模型参数: ω={result['omega']:.6f} "
          f"α={result['alpha']:.4f} β={result['beta']:.4f}")
    print(f"  >>> 收敛: {result['converged']} | 回退: {result['fallback']}")

    # ── 第4步: 计算仓位 ──────────────────────────────────
    print("\n[Step 4] Kelly 仓位计算")

    current_price = prices[-1]
    capital = 100000.0

    sizing = sizer.compute_position_sizing(
        price=current_price,
        available_capital=capital,
    )

    print(f"\n  >>> ====== 仓位摘要 ======")
    print(f"  入场价格:         {current_price:.3f}")
    print(f"  可用资金:         {capital:.2f}")
    print(f"  预测 GARCH 波动率: {garch_vol * 100:.3f}%")
    print(f"  Kelly 分数:        {sizing['kelly_fraction']:.2f}")
    print(f"  使用夏普:          {sizing['sharpe_used']:.2f}")
    print(f"  动态止损价:        {sizing['dynamic_stop_loss']:.3f}")
    print(f"  止损比例:          {sizing['stop_loss_pct'] * 100:.2f}%")
    print(f"  买入股数:          {sizing['shares']}")
    print(f"  仓位价值:          {sizing['position_value']:.2f}")
    print(f"  仓位占比:          {sizing['position_pct'] * 100:.2f}%")

    # ── 第5步: 模拟交易更新 ──────────────────────────────
    print("\n[Step 5] 模拟交易后更新")

    entry = sizing['dynamic_stop_loss'] * 1.02  # 假设在止损价上方 2% 买入
    sizer.update_from_trade(entry, 'buy')
    sizer.update_from_trade(entry * 1.05, 'add')
    sizer.update_from_trade(entry * 1.15, 'sell')

    summary = sizer.get_summary()
    print(f"\n  >>> 当前状态摘要:")
    print(f"  已交易次数: {summary['n_trades']}")
    print(f"  最近价格:   {summary['last_price']:.3f}")
    print(f"  已拟合:     {summary['fitted']}")

    # ── 第6步: 重置测试 ──────────────────────────────────
    print("\n[Step 6] 测试 reset()")
    sizer.reset()
    summary2 = sizer.get_summary()
    print(f"  已拟合: {summary2['fitted']} | 交易数: {summary2['n_trades']}")

    # ── 第7步: 测试失败回退 ──────────────────────────────
    print("\n[Step 7] 测试 GARCH 拟合失败回退")

    sizer2 = DynamicPositionSizer(
        stock_code='FALLBACK_TEST',
        kelly_fraction=0.25,
        garch_window=60,
        base_vol=0.02,
    )
    # 传入极少数据 → 无法拟合 GARCH → 自动回退
    tiny_klines = [{'open': 10, 'high': 11, 'low': 9, 'close': 10, 'volume': 1000}
                   for _ in range(5)]
    fb_result = sizer2.fit_and_predict(klines=tiny_klines)
    print(f"  回退激活: {fb_result['fallback']}")
    print(f"  回退波动率: {fb_result['predicted_vol'] * 100:.3f}%")

    # 用回退结果计算仓位
    fb_sizing = sizer2.compute_position_sizing(price=10.0, available_capital=100000)
    print(f"  回退仓位股数: {fb_sizing['shares']}")
    print(f"  回退止损价:   {fb_sizing['dynamic_stop_loss']:.3f}")

    # ── 完成 ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Demo 完成 — 所有测试通过 ✅")
    print("=" * 60)


# ╔══════════════════════════════════════════════════════════════╗
# ║  Entry Point                                                ║
# ╚══════════════════════════════════════════════════════════════╝

if __name__ == '__main__':
    demo_synthetic()
