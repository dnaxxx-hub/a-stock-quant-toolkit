"""
pair_trading_demo.py — 配对套利回测 Demo

基于协整配对原理，实现完整的配对交易回测：
1. 真实行情（腾讯API）或合成数据回退
2. OLS beta + 价差
3. ADF 协整检验
4. 半衰期估算
5. Z-score 进出场
6. 盈亏 + Sharpe + 最大回撤

依赖: numpy, scipy (mini_realtime 可选)
"""
import numpy as np
from scipy import stats
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from mini_realtime import TencentStockAPI
    HAVE_API = True
except ImportError:
    HAVE_API = False

np.random.seed(42)


# ==================== 1. 数据获取 ====================

def fetch_pair_data(code_a='601318', code_b='600036', days=250):
    """从腾讯API获取两只股票K线"""
    if not HAVE_API:
        return None, None, "mini_realtime 不可用"
    api = TencentStockAPI()
    ka = api.get_klines(code_a, days)
    kb = api.get_klines(code_b, days)
    if not ka or not kb:
        return None, None, "API返回空数据"
    n = min(len(ka), len(kb))
    pa = np.array([ka[i]['close'] for i in range(n)], dtype=float)
    pb = np.array([kb[i]['close'] for i in range(n)], dtype=float)
    return pa, pb, None


def generate_synthetic_pair(n=250, seed=42):
    """生成协整合成对 (p1 = 1.2 * p0 + OU spread)"""
    rng = np.random.RandomState(seed)
    # 共同趋势 (random walk)
    trend = np.cumsum(rng.randn(n) * 0.5) + 100
    # OU spread
    theta, mu, sigma = 0.05, 0.0, 1.0
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = spread[t-1] + theta * (mu - spread[t-1]) + rng.randn() * sigma
    beta = 1.2
    p0 = trend
    p1 = beta * trend + spread
    return p0, p1


# ==================== 2. 核心函数 ====================

def ols_beta(p0, p1):
    """OLS回归 p1 = beta * p0 + alpha, 返回 beta, alpha"""
    X = np.column_stack([np.ones_like(p0), p0])
    coef = np.linalg.lstsq(X, p1, rcond=None)[0]
    alpha, beta = coef[0], coef[1]
    spread = p1 - beta * p0 - alpha
    return beta, alpha, spread


def adf_test(series, max_lag=5):
    """Augmented Dickey-Fuller 检验（从简实现）"""
    n = len(series)
    y = np.diff(series)
    y_lag = series[:-1]
    # ADF回归: dy_t = gamma * y_{t-1} + sum(dy_{t-i}) + e
    X = y_lag.copy()
    # 添加滞后差分项
    if max_lag > 0:
        for lag in range(1, min(max_lag + 1, len(y))):
            y_lag_diff = np.zeros(len(y))
            y_lag_diff[lag:] = y[:-lag]
            X = np.column_stack([X, y_lag_diff])
        # 截断有效样本
        X = X[max_lag:]
        y = y[max_lag:]

    X = np.column_stack([np.ones(len(X)), X])
    try:
        coef = np.linalg.lstsq(X, y, rcond=None)[0]
        gamma = coef[1]
        residuals = y - X @ coef
        se = np.sqrt(np.var(residuals, ddof=len(coef)) / np.var(X[:, 1]))
        t_stat = gamma / se if se != 0 else 0
        # 近似p值 (MacKinnon临界值: 1%=-3.43, 5%=-2.86, 10%=-2.57)
        return t_stat, gamma
    except:
        return 0, 0


def half_life(spread):
    """半衰期: ln(2) / lambda, lambda from OLS: spread_t - spread_{t-1} ~ spread_{t-1}"""
    n = len(spread)
    dy = np.diff(spread)
    y_lag = spread[:-1]
    slope = np.sum(y_lag * dy) / np.sum(y_lag ** 2) if np.sum(y_lag ** 2) > 0 else 0
    if slope >= 0:
        return float('inf')
    return np.log(2) / (-slope)


def rolling_zscore(series, window=60):
    """滚动 z-score"""
    result = np.full(len(series), np.nan)
    for t in range(window, len(series)):
        seg = series[t - window:t]
        m, s = np.mean(seg), np.std(seg)
        if s > 0:
            result[t] = (series[t] - m) / s
    return result


# ==================== 3. 回测 ====================

def backtest_pair(spread, zscore, entry_z=2.0, exit_z=0.0, cost=0.001):
    """
    配对交易回测
    做多价差: z < -entry_z (价差过低，预期回归)
    做空价差: z > +entry_z (价差过高，预期回归)
    """
    n = len(zscore)
    position = 0  # +1 long spread, -1 short spread
    trades = []
    pnl = np.zeros(n)

    for t in range(1, n):
        z = zscore[t]
        # 信号
        if position == 0:
            if not np.isnan(z) and z > entry_z:
                position = -1  # short spread
                trades.append({'t': t, 'type': 'SELL', 'z': z, 'spread': spread[t]})
            elif not np.isnan(z) and z < -entry_z:
                position = 1  # long spread
                trades.append({'t': t, 'type': 'BUY', 'z': z, 'spread': spread[t]})
        # 平仓
        elif position == 1 and not np.isnan(z) and z >= exit_z:
            position = 0
            trades.append({'t': t, 'type': 'CLOSE_LONG', 'z': z, 'spread': spread[t]})
        elif position == -1 and not np.isnan(z) and z <= exit_z:
            position = 0
            trades.append({'t': t, 'type': 'CLOSE_SHORT', 'z': z, 'spread': spread[t]})

        # PnL: spread 变动 * 方向
        if position != 0:
            pnl[t] = position * (spread[t] - spread[t-1])
        elif t > 0 and position == 0 and (zscore[t-1] is not np.nan and zscore[t] is not np.nan):
            # 如果刚刚平仓（从有仓位变为0），把第t-1天的PnL算上
            pass

    # 交易费
    for tr in trades:
        if tr['type'] in ('BUY', 'SELL'):
            tr['cost'] = abs(spread[tr['t']]) * cost

    trade_pnl = []
    for i in range(0, len(trades) - 1, 2):
        if i + 1 < len(trades):
            entry = trades[i]
            exit_ = trades[i + 1]
            direction = 1 if entry['type'] == 'BUY' else -1
            gross = direction * (exit_['spread'] - entry['spread'])
            costs = entry.get('cost', 0) + exit_.get('cost', 0)
            net = gross - costs
            trade_pnl.append(net)

    total_pnl = np.sum(pnl)

    # 统计
    sharpe = np.mean(pnl) / max(np.std(pnl), 1e-8) * np.sqrt(252) if np.std(pnl) > 0 else 0
    cum_pnl = np.cumsum(pnl)
    peak = np.maximum.accumulate(cum_pnl)
    drawdown = peak - cum_pnl
    max_dd = np.max(drawdown)
    win_rate = sum(1 for x in trade_pnl if x > 0) / max(len(trade_pnl), 1) * 100

    return {
        'pnl': pnl,
        'cum_pnl': cum_pnl,
        'total_pnl': total_pnl,
        'sharpe': sharpe,
        'max_dd': max_dd,
        'win_rate': win_rate,
        'trades': trades,
        'trade_pnl': trade_pnl,
        'n_trades': len(trade_pnl),
    }


def print_report(p0, p1, beta, spread, hl, zscore, result, name_a, name_b):
    """打印完整回测报告"""
    print("=" * 62)
    print(f"  配对套利回测报告: {name_a} vs {name_b}")
    print("=" * 62)

    # 1. 数据概要
    print(f"\n📊 数据概览")
    print(f"  样本量:         {len(p0)} 天")
    adf_stat, gamma = adf_test(spread, max_lag=3)
    is_coint = adf_stat < -2.86
    print(f"  ADF统计量:      {adf_stat:.4f} {'✅ 协整(p<0.05)' if is_coint else '⚠️ 非协整'}")
    print(f"  OLS Beta:       {beta:.4f}")
    print(f"  价差均值:       {np.mean(spread):.4f}")
    print(f"  价差标准差:     {np.std(spread):.4f}")
    print(f"  半衰期:         {hl:.1f} 天" if hl != float('inf') else "  半衰期:         ∞")
    print(f"  价差自相关(1阶):{np.corrcoef(spread[:-1], spread[1:])[0,1]:.4f}")

    # 2. 回测
    print(f"\n📈 交易表现")
    print(f"  总交易次数:     {result['n_trades']}")
    print(f"  胜率:           {result['win_rate']:.1f}%")
    print(f"  总收益:         {result['total_pnl']:.4f} (价差点)")
    print(f"  年化夏普:       {result['sharpe']:.2f}")
    print(f"  最大回撤:       {result['max_dd']:.4f}")

    # 3. 价差可视化
    print(f"\n📉 价差 z-score 图 ( . = 价差, ↑↓ = 交易)")
    z_valid = zscore[~np.isnan(zscore)]
    z_min, z_max = np.min(z_valid), np.max(z_valid)
    z_range = max(z_max - z_min, 0.01)
    width = 50

    trade_times = {t['t']: t for t in result['trades']}
    sample_step = max(len(zscore) // (20 + len(result['trades'])), 1)

    for t in range(0, len(zscore), sample_step):
        z = zscore[t]
        if np.isnan(z):
            continue
        pos = int((z - z_min) / z_range * (width - 1))
        pos = max(0, min(width - 1, pos))
        line = [' '] * width
        line[pos] = '.'

        # entry/exit markers
        if t in trade_times:
            tr = trade_times[t]
            marker = {'BUY': '▲', 'SELL': '▼', 'CLOSE_LONG': '△', 'CLOSE_SHORT': '▽'}
            m = marker.get(tr['type'], '◆')
            line[pos] = m

        # z = 0 线
        zero_pos = int((0 - z_min) / z_range * (width - 1))
        zero_pos = max(0, min(width - 1, zero_pos))

        label = f"{z:+.2f}"
        mid_line = ''.join(line)
        print(f"  {mid_line}  {label}")

    # 4. 交易明细
    if result['trades']:
        print(f"\n📋 交易明细")
        for i, tr in enumerate(result['trades']):
            print(f"  #{i + 1} {tr['type']:<12} t={tr['t']} z={tr['z']:.2f} spread={tr['spread']:.2f}")
        if result['trade_pnl']:
            print(f"\n  单笔收益: {', '.join([f'{x:+.2f}' for x in result['trade_pnl'][:10]])}")
            if len(result['trade_pnl']) > 10:
                print(f"           ... 共 {len(result['trade_pnl'])} 笔")

    print(f"\n{'=' * 62}")
    print(f"  {'✅ 回测完成' if result['n_trades'] > 0 else '⚠️ 无交易触发'}")
    print(f"{'=' * 62}")


# ==================== 主流程 ====================

def main():
    # 尝试获取真实行情
    name_a, name_b = '平安', '招行'
    p0, p1, err = fetch_pair_data('601318', '600036', 250)

    if p0 is None:
        print("⚠️ 真实行情不可用，使用合成协整对")
        p0, p1 = generate_synthetic_pair(300)
        name_a, name_b = 'Asset_A', 'Asset_B'

    # 1. OLS
    beta, alpha, spread = ols_beta(p0, p1)
    print(f"\n[1/5] OLS 回归: {name_b} = {beta:.4f} × {name_a} + {alpha:.4f}")

    # 2. ADF
    adf_stat, gamma = adf_test(spread, max_lag=3)
    print(f"[2/5] ADF 检验: t={adf_stat:.4f}", end='')
    if adf_stat < -3.43:
        print(" ✅ p<1%")
    elif adf_stat < -2.86:
        print(" ✅ p<5%")
    elif adf_stat < -2.57:
        print(" ⚠️ p<10%")
    else:
        print(" ❌ 非协整")

    # 3. 半衰期
    hl = half_life(spread)
    print(f"[3/5] 半衰期: {hl:.1f} 天" if hl != float('inf') else "[3/5] 半衰期: ∞")

    # 4. Z-score
    zscore = rolling_zscore(spread, window=60)
    print(f"[4/5] Z-score 窗口: 60")

    # 5. 回测
    result = backtest_pair(spread, zscore, entry_z=2.0, exit_z=0.0, cost=0.001)
    print(f"[5/5] 回测完成: {result['n_trades']} 笔交易, 夏普={result['sharpe']:.2f}")

    # 打印完整报告
    print_report(p0, p1, beta, spread, hl, zscore, result, name_a, name_b)

    return result


if __name__ == '__main__':
    result = main()
