"""
GARCH波动率模型 + Kelly仓位计算器
================================
- GARCH(1,1) 波动率预测（迭代 MLE 估计）
- 半凯利仓位：f = 0.5 * (p * win - (1-p) * loss) / win
- 直接从腾讯API获取数据

依赖：requests, numpy
"""

import math
import requests


# ============================================================
# 1. 数据获取
# ============================================================

def fetch_kline(code, count=200):
    """从腾讯API拉K线数据

    Args:
        code: 股票代码，如 'sz000009', 'sz002332'
        count: 获取的K线根数

    Returns:
        收盘价列表 float[]，从旧到新排列
    """
    url = f"http://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={code},day,,,{count},qfq"
    resp = requests.get(url, timeout=15)
    data = resp.json()

    # 解析返回的 JSON 结构
    # 典型路径: data[code]['day'] or data[code]['qfqday']
    keys = list(data.get('data', {}).keys())
    if not keys:
        raise ValueError(f"无法获取数据: {code}")

    code_key = keys[0]
    inner = data['data'].get(code_key, {})

    # 优先取 qfqday（前复权），再取 day
    day_data = inner.get('qfqday') or inner.get('day')
    if not day_data:
        raise ValueError(f"K线数据为空: {code}")

    # day_data 格式: [["2025-01-02", 5.55, ...], ...]
    # 每行: [date, open, close, high, low, volume?]
    closes = []
    for row in day_data:
        # 收盘价在索引2
        try:
            close = float(row[2])
            closes.append(close)
        except (IndexError, ValueError, TypeError):
            continue

    if len(closes) < 10:
        raise ValueError(f"有效收盘价不足: {len(closes)}")

    return closes


# ============================================================
# 2. GARCH(1,1) 模型
# ============================================================

def garch11_loglik(theta, returns):
    """GARCH(1,1) 对数似然（负值，用于最小化）

    Args:
        theta: [omega, alpha, beta]
        returns: 对数收益率序列

    Returns:
        负对数似然值
    """
    omega, alpha, beta = theta
    n = len(returns)

    # 稳定性约束
    if alpha + beta >= 1.0:
        return 1e10
    if omega <= 0 or alpha < 0 or beta < 0:
        return 1e10

    # 初始方差用无条件方差估计: ω / (1 - α - β)
    sigma2 = omega / (1.0 - alpha - beta) if alpha + beta < 1 else returns[0] ** 2
    if sigma2 <= 0:
        sigma2 = max(returns[0] ** 2, 1e-8)

    loglik = 0.0

    for t in range(n):
        # sigma²_t = ω + α * r²_{t-1} + β * σ²_{t-1}
        if t == 0:
            # 第一个时间点用无条件方差
            pass
        else:
            sigma2 = omega + alpha * (returns[t - 1] ** 2) + beta * sigma2

        # 保护：避免 sigma2=0
        sigma2 = max(sigma2, 1e-10)

        # 对数似然: -0.5 * (log(2π) + log(σ²) + r²/σ²)
        loglik += -0.5 * (math.log(2 * math.pi) + math.log(sigma2) + (returns[t] ** 2) / sigma2)

    return -loglik  # 负值让优化器最小化


def fit_garch11(returns):
    """拟合 GARCH(1,1) 参数

    使用精细网格搜索 + 局部坐标下降精调

    Args:
        returns: 对数收益率序列

    Returns:
        tuple: ([omega, alpha, beta], last_sigma)
               last_sigma 是最后一个时间点的日波动率
    """
    n = len(returns)
    if n < 5:
        return [0.0001, 0.1, 0.7], 0.01

    # 样本方差
    var_est = statistics_variance(returns)
    if var_est <= 0:
        var_est = 0.0001

    # ---- 阶段1: 精细网格搜索 ----
    best_ll = 1e10
    best_theta = [var_est * 0.05, 0.1, 0.8]

    # ω 候选: 从 var_est 的 1%~30%
    omegas = [var_est * r for r in [0.01, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3]]
    # α 候选
    alphas = [0.02, 0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25]
    # β 候选
    betas = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]

    for omega in omegas:
        for alpha in alphas:
            for beta in betas:
                if alpha + beta >= 0.98:
                    continue
                ll = garch11_loglik([omega, alpha, beta], returns)
                if ll < best_ll:
                    best_ll = ll
                    best_theta = [omega, alpha, beta]

    # ---- 阶段2: 局部坐标下降精调（粗） ----
    omega, alpha, beta = best_theta
    for _ in range(30):
        improved = False

        # 尝试调整 ω: ×0.9 ~ ×1.1
        for factor in [0.9, 0.95, 1.05, 1.1]:
            w2 = omega * factor
            if alpha + beta >= 0.98:
                continue
            ll = garch11_loglik([w2, alpha, beta], returns)
            if ll < best_ll - 0.001:
                best_ll, omega = ll, w2
                improved = True

        # 尝试调整 α
        for da in [-0.01, -0.005, 0.005, 0.01]:
            a2 = alpha + da
            if a2 < 0.001 or a2 + beta >= 0.98:
                continue
            ll = garch11_loglik([omega, a2, beta], returns)
            if ll < best_ll - 0.001:
                best_ll, alpha = ll, a2
                improved = True

        # 尝试调整 β
        for db in [-0.01, -0.005, 0.005, 0.01]:
            b2 = beta + db
            if b2 < 0.001 or alpha + b2 >= 0.98:
                continue
            ll = garch11_loglik([omega, alpha, b2], returns)
            if ll < best_ll - 0.001:
                best_ll, beta = ll, b2
                improved = True

        if not improved:
            break

    # 计算最后一个 sigma
    sigma2 = returns[0] ** 2 if n > 0 else var_est
    for t in range(1, n):
        sigma2 = omega + alpha * (returns[t - 1] ** 2) + beta * sigma2

    last_sigma = math.sqrt(max(sigma2, 1e-10))

    return [omega, alpha, beta], last_sigma


def predict_volatility(returns, n_days=5):
    """预测未来波动率（年化）

    使用拟合的 GARCH(1,1) 参数预测 n_days 天后的日波动率，
    然后年化（×√252）

    Args:
        returns: 对数收益率序列
        n_days: 预测天数

    Returns:
        年化波动率（如 0.25 表示 25%）
    """
    theta, last_sigma = fit_garch11(returns)
    omega, alpha, beta = theta

    # 预测未来 n_days 天的条件方差
    sigma2_fwd = last_sigma ** 2
    for _ in range(n_days):
        # 无条件预测：长期方差 + 衰减
        sigma2_fwd = omega + (alpha + beta) * sigma2_fwd

    sigma_fwd = math.sqrt(sigma2_fwd)

    # 年化
    annual_vol = sigma_fwd * math.sqrt(252)

    return annual_vol


# ============================================================
# 3. Kelly 仓位
# ============================================================

def kelly_fraction(win_prob, win_loss_ratio, half_kelly=True):
    """计算 Kelly 仓位

    Args:
        win_prob: 上涨概率 (0~1)
        win_loss_ratio: 平均收益 / 平均损失（正值）
        half_kelly: 是否半凯利

    Returns:
        建议仓位比例 (0 ~ 0.25)，超过 0.25 则截断
    """
    if win_loss_ratio <= 0 or win_prob <= 0 or win_prob >= 1:
        return 0.0

    # 完整 Kelly：f = p - (1-p)/R  (R = win_loss_ratio)
    # 等价于：f = (p * R - (1-p)) / R
    f_full = (win_prob * win_loss_ratio - (1 - win_prob)) / win_loss_ratio

    if half_kelly:
        f = f_full * 0.5
    else:
        f = f_full

    # 截断到 [0, 0.25]
    f = max(0.0, min(f, 0.25))

    return f


def statistics_variance(values):
    """手写方差（避免依赖 numpy）"""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return var


# ============================================================
# 4. 完整推荐
# ============================================================

def get_position_suggestion(code, current_price=None):
    """获取完整的仓位建议

    Args:
        code: 股票代码，如 'sz000009'
        current_price: 当前价格（可选，为 None 则用最新收盘价）

    Returns:
        dict:
            - volatility: 年化波动率
            - kelly_fraction: Kelly仓位比例
            - suggested_position: 文字建议
            - signal: 信号强度 ('strong_buy', 'buy', 'hold', 'reduce', 'avoid')
            以及其他中间数据
    """
    # 1. 拉数据
    klines = fetch_kline(code, count=200)
    closes = klines[-120:]  # 用最近 120 根

    if current_price is None:
        current_price = closes[-1]

    # 2. 计算对数收益率
    returns = []
    for i in range(1, len(closes)):
        r = math.log(closes[i] / closes[i - 1])
        returns.append(r)

    # 3. GARCH 波动率
    annual_vol = predict_volatility(returns)
    daily_vol = annual_vol / math.sqrt(252)

    # 4. 历史统计：计算上涨概率和盈亏比
    n_lookback = min(60, len(returns))
    recent_returns = returns[-n_lookback:]

    wins = [r for r in recent_returns if r > 0]
    losses = [r for r in recent_returns if r <= 0]

    win_prob = len(wins) / len(recent_returns) if recent_returns else 0.5
    avg_win = sum(wins) / len(wins) if wins else 0.01
    avg_loss = abs(sum(losses) / len(losses)) if losses else 0.01
    win_loss_ratio = avg_win / avg_loss if avg_loss > 0 else 1.0

    # 5. Kelly仓位
    kelly = kelly_fraction(win_prob, win_loss_ratio)

    # 6. 波动率调整：高波动降仓
    vol_adjust = 1.0
    if annual_vol > 0.50:  # 年化波动 > 50%
        vol_adjust = 0.5
    elif annual_vol > 0.35:
        vol_adjust = 0.7
    elif annual_vol > 0.25:
        vol_adjust = 0.85

    adjusted_kelly = kelly * vol_adjust

    # 7. 信号判定
    if adjusted_kelly >= 0.15:
        signal = "strong_buy"
    elif adjusted_kelly >= 0.08:
        signal = "buy"
    elif adjusted_kelly >= 0.03:
        signal = "hold"
    elif adjusted_kelly > 0:
        signal = "reduce"
    else:
        signal = "avoid"

    # 8. 文字建议
    position_pct = round(adjusted_kelly * 100, 1)
    if signal == "strong_buy":
        suggested = f"积极建仓 ({position_pct}%) — 低波动+高赔率"
    elif signal == "buy":
        suggested = f"逐步建仓 ({position_pct}%) — 中等机会"
    elif signal == "hold":
        suggested = f"持仓观望 ({position_pct}%) — 波动适中，等待明确信号"
    elif signal == "reduce":
        suggested = f"减仓 ({position_pct}%) — 高波动或低赔率"
    else:
        suggested = "暂不参与 — 风险过高或赔率不足"

    return {
        'code': code,
        'current_price': current_price,
        'volatility': round(annual_vol, 4),
        'daily_volatility': round(daily_vol, 4),
        'win_prob': round(win_prob, 4),
        'win_loss_ratio': round(win_loss_ratio, 4),
        'kelly_fraction': round(adjusted_kelly, 4),
        'suggested_position': suggested,
        'signal': signal,
    }
