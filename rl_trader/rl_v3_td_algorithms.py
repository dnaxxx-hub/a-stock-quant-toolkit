"""
RL实战 v3 — SARSA + Q-Learning + TD(λ) 多算法对比Agent
基于 RL #2 知识：Model-Free TD控制算法的实战应用
对比实验：Q-Learning(冒进) vs SARSA(保守) vs 资格迹TD(λ)
"""
import os, sys, warnings, json, random
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from collections import deque
from datetime import datetime, date
import time

print("=" * 62)
print("RL v3 — SARSA / Q-Learning / TD(λ) 多算法对比")
print("=" * 62)

# ====== 配置 ======
STOCK = '000009'
KLINE_DAYS = 800
SEQ_LEN = 20          # 观察窗口
GAMMA = 0.95          # 折扣因子
ALPHA = 0.1           # 学习率
LAMBDA_VALUES = [0.3, 0.7, 0.9]  # TD(λ) 资格迹参数
EPSILON = 0.1         # 探索率（固定，专注算法对比）
EPISODES = 100        # 训练轮数
EPISODE_LEN = 200     # 每轮步数上限
N_ACTIONS = 3         # 0=卖出, 1=持有, 2=买入
N_POSITIONS = 3       # 仓位状态: 0=空仓, 1=半仓, 2=满仓
device = 'cpu'
print(f"  α={ALPHA}, γ={GAMMA}, ε={EPSILON}")

# ====== 1. 数据 ======
df, train_df, test_df = None, None, None

def _load_data():
    """延迟加载数据（避免import时执行）"""
    global df, train_df, test_df
    print("\n📡 拉取K线数据...")
    from mini_realtime import TencentStockAPI
    api = TencentStockAPI()
    klines = api.get_klines(STOCK, KLINE_DAYS)
    df = pd.DataFrame(klines)
    print(f"  {STOCK}: {len(df)}条")
    split = int(len(df) * 0.8)
    train_df = df.iloc[:split].reset_index(drop=True)
    test_df = df.iloc[split:].reset_index(drop=True)

# ====== 2. 状态离散化（RL #2的Q表方法，适合中小规模） ======
def price_trend(closes, window=5):
    """价格趋势: -1下跌, 0震荡, 1上涨"""
    if len(closes) < window:
        return 0
    ret = (closes[-1] - closes[-window]) / max(closes[-window], 0.01)
    if ret > 0.03:
        return 2  # 大涨
    elif ret > 0.008:
        return 1  # 微涨
    elif ret < -0.03:
        return -2  # 大跌
    elif ret < -0.008:
        return -1  # 微跌
    return 0  # 震荡

def rsi_signal(closes, period=14):
    """RSI信号: -1超卖, 0中性, 1超买"""
    if len(closes) < period + 1:
        return 0
    gains, losses = 0, 0
    for i in range(-period, 0):
        diff = closes[i] - closes[i-1]
        gains += max(diff, 0)
        losses += max(-diff, 0)
    avg_gain = gains / period
    avg_loss = losses / period
    if avg_loss == 0:
        rsi = 100
    else:
        rs = avg_gain / avg_loss
        rsi = 100 - 100 / (1 + rs)
    if rsi < 30:
        return -1  # 超卖→买入信号
    elif rsi > 70:
        return 1   # 超买→卖出信号
    return 0

def get_discrete_state(df, step):
    """提取离散状态元组 (趋势, RSI, 仓位) → 用于Q表"""
    closes = df['close'].values[:step+1]
    trend = price_trend(closes)
    rsi = rsi_signal(closes)
    return (trend, rsi)

# ====== 3. Q表算法实现 ======
class QTableAgent:
    """基础Q表Agent（RL #2：Q-Learning / SARSA）"""
    def __init__(self, name, algo='q_learning', alpha=ALPHA, gamma=GAMMA, epsilon=EPSILON):
        self.name = name
        self.algo = algo  # 'q_learning' or 'sarsa'
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_table = {}  # (state_tuple, action) → value
        self.stats = {'train_rewards': [], 'test_rewards': [], 'trades': []}

    def get_state_key(self, position, trend, rsi):
        return (position, trend, rsi)

    def get_q(self, state_key, action):
        return self.q_table.get((state_key, action), 0.0)

    def set_q(self, state_key, action, value):
        self.q_table[(state_key, action)] = value

    def choose_action(self, state_key, force_greedy=False):
        eps = 0.0 if force_greedy else self.epsilon
        if random.random() < eps:
            return random.randint(0, N_ACTIONS - 1)
        qs = [self.get_q(state_key, a) for a in range(N_ACTIONS)]
        max_q = max(qs)
        # 多个相同最大值时随机选（打破平局）
        best_actions = [a for a, q in enumerate(qs) if q == max_q]
        return random.choice(best_actions)

    def update_q_learning(self, state_key, action, reward, next_state_key):
        # Q-Learning: Q(s,a) ← Q(s,a) + α[R + γ·max Q(s',a') - Q(s,a)]
        max_next_q = max(self.get_q(next_state_key, a) for a in range(N_ACTIONS))
        current_q = self.get_q(state_key, action)
        new_q = current_q + self.alpha * (reward + self.gamma * max_next_q - current_q)
        self.set_q(state_key, action, new_q)

    def update_sarsa(self, state_key, action, reward, next_state_key, next_action):
        # SARSA: Q(s,a) ← Q(s,a) + α[R + γ·Q(s',a') - Q(s,a)]
        next_q = self.get_q(next_state_key, next_action)
        current_q = self.get_q(state_key, action)
        new_q = current_q + self.alpha * (reward + self.gamma * next_q - current_q)
        self.set_q(state_key, action, new_q)

    def train_episode(self, df, start_step, capital=100000):
        """单轮训练"""
        position = 0  # 0=空仓
        shares = 0
        capital_left = capital
        total_reward = 0
        steps = 0
        trades = 0

        step = start_step
        while steps < EPISODE_LEN and step < len(df) - 1:
            trend = price_trend(df['close'].values[:step+1])
            rsi_val = rsi_signal(df['close'].values[:step+1])
            state_key = self.get_state_key(position, trend, rsi_val)

            action = self.choose_action(state_key)
            price = float(df.iloc[step]['close'])
            next_price = float(df.iloc[step + 1]['close'])
            old_value = capital_left + shares * price

            # 执行动作
            reward = 0
            if action == 2 and shares == 0 and capital_left > price * 100:
                shares = int(capital_left * 0.95 / price / 100) * 100
                capital_left -= shares * price
                trades += 1
                reward = -0.01  # 交易成本
            elif action == 0 and shares > 0:
                capital_left += shares * price
                shares = 0
                trades += 1
                reward = -0.01  # 交易成本
            elif (action == 2 and shares > 0) or (action == 0 and shares == 0):
                reward = -0.005  # 无效动作惩罚

            # 模拟下一步
            step += 1
            steps += 1

            # 更新仓位状态
            if shares > 0:
                position = 2
            else:
                position = 0

            if step >= len(df) - 1:
                break

            new_value = capital_left + shares * next_price
            reward += (new_value - old_value) / capital * 100

            # 过度交易惩罚
            if trades > 12:
                reward -= 0.01 * (trades - 12)

            next_trend = price_trend(df['close'].values[:step+1])
            next_rsi = rsi_signal(df['close'].values[:step+1])
            next_state_key = self.get_state_key(position, next_trend, next_rsi)

            # 算法更新
            if self.algo == 'q_learning':
                self.update_q_learning(state_key, action, reward, next_state_key)
            else:
                next_action = self.choose_action(next_state_key)
                self.update_sarsa(state_key, action, reward, next_state_key, next_action)

            total_reward += reward

        final_value = capital_left + shares * float(df.iloc[step]['close'])
        ret = (final_value - capital) / capital
        self.stats['train_rewards'].append(total_reward)
        self.stats['trades'].append(trades)

        return total_reward, final_value, ret, trades

    def test(self, df, capital=100000):
        """测试集回测（无探索）"""
        position = 0
        shares = 0
        capital_left = capital
        start_step = 0
        values = []

        for step in range(SEQ_LEN, len(df)):
            trend = price_trend(df['close'].values[:step+1])
            rsi_val = rsi_signal(df['close'].values[:step+1])
            state_key = self.get_state_key(position, trend, rsi_val)
            action = self.choose_action(state_key, force_greedy=True)
            price = float(df.iloc[step]['close'])

            if action == 2 and shares == 0 and capital_left > price * 100:
                shares = int(capital_left * 0.95 / price / 100) * 100
                capital_left -= shares * price
            elif action == 0 and shares > 0:
                capital_left += shares * price
                shares = 0

            if shares > 0:
                position = 2
            else:
                position = 0

            values.append(capital_left + shares * price)

        final_value = capital_left + shares * float(df.iloc[-1]['close'])
        ret = (final_value - capital) / capital
        values = np.array(values)
        max_dd = (values / np.maximum.accumulate(values) - 1).min()
        buy_hold = (float(df.iloc[-1]['close']) - float(df.iloc[SEQ_LEN]['close'])) / float(df.iloc[SEQ_LEN]['close'])
        excess = ret - buy_hold

        return {
            'return': ret,
            'buy_hold': buy_hold,
            'excess': excess,
            'max_dd': max_dd,
            'final_value': final_value,
            'actions_count': 0  # Q表不追踪
        }


# ====== 4. TD(λ) 资格迹Agent ======
class TDLambdaAgent:
    """RL #2 中的 TD(λ) — 资格迹Traces（比TD(0)更快传播奖励）"""
    def __init__(self, name, lam=0.7, alpha=ALPHA, gamma=GAMMA, epsilon=EPSILON):
        self.name = name
        self.lam = lam  # 资格迹衰减参数
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_table = {}
        self.eligibility = {}  # 资格迹缓存
        self.stats = {'train_rewards': [], 'trades': []}

    def get_state_key(self, position, trend, rsi):
        return (position, trend, rsi)

    def get_q(self, state_key, action):
        return self.q_table.get((state_key, action), 0.0)

    def set_q(self, state_key, action, value):
        self.q_table[(state_key, action)] = value

    def get_e(self, state_key, action):
        return self.eligibility.get((state_key, action), 0.0)

    def set_e(self, state_key, action, value):
        self.eligibility[(state_key, action)] = value

    def choose_action(self, state_key, force_greedy=False):
        eps = 0.0 if force_greedy else self.epsilon
        if random.random() < eps:
            return random.randint(0, N_ACTIONS - 1)
        qs = [self.get_q(state_key, a) for a in range(N_ACTIONS)]
        max_q = max(qs)
        best = [a for a, q in enumerate(qs) if q == max_q]
        return random.choice(best)

    def update(self, state_key, action, reward, next_state_key):
        """TD(λ)更新 — 核心：误差沿整个轨迹传播"""
        current_q = self.get_q(state_key, action)
        max_next_q = max(self.get_q(next_state_key, a) for a in range(N_ACTIONS))
        td_error = reward + self.gamma * max_next_q - current_q

        # 更新当前(s,a)的资格迹（替换迹，比累积迹更稳定）
        for key in list(self.eligibility.keys()):
            self.set_e(*key, self.eligibility[key] * self.gamma * self.lam)
        self.set_e(state_key, action, self.get_e(state_key, action) + 1)

        # 沿迹更新所有(s,a)对的Q值
        for key in list(self.eligibility.keys()):
            new_q = self.get_q(*key) + self.alpha * td_error * self.eligibility[key]
            self.set_q(*key, new_q)

    def train_episode(self, df, start_step, capital=100000):
        position = 0
        shares = 0
        capital_left = capital
        total_reward = 0
        steps = 0
        trades = 0
        self.eligibility = {}  # 每轮重置资格迹

        step = start_step
        while steps < EPISODE_LEN and step < len(df) - 1:
            trend = price_trend(df['close'].values[:step+1])
            rsi_val = rsi_signal(df['close'].values[:step+1])
            state_key = self.get_state_key(position, trend, rsi_val)

            action = self.choose_action(state_key)
            price = float(df.iloc[step]['close'])
            next_price = float(df.iloc[step + 1]['close'])
            old_value = capital_left + shares * price

            reward = 0
            if action == 2 and shares == 0 and capital_left > price * 100:
                shares = int(capital_left * 0.95 / price / 100) * 100
                capital_left -= shares * price
                trades += 1
                reward = -0.01
            elif action == 0 and shares > 0:
                capital_left += shares * price
                shares = 0
                trades += 1
                reward = -0.01
            elif (action == 2 and shares > 0) or (action == 0 and shares == 0):
                reward = -0.005

            step += 1
            steps += 1

            if shares > 0:
                position = 2
            else:
                position = 0

            if step >= len(df) - 1:
                break

            new_value = capital_left + shares * next_price
            reward += (new_value - old_value) / capital * 100

            if trades > 12:
                reward -= 0.01 * (trades - 12)

            next_trend = price_trend(df['close'].values[:step+1])
            next_rsi = rsi_signal(df['close'].values[:step+1])
            next_state_key = self.get_state_key(position, next_trend, next_rsi)

            self.update(state_key, action, reward, next_state_key)
            total_reward += reward

        final_value = capital_left + shares * float(df.iloc[step]['close'])
        ret = (final_value - capital) / capital
        self.stats['train_rewards'].append(total_reward)
        self.stats['trades'].append(trades)

        return total_reward, final_value, ret, trades

    def test(self, df, capital=100000):
        position = 0
        shares = 0
        capital_left = capital
        values = []

        for step in range(SEQ_LEN, len(df)):
            trend = price_trend(df['close'].values[:step+1])
            rsi_val = rsi_signal(df['close'].values[:step+1])
            state_key = self.get_state_key(position, trend, rsi_val)
            action = self.choose_action(state_key, force_greedy=True)
            price = float(df.iloc[step]['close'])

            if action == 2 and shares == 0 and capital_left > price * 100:
                shares = int(capital_left * 0.95 / price / 100) * 100
                capital_left -= shares * price
            elif action == 0 and shares > 0:
                capital_left += shares * price
                shares = 0

            position = 2 if shares > 0 else 0
            values.append(capital_left + shares * price)

        final_value = capital_left + shares * float(df.iloc[-1]['close'])
        ret = (final_value - capital) / capital
        values = np.array(values)
        max_dd = (values / np.maximum.accumulate(values) - 1).min()
        buy_hold = (float(df.iloc[-1]['close']) - float(df.iloc[SEQ_LEN]['close'])) / float(df.iloc[SEQ_LEN]['close'])
        excess = ret - buy_hold

        return {
            'return': ret, 'buy_hold': buy_hold, 'excess': excess,
            'max_dd': max_dd, 'final_value': final_value, 'actions_count': 0
        }


def run_all():
    """主入口"""
    global df, train_df, test_df
    _load_data()
    
    # ====== 5. 训练所有算法 ======
    print("\n🏋️ 训练中...")

    agents = [
        QTableAgent("Q-Learning(冒进)", algo='q_learning', epsilon=0.15),
        QTableAgent("SARSA(保守)", algo='sarsa', epsilon=0.05),
    ]

    for lam in LAMBDA_VALUES:
        agents.append(TDLambdaAgent(f"TD(λ=0.{int(lam*10)})", lam=lam, epsilon=0.1))

    for agent in agents:
        start = time.time()
        for ep in range(EPISODES):
            start_step = SEQ_LEN + random.randint(0, max(1, len(train_df) - EPISODE_LEN - SEQ_LEN))
            agent.train_episode(train_df, start_step, capital=100000)
        elapsed = time.time() - start
        print(f"  {agent.name:20s} | {EPISODES}轮 | {elapsed:.1f}s")

    # ====== 6. 测试集评估 ======
    print(f"\n{'='*50}")
    print("📊 测试集对比（RL #2 算法大战）")
    print(f"{'='*50}")
    print(f"{'算法':20s} {'收益率':>8s} {'买入持有':>8s} {'超额':>8s} {'最大回撤':>8s}")
    print("-" * 52)

    buy_hold_ref = None
    results = []

    for agent in agents:
        r = agent.test(test_df)
        results.append(r)
        if buy_hold_ref is None:
            buy_hold_ref = r['buy_hold']
        exc_sign = '+' if r['excess'] >= 0 else ''
        print(f"{agent.name:20s} {r['return']*100:+6.2f}%  {r['buy_hold']*100:+6.2f}%  {exc_sign}{r['excess']*100:+5.2f}%  {r['max_dd']*100:+5.1f}%")

    print("-" * 52)

    # ====== 7. 对比分析 ======
    print(f"\n{'='*50}")
    print("🧬 RL #2 知识验证")
    print(f"{'='*50}")

    ql_result = results[0]
    sarsa_result = results[1]

    print(f"\n📌 验证1: Q-Learning vs SARSA")
    print(f"  Q-Learning(冒进)  超额: {ql_result['excess']*100:+6.2f}%  回撤: {ql_result['max_dd']*100:.1f}%")
    print(f"  SARSA(保守)       超额: {sarsa_result['excess']*100:+6.2f}%  回撤: {sarsa_result['max_dd']*100:.1f}%")

    if ql_result['excess'] > sarsa_result['excess']:
        print(f"  → Q-Learning收益更高（Off-Policy最优解）")
    else:
        print(f"  → SARSA更保守安全（On-Policy，适合风险厌恶场景）")

    # TD(λ) 对比
    print(f"\n📌 验证2: TD(λ) 资格迹效果")
    best_lam_ret = -999
    best_lam_name = ""
    for i, lam in enumerate(LAMBDA_VALUES):
        r = results[2 + i]
        print(f"  TD(λ={lam:.1f}) 超额: {r['excess']*100:+6.2f}%  回撤: {r['max_dd']*100:.1f}%")
        if r['excess'] > best_lam_ret:
            best_lam_ret = r['excess']
            best_lam_name = f"TD(λ={lam:.1f})"

    print(f"  → 最佳资格迹参数: {best_lam_name}")

    # ====== 8. 排名 ======
    print(f"\n{'='*50}")
    print("🏆 最终排名（按超额收益）")
    print(f"{'='*50}")

    all_with_names = [(agent.name, r['excess']) for agent, r in zip(agents, results)]
    all_with_names.sort(key=lambda x: x[1], reverse=True)
    for i, (name, exc) in enumerate(all_with_names):
        mark = "🥇" if i == 0 else ("🥈" if i == 1 else ("🥉" if i == 2 else "  "))
        print(f"  {mark} {name:20s} 超额: {exc*100:+6.2f}%")

    best_agent_idx = max(range(len(results)), key=lambda i: results[i]['excess'])
    best_name = agents[best_agent_idx].name

    print(f"\n✅ 最佳算法: {best_name}")
    print(f"  收益率: {results[best_agent_idx]['return']*100:+.2f}%")
    print(f"  超额收益: {results[best_agent_idx]['excess']*100:+.2f}%")
    print(f"  最大回撤: {results[best_agent_idx]['max_dd']*100:.1f}%")

    # ====== 9. 保存报告 ======
    os.makedirs('ml_snapshot', exist_ok=True)
    report = {
        'date': str(date.today()),
        'stock': STOCK,
        'algorithms': []
    }
    for agent, r in zip(agents, results):
        report['algorithms'].append({
            'name': agent.name,
            'return': round(r['return']*100, 2),
            'buy_hold': round(r['buy_hold']*100, 2),
            'excess': round(r['excess']*100, 2),
            'max_dd': round(r['max_dd']*100, 1),
        })
    report['best_algo'] = best_name
    report['best_excess'] = round(results[best_agent_idx]['excess']*100, 2)

    with open('ml_snapshot/rl_v3_report.json', 'w') as f:
        json.dump(report, f, indent=2)

    print(f"\n📁 报告已保存: ml_snapshot/rl_v3_report.json")
    print(f"\n✅ 完成！RL #2 知识已落地为可运行代码")

if __name__ == "__main__":
    run_all()
