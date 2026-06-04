"""
RL v4 — 神经网络版TD(λ) 交易Agent
将v3的资格迹(λ)从离散Q表升级到神经网络DQN
融合：LSTM时序特征 + DQN + TD(λ)资格迹梯度 + ε-衰减
"""
import os, sys, warnings, json, random
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from datetime import datetime, date

print("=" * 62)
print("RL v4 — TD(λ) + LSTM DQN 融合Agent")
print("=" * 62)

# ====== 配置 ======
STOCK = '000009'
KLINE_DAYS = 800
SEQ_LEN = 20            # 观察窗口
HIDDEN = 128            # LSTM隐层
LR = 0.0005
GAMMA = 0.95
LAMBDA = 0.7            # 资格迹衰减
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY = 0.997
BATCH_SIZE = 64
MEMORY_SIZE = 50000
TARGET_UPDATE = 10
EPISODES = 100
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"  股票: {STOCK} | λ={LAMBDA} | γ={GAMMA} | 设备: {device}")

# ====== 1. 数据 ======
print("\n📡 拉取K线数据...")
from mini_realtime import TencentStockAPI
api = TencentStockAPI()
klines = api.get_klines(STOCK, KLINE_DAYS)
df = pd.DataFrame(klines)
print(f"  {STOCK}: {len(df)}条 ({df.iloc[0]['date']} ~ {df.iloc[-1]['date']})")

split = int(len(df) * 0.8)
train_df = df.iloc[:split].reset_index(drop=True)
test_df = df.iloc[split:].reset_index(drop=True)
print(f"  训练: {len(train_df)}天 | 测试: {len(test_df)}天")

# ====== 2. 环境 ======
class TradingEnv:
    """交易环境：仓位比例连续型 + 步进式回报"""
    def __init__(self, df, seq_len=SEQ_LEN, initial_capital=100000):
        self.df = df
        self.seq_len = seq_len
        self.initial_capital = initial_capital
        self.reset()

    def reset(self, start_step=None):
        max_start = max(0, len(self.df) - self.seq_len - 300)
        if start_step is not None:
            self.current_step = min(start_step, max_start)
        else:
            self.current_step = self.seq_len + random.randint(0, max_start - self.seq_len)
        self.capital = self.initial_capital
        self.shares = 0
        self.total_value = self.capital
        self.trades = 0
        self.episode_steps = 0
        self.done = False
        return self._get_state()  # 返回 (seq, meta) 元组

    def _get_state(self):
        """状态：归一化OHLCV序列 + 持仓信息"""
        step = self.current_step
        closes = self.df['close'].values.astype(np.float32)
        opens = self.df['open'].values.astype(np.float32)
        highs = self.df['high'].values.astype(np.float32)
        lows = self.df['low'].values.astype(np.float32)
        volumes = self.df['volume'].values.astype(np.float32)

        safe_start = max(0, step - self.seq_len)
        idx = slice(safe_start, step)
        pad_len = self.seq_len - (step - safe_start)

        if pad_len > 0:
            pad = np.ones((pad_len, 5)) * \
                  np.array([[opens[max(0,safe_start-1)], highs[max(0,safe_start-1)],
                             lows[max(0,safe_start-1)], closes[max(0,safe_start-1)],
                             volumes[max(0,safe_start-1)]]])
            window = np.vstack([
                pad,
                np.column_stack([opens[idx], highs[idx], lows[idx], closes[idx], volumes[idx]])
            ])
        else:
            window = np.column_stack([opens[idx], highs[idx], lows[idx], closes[idx], volumes[idx]])

        # 归一化
        norm = window[-1, 3]
        if norm > 0 and not np.isnan(norm):
            window[:, :4] /= norm
        vol_mean = np.mean(volumes[max(0, step - self.seq_len * 2):step])
        if vol_mean > 0:
            window[:, 4] /= vol_mean

        pos = 1.0 if self.shares > 0 else 0.0
        cash_ratio = self.capital / max(self.initial_capital, 1)
        return window.astype(np.float32), np.array([pos, cash_ratio], dtype=np.float32)

    def step(self, action):
        """动作: 0=卖出, 1=持有, 2=买入"""
        step = self.current_step
        if step >= len(self.df) - 1:
            self.done = True
            seq, meta = self._get_state()
            return (seq, meta), 0.0, self.done, {}

        current_price = float(self.df.iloc[step]['close'])
        next_price = float(self.df.iloc[step + 1]['close'])
        self.episode_steps += 1

        old_value = self.total_value
        reward = 0.0

        if action == 2 and self.shares == 0 and self.capital > current_price * 100:
            self.shares = int(self.capital * 0.95 / current_price / 100) * 100
            self.capital -= self.shares * current_price
            self.trades += 1
            reward = -0.001

        elif action == 0 and self.shares > 0:
            self.capital += self.shares * current_price
            self.shares = 0
            self.trades += 1
            reward = -0.001

        elif (action == 2 and self.shares > 0) or (action == 0 and self.shares == 0):
            reward = -0.005

        self.total_value = self.capital + self.shares * current_price
        reward += (self.total_value - old_value) / self.initial_capital * 100

        if self.trades > 10:
            reward -= 0.01 * (self.trades - 10)

        self.current_step += 1

        max_steps = 150
        if self.episode_steps >= max_steps or self.current_step >= len(self.df) - 2:
            self.done = True
            buy_hold_ret = (self.df.iloc[self.current_step]['close'] -
                          self.df.iloc[self.current_step - self.episode_steps]['close']) / \
                          max(self.df.iloc[self.current_step - self.episode_steps]['close'], 0.01)
            strategy_ret = (self.total_value - self.initial_capital) / self.initial_capital
            reward += (strategy_ret - buy_hold_ret) * 20

        seq, meta = self._get_state()
        return (seq, meta), reward, self.done, {
            'value': self.total_value, 'shares': self.shares,
            'price': current_price, 'ret': reward
        }


# ====== 3. LSTM DQN + 资格迹 ======
class LSTMQNet(nn.Module):
    """LSTM特征提取 + Q值输出"""
    def __init__(self, input_dim=5, hidden=HIDDEN, action_dim=3):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden + 2, 64),  # +2 持仓/资金
            nn.ReLU(),
            nn.Linear(64, action_dim),
        )

    def forward(self, x_seq, x_meta):
        # x_seq: (batch, seq_len, 5)
        lstm_out, _ = self.lstm(x_seq)
        last_feat = lstm_out[:, -1, :]  # (batch, hidden)
        combined = torch.cat([last_feat, x_meta], dim=1)
        return self.fc(combined)


class TDLambdaDQNAgent:
    """TD(λ) + DQN 融合Agent"""
    def __init__(self, state_dim=5, action_dim=3):
        self.action_dim = action_dim
        self.policy_net = LSTMQNet(state_dim, HIDDEN, action_dim).to(device)
        self.target_net = LSTMQNet(state_dim, HIDDEN, action_dim).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=LR)
        self.memory = deque(maxlen=MEMORY_SIZE)
        self.epsilon = EPSILON_START

        # 资格迹：记录网络参数维度的迹
        self._init_eligibility()

    def _init_eligibility(self):
        """初始化资格迹（按参数分组）"""
        self.eligibility = []
        for p in self.policy_net.parameters():
            self.eligibility.append(torch.zeros_like(p))

    def _reset_eligibility(self):
        """清除资格迹（新episode）"""
        for e in self.eligibility:
            e.zero_()

    def _decay_eligibility(self, lam=LAMBDA, gamma=GAMMA):
        """资格迹衰减: e ← γ·λ·e"""
        for e in self.eligibility:
            e.mul_(gamma * lam)

    def choose_action(self, seq, meta, force_greedy=False):
        """ε-贪心选动作"""
        eps = 0.0 if force_greedy else self.epsilon
        if random.random() < eps:
            return random.randint(0, self.action_dim - 1)

        with torch.no_grad():
            seq_t = torch.FloatTensor(seq).unsqueeze(0).to(device)
            meta_t = torch.FloatTensor(meta).unsqueeze(0).to(device)
            q = self.policy_net(seq_t, meta_t)
            return q.argmax().item()

    def get_q_values(self, seq, meta):
        """获取Q值（用于loss计算，支持梯度）"""
        return self.policy_net(seq, meta)

    def get_target_q(self, seq, meta):
        """获取目标网络Q值"""
        with torch.no_grad():
            return self.target_net(seq, meta)

    def train_td_lambda(self, seq, meta, action, reward, next_seq, next_meta, done):
        """TD(λ) 在线更新（每步执行）"""
        self.policy_net.train()

        # 前向
        q_all = self.get_q_values(seq, meta)
        q = q_all.gather(1, action.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_all = self.get_target_q(next_seq, next_meta)
            next_q = next_q_all.max(1)[0]
            target = reward + GAMMA * next_q * (1 - done.float())

        # TD误差
        td_error = target - q
        loss = td_error.pow(2).mean()

        # 标准梯度下降 + 裁剪，但用我们自己的资格迹更新
        self.optimizer.zero_grad()
        loss.backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 5.0)

        # 更新资格迹：e ← γλ·e + ∇θ
        self._decay_eligibility()
        with torch.no_grad():
            for e, p in zip(self.eligibility, self.policy_net.parameters()):
                if p.grad is not None:
                    e.add_(p.grad)  # e ← e + ∇θ
                    # 用迹更新参数，且对迹本身做裁剪
                    delta = LR * td_error.mean().clamp(-3.0, 3.0) * e
                    delta = delta.clamp(-10.0, 10.0)
                    p.data.add_(delta)  # θ ← θ + α·δ·e
        return td_error.mean().item()


# ====== 4. 训练循环 ======
print("\n🏋️ 训练TD(λ)+DQN...", flush=True)
agent = TDLambdaDQNAgent()
episode_rewards = []
best_avg = -float('inf')

for ep in range(EPISODES):
    start = random.randint(0, max(0, len(train_df) - 500))
    sub_df = train_df.iloc[start:start+500].reset_index(drop=True)
    env = TradingEnv(sub_df, SEQ_LEN)
    seq, meta = env.reset()

    agent._reset_eligibility()
    total_reward = 0
    td_errors = []

    while not env.done:
        seq_t = torch.FloatTensor(seq).unsqueeze(0).to(device)
        meta_t = torch.FloatTensor(meta).unsqueeze(0).to(device)

        action = agent.choose_action(seq, meta)
        state, reward, done, info = env.step(action)
        next_seq, next_meta = state
        total_reward += reward

        next_seq_t = torch.FloatTensor(next_seq).unsqueeze(0).to(device)
        next_meta_t = torch.FloatTensor(next_meta).unsqueeze(0).to(device)
        action_t = torch.LongTensor([action]).to(device)
        reward_t = torch.FloatTensor([reward]).to(device)
        done_t = torch.FloatTensor([1.0 if done else 0.0]).to(device)

        td_err = agent.train_td_lambda(
            seq_t, meta_t, action_t, reward_t,
            next_seq_t, next_meta_t, done_t
        )
        td_errors.append(abs(td_err))
        seq, meta = next_seq, next_meta

    # 衰减ε
    agent.epsilon = max(EPSILON_END, agent.epsilon * EPSILON_DECAY)
    episode_rewards.append(total_reward)

    if (ep + 1) % TARGET_UPDATE == 0:
        agent.target_net.load_state_dict(agent.policy_net.state_dict())

    avg_reward = np.mean(episode_rewards[-10:]) if len(episode_rewards) >= 10 else total_reward
    if avg_reward > best_avg:
        best_avg = avg_reward
        torch.save(agent.policy_net.state_dict(), 'models/rl_v4_best.pth')

    if (ep + 1) % 10 == 0 or ep == 0:
        avg_td = np.mean(td_errors) if td_errors else 0
        print(f"  Ep {ep+1:3d}/{EPISODES} | R={total_reward:+.2f} | ε={agent.epsilon:.3f} "
              f"| 交易={env.trades} | 终值={env.total_value:.0f} | TD|={avg_td:.4f}", flush=True)

# ====== 5. 测试 ======
print("\n📊 回测测试集...")
agent.policy_net.load_state_dict(torch.load('models/rl_v4_best.pth'))
agent.policy_net.eval()

test_env = TradingEnv(test_df)
seq, meta = test_env.reset()

actions_rec, values_rec = [], []
buy_hold_start = test_env.df.iloc[test_env.current_step]['close']

while not test_env.done:
    action = agent.choose_action(seq, meta, force_greedy=True)
    state, _, done, info = test_env.step(action)
    seq, meta = state
    actions_rec.append(action)
    values_rec.append(info['value'])

final_val = test_env.total_value
buy_hold_end = test_env.df.iloc[test_env.current_step - 1]['close']
buy_hold_ret = (buy_hold_end - buy_hold_start) / buy_hold_start
strategy_ret = (final_val - test_env.initial_capital) / test_env.initial_capital
buy_acts = sum(1 for a in actions_rec if a == 2)
sell_acts = sum(1 for a in actions_rec if a == 0)

values = np.array(values_rec, dtype=np.float32)
ret_seg = values[1:] / (values[:-1] + 1e-10) - 1
win_rate = float((ret_seg > 0).mean())
# 安全计算最大回撤
if len(values) > 0:
    cumulative_max = np.maximum.accumulate(values)
    dd = (values / (cumulative_max + 1e-10) - 1).min() * 100
else:
    dd = 0.0

excess = (strategy_ret - buy_hold_ret) * 100

print(f"\n  {'='*50}")
print(f"  RL v4 — TD(λ)+DQN 结果")
print(f"  {'='*50}")
print(f"  策略收益:   {strategy_ret*100:+.2f}%")
print(f"  买入持有:   {buy_hold_ret*100:+.2f}%")
print(f"  超额收益:   {excess:+.2f}%")
print(f"  终值:   {final_val:.0f} (起步{test_env.initial_capital})")
print(f"  动作分布:   买入{buy_acts} 持有{len(actions_rec)-buy_acts-sell_acts} 卖出{sell_acts}")
print(f"  步胜率: {win_rate:.1%}")
print(f"  最大回撤: {dd:.1f}%")

# ====== 6. V3对比 ======
print(f"\n  {'='*50}")
print(f"  📊 版本对比")
print(f"  {'='*50}")
print(f"  DQN v1         | +9.19%  | 回撤 24%")
print(f"  LSTM+DQN v2    | +18.22% | 回撤 12.4%")
print(f"  TD(λ) v3 (Q表) | +36.22% | 回撤 4.0%")
print(f"  TD(λ)+DQN v4   | {excess:+.2f}% | 回撤 {dd:.1f}%")

# ====== 7. 今日信号 ======
print(f"\n🔮 今日信号 ({STOCK})...")
full_df = pd.concat([train_df, test_df]).reset_index(drop=True)
env = TradingEnv(full_df, SEQ_LEN)
env.current_step = len(full_df) - SEQ_LEN - 1
seq, meta = env._get_state()
action = agent.choose_action(seq, meta, force_greedy=True)
action_names = ['卖出🔴', '持有⚪', '买入🟢']

# Q值
with torch.no_grad():
    seq_t = torch.FloatTensor(seq).unsqueeze(0).to(device)
    meta_t = torch.FloatTensor(meta).unsqueeze(0).to(device)
    q = agent.policy_net(seq_t, meta_t)

price = float(full_df.iloc[env.current_step]['close'])
print(f"  {STOCK} @ {price:.2f} → {action_names[action]}")
print(f"  Q值: 卖出={q[0][0]:.2f} 持有={q[0][1]:.2f} 买入={q[0][2]:.2f}")

# ====== 8. 保存 ======
os.makedirs('models', exist_ok=True)
os.makedirs('ml_snapshot', exist_ok=True)
torch.save(agent.policy_net.state_dict(), 'models/rl_v4_daily.pth')
with open('ml_snapshot/rl_v4_report.json', 'w') as f:
    json.dump({
        'version': 'v4_td_lambda_dqn',
        'stock': STOCK,
        'strategy_ret': round(strategy_ret * 100, 2),
        'buy_hold_ret': round(buy_hold_ret * 100, 2),
        'excess_ret': round(excess, 2),
        'win_rate': round(win_rate, 3),
        'max_drawdown': round(dd, 1),
        'trades': buy_acts + sell_acts,
        'signal': ['卖出', '持有', '买入'][action],
        'q_values': [round(float(q[0][i]), 2) for i in range(3)],
        'config': {'lambda': LAMBDA, 'gamma': GAMMA, 'hidden': HIDDEN, 'episodes': EPISODES}
    }, f, indent=2)

print(f"\n✅ RL v4 完成！模型保存: models/rl_v4_daily.pth")
