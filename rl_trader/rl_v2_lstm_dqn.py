"""
RL实战 v2 — LSTM+DQN混合交易Agent
LSTM提取时序特征 → DQN做买卖决策
"""
import os, sys, warnings, json, random
warnings.filterwarnings('ignore')
sys.path.insert(0, '.')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from datetime import datetime, date

print("=" * 60)
print("RL v2 — LSTM+DQN混合交易Agent")
print("=" * 60)

# ====== 配置 ======
STOCK = '000009'
KLINE_DAYS = 800
SEQ_LEN = 20
LSTM_HIDDEN = 64
DQN_HIDDEN = 64
LR = 0.0003
GAMMA = 0.95
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY = 0.993
BATCH_SIZE = 64
MEMORY_SIZE = 30000
TARGET_UPDATE = 5
EPISODES = 60
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"设备: {device}")

# ====== 1. 数据 ======
print("\n📡 拉取K线数据...")
from mini_realtime import TencentStockAPI
api = TencentStockAPI()
klines = api.get_klines(STOCK, KLINE_DAYS)
df = pd.DataFrame(klines)
print(f"  ✅ {STOCK}: {len(df)}条")

split_idx = int(len(df) * 0.8)
train_df = df.iloc[:split_idx].reset_index(drop=True)
test_df = df.iloc[split_idx:].reset_index(drop=True)

# ====== 2. 环境 ======
class TradingEnv:
    def __init__(self, df, seq_len=SEQ_LEN, initial_capital=100000):
        self.df = df
        self.seq_len = seq_len
        self.initial_capital = initial_capital
        self.reset()

    def reset(self):
        max_start = max(self.seq_len, len(self.df) - self.seq_len - 200)
        self.current_step = self.seq_len + random.randint(0, max(1, max_start - self.seq_len))
        self.capital = self.initial_capital
        self.shares = 0
        self.total_value = self.capital
        self.done = False
        self.episode_steps = 0
        self.trades = 0
        return self._get_state()

    def _get_state(self):
        step = self.current_step
        closes = self.df['close'].values.astype(np.float32)
        opens = self.df['open'].values.astype(np.float32)
        highs = self.df['high'].values.astype(np.float32)
        lows = self.df['low'].values.astype(np.float32)
        volumes = self.df['volume'].values.astype(np.float32)

        idx = slice(step - self.seq_len, step)
        window = np.column_stack([opens[idx], highs[idx], lows[idx], closes[idx], volumes[idx]])
        norm = window[-1, 3] if window[-1, 3] > 0 else 1
        window[:, :4] /= norm
        vol_mean = np.mean(volumes[max(0, step - self.seq_len * 2):step]) + 1e-10
        window[:, 4] /= vol_mean

        pos = 1.0 if self.shares > 0 else 0.0
        cash_ratio = self.capital / max(self.initial_capital, 1)
        return np.array(window, dtype=np.float32), np.array([pos, cash_ratio], dtype=np.float32)

    def step(self, action):
        step = self.current_step
        if step >= len(self.df) - 1:
            self.done = True
            return *self._get_state(), 0, self.done, {}

        current_price = float(self.df.iloc[step]['close'])
        next_price = float(self.df.iloc[step + 1]['close'])
        self.episode_steps += 1

        old_value = self.total_value
        reward = 0

        if action == 2 and self.shares == 0 and self.capital > current_price * 100:
            self.shares = int(self.capital * 0.95 / current_price / 100) * 100
            self.capital -= self.shares * current_price
            self.trades += 1
            reward = -0.01
        elif action == 0 and self.shares > 0:
            self.capital += self.shares * current_price
            self.shares = 0
            self.trades += 1
            reward = -0.01
        elif (action == 2 and self.shares > 0) or (action == 0 and self.shares == 0):
            reward = -0.02

        self.total_value = self.capital + self.shares * current_price
        reward += (self.total_value - old_value) / self.initial_capital * 50

        # 过度交易惩罚
        if self.trades > 8:
            reward -= 0.02 * (self.trades - 8)

        self.current_step += 1

        if self.episode_steps >= 150 or self.current_step >= len(self.df) - 2:
            self.done = True
            buy_hold_ret = (self.df.iloc[self.current_step - 1]['close'] -
                          self.df.iloc[self.current_step - 1 - self.episode_steps]['close']) / \
                          max(abs(self.df.iloc[self.current_step - 1 - self.episode_steps]['close']), 1)
            strategy_ret = (self.total_value - self.initial_capital) / self.initial_capital
            reward += (strategy_ret - buy_hold_ret) * 30

        return *self._get_state(), reward, self.done, {'value': self.total_value}

# ====== 3. LSTM+DQN网络 ======
class LSTM_DQN(nn.Module):
    def __init__(self, input_size=5, seq_len=SEQ_LEN, lstm_hidden=LSTM_HIDDEN, dqn_hidden=DQN_HIDDEN):
        super().__init__()
        self.seq_len = seq_len
        self.lstm = nn.LSTM(input_size, lstm_hidden, batch_first=True)
        self.feat_proj = nn.Linear(lstm_hidden + 2, dqn_hidden)
        self.relu = nn.ReLU()
        self.q_head = nn.Linear(dqn_hidden, 3)

    def forward(self, seq, aux):
        # seq: (B, T, 5), aux: (B, 2)
        lstm_out, _ = self.lstm(seq)                     # (B, T, H)
        feat = lstm_out[:, -1, :]                         # (B, H)
        combined = torch.cat([feat, aux], dim=1)          # (B, H+2)
        h = self.relu(self.feat_proj(combined))           # (B, D)
        return self.q_head(h)                             # (B, 3)

# ====== 4. 回放缓冲区(适配双输出状态) ======
class ReplayBuffer:
    def __init__(self, capacity=MEMORY_SIZE):
        self.seq_buf = deque(maxlen=capacity)
        self.aux_buf = deque(maxlen=capacity)
        self.act_buf = deque(maxlen=capacity)
        self.rew_buf = deque(maxlen=capacity)
        self.next_seq_buf = deque(maxlen=capacity)
        self.next_aux_buf = deque(maxlen=capacity)
        self.done_buf = deque(maxlen=capacity)

    def push(self, seq, aux, action, reward, next_seq, next_aux, done):
        self.seq_buf.append(seq)
        self.aux_buf.append(aux)
        self.act_buf.append(action)
        self.rew_buf.append(reward)
        self.next_seq_buf.append(next_seq)
        self.next_aux_buf.append(next_aux)
        self.done_buf.append(done)

    def sample(self, batch_size):
        idx = random.sample(range(len(self)), batch_size)
        def pick(buf): return np.array([buf[i] for i in idx])
        return (
            torch.FloatTensor(pick(self.seq_buf)),
            torch.FloatTensor(pick(self.aux_buf)),
            torch.LongTensor(pick(self.act_buf)).unsqueeze(1),
            torch.FloatTensor(pick(self.rew_buf)).unsqueeze(1),
            torch.FloatTensor(pick(self.next_seq_buf)),
            torch.FloatTensor(pick(self.next_aux_buf)),
            torch.FloatTensor(np.array(self.done_buf, dtype=float)[idx]).unsqueeze(1),
        )

    def __len__(self):
        return len(self.act_buf)

# ====== 5. 训练 ======
print("\n🏋️ 训练LSTM+DQN...")

policy_net = LSTM_DQN().to(device)
target_net = LSTM_DQN().to(device)
target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

optimizer = optim.Adam(policy_net.parameters(), lr=LR)
memory = ReplayBuffer()
epsilon = EPSILON_START
episode_rewards = []
best_avg = -float('inf')

for episode in range(EPISODES):
    sub_df = train_df.iloc[
        random.randint(0, max(0, len(train_df) - 500)):
    ].iloc[:500].reset_index(drop=True)
    env = TradingEnv(sub_df, SEQ_LEN)
    seq, aux = env.reset()
    total_reward = 0

    while not env.done:
        if random.random() < epsilon:
            action = random.randint(0, 2)
        else:
            with torch.no_grad():
                q = policy_net(
                    torch.FloatTensor(seq).unsqueeze(0).to(device),
                    torch.FloatTensor(aux).unsqueeze(0).to(device),
                )
                action = q.argmax().item()

        next_seq, next_aux, reward, done, info = env.step(action)
        memory.push(seq, aux, action, reward, next_seq, next_aux, done)
        seq, aux = next_seq, next_aux
        total_reward += reward

        if len(memory) >= BATCH_SIZE:
            s, a, act, r, ns, na, d = [x.to(device) for x in memory.sample(BATCH_SIZE)]
            current_q = policy_net(s, a).gather(1, act)
            with torch.no_grad():
                next_q = target_net(ns, na).max(1, keepdim=True)[0]
                target_q = r + GAMMA * next_q * (1 - d)
            loss = nn.MSELoss()(current_q, target_q)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 1.0)
            optimizer.step()

    decay = 0.97 if total_reward < -5 else EPSILON_DECAY
    epsilon = max(EPSILON_END, epsilon * decay)
    episode_rewards.append(total_reward)

    if (episode + 1) % TARGET_UPDATE == 0:
        target_net.load_state_dict(policy_net.state_dict())

    if len(episode_rewards) >= 5:
        avg_r = np.mean(episode_rewards[-5:])
        if avg_r > best_avg:
            best_avg = avg_r
            torch.save(policy_net.state_dict(), 'models/lstm_dqn_best.pth')

    if (episode + 1) % 10 == 0 or episode == 0:
        print(f"  Ep {episode+1:3d}/{EPISODES} | 奖励:{total_reward:+7.2f} | ε:{epsilon:.3f} | 交易:{env.trades} | 终值:{env.total_value:.0f}")

policy_net.load_state_dict(torch.load('models/lstm_dqn_best.pth'))

# ====== 6. 回测测试集 ======
print("\n📊 回测测试集...")
test_env = TradingEnv(test_df, SEQ_LEN)
seq, aux = test_env.reset()
actions_record = []
values_record = []
prices_record = []

while not test_env.done:
    with torch.no_grad():
        q = policy_net(
            torch.FloatTensor(seq).unsqueeze(0).to(device),
            torch.FloatTensor(aux).unsqueeze(0).to(device),
        )
        action = q.argmax().item()
    seq, aux, _, done, info = test_env.step(action)
    actions_record.append(action)
    values_record.append(info['value'])
    prices_record.append(float(test_env.df.iloc[test_env.current_step - 1]['close']))

final_value = test_env.total_value
buy_hold_start = float(test_env.df.iloc[SEQ_LEN]['close'])
buy_hold_end = float(test_env.df.iloc[test_env.current_step - 1]['close'])
buy_hold_ret = (buy_hold_end - buy_hold_start) / buy_hold_start
strategy_ret = (final_value - test_env.initial_capital) / test_env.initial_capital
excess = strategy_ret - buy_hold_ret

buy_actions = sum(1 for a in actions_record if a == 2)
sell_actions = sum(1 for a in actions_record if a == 0)
hold_actions = sum(1 for a in actions_record if a == 1)

values = np.array(values_record)
max_dd = (values / np.maximum.accumulate(values) - 1).min()

print(f"  LSTM+DQN 策略收益: {strategy_ret*100:+.2f}%")
print(f"  买入持有: {buy_hold_ret*100:+.2f}%")
print(f"  超额收益: {excess*100:+.2f}%")
print(f"  最终资产: {final_value:.0f}")
print(f"  交易次数: {buy_actions + sell_actions}")
print(f"  动作: 买{buy_actions}/持{hold_actions}/卖{sell_actions}")
print(f"  最大回撤: {max_dd*100:.1f}%")

# ====== 7. 今日信号 ======
print(f"\n🔮 今日信号 ({STOCK})...")
full_df = pd.concat([train_df, test_df]).reset_index(drop=True)
env = TradingEnv(full_df, SEQ_LEN)
env.current_step = len(full_df) - SEQ_LEN - 1
seq, aux = env._get_state()
with torch.no_grad():
    q = policy_net(
        torch.FloatTensor(seq).unsqueeze(0).to(device),
        torch.FloatTensor(aux).unsqueeze(0).to(device),
    )
    action = q.argmax().item()

action_names = ['卖出🔴', '持有⚪', '买入🟢']
price = float(full_df.iloc[env.current_step]['close'])
print(f"  {STOCK} @ {price:.2f} → {action_names[action]}")
print(f"  Q值: 卖={q[0][0]:.2f} 持={q[0][1]:.2f} 买={q[0][2]:.2f}")

# 保存
torch.save(policy_net.state_dict(), 'models/lstm_dqn_daily.pth')
with open('ml_snapshot/rl_v2_report.json', 'w') as f:
    json.dump({
        'stock': STOCK, 'model': 'LSTM+DQN',
        'strategy_ret': round(strategy_ret*100, 2),
        'buy_hold': round(buy_hold_ret*100, 2),
        'excess': round(excess*100, 2),
        'max_dd': round(max_dd*100, 2),
        'trades': buy_actions + sell_actions,
        'signal': ['卖出', '持有', '买入'][action],
        'q_values': [round(float(q[0][i]), 2) for i in range(3)],
    }, f, indent=2)

# ====== 8. 对比汇总 ======
print(f"\n{'='*50}")
print("📊 四模型对比")
print(f"{'='*50}")
print(f"  Ridge R²:     -0.04 (预测)")
print(f"  RF    R²:     -0.02 (预测)")
print(f"  LSTM  R²:     +0.04 (预测)")
print(f"  DQN   v1超额: {9.19:+.2f}% (决策)")
print(f"  LSTM+DQN超额: {excess*100:+.2f}% (决策)")

print(f"\n✅ 完成！")
