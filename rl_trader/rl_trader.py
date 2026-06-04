"""
RL实战 — DQN交易Agent
用强化学习做买卖决策（不预测，直接决策）
依赖：mini_realtime.py（数据源）+ backtest_v3.py（回测逻辑）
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
print("RL实战 — DQN交易Agent")
print("=" * 60)

# ====== 配置 ======
STOCK = '000009'
KLINE_DAYS = 800
SEQ_LEN = 10
HIDDEN = 128
LR = 0.0005
GAMMA = 0.95
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY = 0.998
BATCH_SIZE = 64
MEMORY_SIZE = 50000
TARGET_UPDATE = 10
EPISODES = 80
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"设备: {device}")

# ====== 1. 环境 ======
class TradingEnv:
    """交易环境 (单股票, 单仓位)"""
    
    def __init__(self, df, seq_len=SEQ_LEN, initial_capital=100000):
        self.df = df
        self.seq_len = seq_len
        self.initial_capital = initial_capital
        self.reset()
        
    def reset(self):
        # 随机选择一个起始点
        max_start = max(0, len(self.df) - self.seq_len - 300)
        self.current_step = self.seq_len + random.randint(0, max(self.seq_len, max_start - self.seq_len))
        self.capital = self.initial_capital
        self.shares = 0
        self.total_value = self.capital
        
        actions_taken = []
        for step in range(self.current_step, self.current_step + self.seq_len):
            actions_taken.append(self._get_position_at_step(step))
        self.actions_taken = deque(actions_taken, maxlen=self.seq_len)
        
        self.done = False
        self.episode_steps = 0
        self.trades = 0
        return self._get_state()
    
    def _get_position_at_step(self, step):
        """获取某一步的持仓状态（作为action编码）"""
        # 简化为历史action的记忆
        return 0  # 0=空仓, 1=持仓
    
    def _get_state(self):
        """状态: 最近seq_len天的OHLCV归一化 + 持仓 + 资金比"""
        step = self.current_step
        closes = self.df['close'].values.astype(np.float32)
        opens = self.df['open'].values.astype(np.float32)
        highs = self.df['high'].values.astype(np.float32)
        lows = self.df['low'].values.astype(np.float32)
        volumes = self.df['volume'].values.astype(np.float32)
        
        if step < self.seq_len:
            step = self.seq_len
        idx = slice(step - self.seq_len, step)
        safe_start = max(0, step - self.seq_len)
        idx = slice(safe_start, max(safe_start, step))
        if idx.stop - idx.start < self.seq_len:
            # padding
            pad_len = self.seq_len - (idx.stop - idx.start)
            pad_o = np.ones(pad_len) * opens[safe_start]
            window = np.column_stack([
                np.concatenate([pad_o, opens[idx]]),
                np.concatenate([np.ones(pad_len)*highs[safe_start], highs[idx]]),
                np.concatenate([np.ones(pad_len)*lows[safe_start], lows[idx]]),
                np.concatenate([np.ones(pad_len)*closes[safe_start], closes[idx]]),
                np.concatenate([np.ones(pad_len)*volumes[safe_start], volumes[idx]]),
            ])
        else:
            window = np.column_stack([opens[idx], highs[idx], lows[idx], closes[idx], volumes[idx]])
        norm = window[-1, 3] if window[-1, 3] > 0 else 1
        window[:, :4] /= norm
        vol_mean = np.mean(volumes[max(0,step-self.seq_len*2):step]) + 1e-10
        window[:, 4] /= vol_mean
        
        # 展平 + 持仓信息
        flat = window.flatten()
        pos = 1.0 if self.shares > 0 else 0.0
        cash_ratio = self.capital / max(self.initial_capital, 1)
        
        return np.concatenate([flat, [pos, cash_ratio]])
    
    def step(self, action):
        """
        动作: 0=卖出, 1=持有, 2=买入
        返回: state, reward, done, info
        """
        step = self.current_step
        if step >= len(self.df) - 1:
            self.done = True
            return self._get_state(), 0, self.done, {}
        
        current_price = float(self.df.iloc[step]['close'])
        next_price = float(self.df.iloc[step + 1]['close'])
        self.episode_steps += 1
        
        reward = 0
        old_value = self.total_value
        
        # 买入
        if action == 2 and self.shares == 0 and self.capital > current_price * 100:
            self.shares = int(self.capital * 0.95 / current_price / 100) * 100  # 95%仓位
            self.capital -= self.shares * current_price
            self.trades += 1
            reward = -0.001  # 小惩罚（手续费模拟）
            
        # 卖出
        elif action == 0 and self.shares > 0:
            self.capital += self.shares * current_price
            self.shares = 0
            self.trades += 1
            reward = -0.001
            
        # 持有
        elif action == 1:
            pass
            
        # 无效动作惩罚（已持仓时买入/已空仓时卖出）
        elif (action == 2 and self.shares > 0) or (action == 0 and self.shares == 0):
            reward = -0.005
        
        # 计算价值变化
        self.total_value = self.capital + self.shares * current_price
        
        # 核心奖励：市值变化（归一化后）
        reward += (self.total_value - old_value) / self.initial_capital * 100
        
        # 过度交易惩罚
        if self.trades > 10:
            reward -= 0.01 * (self.trades - 10)
        
        # 前进
        self.current_step += 1
        self.actions_taken.append(action)
        
        # 检查是否结束
        max_steps = 150
        if self.episode_steps >= max_steps or self.current_step >= len(self.df) - 2:
            self.done = True
            # 最终奖励：相对收益
            buy_hold_ret = (self.df.iloc[self.current_step]['close'] - 
                          self.df.iloc[self.current_step - self.episode_steps]['close']) / \
                          self.df.iloc[self.current_step - self.episode_steps]['close']
            strategy_ret = (self.total_value - self.initial_capital) / self.initial_capital
            reward += (strategy_ret - buy_hold_ret) * 20  # 超额收益奖励
        
        return self._get_state(), reward, self.done, {
            'value': self.total_value,
            'shares': self.shares,
            'price': current_price,
            'ret': reward
        }

# ====== 2. DQN网络 ======
class DQN(nn.Module):
    def __init__(self, state_dim, action_dim=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, action_dim),
        )
    
    def forward(self, x):
        return self.net(x)

# ====== 3. 经验回放 ======
class ReplayBuffer:
    def __init__(self, capacity=MEMORY_SIZE):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)
        return (
            torch.FloatTensor(np.array(state)),
            torch.LongTensor(np.array(action)).unsqueeze(1),
            torch.FloatTensor(np.array(reward)).unsqueeze(1),
            torch.FloatTensor(np.array(next_state)),
            torch.FloatTensor(np.array(done, dtype=np.float32)).unsqueeze(1),
        )
    
    def __len__(self):
        return len(self.buffer)

# ====== 4. 拉数据 ======
print("\n📡 拉取K线数据...")
from mini_realtime import TencentStockAPI
api = TencentStockAPI()
klines = api.get_klines(STOCK, KLINE_DAYS)
df = pd.DataFrame(klines)
print(f"  ✅ {STOCK}: {len(df)}条 ({df.iloc[0]['date']} ~ {df.iloc[-1]['date']})")

# 拆分训练/测试
split_idx = int(len(df) * 0.8)
train_df = df.iloc[:split_idx].reset_index(drop=True)
test_df = df.iloc[split_idx:].reset_index(drop=True)
print(f"  训练集: {len(train_df)}天 | 测试集: {len(test_df)}天")

# ====== 5. 训练 ======
print("\n🏋️ 训练DQN...")

state_dim = SEQ_LEN * 5 + 2  # OHLCV * 10天 + 持仓 + 资金比
policy_net = DQN(state_dim).to(device)
target_net = DQN(state_dim).to(device)
target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

optimizer = optim.Adam(policy_net.parameters(), lr=LR)
memory = ReplayBuffer()
epsilon = EPSILON_START

episode_rewards = []
best_avg_reward = -float('inf')

for episode in range(EPISODES):
    # 每个episode用不同的训练数据子集
    start = random.randint(0, max(0, len(train_df) - 500))
    sub_df = train_df.iloc[start:start+500].reset_index(drop=True)
    env = TradingEnv(sub_df, SEQ_LEN)
    state = env.reset()
    total_reward = 0
    
    while not env.done:
        # ε-贪心
        if random.random() < epsilon:
            action = random.randint(0, 2)
        else:
            with torch.no_grad():
                q_values = policy_net(torch.FloatTensor(state).unsqueeze(0).to(device))
                action = q_values.argmax().item()
        
        next_state, reward, done, info = env.step(action)
        memory.push(state, action, reward, next_state, done)
        state = next_state
        total_reward += reward
        
        # 训练
        if len(memory) >= BATCH_SIZE:
            states, actions, rewards, next_states, dones = memory.sample(BATCH_SIZE)
            states, actions, rewards, next_states, dones = \
                [x.to(device) for x in (states, actions, rewards, next_states, dones)]
            
            current_q = policy_net(states).gather(1, actions)
            with torch.no_grad():
                next_q = target_net(next_states).max(1, keepdim=True)[0]
                target_q = rewards + GAMMA * next_q * (1 - dones)
            
            loss = nn.MSELoss()(current_q, target_q)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 1.0)
            optimizer.step()
    
    # 衰减epsilon（奖励差时加速衰减，逼它不再随机）
    decay = EPSILON_DECAY
    if total_reward < -5:
        decay = 0.97
    epsilon = max(EPSILON_END, epsilon * decay)
    episode_rewards.append(total_reward)
    
    # 更新target网络
    if (episode + 1) % TARGET_UPDATE == 0:
        target_net.load_state_dict(policy_net.state_dict())
    
    # 记录最佳
    if len(episode_rewards) >= 10:
        avg_reward = np.mean(episode_rewards[-10:])
        if avg_reward > best_avg_reward:
            best_avg_reward = avg_reward
            torch.save(policy_net.state_dict(), 'models/dqn_best.pth')
    
    if (episode + 1) % 10 == 0 or episode == 0:
        print(f"  Episode {episode+1:3d}/{EPISODES} | 奖励: {total_reward:+.2f} | ε: {epsilon:.3f} | 交易: {env.trades} | 终值: {env.total_value:.0f}")

# 加载最佳
policy_net.load_state_dict(torch.load('models/dqn_best.pth'))

# ====== 6. 回测测试集 ======
print("\n📊 回测测试集...")

test_env = TradingEnv(test_df, SEQ_LEN)
state = test_env.reset()

actions_record = []
values_record = []
prices_record = []
buy_hold_start = test_env.df.iloc[test_env.current_step]['close']

while not test_env.done:
    with torch.no_grad():
        q_values = policy_net(torch.FloatTensor(state).unsqueeze(0).to(device))
        action = q_values.argmax().item()
    
    state, _, done, info = test_env.step(action)
    actions_record.append(action)
    values_record.append(info['value'])
    prices_record.append(info['price'])

# 计算收益
final_value = test_env.total_value
buy_hold_end = test_env.df.iloc[test_env.current_step - 1]['close']
buy_hold_ret = (buy_hold_end - buy_hold_start) / buy_hold_start
strategy_ret = (final_value - test_env.initial_capital) / test_env.initial_capital

# 胜率
buy_actions = sum(1 for a in actions_record if a == 2)
sell_actions = sum(1 for a in actions_record if a == 0)
hold_actions = sum(1 for a in actions_record if a == 1)

# 画出净值曲线（控制台）
print(f"\n  策略收益: {strategy_ret*100:+.2f}%")
print(f"  买入持有: {buy_hold_ret*100:+.2f}%")
print(f"  超额收益: {(strategy_ret - buy_hold_ret)*100:+.2f}%")
print(f"  最终资产: {final_value:.0f} (起步{test_env.initial_capital})")
print(f"\n  动作分布: 买入{buy_actions} 持有{hold_actions} 卖出{sell_actions}")
print(f"  交易次数: {buy_actions + sell_actions}")

# 逐段收益分析
values = np.array(values_record)
ret_segments = values[1:] / values[:-1] - 1
win_rate = (ret_segments > 0).mean()
print(f"  步胜率: {win_rate:.1%}")
print(f"  最大回撤: {(values / np.maximum.accumulate(values) - 1).min()*100:.1f}%")

# ====== 7. 与现有模型对比 ======
print(f"\n{'='*50}")
print("📊 模型对比")
print(f"{'='*50}")
print(f"  Ridge R²:    -0.04 (日报)")
print(f"  RF    R²:    -0.02")
print(f"  LSTM  R²:    +0.04")
print(f"  DQN   超额:  {(strategy_ret - buy_hold_ret)*100:+.2f}%")

# ====== 8. 今日信号 ======
print(f"\n🔮 实时信号 ({STOCK})...")
# 用最新数据做个快速评估
recent_df = pd.concat([train_df, test_df]).reset_index(drop=True)
env = TradingEnv(recent_df, SEQ_LEN)
env.current_step = len(recent_df) - SEQ_LEN - 1
state = env._get_state()

with torch.no_grad():
    q = policy_net(torch.FloatTensor(state).unsqueeze(0).to(device))
    action = q.argmax().item()

action_names = ['卖出🔴', '持有⚪', '买入🟢']
price = float(recent_df.iloc[env.current_step]['close'])
print(f"  {STOCK} @ {price:.2f} → {action_names[action]}")
print(f"  Q值: 卖出={q[0][0]:.2f} 持有={q[0][1]:.2f} 买入={q[0][2]:.2f}")

# 保存模型
torch.save(policy_net.state_dict(), 'models/dqn_daily.pth')
with open('ml_snapshot/rl_report.json', 'w') as f:
    json.dump({
        'stock': STOCK,
        'strategy_ret': round(strategy_ret*100, 2),
        'buy_hold_ret': round(buy_hold_ret*100, 2),
        'excess_ret': round((strategy_ret - buy_hold_ret)*100, 2),
        'win_rate': round(win_rate, 3),
        'max_drawdown': round((values/np.maximum.accumulate(values)-1).min()*100, 2),
        'trades': buy_actions + sell_actions,
        'signal': ['卖出','持有','买入'][action],
        'q_values': [round(float(q[0][i]), 2) for i in range(3)],
    }, f, indent=2)

print(f"\n✅ DQN训练完成！")
