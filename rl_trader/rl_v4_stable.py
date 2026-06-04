"""
RL v4 稳定版 — 修复：鼓励交易 + 类型修复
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
print("RL v4.1 — 强交易型LSTM DQN")
print("=" * 62)

STOCK = '000009'
KLINE_DAYS = 800
SEQ_LEN = 20
HIDDEN = 128
LR = 0.0005
GAMMA = 0.95
EPSILON_START = 0.8
EPSILON_END = 0.05
EPSILON_DECAY = 0.995
BATCH_SIZE = 64
MEMORY_SIZE = 30000
TARGET_UPDATE = 5
EPISODES = 500  # 通宵跑
CHECKPOINT_EVERY = 25  # 更频繁checkpoint，防止训练中途崩溃丢失进度
PRINT_INTERVAL = 10   # 更细粒度打印进度
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"  {STOCK} | LR={LR} | ε={EPSILON_START}→{EPSILON_END} | 设备: {device}", flush=True)

# ====== 数据 ======
print("\n📡 拉取K线...", flush=True)
from mini_realtime import TencentStockAPI
api = TencentStockAPI()
klines = api.get_klines(STOCK, KLINE_DAYS)
df = pd.DataFrame(klines)
print(f"  {STOCK}: {len(df)}条", flush=True)
split = int(len(df) * 0.8)
train_df = df.iloc[:split].reset_index(drop=True)
test_df = df.iloc[split:].reset_index(drop=True)
print(f"  训练: {len(train_df)}天 | 测试: {len(test_df)}天", flush=True)

# ====== 环境（强交易模式） ======
class TradingEnv:
    def __init__(self, df, seq_len=SEQ_LEN, capital=100000):
        self.df = df; self.seq_len = seq_len; self.initial_capital = capital
        self.reset()
    def reset(self):
        max_start = max(self.seq_len, len(self.df) - 500)
        self.step_i = self.seq_len + random.randint(0, max_start - self.seq_len)
        self.cash = self.initial_capital; self.shares = 0
        self.val = self.cash; self.trades = 0; self.ep_steps = 0; self.done = False
        return self._state()
    def _state(self):
        c = self.df['close'].values.astype(np.float32); o = self.df['open'].values.astype(np.float32)
        h = self.df['high'].values.astype(np.float32); l = self.df['low'].values.astype(np.float32)
        v = self.df['volume'].values.astype(np.float32); s = self.step_i - self.seq_len
        if s < 0: s = 0
        arr = np.column_stack([o[s:self.step_i], h[s:self.step_i], l[s:self.step_i], c[s:self.step_i], v[s:self.step_i]])
        pad = self.seq_len - len(arr)
        if pad > 0:
            ref = arr[0] if len(arr) > 0 else np.array([c[s-1],h[s-1],l[s-1],c[s-1],v[s-1]])
            arr = np.vstack([np.tile(ref, (pad,1)), arr])
        base = float(arr[-1,3]) or 1
        arr[:,:4] /= base
        vol_base = float(np.mean(v[max(0,self.step_i-self.seq_len):self.step_i])) or 1
        arr[:,4] /= vol_base
        return arr.astype(np.float32), np.array([float(self.shares > 0), self.cash / max(self.initial_capital,1)], dtype=np.float32)
    def step(self, a):
        if self.step_i >= len(self.df) - 1:
            self.done = True; s,m = self._state(); return (s,m), 0.0, self.done, {}
        cp = float(self.df.iloc[self.step_i]['close']); self.ep_steps += 1; old = self.val
        r = 0.0
        if a == 2 and self.shares == 0 and self.cash > cp * 100:
            self.shares = int(self.cash * 0.95 / cp / 100) * 100
            self.cash -= self.shares * cp; self.trades += 1
        elif a == 0 and self.shares > 0:
            self.cash += self.shares * cp; self.shares = 0; self.trades += 1
        elif (a == 2 and self.shares > 0) or (a == 0 and self.shares == 0):
            r -= 0.005
        self.val = self.cash + self.shares * cp
        r += (self.val - old) / self.initial_capital * 100
        if self.trades > 15: r -= 0.02 * (self.trades - 15)
        self.step_i += 1
        if self.ep_steps >= 150 or self.step_i >= len(self.df) - 2:
            self.done = True
            bh = (float(self.df.iloc[self.step_i]['close']) - float(self.df.iloc[self.step_i - self.ep_steps]['close']))
            bh = bh / max(float(self.df.iloc[self.step_i - self.ep_steps]['close']), 0.01)
            sr = (self.val - self.initial_capital) / self.initial_capital
            r += (sr - bh) * 30  # 超额权重放大
        s,m = self._state(); return (s,m), r, self.done, {'v': float(self.val), 'n': self.shares}

# ====== 网络 ======
class LSTMQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(5, HIDDEN, batch_first=True)
        self.fc = nn.Sequential(nn.Linear(HIDDEN+2, 64), nn.ReLU(), nn.Linear(64, 3))
    def forward(self, s, m):
        o,_ = self.lstm(s); return self.fc(torch.cat([o[:,-1,:], m], 1))

# ====== 训练 ======
agent_policy = LSTMQ().to(device)
agent_target = LSTMQ().to(device)
agent_target.load_state_dict(agent_policy.state_dict())
agent_target.eval()
opt = optim.Adam(agent_policy.parameters(), lr=LR)
mem = deque(maxlen=MEMORY_SIZE)
eps = EPSILON_START
best_avg = -1e9
rlog = []
buys, sells = 0, 0

print("\n🏋️ 训练...", flush=True)
for ep in range(EPISODES):
    try:
        start = random.randint(0, max(0, len(train_df)-500))
        env = TradingEnv(train_df.iloc[start:start+500].reset_index(drop=True))
        s = env.reset()
        tr = 0
        while not env.done:
            seq, meta = s
            # 形状保护
            seq_arr = np.asarray(seq, dtype=np.float32)
            meta_arr = np.asarray(meta, dtype=np.float32)
            if seq_arr.ndim == 1:
                seq_arr = seq_arr.reshape(1, -1)
            if meta_arr.ndim == 0:
                meta_arr = np.array([meta_arr, 0.0], dtype=np.float32)
            if meta_arr.ndim == 1 and len(meta_arr) == 1:
                meta_arr = np.array([meta_arr[0], 0.0], dtype=np.float32)

            if random.random() < eps:
                a = random.randint(0,2)
            else:
                with torch.no_grad():
                    sq = torch.FloatTensor(seq_arr).unsqueeze(0).to(device)
                    mt = torch.FloatTensor(meta_arr).unsqueeze(0).to(device)
                    a = agent_policy(sq, mt).argmax().item()
            s2, r, done, info = env.step(a)
            s2_seq, s2_meta = s2
            mem.append(((seq_arr, meta_arr), a, r, (s2_seq, s2_meta), done))
            s = s2; tr += r
            if a == 2: buys += 1
            elif a == 0: sells += 1

        eps = max(EPSILON_END, eps * EPSILON_DECAY)
    except Exception as e:
        print(f"  ❌ Ep {ep+1} 执行出错: {e}", flush=True)
        import traceback
        traceback.print_exc()
        torch.save(agent_policy.state_dict(), 'models/rl_v4_crash_snapshot.pth')
        print(f"  💾 已保存崩溃快照", flush=True)
        # 继续下一ep，不中断训练
        continue

    # Replay — 带try/except保护
    if len(mem) >= BATCH_SIZE:
        try:
            batch = random.sample(mem, BATCH_SIZE)
            ss, aa, rr, s2s, dd = zip(*batch)

            # ====== 维度断言 ======
            seqs_np = np.array([x[0] for x in ss])
            metas_np = np.array([x[1] for x in ss])
            seqs2_np = np.array([x[0] for x in s2s])
            metas2_np = np.array([x[1] for x in s2s])

            assert seqs_np.shape == (BATCH_SIZE, SEQ_LEN, 5), f"seqs shape {seqs_np.shape} != ({BATCH_SIZE},{SEQ_LEN},5)"
            assert metas_np.shape == (BATCH_SIZE, 2), f"metas shape {metas_np.shape} != ({BATCH_SIZE},2)"
            assert seqs2_np.shape == (BATCH_SIZE, SEQ_LEN, 5), f"seqs2 shape {seqs2_np.shape} != ({BATCH_SIZE},{SEQ_LEN},5)"
            assert metas2_np.shape == (BATCH_SIZE, 2), f"metas2 shape {metas2_np.shape} != ({BATCH_SIZE},2)"

            seqs = torch.FloatTensor(seqs_np).to(device)
            metas = torch.FloatTensor(metas_np).to(device)
            seqs2 = torch.FloatTensor(seqs2_np).to(device)
            metas2 = torch.FloatTensor(metas2_np).to(device)
            acts = torch.LongTensor(np.array(aa)).unsqueeze(1).to(device)
            rws = torch.FloatTensor(np.array(rr)).unsqueeze(1).to(device)
            dns = torch.FloatTensor(np.array(dd, dtype=np.float32)).unsqueeze(1).to(device)
            with torch.no_grad():
                nacts = agent_policy(seqs2, metas2).argmax(1, keepdim=True)
                nq = agent_target(seqs2, metas2).gather(1, nacts)
                tq = rws + GAMMA * nq * (1 - dns)
            cq = agent_policy(seqs, metas).gather(1, acts)
            loss = nn.MSELoss()(cq, tq)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(agent_policy.parameters(), 5.0)
            opt.step()
        except Exception as e:
            print(f"  ❌ Ep {ep+1} 回放训练出错: {e}", flush=True)
            print(f"      seqs shape: {seqs_np.shape if 'seqs_np' in dir() else 'N/A'}", flush=True)
            print(f"      metas shape: {metas_np.shape if 'metas_np' in dir() else 'N/A'}", flush=True)
            print(f"      batch size: {len(batch)}", flush=True)
            # 保存当前模型作为崩溃前快照
            torch.save(agent_policy.state_dict(), 'models/rl_v4_crash_snapshot.pth')
            print(f"  💾 已保存崩溃快照到 models/rl_v4_crash_snapshot.pth", flush=True)

    if (ep+1) % TARGET_UPDATE == 0:
        agent_target.load_state_dict(agent_policy.state_dict())

    rlog.append(tr)
    avg = np.mean(rlog[-10:])
    if avg > best_avg:
        best_avg = avg
        torch.save(agent_policy.state_dict(), 'models/rl_v4_best.pth')
    if (ep+1) % CHECKPOINT_EVERY == 0:
        torch.save(agent_policy.state_dict(), f'models/rl_v4_cp_{ep+1}.pth')
        torch.save(agent_policy.state_dict(), 'models/rl_v4_daily.pth')

    if (ep+1) % PRINT_INTERVAL == 0 or ep == 0:
        print(f"  Ep {ep+1:4d}/{EPISODES} | R={tr:+.0f} | ε={eps:.3f} | 终值={env.val:.0f} | 交易={env.trades} | mem={len(mem)}", flush=True)

# ====== 测试（带保护） ======
print("\n📊 回测...", flush=True)
try:
    agent_policy.load_state_dict(torch.load('models/rl_v4_best.pth', weights_only=True))
except:
    try:
        agent_policy.load_state_dict(torch.load('models/rl_v4_daily.pth', weights_only=True))
    except:
        print("  ⚠️ 无可用模型，跳过后测", flush=True)
        agent_policy = None

if agent_policy is not None:
    agent_policy.eval()
    env = TradingEnv(test_df)
    s = env.reset()
    vals = []
    acts_log = []
    while not env.done:
        seq, meta = s
        with torch.no_grad():
            sq = torch.FloatTensor(seq).unsqueeze(0).to(device)
            mt = torch.FloatTensor(meta).unsqueeze(0).to(device)
            a = agent_policy(sq, mt).argmax().item()
        s2, _, done, info = env.step(a)
        s = s2
        vals.append(info['v'])
        acts_log.append(a)
fv = env.val
bh_s = float(test_df.iloc[env.step_i - min(len(acts_log), env.ep_steps)]['close'])
bh_e = float(test_df.iloc[len(test_df)-1]['close'])
# 更准确的BH
env_bh = TradingEnv(test_df)
env_bh.step_i = env.step_i - len(acts_log) - env.ep_steps
bh_c = float(test_df.iloc[env_bh.step_i]['close'])
bh_e2 = float(test_df.iloc[min(len(test_df)-1, env_bh.step_i + len(acts_log))]['close'])
bh_ret = (bh_e2 - bh_c) / max(bh_c, 0.01)
sr = (fv - 100000) / 100000
vals_np = np.array(vals, dtype=float)
dd = ((vals_np / np.maximum.accumulate(vals_np) - 1).min() * 100) if len(vals) > 0 else 0.0
wr = ((vals_np[1:] / (vals_np[:-1] + 1e-10) - 1) > 0).mean() * 100 if len(vals) > 1 else 0.0
ex = (sr - bh_ret) * 100
t_buy = acts_log.count(2)
t_sell = acts_log.count(0)
t_hold = acts_log.count(1)

print(f"\n  {'='*50}")
print(f"  RL v4.1 — 强交易型 结果")
print(f"  {'='*50}")
print(f"  策略收益:   {sr*100:+.2f}%")
print(f"  买入持有:   {bh_ret*100:+.2f}%")
print(f"  超额收益:   {ex:+.2f}%")
print(f"  步胜率:     {wr:.1f}%")
print(f"  最大回撤:   {dd:.1f}%")
print(f"  动作: 买入{t_buy} 持有{t_hold} 卖出{t_sell}")

print(f"\n  {'='*50}")
print(f"  📊 版本对比")
print(f"  {'='*50}")
print(f"  DQN v1         | +9.19%  | 回撤 24%")
print(f"  LSTM+DQN v2    | +18.22% | 回撤 12.4%")
print(f"  TD(λ) v3 (Q表) | +36.22% | 回撤 4.0%")
print(f"  v4.1 强交易型  | {ex:+.2f}% | 回撤 {dd:.1f}%")

# 信号
print(f"\n🔮 今日信号...", flush=True)
try:
    full = pd.concat([train_df, test_df]).reset_index(drop=True)
    env = TradingEnv(full)
    env.step_i = len(full) - SEQ_LEN - 1
    seq, meta = env._state()
    with torch.no_grad():
        sq = torch.FloatTensor(seq).unsqueeze(0).to(device)
        mt = torch.FloatTensor(meta).unsqueeze(0).to(device)
        q = agent_policy(sq, mt)
        a = q.argmax().item()
    nm = ['卖出🔴','持有⚪','买入🟢']
    pr = float(full.iloc[env.step_i]['close'])
    print(f"  {STOCK} @ {pr:.2f} → {nm[a]}")
    print(f"  Q: 卖出={q[0][0]:.2f} 持有={q[0][1]:.2f} 买入={q[0][2]:.2f}")
except Exception as e:
    print(f"  ⚠️ 信号生成跳过: {e}", flush=True)
    a = 1; q = [[0,0,0]]; pr = 0

os.makedirs('models', exist_ok=True); os.makedirs('ml_snapshot', exist_ok=True)
torch.save(agent_policy.state_dict(), 'models/rl_v4_daily.pth')
with open('ml_snapshot/rl_v4_report.json', 'w') as f:
    json.dump({
        'version': 'v41_aggressive_dqn', 'stock': STOCK,
        'strategy_ret': round(float(sr*100),2), 'buy_hold_ret': round(float(bh_ret*100),2),
        'excess_ret': round(float(ex),2), 'win_rate': round(float(wr),1),
        'max_drawdown': round(float(dd),1), 'trades_buy': t_buy, 'trades_sell': t_sell,
        'signal': ['卖出','持有','买入'][a],
        'q': [round(float(q[0][i]),2) for i in range(3)]
    }, f, indent=2)
print(f"\n✅ RL v4.1 完成！")
