"""
RL v5 — PPO 交易 Agent (Proximal Policy Optimization)
使用 rl_ppo_agent.py 的 Actor-Critic 架构 + GAE
使用 rl_data.py 的 300维状态空间（60天×5指标）
滚动夏普比奖励 + 交易成本惩罚
"""
import os, sys, warnings, json
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
import torch

from rl_ppo_agent import PPOAgent, Actor, Critic, device
from rl_data import load_data, add_indicators, make_state

print("=" * 62)
print("RL v5 — PPO 交易 Agent")
print("=" * 62)

# ====== 配置 ======
STOCK = '000009'
SEQ_LEN = 60                # 观察窗口（与 rl_data 一致）
LOOKBACK = 60               # make_state 的 lookback
EPISODE_LENGTH = 150        # 每个 episode 最大步数
EPISODE_STRIDE = 100        # 滑动窗口步长
HIDDEN = 64                 # Actor/Critic 隐层
LR = 3e-4
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_EPS = 0.2
VALUE_COEF = 0.5
ENTROPY_COEF = 0.01
MAX_GRAD_NORM = 0.5
TRAIN_EPOCHS = 10           # 每个 episode 的 PPO epoch 数
PPO_BATCH_SIZE = 64         # mini-batch 大小
TOTAL_EPISODES = 500        # 总训练 episode 数
TRANSACTION_COST = 0.0005    # 交易成本 (0.05%，从0.1%降为0.05%)
# 连续空仓惩罚参数
MAX_NO_TRADE_STEPS = 30      # 最多连续空仓步数（回退到v1值）
NO_TRADE_PENALTY = 0.002     # 空仓太久惩罚（回退到v1值）

models_dir = os.path.join(os.path.dirname(__file__), 'models')
snapshot_dir = os.path.join(os.path.dirname(__file__), 'ml_snapshot')
os.makedirs(models_dir, exist_ok=True)
os.makedirs(snapshot_dir, exist_ok=True)

print(f"  股票: {STOCK} | 设备: {device}")


# ============================
# 1. 数据下载（如果缺失）
# ============================
def ensure_data(code=STOCK):
    """检查数据是否存在，不存在则用 akshare 下载"""
    data_dir = os.path.join(os.path.dirname(__file__), 'data')
    csv_path = os.path.join(data_dir, f'{code}.csv')
    if os.path.exists(csv_path):
        print(f"  数据已存在: {csv_path}")
        return csv_path

    print(f"  📡 下载 {code} K线数据...")
    os.makedirs(data_dir, exist_ok=True)
    try:
        import akshare as ak
        df = ak.stock_zh_a_hist(symbol=code, period="daily", start_date="20200101")
        df = df.rename(columns={
            "日期": "date", "开盘": "open", "最高": "high",
            "最低": "low", "收盘": "close", "成交量": "volume"
        })
        df.to_csv(csv_path, index=False)
        print(f"  保存到 {csv_path} ({len(df)} 行)")
        return csv_path
    except ImportError:
        print("  ⚠️ akshare 未安装，尝试 via TencentStockAPI...")
        try:
            sys.path.insert(0, os.path.dirname(__file__))
            from mini_realtime import TencentStockAPI
            api = TencentStockAPI()
            klines = api.get_klines(code, 800)
            df = pd.DataFrame(klines)
            df.to_csv(csv_path, index=False)
            print(f"  保存到 {csv_path} ({len(df)} 行)")
            return csv_path
        except Exception as e:
            print(f"  ❌ 无法下载数据: {e}")
            print("  请手动创建 data/000009.csv，格式: date,open,high,low,close,volume")
            sys.exit(1)


# ============================
# 2. PPO 交易环境
# ============================
class PPOEnvironment:
    """
    PPO 交易环境 v5 改进版
    - 使用 rl_data 构建 300维状态（60天×5指标）
    - 动作: 0=卖出, 1=持有, 2=买入
    - 奖励设计:
        * 核心奖励 = 超额收益贡献（持仓期间的超额收益/初始资金）
        * 次奖励 = max(滚动夏普比, 0) * 0.3（夏普比为正才给奖）
        * 惩罚 = 交易成本0.0005 + 连续空仓>30步惩罚0.002
        * 额外奖励：超卖区(RSI<30)买入 +0.01
    - 最大 episode 长度 150 步
    """
    def __init__(self, df, seq_len=SEQ_LEN, lookback=LOOKBACK,
                 episode_len=EPISODE_LENGTH, initial_capital=100000):
        self.df = df.copy()
        self.seq_len = seq_len
        self.lookback = lookback
        self.episode_len = episode_len
        self.initial_capital = initial_capital

        # 预处理：加技术指标
        self.df = add_indicators(self.df)

        # 去掉头部带 NaN 的行
        valid_start = max(seq_len, lookback)
        self.df = self.df.iloc[valid_start:].reset_index(drop=True)

        self.hold_start_value = None          # 本次持仓开始时的总资产
        self.bh_start_price = None             # 买入持有参考起始价
        self.consecutive_no_trade = 0          # 连续无交易步数
        self.max_dd = 0.0                      # 跟踪最大回撤

        self.reset()

    def reset(self, start_idx=None):
        """重置环境到指定起始位置"""
        max_start = max(0, len(self.df) - self.episode_len)
        if start_idx is not None:
            self._step = min(start_idx, max_start)
        else:
            self._step = 0

        self.capital = self.initial_capital
        self.shares = 0          # 持仓股数
        self.holding = False     # 是否持仓
        self.trade_count = 0
        self.episode_step = 0
        self.done = False
        self.consecutive_no_trade = 0
        self.max_dd = 0.0
        self.hold_start_value = None
        self.bh_start_price = None

        # 记录收益序列用于夏普比计算
        self.returns_history = []

        state = self._get_state()
        return state

    def _get_state(self):
        """构建当前 300维 状态"""
        idx_in_df = self._step + self.lookback
        if idx_in_df >= len(self.df):
            idx_in_df = len(self.df) - 1

        s = make_state(self.df, idx_in_df, self.lookback)
        if s is None:
            s = np.zeros(300, dtype=np.float32)
        return s

    def _get_price(self):
        """当前 close 价格"""
        idx = min(self._step, len(self.df) - 1)
        return float(self.df.iloc[idx]['close'])

    def _get_rsi(self):
        """获取当前 RSI 值"""
        idx = min(self._step, len(self.df) - 1)
        rsi_val = self.df.iloc[idx].get('rsi', 50.0)
        return float(rsi_val) if not np.isnan(rsi_val) else 50.0

    def _get_rolling_sharpe(self, window=20):
        """
        滚动夏普比: 最近 window 步收益的均值/标准差 * sqrt(252)
        方向性：夏普比为正才给奖，为负不惩罚
        """
        if len(self.returns_history) < window:
            return 0.0
        recent = np.array(self.returns_history[-window:])
        if recent.std() < 1e-8:
            return 0.0
        sharpe = (recent.mean() / recent.std()) * np.sqrt(252)
        # 裁剪
        sharpe = np.clip(sharpe, -3.0, 3.0)
        # ★ 方向性：只有正夏普比给奖励，负的不惩罚
        return max(sharpe, 0.0)

    def step(self, action):
        """
        执行动作
        action: 0=卖出, 1=持有, 2=买入
        返回: (next_state, reward, done, info)

        奖励设计（v5 改进）:
        - 核心奖励 = 超额收益贡献（持仓期间的超额收益/初始资金）
        - 次奖励 = max(滚动夏普比, 0) * 0.3（夏普比为正才给）
        - 惩罚 = 交易成本0.0005 + 连续空仓>30步惩罚0.002
        - 额外奖励：超卖区(RSI<30)买入 +0.01
        """
        self.episode_step += 1

        price_now = self._get_price()
        next_idx = self._step + 1
        if next_idx >= len(self.df):
            self.done = True
            return self._get_state(), 0.0, True, {'value': self._portfolio_value(price_now)}

        price_next = float(self.df.iloc[next_idx]['close'])
        old_value = self._portfolio_value(price_now)

        reward = 0.0
        buy_signal_bonus = 0.0
        rsi_now = self._get_rsi()

        # --- 执行动作 ---
        if action == 2:   # 买入
            if not self.holding:
                # 全仓买入（保留一点现金应付滑点）
                shares = int(self.capital * 0.98 / price_now / 100) * 100
                if shares >= 100:
                    cost = shares * price_now
                    self.capital -= cost
                    self.shares = shares
                    self.holding = True
                    self.trade_count += 1
                    reward -= TRANSACTION_COST  # 交易成本惩罚
                    self.hold_start_value = self._portfolio_value(price_now)
                    self.bh_start_price = price_now
                    self.consecutive_no_trade = 0  # 重置空仓计数器

                    # ★ 超卖区买入额外奖励
                    if rsi_now < 30:
                        buy_signal_bonus = 0.01
                        reward += buy_signal_bonus
                else:
                    # 钱不够买入 → 小惩罚
                    reward -= 0.001
                    self.consecutive_no_trade += 1
            else:
                # 已持仓还买入 → 小惩罚
                reward -= 0.001
                self.consecutive_no_trade = 0

        elif action == 0:  # 卖出
            if self.holding:
                self.capital += self.shares * price_now
                self.trade_count += 1
                reward -= TRANSACTION_COST  # 交易成本惩罚
                self.shares = 0
                self.holding = False
                self.hold_start_value = None
                self.bh_start_price = None
                self.consecutive_no_trade = 0  # 平仓后重新计数
            else:
                # 空仓卖 → 无操作，算空仓一步
                reward -= 0.0005  # 小惩罚
                self.consecutive_no_trade += 1

        elif action == 1:  # 持有
            if self.holding:
                self.consecutive_no_trade = 0
            else:
                self.consecutive_no_trade += 1

        self._step = next_idx
        new_value = self._portfolio_value(price_next)

        # 记录日收益
        if old_value > 0:
            daily_ret = (new_value - old_value) / old_value
        else:
            daily_ret = 0.0
        self.returns_history.append(daily_ret)

        # --- 奖励计算（v5 改进版） ---

        # 1) 核心奖励：持仓超额收益贡献
        if self.holding and self.hold_start_value is not None and self.bh_start_price is not None:
            strategy_gain = (new_value - self.hold_start_value) / self.initial_capital
            bh_gain = (price_next - self.bh_start_price) / self.bh_start_price if self.bh_start_price > 0 else 0
            bh_contribution = bh_gain * (self.hold_start_value / self.initial_capital)
            excess_contribution = (new_value - self.hold_start_value) / self.initial_capital - bh_contribution
            core_reward = excess_contribution * 100

            # 持仓持续时间奖励已移除（v1版本最佳）
            # 保持 v1 版本的奖励设计
        else:
            core_reward = 0.0

        # 2) 次奖励：方向性夏普比（只为正）
        sharpe_reward = self._get_rolling_sharpe(20) * 0.3

        # 3) 惩罚项
        trade_penalty = 0.0
        # 交易频率惩罚（从40次改回v1的20次）
        if self.trade_count > 20:
            trade_penalty = 0.001 * (self.trade_count - 20)
        # 连续空仓太久惩罚
        idle_penalty = 0.0
        if self.consecutive_no_trade > MAX_NO_TRADE_STEPS:
            idle_penalty = NO_TRADE_PENALTY

        # 组合奖励
        reward += core_reward + sharpe_reward - trade_penalty - idle_penalty

        # 跟踪最大回撤（用于episode结束评估）
        if new_value < old_value:
            dd = (old_value - new_value) / old_value
            self.max_dd = max(self.max_dd, dd)

        # --- 终止条件 ---
        if self.episode_step >= self.episode_len or self._step >= len(self.df) - 1:
            self.done = True
            total_ret = (new_value - self.initial_capital) / self.initial_capital

            # end奖励：超额收益
            start_price = float(self.df.iloc[0]['close'])
            bh_ret = (price_next - start_price) / start_price if start_price > 0 else 0
            excess = total_ret - bh_ret
            reward += max(excess, 0) * 30  # 只奖励正超额

            # 回撤惩罚
            if self.max_dd > 0.1:  # 回撤>10%减分
                reward -= self.max_dd * 10

        next_state = self._get_state()
        return next_state, reward, self.done, {
            'value': new_value,
            'shares': self.shares,
            'price': price_now,
            'holding': self.holding,
            'trades': self.trade_count,
            'sharpe': self._get_rolling_sharpe(20),
            'total_ret': total_ret if self.done else (new_value - self.initial_capital) / self.initial_capital,
            'excess_contribution': core_reward,
            'buy_bonus': buy_signal_bonus,
            'rsi': rsi_now,
        }

    def _portfolio_value(self, price):
        """当前总资产（现金 + 持仓市值）"""
        return self.capital + self.shares * price


# ============================
# 3. Episode 生成器
# ============================
def generate_episodes(df, episode_len=EPISODE_LENGTH, stride=EPISODE_STRIDE):
    """
    从 DataFrame 生成多个 episode 的起始索引
    使用滑动窗口，stride 控制重叠度
    """
    ready_start = max(SEQ_LEN, LOOKBACK)  # 前面部分有 NaN
    total = len(df) - ready_start
    if total <= episode_len:
        return [0]

    start_indices = []
    s = 0
    while s + episode_len <= total:
        start_indices.append(s)
        s += stride
    return start_indices


# ============================
# 4. PPO 训练
# ============================
def train_ppo(stock=STOCK, episodes=None):
    """PPO 训练主函数"""
    print("\n" + "=" * 62)
    print("🏋️  PPO 训练")
    print("=" * 62)

    # 加载数据
    csv_path = ensure_data(stock)
    df = load_data(stock)
    print(f"  数据: {len(df)} 条 ({df.iloc[0]['date']} ~ {df.iloc[-1]['date']})")

    # 分割：80% 训练，20% 测试
    split = int(len(df) * 0.8)
    train_df = df.iloc[:split].reset_index(drop=True)
    test_df = df.iloc[split:].reset_index(drop=True)
    print(f"  训练: {len(train_df)} 天 | 测试: {len(test_df)} 天")

    # 生成训练 episode 起始索引
    start_indices = generate_episodes(train_df, EPISODE_LENGTH, EPISODE_STRIDE)
    print(f"  生成 {len(start_indices)} 个训练窗口")

    # 初始化 PPO Agent
    agent = PPOAgent(
        state_dim=300,
        hidden=HIDDEN,
        action_dim=3,
        lr=LR,
        gamma=GAMMA,
        gae_lambda=GAE_LAMBDA,
        clip_eps=CLIP_EPS,
        value_coef=VALUE_COEF,
        entropy_coef=ENTROPY_COEF,
        max_grad_norm=MAX_GRAD_NORM,
    )

    # --- 训练循环 ---
    all_rewards = []
    all_losses = []
    best_avg_reward = -float('inf')

    if episodes is None:
        episodes = TOTAL_EPISODES

    for ep in range(episodes):
        # 选择一个训练窗口
        idx = start_indices[ep % len(start_indices)]
        # 加一点随机抖动
        if len(start_indices) > 1:
            jitter = np.random.randint(-30, 30)
            idx = max(0, min(len(start_indices) - 1, (ep % len(start_indices)) + jitter // 10))
            idx = start_indices[idx]

        # 创建环境
        env = PPOEnvironment(train_df, episode_len=EPISODE_LENGTH)
        state = env.reset(start_idx=idx)

        # --- Rollout ---
        states, actions, log_probs, rewards, dones = [], [], [], [], []

        while not env.done:
            action, log_prob, value = agent.get_action(state)
            next_state, reward, done, info = env.step(action)

            states.append(state)
            actions.append(action)
            log_probs.append(log_prob)
            rewards.append(reward)
            dones.append(done)

            state = next_state

        total_reward = sum(rewards)
        all_rewards.append(total_reward)

        # --- PPO Update (多个 epoch) ---
        epoch_losses = []
        for _ in range(TRAIN_EPOCHS):
            loss_dict = agent.update(states, actions, log_probs, rewards, dones)
            epoch_losses.append(loss_dict)

        all_losses.append(epoch_losses[-1])

        # --- 日志 ---
        avg_reward = np.mean(all_rewards[-20:]) if len(all_rewards) >= 20 else total_reward
        if avg_reward > best_avg_reward:
            best_avg_reward = avg_reward
            agent.save(
                os.path.join(models_dir, f'ppo_actor_{stock}.pt'),
                os.path.join(models_dir, f'ppo_critic_{stock}.pt'),
            )

        if (ep + 1) % 20 == 0 or ep == 0:
            last_loss = epoch_losses[-1]
            print(f"  Ep {ep+1:4d}/{episodes} | R={total_reward:+.2f} | "
                  f"avgR={avg_reward:+.2f} | "
                  f"loss={last_loss['loss']:.4f} | "
                  f"entropy={last_loss['entropy']:.4f} | "
                  f"trades={env.trade_count} | "
                  f"终值={info['value']:.0f}", flush=True)

    # 保存最终模型
    agent.save(
        os.path.join(models_dir, f'ppo_actor_{stock}.pt'),
        os.path.join(models_dir, f'ppo_critic_{stock}.pt'),
    )
    print(f"  ✅ 模型保存到 {models_dir}/ppo_{{actor,critic}}_{stock}.pt")

    # 保存训练报告
    report = {
        'version': 'v5_ppo',
        'stock': stock,
        'config': {
            'hidden': HIDDEN, 'lr': LR, 'gamma': GAMMA,
            'gae_lambda': GAE_LAMBDA, 'clip_eps': CLIP_EPS,
            'entropy_coef': ENTROPY_COEF, 'episodes': episodes,
            'episode_len': EPISODE_LENGTH, 'seq_len': SEQ_LEN,
        },
        'final_avg_reward': round(float(np.mean(all_rewards[-50:])), 4) if len(all_rewards) >= 50 else round(float(np.mean(all_rewards)), 4),
        'best_avg_reward': round(float(best_avg_reward), 4),
    }
    with open(os.path.join(snapshot_dir, 'rl_v5_train_report.json'), 'w') as f:
        json.dump(report, f, indent=2)

    return agent, train_df, test_df


# ============================
# 5. PPO 回测
# ============================
def backtest_ppo(agent, test_df, stock=STOCK):
    """在测试集上回测 PPO Agent"""
    print("\n" + "=" * 62)
    print("📊  PPO 回测")
    print("=" * 62)

    env = PPOEnvironment(test_df, episode_len=len(test_df))
    state = env.reset(start_idx=0)

    actions_rec = []
    values_rec = []
    prices_rec = []
    sharpe_rec = []

    while not env.done:
        action, _, _ = agent.get_action(state)
        next_state, reward, done, info = env.step(action)
        state = next_state
        actions_rec.append(action)
        values_rec.append(info['value'])
        prices_rec.append(info['price'])
        sharpe_rec.append(info.get('sharpe', 0.0))

    final_value = values_rec[-1] if values_rec else env.initial_capital
    strategy_ret = (final_value - env.initial_capital) / env.initial_capital

    # 买入持有收益
    start_price = prices_rec[0] if prices_rec else 1.0
    end_price = prices_rec[-1] if prices_rec else 1.0
    bh_ret = (end_price - start_price) / start_price

    # 统计
    buy_count = sum(1 for a in actions_rec if a == 2)
    sell_count = sum(1 for a in actions_rec if a == 0)
    hold_count = len(actions_rec) - buy_count - sell_count

    # 夏普比
    values_arr = np.array(values_rec, dtype=np.float32)
    if len(values_arr) > 1:
        daily_rets = values_arr[1:] / (values_arr[:-1] + 1e-10) - 1
        sharpe_ratio = daily_rets.mean() / (daily_rets.std() + 1e-8) * np.sqrt(252)
        win_rate = (daily_rets > 0).mean()
    else:
        sharpe_ratio = 0.0
        win_rate = 0.0

    # 最大回撤
    if len(values_arr) > 0:
        cumulative_max = np.maximum.accumulate(values_arr)
        drawdowns = (values_arr - cumulative_max) / (cumulative_max + 1e-10)
        max_dd = drawdowns.min() * 100
    else:
        max_dd = 0.0

    excess = strategy_ret - bh_ret

    print(f"  {'='*50}")
    print(f"  RL v5 — PPO 回测结果")
    print(f"  {'='*50}")
    print(f"  策略收益:     {strategy_ret*100:+6.2f}%")
    print(f"  买入持有:     {bh_ret*100:+6.2f}%")
    print(f"  超额收益:     {excess*100:+6.2f}%")
    print(f"  终值:         {final_value:.0f} (起步{env.initial_capital})")
    print(f"  夏普比:       {sharpe_ratio:+.3f}")
    print(f"  最大回撤:     {max_dd:.2f}%")
    print(f"  步胜率:       {win_rate:.1%}")
    print(f"  交易次数:     买入{buy_count} 持有{hold_count} 卖出{sell_count}")
    print(f"  平均夏普比:   {np.mean(sharpe_rec):+.3f}")

    # 保存回测结果
    result = {
        'version': 'v5_ppo',
        'stock': stock,
        'strategy_ret': float(round(strategy_ret * 100, 2)),
        'buy_hold_ret': float(round(bh_ret * 100, 2)),
        'excess_ret': float(round(excess * 100, 2)),
        'sharpe_ratio': float(round(sharpe_ratio, 3)),
        'max_drawdown': float(round(max_dd, 2)),
        'win_rate': float(round(win_rate, 3)),
        'trades': {'buy': int(buy_count), 'hold': int(hold_count), 'sell': int(sell_count)},
        'final_value': float(round(final_value, 2)),
    }
    with open(os.path.join(snapshot_dir, 'rl_v5_backtest_report.json'), 'w') as f:
        json.dump(result, f, indent=2)

    return result


# ============================
# 6. 版本对比
# ============================
def compare_rl_versions(stock=STOCK):
    """对比各 RL 版本和买入持有"""
    print("\n" + "=" * 62)
    print("📊  版本对比")
    print("=" * 62)

    versions = {}

    # 尝试加载 v5 结果
    try:
        with open(os.path.join(snapshot_dir, 'rl_v5_backtest_report.json')) as f:
            v5 = json.load(f)
            versions['PPO v5'] = {
                '收益%': v5['strategy_ret'],
                '夏普比': v5['sharpe_ratio'],
                '最大回撤%': v5['max_drawdown'],
            }
    except FileNotFoundError:
        pass

    # 尝试加载 v4 结果
    try:
        with open(os.path.join(snapshot_dir, 'rl_v4_report.json')) as f:
            v4 = json.load(f)
            versions['TD(λ)+DQN v4'] = {
                '收益%': v4['strategy_ret'],
                '夏普比': 0.0,  # v4 没有夏普比
                '最大回撤%': v4['max_drawdown'],
            }
    except FileNotFoundError:
        pass

    # 买入持有（从数据计算）
    try:
        df = load_data(stock)
        split = int(len(df) * 0.8)
        test_df = df.iloc[split:].reset_index(drop=True)
        bh_ret = (test_df['close'].iloc[-1] - test_df['close'].iloc[0]) / test_df['close'].iloc[0] * 100
        versions['买入持有'] = {'收益%': round(bh_ret, 2), '夏普比': '-', '最大回撤%': '-'}
    except:
        pass

    if not versions:
        print("  没有可对比的数据。请先执行训练+回测。")
        return

    print(f"  {'版本':<20} {'收益%':>8} {'夏普比':>8} {'最大回撤%':>10}")
    print(f"  {'-'*50}")
    for name, metrics in versions.items():
        ret = f"{metrics['收益%']:+.2f}"
        sharpe = f"{metrics['夏普比']:+.3f}" if isinstance(metrics['夏普比'], float) else metrics['夏普比']
        dd = f"{metrics['最大回撤%']:+.2f}" if isinstance(metrics['最大回撤%'], float) else metrics['最大回撤%']
        print(f"  {name:<20} {ret:>8} {sharpe:>8} {dd:>10}")

    # 跟买入持有对比
    bh_ret = [v['收益%'] for k, v in versions.items() if k == '买入持有']
    if bh_ret:
        for name, metrics in versions.items():
            if name != '买入持有' and isinstance(metrics['收益%'], (int, float)):
                vs_bh = metrics['收益%'] - bh_ret[0]
                print(f"  {name:<20}  vs 买入持有: {vs_bh:+.2f}%")


# ============================
# 7. 今日信号
# ============================
def today_signal(agent, stock=STOCK):
    """用最新数据生成交易信号"""
    print("\n" + "=" * 62)
    print("🔮  今日信号")
    print("=" * 62)

    df = load_data(stock)
    if len(df) < SEQ_LEN + 10:
        print(f"  ❌ 数据不足：{len(df)} 行，需要至少 {SEQ_LEN + 10}")
        return

    env = PPOEnvironment(df, episode_len=min(EPISODE_LENGTH, len(df) - SEQ_LEN))
    env._step = max(0, len(env.df) - 1 - 5)  # 用最新数据
    env.lookback = LOOKBACK
    state = env._get_state()

    action, log_prob, value = agent.get_action(state)

    action_names = ['卖出🔴', '持有⚪', '买入🟢']
    price = env._get_price()

    print(f"  {stock} @ {price:.2f}")
    print(f"  信号: {action_names[action]}")
    print(f"  Value (Critic): {value:+.4f}")
    print(f"  Log prob: {log_prob:.4f}")


# ============================
# 8. 主入口
# ============================
if __name__ == '__main__':
    print(f"\n🔧 启动 PPO 训练管线 @ {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # 训练
    agent, train_df, test_df = train_ppo(STOCK, episodes=TOTAL_EPISODES)

    # 回测
    backtest_ppo(agent, test_df, STOCK)

    # 对比
    compare_rl_versions(STOCK)

    # 今日信号
    today_signal(agent, STOCK)

    print("\n" + "=" * 62)
    print("✅ RL v5 PPO 管线完成！")
    print("=" * 62)
