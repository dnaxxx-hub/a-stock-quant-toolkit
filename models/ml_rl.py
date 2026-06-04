#!/usr/bin/env python3
"""
强化学习 — ML-19
===================
1. MDP (马尔可夫决策过程)
2. Q-learning (表格法)
3. Policy Gradient (REINFORCE)
4. 简单环境验证
"""

import numpy as np
import time
import random

np.random.seed(42)
random.seed(42)


# ══════════════════════════════════════════════
# 1. 环境: 格点世界
# ══════════════════════════════════════════════

class GridWorld:
    """4×4 格点世界

    状态: 0~15 (4×4网格)
    动作: 0=上, 1=下, 2=左, 3=右
    目标: 到达右下角(状态15)
    墙壁: 无
    奖励: 达目标+10, 每步-0.1
    """

    def __init__(self, size=4):
        self.size = size
        self.n_states = size * size
        self.n_actions = 4
        self.state = 0
        self.goal = size * size - 1

    def reset(self):
        self.state = 0
        return self.state

    def step(self, action):
        """执行动作, 返回 (next_state, reward, done)"""
        r, c = divmod(self.state, self.size)

        if action == 0:  # 上
            r = max(0, r - 1)
        elif action == 1:  # 下
            r = min(self.size - 1, r + 1)
        elif action == 2:  # 左
            c = max(0, c - 1)
        elif action == 3:  # 右
            c = min(self.size - 1, c + 1)

        next_state = r * self.size + c

        if next_state == self.goal:
            reward = 10.0
            done = True
        else:
            reward = -0.1
            done = False

        self.state = next_state
        return next_state, reward, done


# ══════════════════════════════════════════════
# 2. Q-learning (表格法)
# ══════════════════════════════════════════════

class QLearning:
    """Q-learning

    Q(s,a) ← Q(s,a) + α[r + γ·max_a' Q(s',a') - Q(s,a)]

    ε-贪心: 以ε概率随机探索, 1-ε概率选择最优
    """

    def __init__(self, n_states, n_actions, lr=0.1, gamma=0.9, epsilon=0.2):
        self.Q = np.zeros((n_states, n_actions))
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.n_actions = n_actions

    def act(self, state, explore=True):
        """选择动作 (ε-贪心)"""
        if explore and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        return np.argmax(self.Q[state])

    def update(self, s, a, r, s_next, done):
        """Q-learning更新"""
        if done:
            target = r
        else:
            target = r + self.gamma * np.max(self.Q[s_next])

        self.Q[s, a] += self.lr * (target - self.Q[s, a])

    def get_policy(self):
        """提取最优策略"""
        return np.argmax(self.Q, axis=1)

    def get_value_function(self):
        """提取值函数 V(s) = max_a Q(s,a)"""
        return np.max(self.Q, axis=1)


# ══════════════════════════════════════════════
# 3. Policy Gradient (REINFORCE)
# ══════════════════════════════════════════════

class PolicyGradient:
    """REINFORCE 算法

    π(a|s) = softmax(s·W + b) — 策略网络

    更新: ∇J ≈ G_t · ∇log π(a_t|s_t)
    G_t = 折扣回报 ∑γ^k · r_{t+k}

    不做完整蒙特卡洛, 用eligibility trace近似
    """

    def __init__(self, n_states, n_actions, lr=0.01, gamma=0.9):
        self.n_actions = n_actions
        self.gamma = gamma

        # 策略参数: 状态特征→动作概率
        # 使用one-hot状态编码
        self.W = np.random.randn(n_states, n_actions) * 0.1
        self.b = np.zeros(n_actions)
        self.lr = lr

        # 轨迹存储
        self.states = []
        self.actions = []
        self.rewards = []

    def _softmax(self, x):
        e = np.exp(x - np.max(x))
        return e / np.sum(e)

    def act(self, state, explore=True):
        """根据策略采样动作"""
        logits = self.W[state] + self.b
        probs = self._softmax(logits)

        if explore:
            action = np.random.choice(self.n_actions, p=probs)
        else:
            action = np.argmax(probs)
        return action

    def store_transition(self, s, a, r):
        """存储轨迹"""
        self.states.append(s)
        self.actions.append(a)
        self.rewards.append(r)

    def learn(self):
        """REINFORCE: 用完整轨迹更新"""
        if len(self.rewards) == 0:
            return

        # 计算折扣回报 G_t
        G = np.zeros(len(self.rewards))
        running_sum = 0
        for t in reversed(range(len(self.rewards))):
            running_sum = self.rewards[t] + self.gamma * running_sum
            G[t] = running_sum

        # 标准化 (降方差, 不改变梯度方向)
        G = (G - np.mean(G)) / (np.std(G) + 1e-8)

        # 策略梯度更新
        for t in range(len(self.states)):
            s = self.states[t]
            a = self.actions[t]

            logits = self.W[s] + self.b
            probs = self._softmax(logits)

            # ∇log π(a|s) = 1_{a} - π
            grad_log = -probs
            grad_log[a] += 1

            self.W[s] += self.lr * G[t] * grad_log
            self.b += self.lr * G[t] * grad_log

        # 清空轨迹
        self.states = []
        self.actions = []
        self.rewards = []

    def get_policy(self):
        return np.argmax(self.W + self.b, axis=1)


# ══════════════════════════════════════════════
# 4. 测试
# ══════════════════════════════════════════════

def print_policy(policy, size=4):
    """打印策略箭头"""
    arrows = ['↑', '↓', '←', '→', '★']
    for r in range(size):
        line = "  "
        for c in range(size):
            s = r * size + c
            if s == size * size - 1:
                line += " ★ "
            else:
                line += f" {arrows[policy[s]]} "
        print(line)


def test_q_learning():
    print("\n── 1. Q-learning (表格法) ──")
    np.random.seed(42)

    env = GridWorld(4)
    agent = QLearning(env.n_states, env.n_actions, lr=0.1, gamma=0.9, epsilon=0.3)

    n_episodes = 500
    rewards = []
    steps_to_goal = []

    for ep in range(n_episodes):
        s = env.reset()
        total_reward = 0
        steps = 0
        done = False

        while not done:
            a = agent.act(s)
            s_next, r, done = env.step(a)
            agent.update(s, a, r, s_next, done)
            s = s_next
            total_reward += r
            steps += 1

        rewards.append(total_reward)
        steps_to_goal.append(steps)

    print(f"  训练: {n_episodes} episodes")
    avg_reward = np.mean(rewards[-50:])
    avg_steps = np.mean(steps_to_goal[-50:])
    print(f"  最后50轮平均奖励: {avg_reward:.2f}")
    print(f"  最后50轮平均步数: {avg_steps:.1f}")
    print(f"  最优路径: {env.size*2 - 2}步" if env.size == 4 else "")

    print("\n  学习到的策略 (箭头=动作方向):")
    policy = agent.get_policy()
    print_policy(policy)

    # 最优路径测试
    print("\n  最优路径执行 (从状态0到15):")
    s = env.reset()
    path = [s]
    done = False
    while not done and len(path) < 20:
        a = agent.act(s, explore=False)
        s, _, done = env.step(a)
        path.append(s)
    print(f"  路径: {path}")
    print(f"  步数: {len(path) - 1}")


def test_policy_gradient():
    print("\n── 2. Policy Gradient (REINFORCE) ──")
    np.random.seed(42)

    env = GridWorld(4)
    agent = PolicyGradient(env.n_states, env.n_actions, lr=0.01, gamma=0.9)

    n_episodes = 200
    rewards = []

    for ep in range(n_episodes):
        s = env.reset()
        total_reward = 0
        done = False

        while not done:
            a = agent.act(s)
            s_next, r, done = env.step(a)
            agent.store_transition(s, a, r)
            s = s_next
            total_reward += r

        agent.learn()
        rewards.append(total_reward)

    print(f"  训练: {n_episodes} episodes")
    avg_reward = np.mean(rewards[-50:])
    print(f"  最后50轮平均奖励: {avg_reward:.2f}")

    print("\n  学习到的策略 (REINFORCE):")
    policy = agent.get_policy()
    print_policy(policy)


def test_compare():
    """对比Q-learning vs Policy Gradient"""
    print("\n── 3. 算法对比 ──")
    np.random.seed(42)

    env = GridWorld(4)

    # Q-learning
    ql = QLearning(env.n_states, env.n_actions, lr=0.1, gamma=0.9, epsilon=0.3)
    ql_rewards = []
    for ep in range(500):
        s = env.reset()
        done = False
        while not done:
            a = ql.act(s)
            s_next, r, done = env.step(a)
            ql.update(s, a, r, s_next, done)
            s = s_next
        # 测试
        s = env.reset()
        done = False
        test_reward = 0
        while not done:
            a = ql.act(s, explore=False)
            s, r, done = env.step(a)
            test_reward += r
        ql_rewards.append(test_reward)

    # Policy Gradient
    pg = PolicyGradient(env.n_states, env.n_actions, lr=0.01, gamma=0.9)
    pg_rewards = []
    for ep in range(200):
        s = env.reset()
        done = False
        while not done:
            a = pg.act(s)
            s_next, r, done = env.step(a)
            pg.store_transition(s, a, r)
            s = s_next
        pg.learn()
        # 测试
        s = env.reset()
        done = False
        test_reward = 0
        while not done:
            a = pg.act(s, explore=False)
            s, r, done = env.step(a)
            test_reward += r
        pg_rewards.append(test_reward)

    print(f"  Q-learning: 最后50轮平均奖励={np.mean(ql_rewards[-50:]):.2f}")
    print(f"  REINFORCE:  最后50轮平均奖励={np.mean(pg_rewards[-50:]):.2f}")


def main():
    print("=" * 60)
    print("  ML-19: 强化学习")
    print("  Q-learning / REINFORCE / GridWorld")
    print("=" * 60)

    test_q_learning()
    test_policy_gradient()
    test_compare()

    print("\n" + "=" * 60)
    print("  ML-19 完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
