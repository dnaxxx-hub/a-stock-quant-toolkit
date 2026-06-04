"""
实盘模拟器 - 佣金计算、持仓管理、报告生成
"""
import json
import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

COMMISSION_RATE = 0.0003   # 万三
STAMP_TAX = 0.001         # 千一
MIN_COMMISSION = 5.0      # 最低5元


class PaperPortfolio:
    """模拟投资组合"""

    def __init__(self, initial_cash=100000):
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.positions = {}  # symbol -> {'shares': int, 'cost': float}
        self.trades = []
        self.equity_curve = [(datetime.now(), initial_cash)]

    def buy(self, symbol, price, shares, date=None):
        """买入"""
        if date is None:
            date = datetime.now()

        amount = price * shares
        commission = max(amount * COMMISSION_RATE, MIN_COMMISSION)
        total_cost = amount + commission

        if total_cost > self.cash:
            shares = int((self.cash - commission) / price)
            if shares <= 0:
                return False
            amount = price * shares
            total_cost = amount + commission

        self.cash -= total_cost

        if symbol in self.positions:
            old_shares = self.positions[symbol]['shares']
            old_cost = self.positions[symbol]['cost']
            total_shares = old_shares + shares
            avg_cost = (old_cost * old_shares + total_cost) / total_shares
            self.positions[symbol] = {'shares': total_shares, 'cost': avg_cost}
        else:
            self.positions[symbol] = {'shares': shares, 'cost': total_cost / shares}

        self.trades.append({
            'date': date.isoformat() if hasattr(date, 'isoformat') else str(date),
            'symbol': symbol, 'side': 'BUY', 'price': round(price, 2),
            'shares': shares, 'cost': round(total_cost, 2),
            'commission': round(commission, 2)
        })
        return True

    def sell(self, symbol, price, shares=None, date=None):
        """卖出"""
        if date is None:
            date = datetime.now()
        if symbol not in self.positions:
            return False

        pos = self.positions[symbol]
        sell_shares = shares if shares is not None else pos['shares']
        sell_shares = min(sell_shares, pos['shares'])

        amount = price * sell_shares
        commission = max(amount * COMMISSION_RATE, MIN_COMMISSION)
        tax = amount * STAMP_TAX
        net_proceeds = amount - commission - tax

        self.cash += net_proceeds

        pos['shares'] -= sell_shares
        if pos['shares'] <= 0:
            del self.positions[symbol]

        self.trades.append({
            'date': date.isoformat() if hasattr(date, 'isoformat') else str(date),
            'symbol': symbol, 'side': 'SELL', 'price': round(price, 2),
            'shares': sell_shares, 'proceeds': round(net_proceeds, 2),
            'commission': round(commission, 2), 'tax': round(tax, 2)
        })
        return True

    def get_market_value(self, prices):
        """获取持仓市值"""
        value = self.cash
        for symbol, pos in self.positions.items():
            price = prices.get(symbol, 0)
            value += price * pos['shares']
        return value

    def get_pnl(self, prices):
        """获取盈亏"""
        total_value = self.get_market_value(prices)
        return total_value - self.initial_cash, total_value / self.initial_cash - 1

    def generate_report(self, prices=None):
        """生成完整报告"""
        if prices is None:
            prices = {}

        total_value = self.get_market_value(prices)
        pnl, pnl_pct = self.get_pnl(prices)

        report = {
            'initial_cash': self.initial_cash,
            'cash': round(self.cash, 2),
            'market_value': round(total_value - self.cash, 2),
            'total_value': round(total_value, 2),
            'pnl': round(pnl, 2),
            'pnl_pct': round(pnl_pct * 100, 2),
            'num_trades': len(self.trades),
            'num_positions': len(self.positions),
            'positions': {s: p for s, p in self.positions.items()},
            'recent_trades': self.trades[-20:] if len(self.trades) > 20 else self.trades
        }

        return report


def simulate_strategy(df, strategy_func, initial_cash=100000, symbol='000009'):
    """基于策略信号的模拟交易"""
    portfolio = PaperPortfolio(initial_cash)
    df = df.copy()

    signals = strategy_func(df)
    if signals is None:
        return portfolio

    for i in range(1, len(df) - 1):
        date = df.index[i]
        price = df['close'].iloc[i]
        next_price = df['close'].iloc[i + 1]

        if signals[i] == 1:  # 买入信号
            if symbol not in portfolio.positions:
                shares = int(portfolio.cash * 0.95 / price)
                if shares > 0:
                    portfolio.buy(symbol, price, shares, date)
        elif signals[i] == -1:  # 卖出信号
            if symbol in portfolio.positions:
                portfolio.sell(symbol, price, None, date)

    # 收盘清仓
    last_price = df['close'].iloc[-1]
    if symbol in portfolio.positions:
        portfolio.sell(symbol, last_price, None, df.index[-1])

    return portfolio


if __name__ == '__main__':
    print('paper_trader.py - 实盘模拟器')
    print('通过 PaperPortfolio 类使用')
