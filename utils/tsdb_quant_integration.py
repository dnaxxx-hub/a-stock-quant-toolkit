"""
tsdb_quant_integration.py — PyTsdb 量化行情数据库集成

将实时行情数据自动持久化到时序数据库。
供 monitor_v3.py 和策略引擎使用。

用法:
    from tsdb_quant_integration import QuantTsdb
    db = QuantTsdb()
    db.record_tick("000009", 9.45, 1234567)  # 记录一个tick
    history = db.get_price_history("000009", hours=24)  # 获取24小时价格
"""

import os
import time
import sys
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

# 确保能找到 py_tsdb
_code_dir = os.path.join(os.path.dirname(__file__), "code")
if os.path.isdir(_code_dir) and _code_dir not in sys.path:
    sys.path.insert(0, _code_dir)

from py_tsdb import PyTsdb, DataPoint, Aggregation


class QuantTsdb:
    """量化时序数据库封装
    
    默认路径: tsdb_data/quant/ （在 workspace 根目录）
    指标命名: {code}.price / {code}.volume / {code}.score
    """

    def __init__(self, db_dir: str = None):
        if db_dir is None:
            # 默认存到 workspace 下的 tsdb_data
            db_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "tsdb_data", "quant"
            )
        self.db = PyTsdb(db_dir)
        self._cache = {}  # code → last_price (去重)

    # ── 写入 ────────────────────────────────────────────────────────

    def record_tick(self, code: str, price: float,
                    volume: Optional[int] = None,
                    timestamp: Optional[int] = None):
        """记录一个tick行情
        
        Args:
            code: 股票代码 (如 "000009")
            price: 当前价格
            volume: 成交量（可选）
            timestamp: 毫秒时间戳（默认当前时间）
        """
        ts = timestamp or int(time.time() * 1000)
        # 去重：同一毫秒不重复记录
        key = f"{code}.price"
        if self._cache.get(key) == (ts, price):
            return
        self._cache[key] = (ts, price)

        self.db.insert(ts, f"{code}.price", price)
        if volume is not None:
            self.db.insert(ts, f"{code}.volume", float(volume))

    def record_minute_bar(self, code: str, ohlcv: dict,
                          timestamp: Optional[int] = None):
        """记录分钟K线
        
        ohlcv: {"open": float, "high": float, "low": float, "close": float, "volume": int}
        """
        ts = timestamp or int(time.time() * 1000)
        for key in ("open", "high", "low", "close"):
            self.db.insert(ts, f"{code}.{key}", ohlcv[key])
        if "volume" in ohlcv:
            self.db.insert(ts, f"{code}.volume", float(ohlcv["volume"]))

    def record_score(self, code: str, score: float,
                     timestamp: Optional[int] = None):
        """记录评分"""
        ts = timestamp or int(time.time() * 1000)
        self.db.insert(ts, f"{code}.score", score)

    # ── 读取 ────────────────────────────────────────────────────────

    def get_price_history(self, code: str,
                          hours: float = 24) -> Tuple[List[int], List[float]]:
        """获取价格历史
        
        Returns:
            (timestamps, prices)
        """
        now = int(time.time() * 1000)
        start = now - int(hours * 3600 * 1000)
        points = self.db.query(f"{code}.price", start, now)
        if not points:
            return [], []
        ts = [p.timestamp for p in points]
        vals = [p.value for p in points]
        return ts, vals

    def get_score_history(self, code: str,
                          hours: float = 24) -> Tuple[List[int], List[float]]:
        """获取评分历史"""
        now = int(time.time() * 1000)
        start = now - int(hours * 3600 * 1000)
        points = self.db.query(f"{code}.score", start, now)
        if not points:
            return [], []
        return [p.timestamp for p in points], [p.value for p in points]

    def get_latest_price(self, code: str) -> Optional[float]:
        """获取最新价格"""
        latest = self.db.latest(f"{code}.price")
        return latest.value if latest else None

    def get_latest_score(self, code: str) -> Optional[float]:
        """获取最新评分"""
        latest = self.db.latest(f"{code}.score")
        return latest.value if latest else None

    def list_stocks(self) -> List[str]:
        """列出所有有数据的股票代码"""
        metrics = self.db.metrics()
        codes = set()
        for m in metrics:
            code = m.split(".")[0]
            codes.add(code)
        return sorted(codes)

    # ── 计算 ────────────────────────────────────────────────────────

    def sma(self, code: str, period: int = 20,
            hours: float = 48) -> Optional[float]:
        """计算SMA"""
        _, prices = self.get_price_history(code, hours)
        if len(prices) < period:
            return None
        return sum(prices[-period:]) / period

    def latest_change(self, code: str) -> Optional[float]:
        """计算最新涨跌幅（百分比）"""
        _, prices = self.get_price_history(code, hours=2)
        if len(prices) < 2:
            return None
        return (prices[-1] - prices[0]) / prices[0] * 100

    def ohlc_last_minute(self, code: str) -> dict:
        """获取最近1分钟的OHLC"""
        _, prices = self.get_price_history(code, hours=1)
        if not prices:
            return {"open": 0, "high": 0, "low": 0, "close": 0}
        return {
            "open": prices[0],
            "high": max(prices),
            "low": min(prices),
            "close": prices[-1],
        }

    # ── 维护 ────────────────────────────────────────────────────────

    def stats(self) -> dict:
        return self.db.stats()

    def close(self):
        self.db.close()


# ─── 桥接：自动记录 monitor_v3 的报价 ────────────────────────────

_live_db = None


def get_live_db() -> QuantTsdb:
    """获取全局实时数据库单例"""
    global _live_db
    if _live_db is None:
        _live_db = QuantTsdb()
    return _live_db


def record_quote_from_api(api_result: dict):
    """从行情API结果自动记录"""
    db = get_live_db()
    for code, data in api_result.items():
        if isinstance(data, dict):
            db.record_tick(code, data.get("price", 0),
                           volume=data.get("volume"))


# ─── 测试 ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    db = QuantTsdb()

    # 模拟写入
    now = int(time.time() * 1000)
    for i in range(200):
        ts = now - (200 - i) * 30000  # 每30秒一个点
        price = 9.50 + 0.05 * ((i % 40) - 20) / 10
        db.record_tick("000009", price, timestamp=ts)

    ts = now - (100) * 30000
    db.record_score("000009", 42.5, timestamp=ts)
    db.record_score("000009", 45.0, timestamp=now - 50000)
    db.record_score("000009", 48.0, timestamp=now)

    print(f"Stats: {db.stats()}")
    print(f"Stocks: {db.list_stocks()}")
    print(f"Latest price 000009: {db.get_latest_price('000009')}")
    print(f"Latest score 000009: {db.get_latest_score('000009')}")
    print(f"Latest change: {db.latest_change('000009'):.2f}%")
    print(f"SMA(20): {db.sma('000009', 20):.4f}")

    ts, prices = db.get_price_history("000009", hours=2)
    print(f"Price history: {len(prices)} points in 2h "
          f"[{prices[0]:.2f}..{prices[-1]:.2f}]")

    ohlc = db.ohlc_last_minute("000009")
    print(f"OHLC last min: {ohlc}")

    db.close()
    print("Done!")
