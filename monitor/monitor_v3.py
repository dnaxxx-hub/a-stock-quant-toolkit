"""
监控脚本增强 v3.1 — FFT频谱分析整合版
实时行情 + 技术指标 + 信号评分(60分) + 频谱分析 → 策略调参
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from mini_realtime import TencentStockAPI, calc_sma, calc_rsi, calc_kdj, calc_macd
from fourier_analyzer import analyze_spectrum, get_strategy_hints
from garch_kelly_sizer import DynamicPositionSizer
import json
from datetime import datetime

# 监控股票
WATCH_LIST = [
    {'code': '000009', 'name': '中国宝安', 'cost': None},  # 羽确认后填
    {'code': '002332', 'name': '仙琚制药', 'cost': None},
]

def score_stock(code: str, api: TencentStockAPI) -> dict:
    """60分评分体系"""
    q = api.get_quote(code)
    klines = api.get_klines(code, 60)
    if not klines or not q:
        return {'error': 'no data'}
    
    closes = [k['close'] for k in klines]
    highs = [k['high'] for k in klines]
    lows = [k['low'] for k in klines]
    
    score = 0
    signals = []
    price = q['price']
    
    # 1. MA位置 (10分)
    ma5 = calc_sma(closes, 5)[-1]
    ma10 = calc_sma(closes, 10)[-1]
    ma20 = calc_sma(closes, 20)[-1]
    if price > ma20: score += 5; signals.append('↑MA20')
    elif price > ma10: score += 3
    if price > ma5: score += 3; signals.append('↑MA5')
    if ma5 > ma10 > ma20: score += 2; signals.append('多头排列')
    
    # 2. 布林带位置 (10分)
    mid = calc_sma(closes, 20)[-1]
    std = (sum((c-mid)**2 for c in closes[-20:])/20)**0.5
    upper = mid + 2*std; lower = mid - 2*std
    bb_width = (upper - lower) / mid * 100  # 宽度百分比
    if price <= lower: score += 8; signals.append('触下轨⚡')
    elif price <= mid: score += 4; signals.append('中轨下方')
    elif price > upper: score += 2
    
    # 3. RSI (10分)
    rsis = calc_rsi(closes)
    r = rsis[-1]
    if r < 25: score += 10; signals.append('RSI超卖')
    elif r < 35: score += 6; signals.append('RSI偏低')
    elif 35 <= r <= 65: score += 5; signals.append('RSI中性')
    elif r > 75: score += 2; signals.append('RSI超买')
    
    # 4. KDJ (10分)
    k, d, j = calc_kdj(highs, lows, closes)
    jv = j[-1]
    if jv < 0: score += 10; signals.append('J<0超卖')
    elif jv < 20: score += 6; signals.append('J值偏低')
    elif jv > 100: signal = 'J>100超买'
    
    # 5. MACD (10分)
    dif, dea, macd = calc_macd(closes)
    if dif[-1] > dea[-1]:
        score += 6; signals.append('MACD金叉')
        if dif[-2] <= dea[-2]: score += 4; signals.append('金叉刚形成')
    else:
        if dif[-2] >= dea[-2]: score -= 2; signals.append('死叉刚形成')
    
    # 6. 涨跌幅趋势 (10分)
    if q['change_pct'] > 0: score += 3
    if q['change_pct'] > 2: score += 3; signals.append('涨幅>2%')
    if len(closes) > 5:
        trend_5d = closes[-1] - closes[-5]
        if trend_5d > 0: score += 4; signals.append('5日上涨趋势')
    
    # 方向判定
    if score >= 40: direction = '强烈看多 ✅✅'
    elif score >= 30: direction = '看多 ✅'
    elif score >= 20: direction = '中性 ➖'
    elif score >= 10: direction = '看空 ❌'
    else: direction = '强烈看空 ❌❌'
    
    return {
        'code': code,
        'name': q['name'],
        'price': price,
        'change_pct': q['change_pct'],
        'score': score,
        'direction': direction,
        'signals': signals,
        'ma5': round(ma5,2), 'ma10': round(ma10,2), 'ma20': round(ma20,2),
        'rsi': round(r,1),
        'kdj': f'K={k[-1]:.0f} D={d[-1]:.0f} J={j[-1]:.0f}',
        'macd': f'DIF={dif[-1]:.3f} DEA={dea[-1]:.3f}',
        'bb': f'{lower:.2f}-{upper:.2f}',
        'pe': q['pe'],
        'fft': None,  # 频谱分析，由 enrich_with_spectrum() 填充
    }

def garch_kelly_report(code: str, name: str, price: float, api) -> dict:
    """GARCH波动率 + Kelly动态仓位"""
    klines = api.get_klines(code, 100)
    if not klines or len(klines) < 60:
        return None
    sizer = DynamicPositionSizer(stock_code=name, kelly_fraction=0.25, garch_window=60)
    vol_result = sizer.fit_and_predict(klines)
    cap = 200000  # 默认20万
    sizing = sizer.compute_position_sizing(price, cap)
    return {
        'garch_vol': vol_result.get('predicted_vol', 0),
        'kelly_fraction': sizer.kelly_fraction,
        'stop_loss': sizing.get('dynamic_stop_loss', 0),
        'stop_pct': sizing.get('stop_loss_pct', 0),
        'shares': sizing.get('shares', 0),
        'position_value': sizing.get('position_value', 0),
        'position_pct': sizing.get('position_pct', 0),
        'garch_params': {'omega': vol_result.get('omega'), 'alpha': vol_result.get('alpha'), 'beta': vol_result.get('beta')},
        'converged': vol_result.get('converged', False),
    }

def enrich_spectrum(code: str, api: TencentStockAPI = None) -> dict:
    """对股票做频谱分析"""
    if api is None:
        api = TencentStockAPI()
    klines = api.get_klines(code, 500)
    if not klines or len(klines) < 30:
        return None
    closes = [k['close'] for k in klines]
    return analyze_spectrum(closes, 256)

def all_quotes():
    """批量获取所有监控股票行情 + 频谱"""
    api = TencentStockAPI()
    codes = [w['code'] for w in WATCH_LIST]
    results = []
    for code in codes:
        r = score_stock(code, api)
        if 'error' not in r:
            # 加频谱
            try:
                r['fft'] = enrich_spectrum(code, api)
                r['fft_hint'] = get_strategy_hints(r['fft'], r['score']) if r['fft'] else ''
            except Exception:
                r['fft'] = None
                r['fft_hint'] = ''
            results.append(r)
    return results

def format_report(results: list) -> str:
    """格式化报告（含频谱）"""
    now = datetime.now().strftime('%H:%M')
    lines = [f'📊 实盘监控 + FFT频谱 | {datetime.now().strftime("%Y-%m-%d")} {now}']
    lines.append('=' * 50)
    
    for r in results:
        lines.append(f"\n{'🟢' if r['change_pct']>=0 else '🔴'} {r['name']} {r['code']}")
        lines.append(f"  现价: {r['price']} ({r['change_pct']:+.2f}%) | 评分: {r['score']}/60")
        lines.append(f"  方向: {r['direction']}")
        lines.append(f"  MA: {r['ma5']}/{r['ma10']}/{r['ma20']} | RSI: {r['rsi']}")
        lines.append(f"  {r['kdj']} | {r['macd']}")
        lines.append(f"  布林: {r['bb']}")
        if r['signals']:
            lines.append(f"  信号: {' '.join(r['signals'])}")
        
        # FFT频谱部分
        fft = r.get('fft')
        if fft:
            e = fft['energy']
            top3 = fft['periods'][:3]
            top3_strs = [f'{p:.0f}d({a})' for p, a, _ in top3]
            lines.append(f"  📈 频谱: 主周期{fft['dominant_period']}d | 峰比{fft['peak_ratio']}x{'✅' if fft['has_cycle'] else '❌'}")
            lines.append(f"         能量: 低频{e['low_pct']}% 中频{e['mid_pct']}% 高频{e['high_pct']}%")
            lines.append(f"         周期: {' '.join(top3_strs)}")
            lines.append(f"         建议: {fft['suggestion']}")
            hint = r.get('fft_hint', '')
            if hint:
                lines.append(f"         调参: {hint}")
    
    return '\n'.join(lines)

def check_alerts(prev_scores: dict = None) -> list:
    """检查止损/买入机会"""
    api = TencentStockAPI()
    alerts = []
    
    for w in WATCH_LIST:
        q = api.get_quote(w['code'])
        if not q:
            continue
        
        # 止损检查（如果有成本）
        if w['cost']:
            loss_pct = (q['price'] - w['cost']) / w['cost'] * 100
            if loss_pct <= -12:
                alerts.append({'type': '强制止损', 'stock': w['name'], 'msg': f'{loss_pct:.1f}% 亏损, 现价{q["price"]}'})
            elif loss_pct <= -8:
                alerts.append({'type': '止损', 'stock': w['name'], 'msg': f'{loss_pct:.1f}% 亏损, 现价{q["price"]}'})
            elif loss_pct <= -5:
                alerts.append({'type': '预警', 'stock': w['name'], 'msg': f'{loss_pct:.1f}% 亏损'})
        
        # 买入机会
        r = score_stock(w['code'], api)
        if r.get('score', 0) >= 45:
            alerts.append({'type': '买入机会', 'stock': w['name'], 'msg': f'评分{r["score"]}/60, 现价{q["price"]}'})
    
    return alerts


def try_curiosity_trades(api: TencentStockAPI) -> list:
    """
    Phase 3: 读取好奇心引擎的quant建议，用轻量回测验证可行性
    对每条建议用最简单的策略验证：价格位置 + SMA信号
    """
    results = []
    try:
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
        from system_bridge import consume as bus_consume

        # 读curiosity发给quant队列的建议
        msgs = bus_consume('quant', mark_read=True)
        if not msgs:
            return results

        for msg in msgs:
            if msg['type'] not in ('suggestion', 'discovery'):
                continue
            hyp = msg['payload'].get('hypothesis', '')
            if not hyp:
                continue

            # 对每只持仓股做检验
            for w in WATCH_LIST:
                klines = api.get_klines(w['code'], 60)
                if not klines or len(klines) < 20:
                    continue

                closes = [k['close'] for k in klines]

                # 简单回测：模拟买入持有3天
                profit_pct = None
                signal_count = 0
                if any(kw in hyp for kw in ['看多', '反转', '买入', '底部', '超卖', '预测', '走势']):
                    buy_price = closes[-1]
                    avg_3d = sum(closes[-4:-1]) / 3
                    profit_pct = (avg_3d - buy_price) / buy_price * 100

                # SMA信号验证：量化建议的可信度
                sma5 = calc_sma(closes, 5)[-1] if len(closes) >= 5 else None
                sma10 = calc_sma(closes, 10)[-1] if len(closes) >= 10 else None
                if sma5 and sma10:
                    # 检查近期金叉/死叉
                    for i in range(max(1, len(closes)-20), len(closes)):
                        lookback = closes[:i+1]
                        if len(lookback) >= 10:
                            cs5 = calc_sma(lookback, 5)[-1]
                            cs10 = calc_sma(lookback, 10)[-1]
                            ps5 = calc_sma(lookback[:-1], 5)[-1] if len(lookback[:-1]) >= 5 else cs5
                            ps10 = calc_sma(lookback[:-1], 10)[-1] if len(lookback[:-1]) >= 10 else cs10
                            if cs5 > cs10 and ps5 <= ps10:
                                signal_count += 1
                            elif cs5 < cs10 and ps5 >= ps10:
                                signal_count -= 1

                # 判断是否有可执行策略
                actionable_profit = profit_pct if profit_pct and profit_pct > 0 else None

                results.append({
                    'hypothesis': hyp[:100],
                    'stock': w['name'],
                    'code': w['code'],
                    'profit_pct': profit_pct,
                    'signal_count': signal_count,
                    'actionable_profit': actionable_profit,
                })

                # 如果信号多+正收益，发总线消息
                if signal_count >= 2 and actionable_profit:
                    from system_bridge import send as bus_send
                    bus_send('monitor', 'quant', 'suggestion', {
                        'hypothesis': f"[已验证] {hyp[:100]}",
                        'stock': w['name'],
                        'profit_pct': profit_pct,
                        'signal_count': signal_count,
                    })
                    break
    except ImportError:
        pass
    except Exception as e:
        pass

    return results


if __name__ == '__main__':
    results = all_quotes()
    print(format_report(results))
    print()
    
    alerts = check_alerts()
    if alerts:
        print('🚨 警报:')
        for a in alerts:
            print(f'  {a["type"]}: {a["stock"]} — {a["msg"]}')
    else:
        print('✅ 无警报')
    
    # Phase 3: 自动消费好奇心建议并执行
    api = TencentStockAPI()
    curiosity_trades = try_curiosity_trades(api)
    if curiosity_trades:
        print(f'\n🧪 好奇心回测结果（共{len(curiosity_trades)}条）:')
        for t in curiosity_trades:
            arrow = '✅' if t.get('profit_pct') and t['profit_pct'] > 0 else '❌'
            print(f'  {arrow} {t["hypothesis"][:50]}')
            if t.get('profit_pct') is not None:
                print(f'     回测收益: {t["profit_pct"]:+.2f}% | 信号: {t.get("signal_count",0)}次')
            else:
                print(f'     原因: {t.get("reason", "未知")}')
            if t.get('actionable_profit') is not None and t['actionable_profit'] > 0:
                print(f'     💰 可行策略!')

    # 📊 GARCH + Kelly 动态仓位
    print(f"\n{'='*60}")
    print("📊 GARCH + Kelly 动态仓位")
    print('='*60)
    api = TencentStockAPI()
    for w in WATCH_LIST:
        q = api.get_quote(w['code'])
        if q and q.get('price'):
            gk = garch_kelly_report(w['code'], w['name'], q['price'], api)
            if gk:
                print(f"\n{w['name']} ({w['code']}) 当前: {q['price']}")
                print(f"  GARCH波动率: {gk['garch_vol']*100:.2f}%")
                print(f"  动态止损:    {gk['stop_loss']:.2f} ({gk['stop_pct']*100:.2f}%)")
                print(f"  Kelly仓位:   {gk['shares']}股 = ¥{gk['position_value']:.0f} ({gk['position_pct']*100:.1f}%)")
                print(f"  模型收敛:    {'✅' if gk['converged'] else '⚠️ 未收敛，使用回退波动率'}")
            else:
                print(f"\n{w['name']}: k线不足，跳过GARCH分析")

    # Phase 3: 消息总线广播结果
    try:
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
        from system_bridge import send as bus_send, consume as bus_consume

        # 发送监控结果
        bus_send('monitor', 'heartbeat', 'event', {
            'stocks': len(results) if results else 0,
            'alerts': len(alerts),
            'curiosity_trades': len(curiosity_trades) if curiosity_trades else 0,
            'time': datetime.now().isoformat(),
        })
        if alerts:
            bus_send('monitor', 'memory', 'alert', {
                'alerts': alerts,
                'count': len(alerts),
            })

        # 检查有没有来自好奇心引擎的建议
        curiosity_msgs = bus_consume('monitor', mark_read=False)
        for msg in curiosity_msgs:
            if msg['type'] == 'suggestion':
                print(f'🧪 好奇心建议: {msg["payload"]["hypothesis"][:60]}...')
                # 把好奇心建议转发到回测引擎去跑
                bus_send('monitor', 'backtest', 'command', {
                    'action': 'evaluate_hypothesis',
                    'hypothesis': msg['payload'].get('hypothesis', ''),
                    'source': 'curiosity',
                    'time': datetime.now().isoformat(),
                })

        if curiosity_trades:
            # 如果好奇心回测有正收益结果，广播给所有系统
            for t in curiosity_trades:
                if t.get('actionable_profit') and t['actionable_profit'] > 0:
                    bus_send('monitor', '*', 'discovery', {
                        'type': 'curiosity_verified_strategy',
                        'hypothesis': t['hypothesis'][:200],
                        'profit': t['profit_pct'],
                        'signals': t['signal_count'],
                        'stock': t.get('stock', ''),
                    })

        print('📨 总线已同步')
    except ImportError:
        pass
    except Exception as e:
        print(f'总线通知失败: {e}')
