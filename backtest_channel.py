#!/usr/bin/env python3
"""
軌道線訊號回測（walk-forward，不偷看未來）

對每檔股票的每個歷史交易日 t：
  1. 只用 t 當天（含）以前最近 WINDOW 根K棒跑 analyze_channel（跟 bot 線上完全同一套邏輯）
  2. 記錄訊號、採用哪條通道、操作計畫（停損/目標/風報比）
  3. 往後看：5/10/20 日報酬；進場訊號另外模擬「隔日開盤進場 → 先碰停損或目標 → 最多持有 20 日」

資料來源：predict_v2 的還原股價快取 .cache_live/TaiwanStockPriceAdj/*.parquet（不打 API）

用法：
    python backtest_channel.py                       # 全部股票，每 2 天取樣一次
    python backtest_channel.py --stocks 300 --step 3
    python backtest_channel.py --out data/backtest   # 原始紀錄存成 CSV，方便自己用 Excel 分析

輸出的「方向報酬」：多方訊號 = 原始報酬，空方訊號 = 原始報酬取負號
（數字越大代表訊號方向越對）。基準線 = 所有樣本日的平均報酬，訊號要明顯優於
基準線才算有用。
"""

import argparse
import glob
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from channel_engine import analyze_channel, ENTRY_SIGNALS, SHORT_ENTRY_SIGNALS  # noqa: E402

warnings.filterwarnings('ignore')

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.cache_live', 'TaiwanStockPriceAdj')
WINDOW = 120          # 線上抓 180 個日曆天 ≈ 120 根K
HORIZONS = (5, 10, 20)
MAX_HOLD = 20

# 方向：+1 看多、-1 看空、0 不帶方向（停利/觀望類）
SIGNAL_DIRECTION = {
    'buy': 1, 'buy_mid': 1, 'neutral_up': 1,
    'short': -1, 'short_mid': -1, 'short_strong': -1, 'neutral_down': -1,
    'breakdown': -1, 'exhaustion': -1, 'watch_exhaustion': -1,
    'breakout_up': 1, 'reverse_exhaustion': 1, 'watch_reverse_exhaustion': 1,
    'watch_buy_weak': 1, 'sell_trend': -1,
    'sell': -1, 'sell_strong': -1, 'watch_sell': -1, 'watch_breakdown': -1, 'watch_reversal_down': -1,
    'cover': 1, 'watch_cover': 1, 'watch_breakout': 1, 'watch_reversal_up': 1,
}


def load_prices(path: str) -> pd.DataFrame:
    d = pd.read_parquet(path)
    d = d.rename(columns={'date': 'Date', 'open': 'Open', 'max': 'High', 'min': 'Low',
                          'close': 'Close', 'Trading_Volume': 'Volume'})
    d['Date'] = pd.to_datetime(d['Date'])
    d = d.set_index('Date').sort_index()
    d = d[['Open', 'High', 'Low', 'Close', 'Volume']].astype(float)
    return d[(d['Open'] > 0) & (d['Volume'] > 0)]


def simulate_trade(df: pd.DataFrame, t: int, side: str, stop: float, target: float):
    """隔日開盤進場，之後每根K先檢查停損（保守假設同一根K兩者都碰到時先停損）"""
    n = len(df)
    if t + 1 >= n:
        return None
    entry = df['Open'].iloc[t + 1]
    if entry <= 0:
        return None
    # 開盤就已經跳過停損/目標
    if side == 'long':
        if entry <= stop:
            return {'outcome': 'gap_stop', 'ret': 0.0, 'bars': 0, 'entry': entry}
        if entry >= target:
            return {'outcome': 'gap_target', 'ret': 0.0, 'bars': 0, 'entry': entry}
    else:
        if entry >= stop:
            return {'outcome': 'gap_stop', 'ret': 0.0, 'bars': 0, 'entry': entry}
        if entry <= target:
            return {'outcome': 'gap_target', 'ret': 0.0, 'bars': 0, 'entry': entry}

    sign = 1 if side == 'long' else -1
    last = min(n - 1, t + MAX_HOLD)
    for j in range(t + 1, last + 1):
        o, h, l = df['Open'].iloc[j], df['High'].iloc[j], df['Low'].iloc[j]
        if side == 'long':
            if l <= stop:
                px = min(o, stop) if j > t + 1 else stop
                return {'outcome': 'stop', 'ret': sign * (px / entry - 1), 'bars': j - t, 'entry': entry}
            if h >= target:
                px = max(o, target) if j > t + 1 else target
                return {'outcome': 'target', 'ret': sign * (px / entry - 1), 'bars': j - t, 'entry': entry}
        else:
            if h >= stop:
                px = max(o, stop) if j > t + 1 else stop
                return {'outcome': 'stop', 'ret': sign * (px / entry - 1), 'bars': j - t, 'entry': entry}
            if l <= target:
                px = min(o, target) if j > t + 1 else target
                return {'outcome': 'target', 'ret': sign * (px / entry - 1), 'bars': j - t, 'entry': entry}
    px = df['Close'].iloc[last]
    return {'outcome': 'timeout', 'ret': sign * (px / entry - 1), 'bars': last - t, 'entry': entry}


def backtest_stock(args):
    path, step, stop_frac = args
    if stop_frac is not None:
        import channel_engine
        channel_engine.STOP_FRAC = stop_frac
    sid = os.path.basename(path)[:-len('.parquet')]
    try:
        df = load_prices(path)
    except Exception:
        return []
    if len(df) < WINDOW + max(HORIZONS) + 5:
        return []

    closes = df['Close'].values
    rows = []
    for t in range(WINDOW - 1, len(df) - 1, step):
        window = df.iloc[t - WINDOW + 1:t + 1]
        try:
            a = analyze_channel(window)
        except Exception:
            continue
        if a is None:
            continue

        if a.uses_secondary:
            source = 'secondary'
        elif a.old_result is not None:
            source = 'realigned'
        else:
            source = 'primary'

        eff = a.effective
        ma60 = closes[max(0, t - 59):t + 1].mean()
        ma20 = closes[max(0, t - 19):t + 1].mean()
        row = {
            'stock_id': sid, 'date': df.index[t], 'signal': a.signal, 'source': source,
            'trend': a.trend, 'close': closes[t], 'choppy': a.choppy,
            'stale': a.result.is_stale_extrapolation,
            # 診斷欄位：用來找「哪些條件下訊號比較準」
            'slope_pct': eff.slope / closes[t] * 100,          # 通道每根K的斜率（%）
            'width_pct': eff.channel_width / closes[t] * 100,  # 通道寬度（%）
            'pos': eff.position_pct,
            'vs_ma20': closes[t] / ma20 - 1,
            'vs_ma60': closes[t] / ma60 - 1,
            'ret_past20': closes[t] / closes[max(0, t - 20)] - 1,
            'er': abs(closes[t] - closes[t - WINDOW + 1]) / max(np.abs(np.diff(closes[t - WINDOW + 1:t + 1])).sum(), 1e-9),
        }
        for h in HORIZONS:
            row[f'ret_{h}'] = closes[t + h] / closes[t] - 1 if t + h < len(df) else np.nan

        if a.plan is not None:
            row.update({'side': a.plan.side, 'stop': a.plan.stop, 'target': a.plan.target, 'rr': a.plan.rr,
                        'risk_pct': a.plan.risk_pct})
            if t + MAX_HOLD < len(df):
                tr = simulate_trade(df, t, a.plan.side, a.plan.stop, a.plan.target)
                if tr:
                    row.update({'outcome': tr['outcome'], 'trade_ret': tr['ret'], 'bars': tr['bars']})
        rows.append(row)
    return rows


def summarize(res: pd.DataFrame):
    pd.set_option('display.width', 200)
    pd.set_option('display.max_columns', 30)

    res = res.copy()
    res['dir'] = res['signal'].map(SIGNAL_DIRECTION).fillna(0)
    for h in HORIZONS:
        res[f'dret_{h}'] = res[f'ret_{h}'] * res['dir'].where(res['dir'] != 0, 1)

    print(f"\n樣本數：{len(res):,}　股票數：{res['stock_id'].nunique()}　"
          f"期間：{res['date'].min().date()} ~ {res['date'].max().date()}")
    base = {h: res[f'ret_{h}'].mean() * 100 for h in HORIZONS}
    print("基準（所有樣本日平均報酬）：" + "　".join(f"{h}日 {base[h]:+.2f}%" for h in HORIZONS))

    print("\n── 各訊號：方向報酬（多方=原始報酬、空方=取負號，越大越準）──")
    g = res.groupby('signal')
    tbl = pd.DataFrame({
        'n': g.size(),
        '佔比%': g.size() / len(res) * 100,
        '方向': g['dir'].first(),
    })
    for h in HORIZONS:
        tbl[f'{h}日%'] = g[f'dret_{h}'].mean() * 100
        tbl[f'{h}日勝率%'] = g[f'dret_{h}'].apply(lambda s: (s > 0).mean() * 100)
    print(tbl.sort_values('n', ascending=False).round(2).to_string())

    print("\n── 依通道來源 × 訊號方向（10日方向報酬%）──")
    piv = res[res['dir'] != 0].pivot_table(index='source', columns='dir', values='dret_10',
                                          aggfunc=['mean', 'count'])
    print((piv.xs('mean', axis=1, level=0) * 100).round(2).to_string())
    print(piv.xs('count', axis=1, level=0).to_string())

    trades = res.dropna(subset=['outcome']) if 'outcome' in res else pd.DataFrame()
    if len(trades):
        trades = trades[~trades['outcome'].str.startswith('gap')]
        print(f"\n── 進場訊號模擬交易（隔日開盤進場、停損/目標、最多 {MAX_HOLD} 日）──")
        tg = trades.groupby('signal')
        tt = pd.DataFrame({
            'n': tg.size(),
            '達標%': tg['outcome'].apply(lambda s: (s == 'target').mean() * 100),
            '停損%': tg['outcome'].apply(lambda s: (s == 'stop').mean() * 100),
            '平均報酬%': tg['trade_ret'].mean() * 100,
            '勝率%': tg['trade_ret'].apply(lambda s: (s > 0).mean() * 100),
            '平均持有': tg['bars'].mean(),
            '中位停損距離%': tg['risk_pct'].median(),
        })
        print(tt.round(2).to_string())

        print("\n── 依風報比分組 ──")
        bins = [0, 0.5, 1, 1.5, 2, 3, 5, np.inf]
        trades['rr_bin'] = pd.cut(trades['rr'], bins=bins, right=False)
        rg = trades.groupby('rr_bin', observed=True)
        print(pd.DataFrame({
            'n': rg.size(),
            '達標%': rg['outcome'].apply(lambda s: (s == 'target').mean() * 100),
            '平均報酬%': rg['trade_ret'].mean() * 100,
            '勝率%': rg['trade_ret'].apply(lambda s: (s > 0).mean() * 100),
        }).round(2).to_string())

        print("\n── 依停損距離分組 ──")
        sbins = [0, 1, 2, 3, 5, 8, np.inf]
        trades['risk_bin'] = pd.cut(trades['risk_pct'], bins=sbins, right=False)
        sg = trades.groupby('risk_bin', observed=True)
        print(pd.DataFrame({
            'n': sg.size(),
            '平均報酬%': sg['trade_ret'].mean() * 100,
            '勝率%': sg['trade_ret'].apply(lambda s: (s > 0).mean() * 100),
        }).round(2).to_string())

        print("\n── 進場訊號 × 通道來源（平均報酬%）──")
        print((trades.pivot_table(index='signal', columns='source', values='trade_ret', aggfunc='mean') * 100)
              .round(2).to_string())
        print(trades.pivot_table(index='signal', columns='source', values='trade_ret', aggfunc='count').to_string())

        print(f"\n全部進場訊號：n={len(trades)}　平均每筆 {trades['trade_ret'].mean() * 100:+.2f}%　"
              f"勝率 {(trades['trade_ret'] > 0).mean() * 100:.1f}%")


def main():
    ap = argparse.ArgumentParser(description='軌道線訊號 walk-forward 回測')
    ap.add_argument('--stocks', type=int, default=0, help='只測前 N 檔（0 = 全部）')
    ap.add_argument('--step', type=int, default=2, help='每幾個交易日取樣一次')
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 4)
    ap.add_argument('--stop-frac', type=float, default=None, help='覆寫停損距離（通道寬的倍數）')
    ap.add_argument('--out', default='', help='原始紀錄 CSV 輸出資料夾')
    ap.add_argument('--load', default='', help='直接讀取先前輸出的 CSV 做統計')
    args = ap.parse_args()

    if args.load:
        res = pd.read_csv(args.load, parse_dates=['date'], dtype={'stock_id': str})
        summarize(res)
        return

    files = sorted(glob.glob(os.path.join(CACHE_DIR, '*.parquet')))
    if args.stocks:
        files = files[:args.stocks]
    if not files:
        print(f"找不到快取資料：{CACHE_DIR}")
        return

    print(f"回測 {len(files)} 檔，step={args.step}，workers={args.workers} ...", flush=True)
    rows = []
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(backtest_stock, [(f, args.step, args.stop_frac) for f in files], chunksize=4)):
            rows.extend(r)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(files)}", flush=True)

    res = pd.DataFrame(rows)
    if res.empty:
        print("沒有任何樣本")
        return

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        path = os.path.join(args.out, f"channel_backtest_{pd.Timestamp.now():%Y%m%d_%H%M}.csv")
        res.to_csv(path, index=False, encoding='utf-8-sig')
        print(f"原始紀錄：{path}")

    summarize(res)


if __name__ == '__main__':
    main()
