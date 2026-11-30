#!/usr/bin/env python3
"""
盤中即時 1 分K（自己用快照組出來）

FinMind 的分K（TaiwanStockKBar / TaiwanFuturesKBar）只有收盤後才更新
（個股 15:50、期貨 16:30），盤中查 /5min 只會拿到前一個交易日。盤中唯一的即時資料
是快照（taiwan_stock_tick_snapshot 約 10 秒、taiwan_futures_snapshot 約 30 秒更新），
每次只給「最新一筆」，所以這裡在盤中定時抓快照，自己組出今天的 1 分K：

- 個股＋指數：一次抓全部（data_id=""），每 10 秒；指數代號 001=加權、101=櫃買
- 期貨：台指期近月連續（TXFR1，含夜盤），每 30 秒
- 每筆快照依「最後成交時間」歸到該分鐘：最新價更新 open/high/low/close；
  當日最高/最低有創新就拿來修正該分鐘高低點（10 秒抽樣才不會漏掉極端價）；
  量 = 累計量差額
- 每分鐘存檔一次（DATA_DIR/live/），bot 重啟後同一天的資料不會不見

限制：bot 啟動前的盤中K棒組不出來；快照只有台指期（沒有小台、電子期、金融期）；
FinMind 規定 2027-02-01 起一次最多查 50 檔、不能再抓全部，屆時要改成只抓觀察清單。
"""

import os
import pickle
import logging
import threading
from datetime import datetime, time as dtime, timedelta
from typing import Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)

SNAPSHOT_URL = "https://api.finmindtrade.com/api/v4/taiwan_stock_tick_snapshot"
FUTURES_SNAPSHOT_URL = "https://api.finmindtrade.com/api/v4/taiwan_futures_snapshot"

INDEX_CODES = {'001': 'TAIEX', '101': 'TPEx'}         # 快照的指數代號 → 本系統代號
FUTURES_CODES = {'TXFR1': 'TX'}                        # 近月連續合約 → 期貨代號

STOCK_SESSION = (dtime(9, 0), dtime(13, 30))
FUTURES_DAY = (dtime(8, 45), dtime(13, 45))
FUTURES_NIGHT_START, FUTURES_NIGHT_END = dtime(15, 0), dtime(5, 0)


def in_stock_session(now: datetime) -> bool:
    return now.weekday() < 5 and STOCK_SESSION[0] <= now.time() <= dtime(13, 31)


def in_futures_session(now: datetime) -> bool:
    t, wd = now.time(), now.weekday()
    if wd < 5 and FUTURES_DAY[0] <= t <= dtime(13, 46):
        return True
    if wd < 5 and t >= FUTURES_NIGHT_START:                 # 週一~五晚上
        return True
    if 0 < wd <= 5 and t <= dtime(5, 1):                    # 週二~六清晨（前一晚夜盤）
        return True
    return False


class LiveRecorder:
    def __init__(self, data_dir: str, token: Optional[str]):
        self.dir = os.path.join(data_dir, 'live')
        os.makedirs(self.dir, exist_ok=True)
        self.token = token
        self.lock = threading.Lock()
        self.bars = {}      # symbol -> {minute Timestamp: [o, h, l, c, v]}
        self.state = {}     # symbol -> (date str, day_high, day_low, total_volume)
        self._last_save = None
        self._load()

    # ---------- 存檔 ----------
    def _path(self) -> str:
        return os.path.join(self.dir, 'bars.pkl')

    def _load(self):
        try:
            with open(self._path(), 'rb') as f:
                saved = pickle.load(f)
            self.bars, self.state = saved.get('bars', {}), saved.get('state', {})
            self._prune()
        except Exception:
            pass

    def _save(self):
        tmp = self._path() + '.tmp'
        with open(tmp, 'wb') as f:
            pickle.dump({'bars': self.bars, 'state': self.state}, f)
        os.replace(tmp, self._path())

    def _prune(self, keep_days: int = 4):
        """只留最近幾天（歷史分K收盤後 FinMind 就有了，這裡只是補盤中缺口）"""
        cutoff = pd.Timestamp.now().normalize() - pd.Timedelta(days=keep_days)
        for sym in list(self.bars):
            self.bars[sym] = {k: v for k, v in self.bars[sym].items() if k >= cutoff}
            if not self.bars[sym]:
                del self.bars[sym]

    # ---------- 組K ----------
    def _ingest(self, sym: str, ts: pd.Timestamp, price: float,
                day_high: float, day_low: float, total_volume: float):
        if not price or price <= 0:
            return
        minute = ts.floor('min')
        day_key = ts.strftime('%Y-%m-%d')
        prev = self.state.get(sym)
        vol = 0.0
        hi = lo = price
        if prev and prev[0] == day_key:
            _, p_hi, p_lo, p_vol = prev
            vol = max(0.0, (total_volume or 0) - (p_vol or 0))
            if day_high and p_hi and day_high > p_hi:
                hi = max(hi, day_high)      # 兩次抽樣之間創了當日新高
            if day_low and p_lo and 0 < day_low < p_lo:
                lo = min(lo, day_low)
        self.state[sym] = (day_key, day_high, day_low, total_volume)
        book = self.bars.setdefault(sym, {})
        bar = book.get(minute)
        if bar is None:
            book[minute] = [price, hi, lo, price, vol]
        else:
            bar[1] = max(bar[1], hi)
            bar[2] = min(bar[2], lo)
            bar[3] = price
            bar[4] += vol

    def _get(self, url: str) -> list:
        headers = {"Authorization": f"Bearer {self.token}"}
        r = requests.get(url, headers=headers, params={"data_id": ""}, timeout=20)
        r.raise_for_status()
        return r.json().get("data", []) or []

    def poll_stocks(self):
        """抓全部個股＋指數快照（盤中每 10 秒）"""
        now = datetime.now()
        if not in_stock_session(now):
            return
        rows = self._get(SNAPSHOT_URL)
        today = now.strftime('%Y-%m-%d')
        with self.lock:
            for x in rows:
                sid = str(x.get('stock_id', ''))
                sym = INDEX_CODES.get(sid, sid) if len(sid) == 3 else sid
                if len(sid) == 3 and sid not in INDEX_CODES:
                    continue
                d = str(x.get('date', ''))
                if not d.startswith(today):
                    continue        # 今天還沒成交的（或停牌）
                ts = pd.Timestamp(d[:19])
                if ts.time() > STOCK_SESSION[1]:
                    ts = ts.replace(hour=13, minute=29, second=0)   # 13:30 收盤撮合併入最後一根
                self._ingest(sym, ts, float(x.get('close') or 0), float(x.get('high') or 0),
                             float(x.get('low') or 0), float(x.get('total_volume') or 0))
            self._maybe_save()

    def poll_futures(self):
        """抓台指期近月連續快照（日夜盤每 30 秒）"""
        now = datetime.now()
        if not in_futures_session(now):
            return
        rows = self._get(FUTURES_SNAPSHOT_URL)
        with self.lock:
            for x in rows:
                sym = FUTURES_CODES.get(str(x.get('futures_id', '')))
                if not sym:
                    continue
                d = str(x.get('date', ''))[:19]
                if not d:
                    continue
                ts = pd.Timestamp(d)
                if now - ts > timedelta(minutes=10):
                    continue        # 舊快照（休市中）
                # 夜盤的當日高低/累計量是「這一盤」的，用日期+盤別當 key，換盤時重算
                session = 'N' if (ts.time() >= FUTURES_NIGHT_START or ts.time() <= FUTURES_NIGHT_END) else 'D'
                self._ingest_session(sym, session, ts, x)
            self._maybe_save()

    def _ingest_session(self, sym: str, session: str, ts: pd.Timestamp, x: dict):
        # 夜盤跨午夜，同一盤用「開盤那天」當 key
        start_day = ts.date() - timedelta(days=1) if (session == 'N' and ts.time() <= FUTURES_NIGHT_END) else ts.date()
        key_sym = f"{sym}|{session}|{start_day}"
        prev = self.state.get(key_sym)
        price = float(x.get('close') or 0)
        day_high, day_low = float(x.get('high') or 0), float(x.get('low') or 0)
        total = float(x.get('total_volume') or 0)
        hi = lo = price
        vol = 0.0
        if prev:
            _, p_hi, p_lo, p_vol = prev
            vol = max(0.0, total - p_vol)
            if day_high > p_hi:
                hi = max(hi, day_high)
            if 0 < day_low < p_lo:
                lo = min(lo, day_low)
        self.state[key_sym] = ('', day_high, day_low, total)
        if price <= 0:
            return
        minute = ts.floor('min')
        book = self.bars.setdefault(sym, {})
        bar = book.get(minute)
        if bar is None:
            book[minute] = [price, hi, lo, price, vol]
        else:
            bar[1], bar[2], bar[3] = max(bar[1], hi), min(bar[2], lo), price
            bar[4] += vol

    def _maybe_save(self):
        now = datetime.now()
        if self._last_save is None or now - self._last_save > timedelta(seconds=60):
            try:
                self._prune()
                self._save()
                self._last_save = now
            except Exception as e:
                logger.warning(f"live bars save failed: {e}")

    # ---------- 給查詢用 ----------
    def bars_df(self, symbol: str, since: Optional[pd.Timestamp] = None) -> pd.DataFrame:
        """某代號盤中組出來的 1 分K（Date index，Open/High/Low/Close/Volume）"""
        with self.lock:
            book = dict(self.bars.get(symbol, {}))
        if not book:
            return pd.DataFrame(columns=['Open', 'High', 'Low', 'Close', 'Volume'])
        df = pd.DataFrame.from_dict(book, orient='index', columns=['Open', 'High', 'Low', 'Close', 'Volume'])
        df.index.name = 'Date'
        df = df.sort_index()
        if since is not None:
            df = df[df.index >= since]
        return df


_recorder: Optional[LiveRecorder] = None


def init_recorder(data_dir: str, token: Optional[str]) -> LiveRecorder:
    global _recorder
    _recorder = LiveRecorder(data_dir, token)
    return _recorder


def get_recorder() -> Optional[LiveRecorder]:
    return _recorder


def merge_live(hist_1m: pd.DataFrame, symbol: str) -> tuple:
    """
    歷史 1 分K（Date 欄或 index）＋盤中自己組的 1 分K。同一分鐘兩邊都有時以 FinMind 為準
    （收盤後的官方資料比 10 秒抽樣準）。
    Returns: (合併後 DataFrame（Date index）, 是否用到盤中資料)
    """
    rec = get_recorder()
    hist = hist_1m.set_index('Date') if 'Date' in hist_1m.columns else hist_1m
    hist = hist[['Open', 'High', 'Low', 'Close', 'Volume']].astype(float)
    if rec is None:
        return hist.sort_index(), False
    live = rec.bars_df(symbol)
    if live.empty:
        return hist.sort_index(), False
    last_hist = hist.index.max() if len(hist) else None
    if last_hist is not None:
        live = live[live.index > last_hist]
    if live.empty:
        return hist.sort_index(), False
    out = pd.concat([hist, live.astype(float)]).sort_index()
    return out[~out.index.duplicated(keep='first')], True
