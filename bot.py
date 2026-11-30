#!/usr/bin/env python3
"""
台股趨勢通道 Telegram Bot
功能：
1. 輸入股號 → 自動畫通道圖 + 判斷訊號 + 停損/目標/風報比
2. 管理觀察清單
3. 每日收盤資料更新後自動掃描 → 只推播「訊號有變化」的股票
4. （選用）盤中觸價提醒：價格碰到前一晚算好的通道線就推播
"""

import os
import asyncio
import logging
import json
import html
from datetime import datetime, date
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

import pandas as pd
from telegram import Update
from telegram.ext import (
    Application, CommandHandler, MessageHandler,
    filters, ContextTypes
)
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from channel_engine import (
    analyze_channel, get_next_day_levels, ChannelAnalysis, params_for,
    ACTION_SIGNALS, WATCH_SIGNALS, BROKEN_SIGNALS, STOP_FRAC, BREAK_FRAC,
)
from chart_drawer import draw_channel_chart
from finmind_fetcher import (
    fetch_stock_ohlc, fetch_stock_ohlc_with_realtime, fetch_stock_name,
    fetch_futures_ohlc, is_futures_keyword, get_futures_info,
    search_stock_by_name, fetch_realtime_snapshot, fetch_stock_intraday,
    get_index_id, INDEX_NAMES, SCALP_DAYS, fetch_futures_intraday,
)
from predict_engine import init_engine, get_engine
from live_bars import init_recorder

# 盤中即時分K（預設開啟；LIVE_BARS=0 關閉）
LIVE_BARS = os.environ.get('LIVE_BARS', '1') != '0'
_live_fail = {'stocks': 0, 'futures': 0}


async def _poll_live(fn, kind: str):
    """盤中定時抓快照組 1 分K；連續失敗只記第一次和每 30 次，避免洗版"""
    try:
        await asyncio.to_thread(fn)
        if _live_fail[kind]:
            logger.info(f"live {kind} snapshot recovered after {_live_fail[kind]} failures")
        _live_fail[kind] = 0
    except Exception as e:
        _live_fail[kind] += 1
        if _live_fail[kind] == 1 or _live_fail[kind] % 30 == 0:
            logger.warning(f"live {kind} snapshot failed ({_live_fail[kind]}x): {e}")

from dotenv import load_dotenv
load_dotenv()

# Logging
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)
# 盤中快照每 10 秒跑一次，排程器每次都會印「Running job / executed successfully」，會洗掉其他 log
logging.getLogger('apscheduler.executors.default').setLevel(logging.WARNING)

TZ = ZoneInfo('Asia/Taipei')

# Config
BOT_TOKEN = os.getenv('BOT_TOKEN')
FINMIND_TOKEN = os.getenv('FINMIND_TOKEN')
DATA_DIR = Path(os.getenv('DATA_DIR', '/app/data'))
WATCHLIST_FILE = DATA_DIR / 'watchlist.json'
SCAN_STATE_FILE = DATA_DIR / 'scan_state.json'

# 每日掃描時間：FinMind 日K大約收盤後 17:30 才更新，太早掃描會拿到「昨天」的K棒。
# 預設 18:00，掃描前還會再確認資料日期是不是今天（不是就等 30 分鐘重試）。
SCAN_HOUR = int(os.getenv('SCAN_HOUR', '18'))
SCAN_MINUTE = int(os.getenv('SCAN_MINUTE', '0'))
SCAN_RETRY_MINUTES = 30
SCAN_MAX_RETRIES = 3

# 風報比低於 MIN_RR：價位已失效、不建議進場。
# 風報比高於 MAX_RR：回測顯示這類單勝率最低（約 20%），因為價格已經貼著停損線，
# 風報比漂亮只是因為停損距離太小，不是因為機會好
MIN_RR = float(os.getenv('MIN_RR', '1.0'))
MAX_RR = float(os.getenv('MAX_RR', '5.0'))

# 盤中觸價提醒（需要 FinMind Sponsor 方案的即時報價），預設關閉
INTRADAY_ALERTS = os.getenv('INTRADAY_ALERTS', '0') == '1'
INTRADAY_INTERVAL_MIN = int(os.getenv('INTRADAY_INTERVAL_MIN', '15'))


# ──────────────────────────────────────────────────────────────────────────
# 檔案存取
# ──────────────────────────────────────────────────────────────────────────

def _load_json(path: Path) -> dict:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            logger.exception(f"讀取 {path} 失敗，視為空檔")
    return {}


def _save_json(path: Path, data: dict):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(path)  # 先寫暫存檔再換名，避免寫到一半當機把檔案弄壞


def load_watchlist() -> dict:
    return _load_json(WATCHLIST_FILE)


def save_watchlist(data: dict):
    _save_json(WATCHLIST_FILE, data)


def load_scan_state() -> dict:
    """{chat_id: {code: {signal, date, levels...}}}：上次掃描的訊號，用來判斷「有沒有變」"""
    return _load_json(SCAN_STATE_FILE)


def save_scan_state(data: dict):
    _save_json(SCAN_STATE_FILE, data)


def today_tw() -> date:
    return datetime.now(TZ).date()


# ──────────────────────────────────────────────────────────────────────────
# 資料抓取（同步函式，呼叫端用 asyncio.to_thread 包起來，避免卡住 bot）
# ──────────────────────────────────────────────────────────────────────────

def _clean_code(text: str) -> str:
    index_id = get_index_id(text)
    if index_id:
        return index_id  # 指數代號有分大小寫（'TPEx'），不能直接 upper
    return text.strip().upper().replace('.TWO', '').replace('.TW', '')


def get_stock_data(ticker_code: str) -> tuple:
    """日K（還原股價）。Returns: (df, name, code)，失敗時 (None, None, code)"""
    code = _clean_code(ticker_code)
    try:
        df = fetch_stock_ohlc(code, token=FINMIND_TOKEN)
    except Exception as e:
        logger.error(f"FinMind fetch error for {code}: {e}")
        return None, None, code

    if df is None or df.empty:
        return None, None, code

    name = fetch_stock_name(code, token=FINMIND_TOKEN) or f"{code}.TW"
    return df, name, code


def get_stock_data_realtime(ticker_code: str) -> tuple:
    """日K + 今天盤中即時K棒。Returns: (df, name, code, is_realtime, snapshot)"""
    code = _clean_code(ticker_code)
    try:
        df, is_realtime, snapshot = fetch_stock_ohlc_with_realtime(code, token=FINMIND_TOKEN)
    except Exception as e:
        logger.error(f"FinMind fetch error for {code}: {e}")
        return None, None, code, False, None

    if df is None or df.empty:
        return None, None, code, False, None

    name = fetch_stock_name(code, token=FINMIND_TOKEN) or f"{code}.TW"
    return df, name, code, is_realtime, snapshot


def resolve_stock_code(text: str) -> Optional[str]:
    """股號或股名 → 股號；都不是的話回傳 None"""
    code = _clean_code(text)
    if code in INDEX_NAMES or (code.isdigit() and 4 <= len(code) <= 6):
        return code
    found = search_stock_by_name(text.strip(), token=FINMIND_TOKEN)
    return found[0] if found else None


# ──────────────────────────────────────────────────────────────────────────
# 訊息格式
# ──────────────────────────────────────────────────────────────────────────

def format_plan_line(analysis: ChannelAnalysis) -> str:
    """進場訊號的『停損/目標/風報比』那一行；非進場訊號回傳空字串"""
    plan = analysis.plan
    if plan is None:
        return ""
    line = (f"🛑 停損 {plan.stop:.1f}（-{plan.risk_pct:.1f}%）｜"
            f"🎯 目標 {plan.target:.1f}（+{plan.reward_pct:.1f}%）｜"
            f"風報比 {plan.rr:.1f}")
    if plan.rr < MIN_RR:
        line += "\n⚠️ 風報比偏低（離目標太近或已跌出停損），不建議追價進場"
    elif plan.rr > MAX_RR:
        line += "\n⚠️ 價格已貼近停損線，盤中一點波動就可能被洗出，可等回穩再進"
    if plan.side == 'short':
        line += "\n📌 回測顯示空方訊號的股票確實會落後大盤，但直接放空平均是虧損的，建議用來減碼/避開多單"
    return line


def format_scan_item(code: str, name: str, analysis: ChannelAnalysis, close: float,
                     is_new: bool = False) -> str:
    new_tag = " 🆕" if is_new else ""
    lines = [f"<b>{html.escape(code)}</b> {html.escape(name)}{new_tag}",
             html.escape(analysis.signal_text),
             f"收盤：{close:.1f}"]
    plan_line = format_plan_line(analysis)
    if plan_line:
        lines.append(html.escape(plan_line))
    if analysis.uses_secondary:
        lines.append("（依新反向通道判斷，原通道已跌破/突破）")
    if analysis.choppy:
        lines.append("📦 長期較偏區間整理，僅供參考")
    return "\n".join(lines)


def levels_snapshot(analysis: ChannelAnalysis, data_date: date) -> dict:
    """存進 scan_state 的資料：訊號 + 隔一交易日的通道線（盤中觸價提醒用）"""
    eff = analysis.effective
    l1, l2, l3 = get_next_day_levels(eff)
    return {
        'signal': analysis.signal,
        'date': data_date.isoformat(),
        'trend': eff.trend,
        'l1': round(float(l1), 3),
        'l2': round(float(l2), 3),
        'l3': round(float(l3), 3),
        'width': round(float(eff.channel_width), 3),
    }


# ──────────────────────────────────────────────────────────────────────────
# 指令
# ──────────────────────────────────────────────────────────────────────────

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Start command"""
    intraday = "\n⚡ 盤中觸價提醒：已開啟" if INTRADAY_ALERTS else ""
    await update.message.reply_text(
        "🐟 台股趨勢通道 Bot\n\n"
        "📋 使用方式：\n"
        "• 直接輸入股號或股名（例如 <code>2408</code>、<code>南亞科</code>）→ 畫通道圖 + 訊號\n"
        "• <code>/watch 2408</code> → 加入觀察清單\n"
        "• <code>/unwatch 2408</code> → 移出觀察清單\n"
        "• <code>/list</code> → 查看觀察清單\n"
        "• <code>/scan</code> → 立即掃描觀察清單\n"
        "• <code>/help</code> → 使用說明\n\n"
        f"⏰ 每日自動掃描：週一至週五 {SCAN_HOUR}:{SCAN_MINUTE:02d}（只推播訊號有變化的股票）"
        f"{intraday}",
        parse_mode='HTML'
    )


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Help command"""
    await update.message.reply_text(
        "📐 <b>通道邏輯：</b>\n"
        "• 多頭：從突破壓力的關鍵K起算，低點連低點為支撐，等距平行往上\n"
        "• 空頭：從跌破支撐的關鍵K起算，高點連高點為壓力，等距平行往下\n"
        "• 價格使用還原股價，除權息缺口不會誤判成跌破\n\n"
        "📊 <b>訊號規則：</b>\n"
        "• 多頭觸下軌 → ✅ 可以買進\n"
        "• 多頭觸上軌 → ⚠️ 停利出場\n"
        "• 空頭觸上軌 → 🔻 可以放空\n"
        "• 空頭觸下軌 → 💰 回補停利\n\n"
        "🛑 <b>進場訊號會附上：</b>\n"
        f"• 停損：進場那條線外側 {STOP_FRAC:.1f} 個通道寬\n"
        "• 目標：多單看 R1、空單看 S1\n"
        f"• 風報比 &lt; {MIN_RR:.1f} 或 &gt; {MAX_RR:.0f}（停損太近）會另外提醒\n\n"
        "🔎 <b>動能過濾（依回測）：</b>\n"
        "• 下軌買點只在「站上季線且近20日上漲」時成立，否則降為觀察\n"
        "• 高於季線10%以上的強勢股觸上軌，不建議停利出清或放空\n\n"
        "📋 <b>指令：</b>\n"
        "• 輸入股號/股名 → 畫日K圖\n"
        "• 輸入「加權」「大盤」「櫃買」→ 指數日K圖\n"
        "• <code>/5min 股號</code>、<code>/15min 股號</code> → 畫5分K／15分K通道（約近4天／8天）\n"
        "• 期貨也可以：<code>/5min 台指</code>、<code>/15min 小台</code>（近月、日盤＋夜盤＝近全）\n"
        "• 後面加「短」（例：<code>/5min 8039 短</code>）→ 極短線模式：只看近1~2天、抓最近這一段的通道\n"
        "• <code>/watch 股號</code> → 加入觀察\n"
        "• <code>/unwatch 股號</code> → 移除觀察\n"
        "• <code>/list</code> → 觀察清單\n"
        "• <code>/scan</code> → 立即掃描（🆕 = 跟上次每日掃描相比是新訊號）",
        parse_mode='HTML'
    )


def _build_analysis_reply(text: str, minutes: Optional[int] = None, scalp: bool = False):
    """
    analyze_stock 的同步部分（抓資料、算通道、畫圖），在背景執行緒跑。
    minutes=None 為日K；5/15 等為分K（用 FinMind 1分K 合成）。
    Returns: (error_message, chart_buf, caption)
    """
    if minutes and is_futures_keyword(text):
        # 期貨分K：近月合約、日盤＋夜盤（近全）
        futures_id, futures_name = get_futures_info(text)
        try:
            df = fetch_futures_intraday(futures_id, minutes, token=FINMIND_TOKEN, scalp=scalp)
        except Exception as e:
            logger.error(f"Futures intraday fetch error for {futures_id}: {e}")
            return f"❌ 抓不到 {text} 的{minutes}分K：{e}", None, None
        name, is_realtime, snapshot = f"{futures_name} 近全", df.attrs.get('live', False), None
    elif minutes:
        try:
            df = fetch_stock_intraday(text, minutes, token=FINMIND_TOKEN,
                                      days=SCALP_DAYS.get(minutes) if scalp else None)
        except Exception as e:
            logger.error(f"Intraday fetch error for {text}: {e}")
            return f"❌ 抓不到 {text} 的{minutes}分K：{e}", None, None
        name = fetch_stock_name(text, token=FINMIND_TOKEN) or text
        is_realtime, snapshot = df.attrs.get('live', False), None
    elif is_futures_keyword(text):
        futures_id, futures_name = get_futures_info(text)
        try:
            df = fetch_futures_ohlc(futures_id, token=FINMIND_TOKEN)
        except Exception as e:
            logger.error(f"Futures fetch error for {futures_id}: {e}")
            return f"❌ 找不到 {text} 的資料：{e}", None, None
        # 期貨日K＝近月合約、日盤＋前一晚夜盤合成（同看盤軟體的「近全」）
        name, is_realtime, snapshot = f"{futures_name} 近全", False, None
    else:
        df, name, _, is_realtime, snapshot = get_stock_data_realtime(text)

    if df is None or len(df) < 30:
        return f"❌ 找不到 {text} 的資料，或資料不足", None, None

    analysis = analyze_channel(df, params_for(minutes, scalp))
    if analysis is None:
        return f"❌ 無法計算 {text} 的通道（資料不足或趨勢不明確）", None, None

    result = analysis.result
    overlay, overlay_label = analysis.overlay

    # 日K / 分K 的用語
    tf_label = (f" {minutes}分K" + (" 極短線" if scalp else "")) if minutes else ""
    next_label = "下一根K" if minutes else "隔一交易日"
    close_label = "最新價" if minutes else "收盤"
    pos_label = "目前位置" if minutes else "今日收盤位置"
    choppy_label = f"近 {len(df)} 根{minutes}分K" if minutes else "長期（近半年）"

    chart_buf = draw_channel_chart(df, result, f"{text} {name}{tf_label}",
                                    is_realtime_last=is_realtime,
                                    secondary_result=overlay,
                                    secondary_label=overlay_label,
                                    signal_text=analysis.signal_text,
                                    signal=analysis.signal)

    # 即時報價那一行
    realtime_line = ""
    if snapshot and snapshot.get('close'):
        change_price = snapshot.get('change_price', 0) or 0
        change_rate = snapshot.get('change_rate', 0) or 0
        arrow = '🔺' if change_price > 0 else ('🔻' if change_price < 0 else '▪️')
        snap_time = snapshot.get('date', '')
        realtime_line = (
            f"\n⚡ 即時：{snapshot['close']:.2f} "
            f"{arrow}{change_price:+.2f} ({change_rate:+.2f}%)"
            f"{f' [{snap_time}]' if snap_time else ''}\n"
        )

    # 用 HTML（只有 &、<、> 需要跳脫），避免 Markdown 符號沒成對就整則送不出去
    safe_text = html.escape(text)
    safe_name = html.escape(name)

    # 通道線顏色跟圖上對應（多頭青色、空頭藍色、次要/對照通道橘色虛線）
    main_color = {'bullish': '🩵', 'bearish': '🔵'}[result.trend]
    sec_emoji = '🟠'

    # 🎯 操作建議一律用「目前實際在走的通道」：主通道跌破後已找到反向新通道時，
    # 用新通道的訊號，而不是每天重複「已跌破」這句落後資訊
    strategy_note = (f"（依{sec_emoji}新通道判斷，原通道已跌破/突破，僅供對照）"
                     if analysis.uses_secondary else "")
    signal_text = analysis.signal_text.replace('今日', '最新K棒') if minutes else analysis.signal_text
    safe_signal_text = html.escape(signal_text)
    plan_line = format_plan_line(analysis)
    plan_block = f"\n{html.escape(plan_line)}" if plan_line else ""

    trend_text = '📈 多頭' if analysis.trend == 'bullish' else '📉 空頭'
    realtime_note = "\n⚡ <b>圖表已包含今日盤中走勢（尚未收盤，數字仍會變動）</b>" if is_realtime else ""

    channel_note = ""
    if analysis.old_result is not None:
        channel_note = (
            "\n\n📐 偵測到走勢明顯加速，近期K棒多數已跑出原通道，"
            f"已切換為最新通道（{sec_emoji} 橘色虛線為原通道，僅供對照）"
        )
    elif analysis.secondary is not None:
        sec = analysis.secondary
        if sec.trend == 'bearish':
            sec_trend_label, l1, l2, l3 = '📉 新的下降通道', 'Resistance', 'S1', 'S2'
        else:
            sec_trend_label, l1, l2, l3 = '📈 新的上升通道', 'Support', 'R1', 'R2'
        sec_t1, sec_t2, sec_t3 = get_next_day_levels(sec)
        channel_note = (
            f"\n\n{sec_trend_label}（{sec_emoji} 橘色虛線，下列為{next_label}位置）：\n"
            f"• {l1}：{sec_t1:.1f}\n"
            f"• {l2}：{sec_t2:.1f}\n"
            f"• {l3}：{sec_t3:.1f}"
        )
    elif result.signal in BROKEN_SIGNALS:
        channel_note = "\n\n📐 新趨勢資料還不足以形成通道，先持續觀察"

    if analysis.choppy:
        channel_note += (
            f"\n\n📦 {choppy_label}走勢較偏區間整理，近期方向僅供參考，"
            "慎防假突破/假跌破"
        )

    if result.is_stale_extrapolation:
        channel_note += (
            "\n\n⏳ 原通道形成時間較短，目前已外推超出合理範圍，"
            "Support/R1/R2 數字僅供參考，請以近期實際走勢及上方新通道（若有）為準"
        )

    t_line1, t_line2, t_line3 = get_next_day_levels(result)
    labels = ('Support', 'R1', 'R2') if result.trend == 'bullish' else ('Resistance', 'S1', 'S2')
    # 主通道已跌破/突破、而且價格已經離開通道超過一個通道寬：外推的數字沒有參考價值
    # （分K跨日跳空、漲跌停時特別常見，例：8039 15分K 壓力線外推到 49.8，股價 146）
    if result.signal in BROKEN_SIGNALS and not (-100 <= result.position_pct <= 300):
        levels_block = (f"📐 {main_color} 主通道已被突破/跌破，價格已遠離通道，"
                        f"外推數字無參考價值{'，請看下方新通道' if analysis.secondary is not None else ''}\n\n")
    else:
        levels_block = (f"📐 {next_label}通道位置（{main_color} 主通道）：\n"
                        f"• {labels[0]}：{t_line1:.1f}\n"
                        f"• {labels[1]}：{t_line2:.1f}\n"
                        f"• {labels[2]}：{t_line3:.1f}\n\n")

    caption = (
        f"<b>{safe_text} {safe_name}{tf_label}</b>\n"
        f"趨勢：{trend_text}\n"
        f"關鍵K：{result.breakout_date}\n\n"
        f"{levels_block}"
        f"💰 {close_label}：{df['Close'].iloc[-1]:.1f}"
        f"{f'（{df.index[-1]:%m/%d %H:%M} 那根K）' if minutes else ''}"
        f"{realtime_line}\n"
        f"📍 {pos_label}：{result.position_pct:.0f}%\n\n"
        f"🎯 {safe_signal_text}{strategy_note}"
        f"{plan_block}"
        f"{realtime_note}"
        f"{channel_note}"
    )
    # Telegram 圖片說明上限 1024 字
    if len(caption) > 1024:
        caption = caption[:1020] + "…"
    return None, chart_buf, caption


async def analyze_stock(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """分析股票（直接輸入股號、期貨關鍵字、或股名）"""
    text = update.message.text.strip()

    if not is_futures_keyword(text):
        code = await asyncio.to_thread(resolve_stock_code, text)
        if code is None:
            return  # 不是股號也不是股名，忽略
        text = code

    await update.message.reply_text(f"⏳ 分析 {text} 中...")

    try:
        err, chart_buf, caption = await asyncio.to_thread(_build_analysis_reply, text)
        if err:
            await update.message.reply_text(err)
            return
        await update.message.reply_photo(photo=chart_buf, caption=caption, parse_mode='HTML')
    except Exception as e:
        logger.exception(f"Error analyzing {text}")
        await update.message.reply_text(f"❌ 分析 {text} 時發生錯誤：{e}")


INTRADAY_COMMANDS = {'5min': 5, '15min': 15}
SCALP_WORDS = {'短', '極短', '極短線', 's', 'scalp'}   # /5min 8039 短


async def intraday_analyze(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """/5min 8039、/15min 台虹 → 畫分K通道"""
    command = update.message.text.split()[0].lstrip('/').split('@')[0].lower()
    minutes = INTRADAY_COMMANDS.get(command)
    if minutes is None:
        return
    if not context.args:
        await update.message.reply_text(
            f"用法：<code>/{command} 8039</code> 或 <code>/{command} 台虹</code>", parse_mode='HTML')
        return

    args = list(context.args)
    scalp = len(args) > 1 and args[-1].lower() in SCALP_WORDS
    if scalp:
        args = args[:-1]
    query = " ".join(args).strip()
    if is_futures_keyword(query):
        code = query.strip()   # 台指、小台、TX… 期貨分K
    else:
        code = await asyncio.to_thread(resolve_stock_code, query)
    if code is None:
        await update.message.reply_text(f"❌ 找不到股票：{query}")
        return

    mode = " 極短線" if scalp else ""
    await update.message.reply_text(f"⏳ 分析 {code} {minutes}分K{mode} 中...")
    try:
        err, chart_buf, caption = await asyncio.to_thread(_build_analysis_reply, code, minutes, scalp)
        if err:
            await update.message.reply_text(err)
            return
        await update.message.reply_photo(photo=chart_buf, caption=caption, parse_mode='HTML')
    except Exception as e:
        logger.exception(f"Error analyzing {code} {minutes}min")
        await update.message.reply_text(f"❌ 分析 {code} {minutes}分K 時發生錯誤：{e}")


async def watch(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """加入觀察清單（可輸入股號或股名）"""
    if not context.args:
        await update.message.reply_text("用法：<code>/watch 2408</code> 或 <code>/watch 南亞科</code>",
                                        parse_mode='HTML')
        return

    query = " ".join(context.args).strip()
    code = await asyncio.to_thread(resolve_stock_code, query)
    if code is None:
        await update.message.reply_text(f"❌ 找不到「{query}」對應的股票")
        return

    chat_id = str(update.effective_chat.id)
    watchlist = load_watchlist()
    stocks = watchlist.setdefault(chat_id, [])

    if code not in stocks:
        stocks.append(code)
        save_watchlist(watchlist)
        name = await asyncio.to_thread(fetch_stock_name, code, FINMIND_TOKEN)
        await update.message.reply_text(f"✅ 已加入觀察清單：{code} {name or ''}")
    else:
        await update.message.reply_text(f"ℹ️ {code} 已在觀察清單中")


async def unwatch(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """移出觀察清單"""
    if not context.args:
        await update.message.reply_text("用法：<code>/unwatch 2408</code>", parse_mode='HTML')
        return

    query = " ".join(context.args).strip()
    code = await asyncio.to_thread(resolve_stock_code, query) or _clean_code(query)
    chat_id = str(update.effective_chat.id)

    watchlist = load_watchlist()
    if chat_id in watchlist and code in watchlist[chat_id]:
        watchlist[chat_id].remove(code)
        save_watchlist(watchlist)
        state = load_scan_state()
        if code in state.get(chat_id, {}):
            del state[chat_id][code]
            save_scan_state(state)
        await update.message.reply_text(f"✅ 已移出觀察清單：{code}")
    else:
        await update.message.reply_text(f"ℹ️ {code} 不在觀察清單中")


async def list_watch(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """查看觀察清單"""
    chat_id = str(update.effective_chat.id)
    stocks = load_watchlist().get(chat_id, [])
    if not stocks:
        await update.message.reply_text("📋 觀察清單是空的\n用 <code>/watch 股號</code> 加入", parse_mode='HTML')
        return
    names = await asyncio.to_thread(lambda: [fetch_stock_name(s, FINMIND_TOKEN) or '' for s in stocks])
    text = "📋 <b>觀察清單：</b>\n" + "\n".join(
        f"• {html.escape(s)} {html.escape(n)}" for s, n in zip(stocks, names))
    await update.message.reply_text(text, parse_mode='HTML')


# ──────────────────────────────────────────────────────────────────────────
# 掃描
# ──────────────────────────────────────────────────────────────────────────

def _scan_codes(codes: list) -> dict:
    """
    逐檔抓資料 + 分析（同步，在背景執行緒跑）。
    Returns: {code: {'name', 'analysis', 'close', 'date'}}，失敗的股票不會出現
    """
    out = {}
    for code in codes:
        try:
            df, name, _ = get_stock_data(code)
            if df is None or len(df) < 30:
                continue
            analysis = analyze_channel(df)
            if analysis is None:
                continue
            out[code] = {
                'name': name,
                'analysis': analysis,
                'close': float(df['Close'].iloc[-1]),
                'date': df.index[-1].date(),
            }
        except Exception:
            logger.exception(f"Scan error for {code}")
    return out


async def scan_watchlist(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """手動掃描觀察清單：列出所有需要動作的訊號，🆕 標示跟上次每日掃描相比的新訊號"""
    chat_id = str(update.effective_chat.id)
    stocks = load_watchlist().get(chat_id, [])
    if not stocks:
        await update.message.reply_text("📋 觀察清單是空的")
        return

    await update.message.reply_text(f"⏳ 掃描 {len(stocks)} 檔股票中...")
    scanned = await asyncio.to_thread(_scan_codes, stocks)
    prev = load_scan_state().get(chat_id, {})

    items = []
    for code in stocks:
        r = scanned.get(code)
        if r is None or r['analysis'].signal not in ACTION_SIGNALS:
            continue
        is_new = prev.get(code, {}).get('signal') != r['analysis'].signal
        items.append(format_scan_item(code, r['name'], r['analysis'], r['close'], is_new))

    data_dates = sorted({r['date'] for r in scanned.values()})
    date_note = f"資料日期：{data_dates[-1]}" if data_dates else ""
    if data_dates and data_dates[-1] < today_tw():
        date_note += "（今日收盤資料約 17:30 後才會更新）"
    failed = len(stocks) - len(scanned)
    fail_note = f"\n⚠️ {failed} 檔抓取或計算失敗" if failed else ""

    if items:
        text = f"🚨 <b>訊號提醒</b>　{date_note}{fail_note}\n\n" + "\n\n".join(items)
    else:
        text = f"✅ 掃描完成，目前沒有需要動作的訊號\n{date_note}{fail_note}"
    for chunk in _split_message(text):
        await update.message.reply_text(chunk, parse_mode='HTML')


def _split_message(text: str, limit: int = 4000) -> list:
    """Telegram 單則訊息上限 4096 字，依段落切開"""
    if len(text) <= limit:
        return [text]
    chunks, cur = [], ""
    for block in text.split("\n\n"):
        if len(cur) + len(block) + 2 > limit and cur:
            chunks.append(cur)
            cur = block
        else:
            cur = f"{cur}\n\n{block}" if cur else block
    if cur:
        chunks.append(cur)
    return chunks


async def _wait_for_fresh_data(probe_code: str) -> bool:
    """
    確認 FinMind 已經有「今天」的日K。沒有的話每 30 分鐘重試，最多 3 次；
    仍然沒有就判定為休市日（或資料延遲），回傳 False，當天不推播。
    """
    today = today_tw()
    for attempt in range(SCAN_MAX_RETRIES + 1):
        df, _, _ = await asyncio.to_thread(get_stock_data, probe_code)
        if df is not None and len(df) and df.index[-1].date() >= today:
            return True
        if attempt < SCAN_MAX_RETRIES:
            logger.info(f"今日日K尚未更新（{probe_code}），{SCAN_RETRY_MINUTES} 分鐘後重試")
            await asyncio.sleep(SCAN_RETRY_MINUTES * 60)
    return False


async def auto_scan(app: Application):
    """
    每日自動掃描（週一至週五）：
    - 先確認今天的日K已經更新，沒有就重試，最後仍沒有則視為休市不推播
    - 所有使用者的觀察清單合併後每檔只抓一次
    - 只推播「訊號跟上次不同」的股票，持續中的訊號用一行帶過，避免每天洗版
    """
    logger.info("Running auto scan...")
    watchlist = load_watchlist()
    all_codes = sorted({c for stocks in watchlist.values() for c in stocks})
    if not all_codes:
        return

    if not await _wait_for_fresh_data(all_codes[0]):
        logger.info("今日無新日K資料，判定為休市日，略過推播")
        return

    scanned = await asyncio.to_thread(_scan_codes, all_codes)
    state = load_scan_state()
    today_str = today_tw().strftime('%Y-%m-%d')

    for chat_id, stocks in watchlist.items():
        if not stocks:
            continue
        prev = state.get(chat_id, {})
        new_state = {}
        new_items, ongoing = [], []

        for code in stocks:
            r = scanned.get(code)
            if r is None:
                if code in prev:
                    new_state[code] = prev[code]
                continue
            analysis = r['analysis']
            new_state[code] = levels_snapshot(analysis, r['date'])
            if analysis.signal not in ACTION_SIGNALS | WATCH_SIGNALS:
                continue
            if prev.get(code, {}).get('signal') != analysis.signal:
                new_items.append(format_scan_item(code, r['name'], analysis, r['close'], is_new=True))
            else:
                ongoing.append(f"{code} {r['name']}")

        state[chat_id] = new_state

        header = f"📊 <b>每日掃描報告</b> ({today_str})"
        if new_items:
            text = header + f"　新訊號 {len(new_items)} 檔\n\n" + "\n\n".join(new_items)
        else:
            text = header + "\n今日沒有新訊號"
        if ongoing:
            text += (f"\n\n⏸ 訊號持續中 {len(ongoing)} 檔：" + html.escape("、".join(ongoing))
                     + "\n（輸入 /scan 查看完整內容）")

        try:
            for chunk in _split_message(text):
                await app.bot.send_message(chat_id=int(chat_id), text=chunk, parse_mode='HTML')
        except Exception:
            logger.exception(f"Failed to send to {chat_id}")

    save_scan_state(state)
    logger.info("Auto scan complete")


# ──────────────────────────────────────────────────────────────────────────
# 盤中觸價提醒（選用）
# ──────────────────────────────────────────────────────────────────────────

def _check_level_hits(lv: dict, price: float) -> list:
    """回傳今天價格觸及的 (key, 說明)；通道線是前一晚掃描存下來的隔日位置"""
    w = lv.get('width') or 0
    if w <= 0:
        return []
    near = BREAK_FRAC * w
    l1, l2 = lv['l1'], lv['l2']
    hits = []
    if lv['trend'] == 'bullish':
        if price < l1 - near:
            hits.append(('break', f"🚨 跌破上升支撐 {l1:.1f}（停損參考 {l1 - STOP_FRAC * w:.1f}）"))
        elif price <= l1 + near:
            hits.append(('support', f"✅ 回測上升支撐 {l1:.1f} 附近"))
        if price >= l2 - near:
            hits.append(('r1', f"⚠️ 觸及上軌 R1 {l2:.1f}，留意停利"))
    else:
        if price > l1 + near:
            hits.append(('break', f"🚨 突破下降壓力 {l1:.1f}（停損參考 {l1 + STOP_FRAC * w:.1f}）"))
        elif price >= l1 - near:
            hits.append(('resist', f"🔻 反彈至下降壓力 {l1:.1f} 附近"))
        if price <= l2 + near:
            hits.append(('s1', f"💰 觸及下軌 S1 {l2:.1f}，留意回補"))
    return hits


async def intraday_alert(app: Application):
    """盤中每 N 分鐘檢查一次即時價，碰到前一晚算好的通道線就推播（每條線每天只提醒一次）"""
    now = datetime.now(TZ)
    if not (now.hour == 9 or (10 <= now.hour <= 12) or (now.hour == 13 and now.minute <= 30)):
        return

    state = load_scan_state()
    today_str = now.date().isoformat()
    codes = sorted({c for per_chat in state.values() for c, lv in per_chat.items()
                    if lv.get('date', '') < today_str and 'l1' in lv})
    if not codes:
        return

    def _fetch_prices():
        prices = {}
        for c in codes:
            try:
                snap = fetch_realtime_snapshot(c, token=FINMIND_TOKEN)
            except Exception as e:
                logger.warning(f"即時報價失敗 {c}: {e}")
                continue
            if snap and str(snap.get('date', ''))[:10] == today_str and snap.get('close'):
                prices[c] = float(snap['close'])
        return prices

    prices = await asyncio.to_thread(_fetch_prices)
    if not prices:
        return

    changed = False
    for chat_id, per_chat in state.items():
        lines = []
        for code, lv in per_chat.items():
            price = prices.get(code)
            if price is None or 'l1' not in lv:
                continue
            alerted = lv.get('alerted', {})
            if alerted.get('date') != today_str:
                alerted = {'date': today_str, 'keys': []}
            for key, msg in _check_level_hits(lv, price):
                if key in alerted['keys']:
                    continue
                alerted['keys'].append(key)
                lines.append(f"<b>{html.escape(code)}</b> {price:.2f}　{html.escape(msg)}")
            lv['alerted'] = alerted
            changed = True
        if lines:
            text = f"⚡ <b>盤中觸價提醒</b> {now.strftime('%H:%M')}\n\n" + "\n".join(lines)
            try:
                await app.bot.send_message(chat_id=int(chat_id), text=text, parse_mode='HTML')
            except Exception:
                logger.exception(f"Failed to send intraday alert to {chat_id}")
    if changed:
        save_scan_state(state)


# ──────────────────────────────────────────────────────────────────────────
# 選股預測
# ──────────────────────────────────────────────────────────────────────────

async def predict_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """產出今日預測名單（背景執行，計算期間 bot 仍可回應其他指令）"""
    await update.message.reply_text("🔄 正在計算預測名單，請稍候（約 3~5 分鐘）...")
    engine = get_engine()
    if engine is None:
        await update.message.reply_text("❌ 預測引擎未初始化")
        return
    try:
        result_path = await asyncio.to_thread(engine.predict)
        if result_path:
            with open(result_path, 'rb') as f:
                await update.message.reply_document(document=f, caption="📊 今日選股預測名單")
        else:
            await update.message.reply_text("❌ 預測失敗，請查看 log")
    except Exception as e:
        logger.exception("predict error")
        await update.message.reply_text(f"❌ 預測錯誤: {e}")


async def review_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """檢核 20 天前的預測"""
    await update.message.reply_text("🔄 正在檢核歷史預測，請稍候...")
    engine = get_engine()
    if engine is None:
        await update.message.reply_text("❌ 預測引擎未初始化")
        return
    try:
        result_path = await asyncio.to_thread(engine.review)
        if result_path:
            with open(result_path, 'rb') as f:
                await update.message.reply_document(document=f, caption="📋 歷史預測檢核報告")
        else:
            await update.message.reply_text("❌ 沒有可檢核的歷史記錄（需先執行 /predict 累積記錄）")
    except Exception as e:
        logger.exception("review error")
        await update.message.reply_text(f"❌ 檢核錯誤: {e}")


# 在 Telegram 輸入「/」時跳出的指令選單（指令名稱限小寫英數與底線，說明最多 256 字）
BOT_COMMANDS = [
    ("help", "使用說明（通道邏輯、訊號規則、指令）"),
    ("5min", "5分K通道，例：/5min 8039（近4天）；/5min 8039 短 → 極短線（近2天）"),
    ("15min", "15分K通道，例：/15min 台虹（近8天）；/15min 台虹 短 → 極短線（近3天）"),
    ("watch", "加入觀察清單，例：/watch 2408 或 /watch 南亞科"),
    ("unwatch", "移出觀察清單，例：/unwatch 2408"),
    ("list", "查看觀察清單"),
    ("scan", "立即掃描觀察清單（🆕 = 新訊號）"),
    ("predict", "產出今日做多/做空 Top 10 預測名單（Excel）"),
    ("review", "檢核 20 天前的預測 vs 實際表現（Excel）"),
    ("start", "開始使用"),
]


async def _register_commands(app: Application):
    """啟動時把指令選單登記到 Telegram；失敗不影響 bot 運作"""
    from telegram import BotCommand
    try:
        await app.bot.set_my_commands([BotCommand(c, d) for c, d in BOT_COMMANDS])
        logger.info(f"Registered {len(BOT_COMMANDS)} bot commands")
    except Exception as e:
        logger.warning(f"set_my_commands failed: {e}")


def main():
    """Bot 主程式"""
    if not BOT_TOKEN:
        logger.error("BOT_TOKEN not set!")
        return

    if not FINMIND_TOKEN:
        logger.warning("FINMIND_TOKEN not set! FinMind 免費額度很低，建議設定 token 以取得較高的請求上限。")

    app = Application.builder().token(BOT_TOKEN).post_init(_register_commands).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("watch", watch))
    app.add_handler(CommandHandler("unwatch", unwatch))
    app.add_handler(CommandHandler("list", list_watch))
    app.add_handler(CommandHandler("scan", scan_watchlist))
    app.add_handler(CommandHandler("predict", predict_handler))
    app.add_handler(CommandHandler("review", review_handler))
    app.add_handler(CommandHandler(list(INTRADAY_COMMANDS), intraday_analyze))

    init_engine(FINMIND_TOKEN)
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, analyze_stock))

    scheduler = AsyncIOScheduler(timezone='Asia/Taipei')
    scheduler.add_job(auto_scan, 'cron', day_of_week='mon-fri',
                      hour=SCAN_HOUR, minute=SCAN_MINUTE, args=[app], id='daily_scan',
                      misfire_grace_time=3600, coalesce=True)
    logger.info(f"Daily scan scheduled at Mon-Fri {SCAN_HOUR}:{SCAN_MINUTE:02d} Asia/Taipei")

    if INTRADAY_ALERTS:
        scheduler.add_job(intraday_alert, 'cron', day_of_week='mon-fri', hour='9-13',
                          minute=f'*/{INTRADAY_INTERVAL_MIN}', args=[app], id='intraday_alert',
                          coalesce=True, max_instances=1)
        logger.info(f"Intraday alerts every {INTRADAY_INTERVAL_MIN} min (09:00-13:30)")

    if LIVE_BARS:
        # 盤中自己用快照組今天的 1 分K（FinMind 分K收盤後才更新，見 live_bars.py）
        rec = init_recorder(DATA_DIR, FINMIND_TOKEN)
        scheduler.add_job(_poll_live, 'interval', seconds=10, args=[rec.poll_stocks, 'stocks'],
                          id='live_stocks', coalesce=True, max_instances=1)
        scheduler.add_job(_poll_live, 'interval', seconds=30, args=[rec.poll_futures, 'futures'],
                          id='live_futures', coalesce=True, max_instances=1)
        logger.info("Live 1-min bars: stocks every 10s (09:00-13:30), TX futures every 30s (day+night)")

    scheduler.start()

    logger.info("Bot starting...")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == '__main__':
    main()
