import os
import json
import time
import smtplib
import requests
import feedparser
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from urllib.parse import quote
from google import genai

# ================= 設定區（從 GitHub Secrets 讀取） =================
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GMAIL_USER = os.environ.get("GMAIL_USER", "")
GMAIL_APP_PASSWORD = os.environ.get("GMAIL_APP_PASSWORD", "")
RECIPIENT_EMAIL = os.environ.get("RECIPIENT_EMAIL", GMAIL_USER)

# Gemini 模型輪替（避免單一模型塞車或額度限制）
GEMINI_MODELS = ["gemini-2.5-flash", "gemini-2.0-flash"]

# ================= 1. 抓取 TWSE / TPEx 官方當日資料 =================
def fetch_twse_daily():
    """抓取上市股票當日收盤價與三大法人"""
    url_price = "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"
    url_inst = "https://www.twse.com.tw/rwd/zh/fund/T86?response=json&selectType=ALLBUT0999"
    
    stocks = {}
    try:
        r = requests.get(url_price, timeout=15)
        for item in r.json():
            code = item.get("Code", "").strip()
            name = item.get("Name", "").strip()
            if len(code) != 4 or not code.isdigit():
                continue
            try:
                close_p = float(str(item.get("ClosingPrice", "0")).replace(",", ""))
                vol_shares = float(str(item.get("TradeVolume", "0")).replace(",", ""))
                turnover = float(str(item.get("TradeValue", "0")).replace(",", ""))
            except ValueError:
                continue
            if close_p > 10:  # 第一層：排除 10 元以下
                stocks[code] = {
                    "code": code,
                    "name": name,
                    "market": "TWSE",
                    "yf_ticker": f"{code}.TW",
                    "close": close_p,
                    "vol_lots": vol_shares / 1000.0,
                    "turnover": turnover,
                    "foreign_net": 0,
                    "trust_net": 0,
                    "inst_net": 0,
                }
    except Exception as e:
        print(f"TWSE 股價抓取失敗: {e}")

    try:
        r_inst = requests.get(url_inst, timeout=15)
        data = r_inst.json().get("data", [])
        for row in data:
            code = str(row[0]).strip()
            if code in stocks:
                try:
                    foreign = float(str(row[4]).replace(",", "")) / 1000.0
                    trust = float(str(row[10]).replace(",", "")) / 1000.0
                    total = float(str(row[18]).replace(",", "")) / 1000.0
                    stocks[code]["foreign_net"] = round(foreign, 1)
                    stocks[code]["trust_net"] = round(trust, 1)
                    stocks[code]["inst_net"] = round(total, 1)
                except Exception:
                    pass
    except Exception as e:
        print(f"TWSE 三大法人抓取失敗: {e}")

    return stocks


def fetch_tpex_daily():
    """抓取上櫃股票當日收盤價與三大法人"""
    url_price = "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes"
    stocks = {}
    try:
        r = requests.get(url_price, timeout=15)
        for item in r.json():
            code = item.get("SecuritiesCompanyCode", "").strip()
            name = item.get("CompanyName", "").strip()
            if len(code) != 4 or not code.isdigit():
                continue
            try:
                close_p = float(str(item.get("Close", "0")).replace(",", ""))
                vol_shares = float(str(item.get("TradingShares", "0")).replace(",", ""))
                turnover = float(str(item.get("TransactionAmount", "0")).replace(",", ""))
            except ValueError:
                continue
            if close_p > 10:
                stocks[code] = {
                    "code": code,
                    "name": name,
                    "market": "TPEx",
                    "yf_ticker": f"{code}.TWO",
                    "close": close_p,
                    "vol_lots": vol_shares / 1000.0,
                    "turnover": turnover,
                    "foreign_net": 0,
                    "trust_net": 0,
                    "inst_net": 0,
                }
    except Exception as e:
        print(f"TPEx 股價抓取失敗: {e}")

    return stocks


# ================= 2. 技術面、籌碼比與風報比計算 =================
def analyze_stock(info):
    ticker = info["yf_ticker"]
    try:
        df = yf.Ticker(ticker).history(period="4mo")
        if df is None or len(df) < 62:
            return None

        close = df["Close"]
        high = df["High"]
        low = df["Low"]
        open_p = df["Open"]
        vol = df["Volume"] / 1000.0  # 轉為張數

        curr_close = float(close.iloc[-1])
        curr_open = float(open_p.iloc[-1])
        curr_low = float(low.iloc[-1])
        curr_vol = float(vol.iloc[-1])

        ma5 = float(close.rolling(5).mean().iloc[-1])
        ma10 = float(close.rolling(10).mean().iloc[-1])
        ma20 = float(close.rolling(20).mean().iloc[-1])
        ma20_prev5 = float(close.rolling(20).mean().iloc[-6])
        ma60 = float(close.rolling(60).mean().iloc[-1])
        vol_ma5 = float(vol.rolling(5).mean().iloc[-1])
        turnover_ma5 = float((close * df["Volume"]).rolling(5).mean().iloc[-1])

        # --- 第一層：防雷硬門檻 ---
        if curr_close <= 10:
            return None
        if not (vol_ma5 > 300 or turnover_ma5 > 30_000_000):  # 零股雙條件流動性
            return None
        if curr_close <= ma20:  # 站穩月線底線
            return None

        bias20 = (curr_close - ma20) / ma20 * 100
        bias60 = (curr_close - ma60) / ma60 * 100
        if bias20 >= 15 or bias60 >= 30:  # 防追高乖離率
            return None

        # --- 籌碼面初步評分 (滿分 40，先以官方三大法人佔成交量比計算) ---
        inst_net = info["inst_net"]
        trust_net = info["trust_net"]
        foreign_net = info["foreign_net"]
        inst_ratio = (inst_net / curr_vol * 100) if curr_vol > 0 else 0
        trust_ratio = (trust_net / curr_vol * 100) if curr_vol > 0 else 0

        chip_score = 0
        if inst_ratio >= 15:
            chip_score += 25
        elif inst_ratio >= 10:
            chip_score += 20
        elif inst_ratio >= 5:
            chip_score += 12
        elif inst_ratio > 0:
            chip_score += 5

        if trust_net > 0 and trust_ratio >= 5:
            chip_score += 10
        elif trust_net > 0:
            chip_score += 5
        # 外資與投信明顯對作且三大法人淨賣超 -> 不給額外加分
        if trust_net > 0 and foreign_net < 0 and inst_net < 0:
            chip_score = max(0, chip_score - 5)

        chip_score = min(40, chip_score)

        # --- 技術面評分 (滿分 30) ---
        tech_score = 0
        ma20_slope = (ma20 - ma20_prev5) / ma20_prev5 * 100
        if ma5 > ma10 > ma20:
            tech_score += 5
        if ma20_slope > 1.0:
            tech_score += 5

        # 布林通道計算
        std20 = float(close.rolling(20).std().iloc[-1])
        bb_upper = ma20 + 2 * std20
        bb_width = (4 * std20) / ma20 * 100
        prev_std20 = float(close.rolling(20).std().iloc[-2])
        prev_ma20 = float(close.rolling(20).mean().iloc[-2])
        prev_bb_width = (4 * prev_std20) / prev_ma20 * 100

        high_20d = float(high.iloc[-21:-1].max())
        pattern_label = "盤整偏多"

        # A 型：突破發動型（布林開口/突破20日高點＋帶量＋月線乖離不大）
        if curr_vol > vol_ma5 * 1.5 and (curr_close > high_20d or (curr_close >= bb_upper and bb_width > prev_bb_width)) and bias20 < 10:
            tech_score += 15
            pattern_label = "🚀 突破發動（小哥布林開口）"
        # B 型：強勢回測型（量縮回測 10MA/20MA 不破收紅 K）
        elif curr_vol < vol_ma5 and (curr_low <= ma10 * 1.01 or curr_low <= ma20 * 1.02) and curr_close >= curr_open and curr_close > ma20:
            tech_score += 15
            pattern_label = "🛡️ 強勢回測（均線支撐）"

        # 乖離率安全加分 (5 分)
        if 0 <= bias20 <= 6:
            tech_score += 5
        elif 6 < bias20 <= 10:
            tech_score += 3

        # --- 防守價、前高停利價與風報比 > 2 計算 ---
        if "突破" in pattern_label:
            stop_loss = round(min(curr_low, ma10), 2)
        else:
            stop_loss = round(min(ma20, curr_low), 2)
        if stop_loss >= curr_close:
            stop_loss = round(curr_close * 0.95, 2)

        high_60d = float(high.iloc[-61:-1].max())
        if high_60d > curr_close * 1.03:
            target_price = round(high_60d, 2)
            target_note = "近60日前高壓力"
        else:
            # 創高無壓力時以等幅空間估算 15%
            target_price = round(curr_close * 1.15, 2)
            target_note = "創高波段目標(+15%)"

        risk = curr_close - stop_loss
        reward = target_price - curr_close
        rr_ratio = round(reward / risk, 2) if risk > 0 else 0

        # 基礎總分 (滿分 70，剩下 30 分為基本面 15 + 消息面 15)
        base_score = chip_score + tech_score

        return {
            **info,
            "close": round(curr_close, 2),
            "vol_lots": round(curr_vol, 0),
            "vol_ma5": round(vol_ma5, 0),
            "ma5": round(ma5, 2),
            "ma10": round(ma10, 2),
            "ma20": round(ma20, 2),
            "bias20": round(bias20, 2),
            "ma20_slope": round(ma20_slope, 2),
            "inst_ratio": round(inst_ratio, 1),
            "trust_ratio": round(trust_ratio, 1),
            "chip_score": chip_score,
            "tech_score": tech_score,
            "base_score": base_score,
            "pattern": pattern_label,
            "stop_loss": stop_loss,
            "target_price": target_price,
            "target_note": target_note,
            "rr_ratio": rr_ratio,
        }
    except Exception:
        return None


# ================= 3. 抓取 Google News RSS 與 Gemini API 評分 =================
def fetch_news_titles(stock_name, stock_code):
    query = quote(f"{stock_code} {stock_name}")
    url = f"https://news.google.com/rss/search?q={query}&hl=zh-TW&gl=TW&ceid=TW:zh-Hant"
    try:
        feed = feedparser.parse(url)
        titles = [entry.title for entry in feed.entries[:5]]
        return titles
    except Exception:
        return []


def score_news_with_gemini(candidates):
    if not GEMINI_API_KEY:
        for c in candidates:
            c["news_score"] = 10
            c["news_summary"] = "未設定 GEMINI_API_KEY，略過 AI 新聞分析。"
        return candidates

    client = genai.Client(api_key=GEMINI_API_KEY)
    news_payload = []
    for c in candidates:
        titles = fetch_news_titles(c["name"], c["code"])
        news_payload.append({
            "code": c["code"],
            "name": c["name"],
            "pattern": c["pattern"],
            "inst_net": c["inst_net"],
            "news": titles
        })

    prompt = f"""
你是台股專業波段分析師。請根據以下 {len(news_payload)} 檔股票近 7 日的新聞標題，為每檔股票評分「消息面與基本面催化（0 到 30 分）」，並用繁體中文給出 1~2 句精簡的題材與風險摘要（標註是否搭上 AI/半導體/主流族群，或有無利多出盡/負面公告風險）。

請嚴格回傳 JSON 陣列格式，不要包含任何 Markdown 標記或額外文字，格式如下：
[
  {{"code": "2330", "score": 25, "summary": "受惠先進封裝需求強勁，無明顯負面消息。"}}
]

資料如下：
{json.dumps(news_payload, ensure_ascii=False)}
"""

    for model_name in GEMINI_MODELS:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            text = resp.text.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            ai_results = json.loads(text)
            ai_map = {str(item["code"]): item for item in ai_results}
            for c in candidates:
                item = ai_map.get(c["code"], {})
                c["news_score"] = int(item.get("score", 15))
                c["news_summary"] = item.get("summary", "無近期重大新聞。")
            return candidates
        except Exception as e:
            print(f"模型 {model_name} 失敗，嘗試下一個: {e}")

    for c in candidates:
        c["news_score"] = 15
        c["news_summary"] = "AI 分析暫時忙碌，採預設中性評分。"
    return candidates


# ================= 4. 產生 HTML 日報並寄出 Gmail =================
def build_html_report(top10, total_passed, market_warning):
    today_str = datetime.now().strftime("%Y-%m-%d")
    rows_html = ""
    for i, s in enumerate(top10, 1):
        cmoney_url = f"https://www.cmoney.tw/finance/f00025.aspx?s={s['code']}"
        rr_badge = f"<span style='color:#0a7d33;font-weight:bold;'>{s['rr_ratio']} ✅</span>" if s["rr_ratio"] >= 2 else f"<span style='color:#c0392b;'>{s['rr_ratio']} ⚠️</span>"
        rows_html += f"""
        <tr style="border-bottom:1px solid #e0e0e0;">
            <td style="padding:10px;text-align:center;font-weight:bold;">{i}</td>
            <td style="padding:10px;">
                <a href="{cmoney_url}" target="_blank" style="color:#1a73e8;text-decoration:none;font-weight:bold;">
                    {s['code']} {s['name']}
                </a><br>
                <span style="font-size:12px;color:#555;">{s['pattern']}</span>
            </td>
            <td style="padding:10px;text-align:center;font-weight:bold;color:#d35400;">{s['total_score']} 分</td>
            <td style="padding:10px;font-size:13px;">
                現價: <b>{s['close']}</b><br>
                防守價: <b>{s['stop_loss']}</b><br>
                停利參考: <b>{s['target_price']}</b><br>
                <span style="font-size:11px;color:#777;">({s['target_note']})</span>
            </td>
            <td style="padding:10px;text-align:center;">{rr_badge}</td>
            <td style="padding:10px;font-size:12px;">
                三大法人: <b>{s['inst_net']}</b> 張 ({s['inst_ratio']}%)<br>
                投信: <b>{s['trust_net']}</b> 張<br>
                月線乖離: {s['bias20']}%
            </td>
            <td style="padding:10px;font-size:12px;color:#333;">{s['news_summary']}</td>
        </tr>
        """

    warning_html = ""
    if market_warning:
        warning_html = f"""
        <div style="background:#fff3cd;border-left:5px solid #ffc107;padding:12px;margin-bottom:16px;font-size:14px;">
            <b>{market_warning}</b>
        </div>
        """

    return f"""
    <html>
    <body style="font-family:Arial,Microsoft JhengHei,sans-serif;color:#222;line-height:1.5;">
        <h2 style="color:#1a73e8;border-bottom:2px solid #1a73e8;padding-bottom:6px;">
            📈 每日台股波段 Top 10 觀察清單 ({today_str})
        </h2>
        <p style="font-size:13px;color:#555;">
            今日通過第一層多頭防雷門檻（站上 20MA、流動性合格、乖離未過熱）共 <b>{total_passed}</b> 檔。點擊股票名稱可直接跳轉<b>籌碼 K 線</b>檢視線圖與分點。
        </p>
        {warning_html}
        <table style="width:100%;border-collapse:collapse;font-size:14px;">
            <thead>
                <tr style="background:#f1f5f9;border-bottom:2px solid #cbd5e1;">
                    <th style="padding:8px;">排名</th>
                    <th style="padding:8px;text-align:left;">股票 / 型態</th>
                    <th style="padding:8px;">總分</th>
                    <th style="padding:8px;text-align:left;">關鍵價位參考</th>
                    <th style="padding:8px;">風報比</th>
                    <th style="padding:8px;text-align:left;">籌碼與均線</th>
                    <th style="padding:8px;text-align:left;">AI 消息面摘要</th>
                </tr>
            </thead>
            <tbody>
                {rows_html}
            </tbody>
        </table>
        <p style="font-size:12px;color:#888;margin-top:16px;">
            ※ 本報告為自動化量化篩選工具產出，僅供個人研究參考，不構成任何投資建議。進場前請務必確認盤勢與自身停損紀律。
        </p>
    </body>
    </html>
    """


def send_email(subject, html_body):
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = GMAIL_USER
    msg["To"] = RECIPIENT_EMAIL
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(GMAIL_USER, GMAIL_APP_PASSWORD)
        server.sendmail(GMAIL_USER, RECIPIENT_EMAIL, msg.as_string())
    print("Email 寄送成功！")


def main():
    print("開始抓取 TWSE 與 TPEx 當日收盤與法人資料...")
    stocks = fetch_twse_daily()
    tpex_stocks = fetch_tpex_daily()
    stocks.update(tpex_stocks)
    print(f"初步取得 {len(stocks)} 檔超過 10 元之上市櫃股票")

    # 為了節省執行時間，優先挑出有成交量且法人偏多或成交額高的前 250 檔進行 yfinance 歷史 K 線掃描
    sorted_initial = sorted(
        stocks.values(),
        key=lambda x: (x["inst_net"] > 0, x["turnover"]),
        reverse=True
    )[:250]

    passed = []
    for idx, info in enumerate(sorted_initial):
        res = analyze_stock(info)
        if res:
            passed.append(res)
        if (idx + 1) % 50 == 0:
            print(f"已掃描 {idx + 1}/{len(sorted_initial)} 檔，目前合格 {len(passed)} 檔")

    total_passed = len(passed)
    print(f"第一層合格總數: {total_passed} 檔")

    # 市場溫度計警示
    market_warning = ""
    if total_passed < 15:
        market_warning = "⚠️ 今日符合多頭條件的股票極少，代表盤勢偏弱，建議提高現金比重、多看少做！"

    # 取基礎分數前 20 檔進入 AI 消息面分析
    passed.sort(key=lambda x: x["base_score"], reverse=True)
    candidates = passed[:20]

    if candidates:
        candidates = score_news_with_gemini(candidates)
        for c in candidates:
            c["total_score"] = c["base_score"] + c.get("news_score", 0)
        candidates.sort(key=lambda x: (x["total_score"], x["rr_ratio"]), reverse=True)

    top10 = candidates[:10]
    html = build_html_report(top10, total_passed, market_warning)
    today_str = datetime.now().strftime("%Y-%m-%d")
    send_email(f"📈 台股波段 Top 10 觀察清單 ({today_str})", html)


if __name__ == "__main__":
    main()
