import os
import json
import time
import smtplib
import requests
import feedparser
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.application import MIMEApplication
from urllib.parse import quote
from google import genai
from weasyprint import HTML

# ================= 設定區（從 GitHub Secrets 讀取） =================
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GMAIL_USER = os.environ.get("GMAIL_USER", "").strip()
GMAIL_APP_PASSWORD = os.environ.get("GMAIL_APP_PASSWORD", "").replace(" ", "").strip()
RECIPIENT_EMAIL = os.environ.get("RECIPIENT_EMAIL", GMAIL_USER).strip()

GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

# ================= 0. 抓取大盤加權指數 (^TWII) 位階 =================
def fetch_taiex_status():
    try:
        df = yf.Ticker("^TWII").history(period="3mo")
        if df is not None and len(df) >= 22:
            close = df["Close"]
            curr = float(close.iloc[-1])
            prev = float(close.iloc[-2])
            ma20 = float(close.rolling(20).mean().iloc[-1])
            chg = curr - prev
            chg_pct = (chg / prev) * 100
            status = "站上月線（多方格局）" if curr >= ma20 else "跌破月線（震盪偏空）"
            return {
                "close": round(curr, 2),
                "chg": round(chg, 2),
                "chg_pct": round(chg_pct, 2),
                "ma20": round(ma20, 2),
                "status": status,
                "above_ma20": curr >= ma20,
            }
    except Exception as e:
        print(f"大盤指數抓取失敗: {e}")
    return None

# ================= 1. 抓取 TWSE / TPEx 官方當日資料（含重試機制） =================
def get_json_with_retry(url, retries=3, timeout=35):
    for i in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            if r.status_code == 200:
                return r.json()
        except Exception as e:
            print(f"連線 {url} 第 {i+1} 次失敗: {e}")
            time.sleep(2)
    return None

def fetch_twse_daily():
    url_price = "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"
    url_inst = "https://www.twse.com.tw/rwd/zh/fund/T86?response=json&selectType=ALLBUT0999"
    stocks = {}

    data_price = get_json_with_retry(url_price)
    if data_price:
        for item in data_price:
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
            if close_p > 10:
                stocks[code] = {
                    "code": code,
                    "name": name,
                    "market": "上市",
                    "yf_ticker": f"{code}.TW",
                    "close": close_p,
                    "vol_lots": vol_shares / 1000.0,
                    "turnover": turnover,
                    "foreign_net": 0.0,
                    "trust_net": 0.0,
                    "inst_net": 0.0,
                }

    data_inst = get_json_with_retry(url_inst)
    if data_inst and "data" in data_inst:
        for row in data_inst.get("data", []):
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
    return stocks

def fetch_tpex_daily():
    url_price = "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes"
    stocks = {}
    data_price = get_json_with_retry(url_price, retries=3, timeout=40)
    if data_price:
        for item in data_price:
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
                    "market": "上櫃",
                    "yf_ticker": f"{code}.TWO",
                    "close": close_p,
                    "vol_lots": vol_shares / 1000.0,
                    "turnover": turnover,
                    "foreign_net": 0.0,
                    "trust_net": 0.0,
                    "inst_net": 0.0,
                }
    else:
        print("TPEx 股價三次重試皆失敗，本次僅掃描上市股。")
    return stocks

# ================= 2. 籌碼面(40)、技術面(30)、風報比與「過關條件明細」 =================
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
        vol = df["Volume"] / 1000.0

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
        if not (vol_ma5 > 300 or turnover_ma5 > 30_000_000):
            return None
        if curr_close <= ma20:
            return None

        bias20 = (curr_close - ma20) / ma20 * 100
        bias60 = (curr_close - ma60) / ma60 * 100
        if bias20 >= 15 or bias60 >= 30:
            return None

        criteria_list = [
            f"站上20MA({round(ma20, 1)})、5日均量{round(vol_ma5)}張",
            f"乖離20MA {round(bias20, 1)}% / 60MA {round(bias60, 1)}% 未過熱"
        ]

        # --- 籌碼面評分（滿分 40） ---
        inst_net = info["inst_net"]
        trust_net = info["trust_net"]
        foreign_net = info["foreign_net"]
        inst_ratio = (inst_net / curr_vol * 100) if curr_vol > 0 else 0
        trust_ratio = (trust_net / curr_vol * 100) if curr_vol > 0 else 0

        chip_score = 0
        if inst_ratio >= 15:
            chip_score += 25
            criteria_list.append(f"法人買超佔量{round(inst_ratio, 1)}% (+25)")
        elif inst_ratio >= 10:
            chip_score += 20
            criteria_list.append(f"法人買超佔量{round(inst_ratio, 1)}% (+20)")
        elif inst_ratio >= 5:
            chip_score += 12
            criteria_list.append(f"法人買超佔量{round(inst_ratio, 1)}% (+12)")
        elif inst_ratio > 0:
            chip_score += 5
            criteria_list.append(f"法人買超佔量{round(inst_ratio, 1)}% (+5)")

        if trust_net > 0 and trust_ratio >= 5:
            chip_score += 10
            criteria_list.append(f"投信買超佔量{round(trust_ratio, 1)}% (+10)")
        elif trust_net > 0:
            chip_score += 5
            criteria_list.append(f"投信買超{round(trust_net, 1)}張 (+5)")

        if trust_net > 0 and foreign_net > 0:
            chip_tag = "土洋同買"
            chip_score += 5
            criteria_list.append("土洋同買 (+5)")
        elif trust_net > 0 and foreign_net < 0:
            chip_tag = "投買外賣"
            if inst_net < 0:
                chip_score = max(0, chip_score - 5)
                criteria_list.append("三大法人合計賣超 (-5)")
        elif foreign_net > 0 and trust_net <= 0:
            chip_tag = "外資主導"
        else:
            chip_tag = "籌碼中性"

        chip_score = min(40, chip_score)

        # --- 技術面評分（滿分 30） ---
        tech_score = 0
        ma20_slope = (ma20 - ma20_prev5) / ma20_prev5 * 100
        if ma5 > ma10 > ma20:
            tech_score += 5
            criteria_list.append("均線多頭5>10>20MA (+5)")
        if ma20_slope > 1.0:
            tech_score += 5
            criteria_list.append(f"20MA斜率+{round(ma20_slope, 1)}% (+5)")

        std20 = float(close.rolling(20).std().iloc[-1])
        bb_upper = ma20 + 2 * std20
        bb_width = (4 * std20) / ma20 * 100
        prev_std20 = float(close.rolling(20).std().iloc[-2])
        prev_ma20 = float(close.rolling(20).mean().iloc[-2])
        prev_bb_width = (4 * prev_std20) / prev_ma20 * 100

        high_20d = float(high.iloc[-21:-1].max())
        pattern_label = "盤整偏多"

        if curr_vol > vol_ma5 * 1.5 and (curr_close > high_20d or (curr_close >= bb_upper and bb_width > prev_bb_width)) and bias20 < 10:
            tech_score += 15
            pattern_label = "突破發動（布林開口）"
            criteria_list.append("量增突破20日高/布林上軌 (+15)")
        elif curr_vol < vol_ma5 and (curr_low <= ma10 * 1.01 or curr_low <= ma20 * 1.02) and curr_close >= curr_open and curr_close > ma20:
            tech_score += 15
            pattern_label = "強勢回測（均線支撐）"
            criteria_list.append("量縮回測均線收紅 (+15)")

        if 0 <= bias20 <= 6:
            tech_score += 5
            criteria_list.append("月線乖離0~6% (+5)")
        elif 6 < bias20 <= 10:
            tech_score += 3
            criteria_list.append("月線乖離6~10% (+3)")

        tech_score = min(30, tech_score)

        # --- 防守價、前高停利價與風報比 >= 2 硬篩選 ---
        if "突破" in pattern_label:
            stop_loss = round(min(curr_low, ma10), 2)
        else:
            stop_loss = round(min(ma20, curr_low), 2)
        if stop_loss >= curr_close:
            stop_loss = round(curr_close * 0.95, 2)

        high_60d = float(high.iloc[-61:-1].max())
        if high_60d > curr_close * 1.03:
            target_price = round(high_60d, 2)
            target_note = "近60日前高"
        else:
            target_price = round(curr_close * 1.15, 2)
            target_note = "創高目標(+15%)"

        risk = curr_close - stop_loss
        reward = target_price - curr_close
        rr_ratio = round(reward / risk, 2) if risk > 0 else 0

        if rr_ratio < 2.0:
            return None

        criteria_list.append(f"風報比 {rr_ratio} ≥ 2.0")
        base_score = chip_score + tech_score

        return {
            **info,
            "close": round(curr_close, 2),
            "vol_lots": round(curr_vol, 0),
            "vol_ma5": round(vol_ma5, 0),
            "ma20": round(ma20, 2),
            "bias20": round(bias20, 2),
            "ma20_slope": round(ma20_slope, 2),
            "inst_ratio": round(inst_ratio, 1),
            "trust_ratio": round(trust_ratio, 1),
            "chip_tag": chip_tag,
            "chip_score": chip_score,
            "tech_score": tech_score,
            "fund_score": 0,
            "news_score": 0,
            "base_score": base_score,
            "pattern": pattern_label,
            "stop_loss": stop_loss,
            "target_price": target_price,
            "target_note": target_note,
            "rr_ratio": rr_ratio,
            "criteria_list": criteria_list,
        }
    except Exception:
        return None

# ================= 3. 基本面評分（滿分 15：營收 YoY ＋ 近四季 EPS > 0） =================
def evaluate_fundamentals(candidates):
    for c in candidates:
        f_score = 0
        try:
            t_info = yf.Ticker(c["yf_ticker"]).info or {}
            eps = t_info.get("trailingEps")
            rev_g = t_info.get("revenueGrowth")  # 小數，如 0.25 代表 +25%

            if eps is not None and eps > 0:
                f_score += 7
                c["criteria_list"].append(f"近四季EPS {round(eps, 2)}>0 (+7)")
            elif eps is not None:
                c["criteria_list"].append(f"近四季EPS {round(eps, 2)} (虧損)")

            if rev_g is not None:
                rev_pct = round(rev_g * 100, 1)
                if rev_pct >= 20:
                    f_score += 8
                    c["criteria_list"].append(f"營收YoY +{rev_pct}% (+8)")
                elif rev_pct >= 10:
                    f_score += 5
                    c["criteria_list"].append(f"營收YoY +{rev_pct}% (+5)")
                elif rev_pct > 0:
                    f_score += 3
                    c["criteria_list"].append(f"營收YoY +{rev_pct}% (+3)")
                else:
                    c["criteria_list"].append(f"營收YoY {rev_pct}%")
        except Exception:
            pass
        c["fund_score"] = min(15, f_score)
    return candidates

# ================= 4. 公開新聞 RSS 與 Gemini API（滿分 15：優劣勢綜整） =================
def fetch_news_titles(stock_name, stock_code):
    query = quote(f"{stock_code} {stock_name}")
    url = f"https://news.google.com/rss/search?q={query}&hl=zh-TW&gl=TW&ceid=TW:zh-Hant"
    try:
        feed = feedparser.parse(url)
        return [entry.title for entry in feed.entries[:6]]
    except Exception:
        return []

def score_news_with_gemini(candidates):
    if not GEMINI_API_KEY:
        for c in candidates:
            c["news_score"] = 7
            c["news_pros"] = "未設定 GEMINI_API_KEY，略過 AI 分析。"
            c["news_cons"] = "無"
        return candidates

    client = genai.Client(api_key=GEMINI_API_KEY)
    news_payload = []
    for c in candidates:
        titles = fetch_news_titles(c["name"], c["code"])
        news_payload.append({
            "code": c["code"],
            "name": c["name"],
            "pattern": c["pattern"],
            "chip_tag": c["chip_tag"],
            "news": titles
        })

    prompt = f"""
你是台股專業波段分析師。請根據以下 {len(news_payload)} 檔股票近 7 日的公開新聞標題，進行兩件事：
1. 給予「消息面分數（0 到 15 分）」。
2. 用繁體中文簡要綜整該股公開新聞的「優勢（利多/題材催化）」與「劣勢（風險/利空/漲多雜音）」，各 1 句精簡說明；若新聞中無明顯風險請寫「暫無明顯負面新聞」。

請嚴格回傳 JSON 陣列格式，不要包含 Markdown 標記或額外文字，格式如下：
[
  {{"code": "2330", "score": 13, "pros": "受惠先進封裝需求強勁與營收創高。", "cons": "須留意匯率波動與地緣政治雜音。"}}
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
                c["news_score"] = min(15, max(0, int(item.get("score", 8))))
                c["news_pros"] = item.get("pros", "無近期重大利多新聞。")
                c["news_cons"] = item.get("cons", "暫無明顯負面新聞。")
            return candidates
        except Exception as e:
            print(f"模型 {model_name} 失敗，嘗試下一個: {e}")

    for c in candidates:
        c["news_score"] = 8
        c["news_pros"] = "AI 分析暫時忙碌，採預設中性評分。"
        c["news_cons"] = "請自行留意最新公告。"
    return candidates

# ================= 5. 產生 HTML 與 PDF 日報 =================
def build_html_report(top10, total_passed, taiex, market_warning, for_pdf=False):
    today_str = datetime.now().strftime("%Y-%m-%d")
    rows_html = ""
    for i, s in enumerate(top10, 1):
        cmoney_url = f"https://www.cmoney.tw/finance/f00025.aspx?s={s['code']}"
        tag_color = "#0a7d33" if s["chip_tag"] == "土洋同買" else ("#b45309" if s["chip_tag"] == "投買外賣" else "#475569")

        criteria_badges = "".join(
            f"<span style='display:inline-block;background:#fff7ed;border:1px solid #fed7aa;color:#9a3412;border-radius:3px;padding:1px 4px;margin:2px 2px 0 0;font-size:9px;'>✓ {c}</span>"
            for c in s.get("criteria_list", [])
        )

        rows_html += f"""
        <tr style="border-bottom:1px solid #e5e7eb;page-break-inside:avoid;">
            <td style="padding:9px 4px;text-align:center;font-weight:bold;vertical-align:top;">{i}</td>
            <td style="padding:9px 6px;vertical-align:top;">
                <a href="{cmoney_url}" target="_blank" style="color:#1a73e8;text-decoration:none;font-weight:bold;font-size:12px;">
                    {s['code']} {s['name']}
                </a>
                <span style="font-size:9px;color:#666;">[{s['market']}]</span><br>
                <span style="font-size:10px;color:#444;">{s['pattern']}</span>
            </td>
            <td style="padding:9px 4px;text-align:center;vertical-align:top;">
                <span style="font-weight:bold;color:#c2410c;font-size:13.5px;">{s['total_score']}</span><br>
                <span style="font-size:8.5px;color:#666;line-height:1.25;">
                    籌{s['chip_score']} 技{s['tech_score']}<br>基{s['fund_score']} 消{s['news_score']}
                </span>
            </td>
            <td style="padding:9px 6px;font-size:10.5px;line-height:1.45;vertical-align:top;">
                現價: <b>{s['close']}</b><br>
                防守: <b>{s['stop_loss']}</b><br>
                停利: <b>{s['target_price']}</b><br>
                <span style="font-size:9px;color:#666;">({s['target_note']})</span>
            </td>
            <td style="padding:9px 4px;text-align:center;font-weight:bold;color:#0a7d33;vertical-align:top;">{s['rr_ratio']}</td>
            <td style="padding:9px 6px;font-size:10px;line-height:1.45;vertical-align:top;">
                <span style="color:{tag_color};font-weight:bold;">[{s['chip_tag']}]</span><br>
                三大: <b>{s['inst_net']}</b>張 ({s['inst_ratio']}%)<br>
                投: <b>{s['trust_net']}</b> / 外: <b>{s['foreign_net']}</b><br>
                月線乖離: {s['bias20']}%
            </td>
            <td style="padding:9px 6px;font-size:10px;color:#333;line-height:1.4;vertical-align:top;">
                <div style="margin-bottom:3px;"><b style="color:#0a7d33;">▲ 優勢：</b>{s.get('news_pros', '')}</div>
                <div style="margin-bottom:5px;"><b style="color:#b91c1c;">▼ 劣勢：</b>{s.get('news_cons', '')}</div>
                <div>{criteria_badges}</div>
            </td>
        </tr>
        """

    taiex_html = ""
    if taiex:
        sign = "+" if taiex["chg"] >= 0 else ""
        t_color = "#0a7d33" if taiex["above_ma20"] else "#c0392b"
        taiex_html = f"""
        <div style="background:#fff3e6;border-left:5px solid #f59e0b;padding:8px 12px;margin-bottom:10px;font-size:11px;">
            <b>大盤溫度計（加權指數）</b>：收盤 <b>{taiex['close']}</b>（{sign}{taiex['chg']} / {sign}{taiex['chg_pct']}%）
            ｜ 20MA 月線：<b>{taiex['ma20']}</b>
            ｜ 位階：<span style="color:{t_color};font-weight:bold;">{taiex['status']}</span>
            ｜ 合格且風報比≥2：<b>{total_passed}</b> 檔
        </div>
        """

    warning_html = ""
    if market_warning:
        warning_html = f"""
        <div style="background:#fee2e2;border-left:5px solid #dc2626;padding:8px 12px;margin-bottom:10px;font-size:11px;color:#991b1b;">
            <b>{market_warning}</b>
        </div>
        """

    page_css = "@page { size: A4 landscape; margin: 10mm; }" if for_pdf else ""
    body_font = "font-family:'Noto Sans CJK TC','Microsoft JhengHei',Arial,sans-serif;"

    return f"""
    <html>
    <head>
        <meta charset="utf-8">
        <style>
            {page_css}
            body {{ {body_font} color:#222; line-height:1.4; margin:0; }}
            table {{ width:100%; border-collapse:collapse; font-size:10.5px; }}
            th {{ background:#ffedd5; color:#7c2d12; padding:7px 5px; border-bottom:2px solid #fdba74; text-align:left; }}
        </style>
    </head>
    <body>
        <h2 style="background:#ffedd5;color:#9a3412;padding:9px 14px;border-left:6px solid #ea580c;margin:0 0 10px 0;font-size:16.5px;">
            每日台股波段 Top 10 觀察清單 ({today_str})
        </h2>
        {taiex_html}
        {warning_html}
        <p style="font-size:10px;color:#555;margin:0 0 8px 0;">
            總分滿分 100 分（<b>籌碼 40＋技術 30＋基本 15＋消息 15</b>），並強制排除預估風報比 &lt; 2.0 之標的。右側完整列出公開新聞優劣勢綜整與該股陸續通過的篩選條件。
        </p>
        <table>
            <thead>
                <tr>
                    <th style="text-align:center;width:4%;">名次</th>
                    <th style="width:13%;">股票 / 型態</th>
                    <th style="text-align:center;width:7%;">總分/拆解</th>
                    <th style="width:11%;">關鍵價位參考</th>
                    <th style="text-align:center;width:5%;">風報比</th>
                    <th style="width:18%;">籌碼與均線</th>
                    <th style="width:42%;">公開新聞優劣勢綜整 ＆ 通過條件明細</th>
                </tr>
            </thead>
            <tbody>
                {rows_html}
            </tbody>
        </table>
        <p style="font-size:9.5px;color:#777;margin-top:12px;">
            ※ 本報告為自動化量化篩選工具產出，僅供個人研究參考，不構成任何投資建議。進場前請務必確認盤勢與自身停損紀律。
        </p>
    </body>
    </html>
    """

def send_email_with_pdf(subject, html_body, pdf_bytes, pdf_filename):
    msg = MIMEMultipart("mixed")
    msg["Subject"] = subject
    msg["From"] = GMAIL_USER
    msg["To"] = RECIPIENT_EMAIL

    msg.attach(MIMEText(html_body, "html", "utf-8"))

    pdf_part = MIMEApplication(pdf_bytes, _subtype="pdf")
    pdf_part.add_header("Content-Disposition", "attachment", filename=pdf_filename)
    msg.attach(pdf_part)

    with smtplib.SMTP("smtp.gmail.com", 587) as server:
        server.starttls()
        server.login(GMAIL_USER, GMAIL_APP_PASSWORD)
        server.sendmail(GMAIL_USER, RECIPIENT_EMAIL, msg.as_string())
    print("Email 與 PDF 附件寄送成功！")

def main():
    print("開始抓取大盤加權指數與上市櫃資料...")
    taiex = fetch_taiex_status()
    stocks = fetch_twse_daily()
    tpex_stocks = fetch_tpex_daily()
    stocks.update(tpex_stocks)
    print(f"初步取得 {len(stocks)} 檔超過 10 元之上市櫃股票")

    sorted_initial = sorted(
        stocks.values(),
        key=lambda x: (x["inst_net"] > 0, x["turnover"]),
        reverse=True
    )[:280]

    passed = []
    for idx, info in enumerate(sorted_initial):
        res = analyze_stock(info)
        if res:
            passed.append(res)
        if (idx + 1) % 70 == 0:
            print(f"已掃描 {idx + 1}/{len(sorted_initial)} 檔，合格且風報比≥2 共 {len(passed)} 檔")

    total_passed = len(passed)
    print(f"第一層＋風報比≥2 合格總數: {total_passed} 檔")

    market_warning = ""
    if total_passed < 15:
        market_warning = "⚠️ 今日符合多頭且風報比 ≥ 2 的股票偏少，建議提高現金比重、多看少做！"

    passed.sort(key=lambda x: x["base_score"], reverse=True)
    candidates = passed[:20]

    if candidates:
        candidates = evaluate_fundamentals(candidates)
        candidates = score_news_with_gemini(candidates)
        for c in candidates:
            c["total_score"] = c["chip_score"] + c["tech_score"] + c["fund_score"] + c["news_score"]
        candidates.sort(key=lambda x: (x["total_score"], x["rr_ratio"]), reverse=True)

    top10 = candidates[:10]
    today_str = datetime.now().strftime("%Y-%m-%d")

    email_html = build_html_report(top10, total_passed, taiex, market_warning, for_pdf=False)
    pdf_html = build_html_report(top10, total_passed, taiex, market_warning, for_pdf=True)
    pdf_bytes = HTML(string=pdf_html).write_pdf()
    pdf_filename = f"TW_Stock_Top10_{today_str}.pdf"

    send_email_with_pdf(f"📈 台股波段 Top 10 觀察清單 ({today_str})", email_html, pdf_bytes, pdf_filename)

if __name__ == "__main__":
    main()
