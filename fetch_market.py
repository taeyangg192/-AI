import json
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from io import StringIO
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from google import genai
from pydantic import BaseModel, Field

KST = ZoneInfo("Asia/Seoul")
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Referer": "https://finance.naver.com/",
}

RSS_FEEDS = [
    ("연합뉴스 증시", "https://www.yna.co.kr/rss/market.xml"),
    ("연합뉴스 경제", "https://www.yna.co.kr/rss/economy.xml"),
    ("한국경제 금융", "https://www.hankyung.com/feed/finance"),
]

MODEL_CANDIDATES = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
]


class StockItem(BaseModel):
    name: str
    market: str
    pct: str
    isUp: bool
    categories: list[str] = Field(description="turnover, gainer, limit 중 해당 항목")
    tags: list[str]
    summary: str
    reason: str
    chart: str
    news: str


class SectorGroup(BaseModel):
    title: str
    items: list[str]


class NewsItem(BaseModel):
    title: str
    source: str
    category: str = Field(description="마감뉴스 또는 주말이슈")
    summary: str


class MarketReport(BaseModel):
    dateLabel: str
    kospiClose: str
    kospiChange: str
    kosdaqClose: str
    kosdaqChange: str
    topTheme: str
    moneyFlowSummary: str
    stocks: list[StockItem]
    sectors: list[SectorGroup]
    news: list[NewsItem]


def _clean_html(text: str) -> str:
    cleaned = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", cleaned).strip()


def _parse_num(val: Any) -> float | None:
    if val is None:
        return None
    s = re.sub(r"[,%\s+]", "", str(val))
    s = s.replace("상승", "").replace("하락", "-")
    try:
        return float(s)
    except Exception:
        return None


def fetch_index_info(code: str, fallback_close: str, fallback_change: str) -> dict[str, str]:
    url = f"https://finance.naver.com/sise/sise_index.naver?code={code}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        resp.encoding = resp.apparent_encoding or "euc-kr"
        html = resp.text

        now_m = re.search(r'id=["\']now_value["\'][^>]*>([^<]+)<', html)
        chg_m = re.search(r'id=["\']change_value_and_rate["\'][^>]*>([\s\S]*?)</span>', html)

        close_val = now_m.group(1).strip() if now_m else ""
        chg_raw = _clean_html(chg_m.group(1)) if chg_m else ""

        pct_m = re.search(r"([+-]?\d+(?:\.\d+)?%)", chg_raw)
        pt_m = re.search(r"([+-]?\d[\d,]*(?:\.\d+)?)", chg_raw.split("%")[0])

        if close_val and pct_m:
            pct = pct_m.group(1)
            if not pct.startswith(("+", "-")):
                pct = ("-" if ("하락" in chg_raw or "-" in chg_raw) else "+") + pct
            pt = pt_m.group(1) if pt_m else ""
            change_str = f"{pct} ({pt}pt)" if pt else pct
            print(f"[{code}] 지수 조회 성공: {close_val} / {change_str}")
            return {"close": close_val, "change": change_str}
    except Exception as e:
        print(f"[{code}] 지수 조회 오류: {e}")

    return {"close": fallback_close, "change": fallback_change}


def _fetch_sise_page(sosok: int, market_label: str, page: int) -> list[dict[str, Any]]:
    url = f"https://finance.naver.com/sise/sise_market_sum.naver?sosok={sosok}&page={page}"
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding or "euc-kr"
    tables = pd.read_html(StringIO(resp.text))

    rows: list[dict[str, Any]] = []
    for tbl in tables:
        cols = [str(c).strip() for c in tbl.columns]
        if "종목명" not in cols:
            continue
        df = tbl.copy()
        df.columns = cols
        df = df.dropna(subset=["종목명"])

        amt_col = next((c for c in ["거래대금", "거래량", "전일거래량"] if c in df.columns), None)
        chg_col = next((c for c in ["등락률", "전일비"] if c in df.columns), None)
        prc_col = next((c for c in ["현재가", "체결가"] if c in df.columns), None)

        for _, r in df.iterrows():
            name = str(r.get("종목명", "")).strip()
            if not name or name in ("N", "합계", "nan", "None"):
                continue
            chg = _parse_num(r.get(chg_col)) if chg_col else 0.0
            amt = _parse_num(r.get(amt_col)) if amt_col else 0.0
            prc = _parse_num(r.get(prc_col)) if prc_col else None
            rows.append({
                "name": name,
                "market": market_label,
                "close": "" if prc is None else str(int(prc)),
                "chg_rate": 0.0 if chg is None else chg,
                "turnover": 0.0 if amt is None else amt,
            })
        if rows:
            break
    return rows


def fetch_market_stocks() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    all_rows: list[dict[str, Any]] = []
    for sosok, label in [(0, "KOSPI"), (1, "KOSDAQ")]:
        for page in range(1, 5):
            try:
                part = _fetch_sise_page(sosok, label, page)
                if not part:
                    break
                all_rows.extend(part)
            except Exception as e:
                print(f"[{label} p.{page}] 시세 수집 오류: {e}")
                break

    if not all_rows:
        print("경고: 네이버 시세 목록이 비어 있습니다.")
        return [], []

    df = pd.DataFrame(all_rows).drop_duplicates(subset=["name", "market"])
    print(f"총 시세 종목 수집 수: {len(df)}개")

    turn_df = df.sort_values(by="turnover", ascending=False).head(10)
    gain_df = df.sort_values(by="chg_rate", ascending=False).head(12)

    def fmt(sub: pd.DataFrame) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        for _, r in sub.iterrows():
            c = float(r["chg_rate"])
            out.append({
                "name": str(r["name"]),
                "market": str(r["market"]),
                "close": str(r["close"]),
                "chg_rate": f"{c:+.2f}%",
                "turnover": str(r["turnover"]),
            })
        return out

    return fmt(turn_df), fmt(gain_df)


def fetch_news_items(is_weekend: bool) -> list[dict[str, str]]:
    items: list[dict
