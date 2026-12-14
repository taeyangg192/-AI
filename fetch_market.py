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
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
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


def fetch_index_info(
    code: str, fallback_close: str = "-", fallback_change: str = "0.00%"
) -> dict[str, str]:
    url = f"https://finance.naver.com/sise/sise_index.naver?code={code}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        resp.encoding = resp.apparent_encoding or "euc-kr"
        html = resp.text

        now_match = re.search(r'id=["\']now_value["\'][^>]*>([^<]+)<', html)
        change_match = re.search(
            r'id=["\']change_value_and_rate["\'][^>]*>([\s\S]*?)</span>', html
        )

        close_val = now_match.group(1).strip() if now_match else ""
        change_raw = _clean_html(change_match.group(1)) if change_match else ""

        pct_match = re.search(r"([+-]?\d+(?:\.\d+)?%)", change_raw)
        pt_match = re.search(
            r"([+-]?\d[\d,]*(?:\.\d+)?)", change_raw.split("%")[0]
        )

        if close_val and pct_match:
            pct_str = pct_match.group(1)
            if not pct_str.startswith(("+", "-")):
                if "하락" in change_raw or "-" in change_raw:
                    pct_str = f"-{pct_str}"
                else:
                    pct_str = f"+{pct_str}"

            pt_str = pt_match.group(1) if pt_match else ""
            change_display = f"{pct_str} ({pt_str}pt)" if pt_str else pct_str
            return {"close": close_val, "change": change_display}
    except Exception as e:
        print(f"[{code}] 지수 조회 경고: {e}")

    return {"close": fallback_close, "change": fallback_change}


def fetch_news_items(is_weekend: bool, limit_per_feed: int = 6) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    seen_titles: set[str] = set()
    category_label = "주말이슈" if is_weekend else "마감뉴스"

    for source_name, feed_url in RSS_FEEDS:
        try:
            resp = requests.get(feed_url, headers=HEADERS, timeout=12)
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            channel = root.find("channel")
            if channel is None:
                continue

            count = 0
            for entry in channel.findall("item"):
                raw_title = entry.findtext("title") or ""
                title = _clean_html(raw_title)
                if not title or title in seen_titles:
                    continue
                seen_titles.add(title)

                raw_desc = entry.findtext("description") or ""
                summary = _clean_html(raw_desc)[:140]
                pub_date = _clean_html(entry.findtext("pubDate") or "")

                items.append({
                    "source": source_name,
                    "category": category_label,
                    "title": title,
                    "summary": summary,
                    "pubDate": pub_date,
                })
                count += 1
                if count >= limit_per_feed:
                    break
        except Exception as e:
            print(f"[{source_name}] RSS 수집 경고: {e}")

    return items[:15]


def _fetch_naver_sise(sosok: int, market_label: str) -> pd.DataFrame:
    all_rows: list[dict[str, Any]] = []

    for page in range(1, 15):
        url = f"https://finance.naver.com/sise/sise_market_sum.naver?sosok={sosok}&page={page}"
        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            resp.
