import json
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import requests
from google import genai
from pydantic import BaseModel, Field

KST = ZoneInfo("Asia/Seoul")
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
        "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1"
    ),
    "Referer": "https://m.stock.naver.com/",
    "Accept": "application/json, text/plain, */*",
}

RSS_FEEDS = [
    ("연합뉴스 증시", "https://www.yna.co.kr/rss/market.xml"),
    ("연합뉴스 경제", "https://www.yna.co.kr/rss/economy.xml"),
]

MODEL_CANDIDATES = [
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
]


class StockItem(BaseModel):
    name: str
    market: str
    pct: str
    isUp: bool
    signalTag: str = Field(description="눌림·매집 선점, 수급 반전, 거래대금 주도, 급등·상한가 중 하나")
    priceZone: str = Field(description="횡보·눌림 구간, 전고점 돌파 시도, 단기 급등·과열 구간 등 실제 등락률에 맞는 위치")
    accumulationClue: str = Field(description="횡보/눌림 중 거래대금·체결강도, 프로그램 또는 연속 순매수 반전 단서")
    playPlan: str = Field(description="트레이더 관점 진입·관망 기준 한 줄")
    categories: list[str] = Field(description="turnover, gainer, limit, accumulation, foreign, inst 중 해당 항목")
    tags: list[str]
    summary: str
    reason: str
    chart: str
    news: str
    peers: list[str] = Field(default_factory=list)


class SectorGroup(BaseModel):
    title: str
    badge: str = Field(default="대장주 → 후발주")
    summary: str = Field(default="대장주 및 후발주 수급 서열입니다.")
    items: list[str]


class NewsItem(BaseModel):
    title: str
    source: str
    category: str = Field(description="마감뉴스 또는 주말이슈")
    summary: str
    relatedStocks: list[str] = Field(default_factory=list, description="뉴스에서 언급된 관련 종목명")


class MarketReport(BaseModel):
    dateLabel: str
    kospiClose: str
    kospiChange: str
    kosdaqClose: str
    kosdaqChange: str
    topTheme: str
    moneyFlowSummary: str
    supplyNote: str
    foreignTop: list[str] = Field(default_factory=list)
    instTop: list[str] = Field(default_factory=list)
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
    s = s.replace("상승", "").replace("하락", "-").replace("백만", "").replace("억", "")
    try:
        return float(s)
    except Exception:
        return None


def fetch_index_info(
    code: str, fallback_close: str, fallback_change: str
) -> dict[str, str]:
    api_url = f"https://m.stock.naver.com/api/index/{code}/basic"
    try:
        resp = requests.get(api_url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        close_val = str(data.get("closePrice") or data.get("nowVal") or "").strip()
        ratio_raw = str(data.get("fluctuationsRatio") or "").strip()
        diff_raw = str(data.get("compareToPreviousClosePrice") or "").strip()
        code_name = str(data.get("compareToPreviousPrice", {}).get("name") or "")

        if close_val and close_val not in ("0", "0.00", "-", "조회 대기"):
            ratio_num = _parse_num(ratio_raw)
            if ratio_num is not None:
                if code_name in ("FALLING", "LOWER_LIMIT") and ratio_num > 0:
                    ratio_num = -ratio_num
                pct_str = f"{ratio_num:+.2f}%"
            else:
                pct_str = ratio_raw

            if diff_raw:
                diff_num = _parse_num(diff_raw)
                if diff_num is not None:
                    if code_name in ("FALLING", "LOWER_LIMIT") and diff_num > 0:
                        diff_num = -diff_num
                    change_str = f"{pct_str} ({diff_num:+.2f}pt)"
                else:
                    change_str = f"{pct_str} ({diff_raw}pt)"
            else:
                change_str = pct_str

            return {"close": close_val, "change": change_str}
    except Exception as e:
        print(f"[{code}] 지수 조회 오류: {e}")

    return {"close": fallback_close, "change": fallback_change}


def _fetch_naver_mobile_rank(rank_type: str, market: str, page_size: int = 20) -> list[dict[str, Any]]:
    url = f"https://m.stock.naver.com/api/stocks/{rank_type}/{market}?page=1&pageSize={page_size}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        items = data.get("stocks") if isinstance(data, dict) else []
        results: list[dict[str, Any]] = []
        for it in items or []:
            name = str(it.get("stockName") or "").strip()
            if not name:
                continue
            close_p = str(it.get("closePrice") or "").strip()
            ratio = _parse_num(it.get("fluctuationsRatio"))
            code_name = str(it.get("compareToPreviousPrice", {}).get("name") or "")
            if ratio is not None and code_name in ("FALLING", "LOWER_LIMIT")
