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
    categories: list[str] = Field(description="turnover, gainer, limit, foreign, inst 중 해당 항목")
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

            print(f"[{code}] 지수 조회 성공: {close_val} / {change_str}")
            return {"close": close_val, "change": change_str}
    except Exception as e:
        print(f"[{code}] 지수 조회 오류: {e}")

    return {"close": fallback_close, "change": fallback_change}


def _fetch_naver_mobile_rank(rank_type: str, market: str, page_size: int = 20) -> list[dict[str, Any]]:
    # rank_type: "quant" (거래상위) 또는 "up" (상승률상위)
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
            if ratio is not None and code_name in ("FALLING", "LOWER_LIMIT") and ratio > 0:
                ratio = -ratio
            amt = _parse_num(it.get("accumulatedTradingValue")) or 0.0
            results.append({
                "name": name,
                "market": market,
                "close": close_p,
                "chg_rate": 0.0 if ratio is None else ratio,
                "turnover": amt,
            })
        return results
    except Exception as e:
        print(f"[{market}/{rank_type}] 랭킹 조회 오류: {e}")
        return []


def _fetch_investor_top(investor_type: str, market: str, limit: int = 8) -> list[dict[str, Any]]:
    # investor_type: "foreign" (외국인) 또는 "organization" (기관)
    url = f"https://m.stock.naver.com/api/stocks/investor/{investor_type}/{market}?page=1&pageSize={limit}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=12)
        if resp.status_code != 200:
            return []
        data = resp.json()
        items = data.get("stocks") if isinstance(data, dict) else []
        out: list[dict[str, Any]] = []
        for it in items or []:
            name = str(it.get("stockName") or "").strip()
            if not name:
                continue
            ratio = _parse_num(it.get("fluctuationsRatio")) or 0.0
            code_name = str(it.get("compareToPreviousPrice", {}).get("name") or "")
            if code_name in ("FALLING", "LOWER_LIMIT") and ratio > 0:
                ratio = -ratio
            net_buy = str(it.get("netBuyAmount") or it.get("netBuyQuantity") or "").strip()
            out.append({
                "name": name,
                "market": market,
                "chg_rate": f"{ratio:+.2f}%",
                "net_buy": net_buy,
            })
        return out
    except Exception:
        return []


def fetch_market_stocks() -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, list[dict[str, str]]]]:
    turnover_pool: list[dict[str, Any]] = []
    gainer_pool: list[dict[str, Any]] = []

    for mkt in ("KOSPI", "KOSDAQ"):
        turnover_pool.extend(_fetch_naver_mobile_rank("quant", mkt, 20))
        gainer_pool.extend(_fetch_naver_mobile_rank("up", mkt, 20))

    turnover_dedup: dict[tuple[str, str], dict[str, Any]] = {}
    for r in turnover_pool:
        turnover_dedup[(r["name"], r["market"])] = r
    turn_sorted = sorted(turnover_dedup.values(), key=lambda x: x["turnover"], reverse=True)[:10]

    gainer_dedup: dict[tuple[str, str], dict[str, Any]] = {}
    for r in gainer_pool:
        gainer_dedup[(r["name"], r["market"])] = r
    gain_sorted = sorted(gainer_dedup.values(), key=lambda x: x["chg_rate"], reverse=True)[:12]

    foreign_list: list[dict[str, str]] = []
    inst_list: list[dict[str, str]] = []
    for mkt in ("KOSPI", "KOSDAQ"):
        for f_it in _fetch_investor_top("foreign", mkt, 5):
            foreign_list.append({
                "name": f_it["name"],
                "market": f_it["market"],
                "chg_rate": f_it["chg_rate"],
                "net_buy": f_it["net_buy"],
            })
        for i_it in _fetch_investor_top("organization", mkt, 5):
            inst_list.append({
                "name": i_it["name"],
                "market": i_it["market"],
                "chg_rate": i_it["chg_rate"],
                "net_buy": i_it["net_buy"],
            })

    print(
        f"수집 완료 -> 거래대금 {len(turn_sorted)}개, 상승률 {len(gain_sorted)}개, "
        f"외인 {len(foreign_list)}개, 기관 {len(inst_list)}개"
    )

    def fmt(sub: list[dict[str, Any]]) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        for r in sub:
            c = float(r["chg_rate"])
            amt_num = float(r["turnover"])
            amt_str = f"{int(amt_num):,}백만" if amt_num > 0 else "-"
            out.append({
                "name": str(r["name"]),
                "market": str(r["market"]),
                "close": str(r["close"]),
                "chg_rate": f"{c:+.2f}%",
                "turnover": amt_str,
            })
        return out

    return (
        fmt(turn_sorted),
        fmt(gain_sorted),
        {"foreign": foreign_list[:8], "institution": inst_list[:8]},
    )


def fetch_news_items(is_weekend: bool) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    seen: set[str] = set()
    cat = "주말이슈" if is_weekend else "마감뉴스"

    for
