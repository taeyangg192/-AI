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
    relatedStocks: list[str] = Field(default_factory=list, description="뉴스에서 언급된 관련 종목명")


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

        if close_val and close_val not in ("0", "0.00", "-"):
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

            print(f"[{code}] 모바일 API 지수 성공: {close_val} / {change_str}")
            return {"close": close_val, "change": change_str}
    except Exception as e:
        print(f"[{code}] 모바일 API 지수 오류: {e}")

    return {"close": fallback_close, "change": fallback_change}


def _fetch_naver_mobile_rank(rank_type: str, market: str, page_size: int = 20) -> list[dict[str, Any]]:
    # rank_type: "quant" (거래상위) 또는 "up" (상승률상위)
    # market: "KOSPI" 또는 "KOSDAQ"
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
        print(f"[{market}/{rank_type}] 모바일 API 랭킹 오류: {e}")
        return []


def fetch_market_stocks() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    turnover_pool: list[dict[str, Any]] = []
    gainer_pool: list[dict[str, Any]] = []

    for mkt in ("KOSPI", "KOSDAQ"):
        turnover_pool.extend(_fetch_naver_mobile_rank("quant", mkt, 20))
        gainer_pool.extend(_fetch_naver_mobile_rank("up", mkt, 20))

    # 거래대금(백만 원 단위 등) 내림차순 정렬
    turnover_dedup: dict[tuple[str, str], dict[str, Any]] = {}
    for r in turnover_pool:
        turnover_dedup[(r["name"], r["market"])] = r
    turn_sorted = sorted(turnover_dedup.values(), key=lambda x: x["turnover"], reverse=True)[:10]

    # 등락률 내림차순 정렬 (ETF/ETN 단순 파생 제외하려면 기본 필터링 가능)
    gainer_dedup: dict[tuple[str, str], dict[str, Any]] = {}
    for r in gainer_pool:
        gainer_dedup[(r["name"], r["market"])] = r
    gain_sorted = sorted(gainer_dedup.values(), key=lambda x: x["chg_rate"], reverse=True)[:12]

    print(f"수집 완료 -> 거래대금 상위 {len(turn_sorted)}개, 상승률 상위 {len(gain_sorted)}개")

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

    return fmt(turn_sorted), fmt(gain_sorted)


def fetch_news_items(is_weekend: bool) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    seen: set[str] = set()
    cat = "주말이슈" if is_weekend else "마감뉴스"

    for name, feed_url in RSS_FEEDS:
        try:
            resp = requests.get(feed_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=12)
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            ch = root.find("channel")
            if ch is None:
                continue
            cnt = 0
            for it in ch.findall("item"):
                title = _clean_html(it.findtext("title") or "")
                if not title or title in seen:
                    continue
                seen.add(title)
                desc = _clean_html(it.findtext("description") or "")[:140]
                items.append({
                    "source": name,
                    "category": cat,
                    "title": title,
                    "summary": desc,
                })
                cnt += 1
                if cnt >= 6:
                    break
        except Exception as e:
            print(f"[{name}] RSS 오류: {e}")

    return items[:15]


def load_prev() -> dict[str, Any]:
    if os.path.exists("data.json"):
        try:
            with open("data.json", "r", encoding="utf-8") as f:
                d = json.load(f)
                if isinstance(d, dict):
                    return d
        except Exception:
            pass
    return {}


def build_raw_bundle(prev: dict[str, Any]) -> dict[str, Any]:
    now = datetime.now(KST)
    wk = ["월", "화", "수", "목", "금", "토", "일"][now.weekday()]
    is_wknd = now.weekday() >= 5
    label = (
        f"{now.year}년 {now.month}월 {now.day}일 ({wk}) "
        f"{'주말 이슈 브리핑' if is_wknd else '장마감'}"
    )

    prev_k_close = prev.get("kospiClose")
    prev_q_close = prev.get("kosdaqClose")
    fb_k = (
        str(prev_k_close)
        if prev_k_close and str(prev_k_close) not in ("0", "0.00", "-", "조회 대기")
        else "-"
    )
    fb_q = (
        str(prev_q_close)
        if prev_q_close and str(prev_q_close) not in ("0", "0.00", "-", "조회 대기")
        else "-"
    )

    k_info = fetch_index_info("KOSPI", fb_k, str(prev.get("kospiChange") or ""))
    q_info = fetch_index_info("KOSDAQ", fb_q, str(prev.get("kosdaqChange") or ""))

    top_turnover, top_gainers = fetch_market_stocks()
    news_list = fetch_news_items(is_wknd)

    return {
        "dateLabel": label,
        "isWeekend": is_wknd,
        "kospiClose": k_info["close"],
        "kospiChange": k_info["change"],
        "kosdaqClose": q_info["close"],
        "kosdaqChange": q_info["change"],
        "top_turnover": top_turnover,
        "top_gainers": top_gainers,
        "news_candidates": news_list,
    }


def _fallback_report(raw: dict[str, Any], prev: dict[str, Any]) -> dict[str, Any]:
    stocks: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for item in raw.get("top_turnover", [])[:6]:
        nm = item.get("name", "")
        if not nm or nm in seen_names:
            continue
        seen_names.add(nm)
        pct_s = item.get("chg_rate", "+0.00%")
        num_c = _parse_num(pct_s) or 0.0
        cats = ["turnover"]
        if num_c >= 20.0:
            cats.append("gainer")
        if num_c >= 29.5:
            cats.append("limit")
        stocks.append({
            "name": nm,
            "market": item.get("market", "KRX"),
            "pct": pct_s,
            "isUp": num_c >= 0,
            "categories": cats,
            "tags": ["거래대금 상위", f"거래대금 {item.get('turnover', '-')}"],
            "summary": f"종가 {item.get('close', '-')}원 · 거래대금 {item.get('turnover', '-')}",
            "reason": f"거래대금 상위권({item.get('turnover', '-')}) 수급 집중",
            "chart": f"종가 {item.get('close', '-')}원 ({pct_s})",
            "news": "당일 거래대금 상위 종목",
        })

    for item in raw.get("top_gainers", [])[:8]:
        nm = item.get("name", "")
        if not nm or nm in seen_names:
            continue
        seen_names.add(nm)
        pct_s = item.get("chg_rate", "+0.00%")
        num_c = _parse_num(pct_s) or 0.0
        cats = ["gainer"]
        if num_c >= 29.5:
            cats.append("limit")
        stocks.append({
            "name": nm,
            "market": item.get("market", "KRX"),
            "pct": pct_s,
            "isUp": num_c >= 0,
            "categories": cats,
            "tags": ["상승률 상위", item.get("market", "KRX")],
            "summary": f"종가 {item.get('close', '-')}원 · 거래대금 {item.get('turnover', '-')}",
            "reason": f"당일 상승률 상위({pct_s}) 강세",
            "chart": f"종가 {item.get('close', '-')}원 ({pct_s})",
            "news": "당일 상승률 상위 종목",
        })

    news_out = [
        {
            "title": n.get("title", ""),
            "source": n.get("source", "뉴스"),
            "category": n.get("category", "마감뉴스"),
            "summary": n.get("summary", ""),
            "relatedStocks": [],
        }
        for n in raw.get("news_candidates", [])[:8]
    ]

    return {
        "dateLabel": raw["dateLabel"],
        "kospiClose": raw["kospiClose"],
        "kospiChange": raw["kospiChange"],
        "kosdaqClose": raw["kosdaqClose"],
        "kosdaqChange": raw["kosdaqChange"],
        "topTheme": prev.get("topTheme") or "거래대금·상승률 상위 주도 수급",
        "moneyFlowSummary": prev.get("moneyFlowSummary") or "거래대금 및 상승률 상위 종목군 중심 수급 이동",
        "stocks": stocks,
        "sectors": prev.get("sectors") or [],
        "news": news_out,
    }


def summarize(raw: dict[str, Any], prev: dict[str, Any]) -> dict[str, Any]:
    client = genai.Client()
    prompt = f"""
한국 증시 데이터({raw['dateLabel']})를 바탕으로 대시보드용 JSON을 작성하세요.
중요 규칙:
1. kospiClose, kospiChange, kosdaqClose, kosdaqChange는 제공된 원본 값을 그대로 유지하세요.
2. stocks 배열에는 반드시 top_turnover와 top_gainers 목록에 있는 실제 종목만 넣고, 각 종목의 실제 chg_rate(등락률 %)를 정확히 pct에 넣으세요. 절대 0.00%로 임의 생성하지 마세요.
3. 거래대금 상위 목록에 있으면 categories에 'turnover', 상승률 상위 목록에 있으면 'gainer', 등락률 +29.5% 이상이면 'limit'를 넣으세요.
4. 뉴스 기사에서만 언급된 종목은 stocks에 넣지 말고 news의 relatedStocks 배열에 넣으세요.
5. sectors에는 top_turnover와 top_gainers 종목들을 테마별로 묶어 대장주 -> 후발주 서열을 만드세요.

원본 데이터:
{json.dumps(raw, ensure_ascii=False, indent=2)}
"""

    parsed: dict[str, Any] | None = None

    for model in MODEL_CANDIDATES:
        for attempt in range(1, 3):
            try:
                res = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config={
                        "response_mime_type": "application/json",
                        "response_schema": MarketReport,
                    },
                )
                parsed = json.loads(res.text)
                break
            except Exception as e:
                print(f"[{model}] 시도 {attempt}/2 실패: {e}")
                time.sleep(2 * attempt)
        if parsed is not None:
            break

    if parsed is None:
        print("Gemini 호출 실패로 원본 시세 데이터 기반 리포트를 저장합니다.")
        return _fallback_report(raw, prev)

    if raw["kospiClose"] and raw["kospiClose"] != "-":
        parsed["kospiClose"] = raw["kospiClose"]
        parsed["kospiChange"] = raw["kospiChange"]
    if raw["kosdaqClose"] and raw["kosdaqClose"] != "-":
        parsed["kosdaqClose"] = raw["kosdaqClose"]
        parsed["kosdaqChange"] = raw["kosdaqChange"]
    parsed["dateLabel"] = raw["dateLabel"]

    # 만약 AI가 stocks를 비웠거나 등락률이 전부 0이면 원본 시세 리스트로 안전하게 보강
    valid_ai_stocks = [
        s for s in parsed.get("stocks", [])
        if s.get("name") and s.get("pct") not in ("0.00%", "+0.00%", "-0.00%", "")
    ]
    if len(valid_ai_stocks) < 4 and (raw.get("top_turnover") or raw.get("top_gainers")):
        parsed["stocks"] = _fallback_report(raw, prev)["stocks"]

    return parsed


def main() -> None:
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY 환경변수가 없습니다.")

    prev = load_prev()
    raw = build_raw_bundle(prev)
    report = summarize(raw, prev)

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("data.json 저장 완료:", report.get("dateLabel"))


if __name__ == "__main__":
    main()
