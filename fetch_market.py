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
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Referer": "https://finance.naver.com/",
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
    url = f"https://finance.naver.com/sise/sise_index.naver?code={code}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        resp.encoding = resp.apparent_encoding or "euc-kr"
        html = resp.text

        now_m = re.search(
            r'(?:id=["\']now_value["\']|class=["\'][^"\']*now_value[^"\']*["\'])[^>]*>([^<]+)<',
            html,
        )
        chg_m = re.search(
            r'(?:id=["\']change_value_and_rate["\']|id=["\']change_sample["\'])[^>]*>([\s\S]*?)</span>',
            html,
        )

        close_val = now_m.group(1).strip() if now_m else ""
        chg_raw = _clean_html(chg_m.group(1)) if chg_m else ""

        pct_m = re.search(r"([+-]?\d+(?:\.\d+)?%)", chg_raw)
        pt_m = re.search(r"([+-]?\d[\d,]*(?:\.\d+)?)", chg_raw.split("%")[0])

        if close_val and close_val not in ("0", "0.00", "-"):
            pct = pct_m.group(1) if pct_m else ""
            if pct and not pct.startswith(("+", "-")):
                pct = ("-" if ("하락" in chg_raw or "-" in chg_raw) else "+") + pct
            pt = pt_m.group(1) if pt_m else ""
            if pct and pt:
                change_str = f"{pct} ({pt}pt)"
            elif pct:
                change_str = pct
            elif pt:
                change_str = f"{pt}pt"
            else:
                change_str = fallback_change

            print(f"[{code}] 지수 조회 성공: {close_val} / {change_str}")
            return {"close": close_val, "change": change_str}
    except Exception as e:
        print(f"[{code}] 지수 조회 오류: {e}")

    return {"close": fallback_close, "change": fallback_change}


def _extract_table_rows(html: str, market_label: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    table_matches = re.findall(
        r"<table[^>]*class=[\"'][^\"']*type_2[^\"']*[\"'][^>]*>([\s\S]*?)</table>",
        html,
    )
    if not table_matches:
        table_matches = re.findall(r"<table[^>]*>([\s\S]*?)</table>", html)

    for tbl_html in table_matches:
        headers_raw = re.findall(r"<th[^>]*>([\s\S]*?)</th>", tbl_html)
        headers = [_clean_html(h) for h in headers_raw]
        if "종목명" not in headers:
            continue

        name_idx = headers.index("종목명")
        prc_idx = next(
            (i for i, h in enumerate(headers) if h in ("현재가", "체결가")), None
        )
        chg_idx = next(
            (i for i, h in enumerate(headers) if h in ("등락률", "전일비")), None
        )
        amt_idx = next(
            (i for i, h in enumerate(headers) if h in ("거래대금", "거래량")), None
        )

        tr_list = re.findall(r"<tr[^>]*>([\s\S]*?)</tr>", tbl_html)
        for tr in tr_list:
            td_list = re.findall(r"<td[^>]*>([\s\S]*?)</td>", tr)
            if len(td_list) <= name_idx:
                continue

            cells = [_clean_html(td) for td in td_list]
            name = cells[name_idx]
            if not name or name in ("N", "합계", "종목명", "None"):
                continue

            prc = (
                _parse_num(cells[prc_idx])
                if prc_idx is not None and prc_idx < len(cells)
                else None
            )
            chg = (
                _parse_num(cells[chg_idx])
                if chg_idx is not None and chg_idx < len(cells)
                else 0.0
            )
            amt = (
                _parse_num(cells[amt_idx])
                if amt_idx is not None and amt_idx < len(cells)
                else 0.0
            )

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
            url = (
                f"https://finance.naver.com/sise/sise_market_sum.naver"
                f"?sosok={sosok}&page={page}"
            )
            try:
                resp = requests.get(url, headers=HEADERS, timeout=15)
                resp.raise_for_status()
                resp.encoding = resp.apparent_encoding or "euc-kr"
                part = _extract_table_rows(resp.text, label)
                if not part:
                    break
                all_rows.extend(part)
            except Exception as e:
                print(f"[{label} p.{page}] 시세 수집 오류: {e}")
                break

    if not all_rows:
        print("경고: 네이버 시세 목록이 비어 있습니다.")
        return [], []

    dedup: dict[tuple[str, str], dict[str, Any]] = {}
    for r in all_rows:
        dedup[(r["name"], r["market"])] = r
    rows_sorted = list(dedup.values())
    print(f"총 시세 종목 수집 수: {len(rows_sorted)}개")

    turn_sorted = sorted(rows_sorted, key=lambda x: x["turnover"], reverse=True)[:10]
    gain_sorted = sorted(rows_sorted, key=lambda x: x["chg_rate"], reverse=True)[:12]

    def fmt(sub: list[dict[str, Any]]) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        for r in sub:
            c = float(r["chg_rate"])
            out.append({
                "name": str(r["name"]),
                "market": str(r["market"]),
                "close": str(r["close"]),
                "chg_rate": f"{c:+.2f}%",
                "turnover": str(r["turnover"]),
            })
        return out

    return fmt(turn_sorted), fmt(gain_sorted)


def fetch_news_items(is_weekend: bool) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    seen: set[str] = set()
    cat = "주말이슈" if is_weekend else "마감뉴스"

    for name, feed_url in RSS_FEEDS:
        try:
            resp = requests.get(feed_url, headers=HEADERS, timeout=12)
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
        if prev_k_close and str(prev_k_close) not in ("0", "0.00", "-")
        else "-"
    )
    fb_q = (
        str(prev_q_close)
        if prev_q_close and str(prev_q_close) not in ("0", "0.00", "-")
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
        stocks.append({
            "name": nm,
            "market": item.get("market", "KRX"),
            "pct": pct_s,
            "isUp": num_c >= 0,
            "categories": ["turnover"],
            "tags": ["거래대금 상위", item.get("market", "KRX")],
            "summary": f"종가 {item.get('close', '-')} / 등락률 {pct_s}",
            "reason": "거래대금 상위 종목군 포착",
            "chart": "거래대금 상위 수급 유입",
            "news": "장마감 시세 데이터 반영",
        })

    for item in raw.get("top_gainers", [])[:6]:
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
            "summary": f"종가 {item.get('close', '-')} / 등락률 {pct_s}",
            "reason": "당일 상승률 상위 종목군 포착",
            "chart": "강세 흐름 지속 여부 확인",
            "news": "장마감 시세 데이터 반영",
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
        "topTheme": prev.get("topTheme") or "거래대금·상승률 상위 수급 추적",
        "moneyFlowSummary": prev.get("moneyFlowSummary") or "시세 및 마감뉴스 기준 수급 확인",
        "stocks": stocks,
        "sectors": prev.get("sectors") or [],
        "news": news_out,
    }


def summarize(raw: dict[str, Any], prev: dict[str, Any]) -> dict[str, Any]:
    client = genai.Client()
    prompt = f"""
한국 증시 데이터({raw['dateLabel']})를 바탕으로 대시보드용 JSON을 작성하세요.
규칙:
1. kospiClose, kospiChange, kosdaqClose, kosdaqChange는 제공된 원본 값을 그대로 유지하세요.
2. topTheme에는 핵심 주도 테마를 짧게 적고, moneyFlowSummary에는 자금 이동 경로를 간결히 적으세요.
3. stocks에는 반드시 top_turnover(거래대금 상위)와 top_gainers(상승률 상위)에 있는 실제 종목들을 중심으로 8~15개 작성하세요. 거래대금 상위는 categories에 'turnover', 상승률 상위는 'gainer', 상한가(약 +29.5% 이상)는 'limit'를 포함하세요. 뉴스 기사에서만 나온 종목은 stocks가 아니라 news의 relatedStocks에 넣으세요.
4. sectors에는 대장주 -> 후발주 흐름을 섹터별로 정리하세요.
5. news에는 news_candidates 중 핵심 5~8개를 고르고, 각 뉴스에서 언급된 종목들을 relatedStocks 배열에 담으세요.

원본 데이터:
{json.dumps(raw, ensure_ascii=False, indent=2)}

이전 참고:
{json.dumps({
    "topTheme": prev.get("topTheme", ""),
    "moneyFlowSummary": prev.get("moneyFlowSummary", ""),
}, ensure_ascii=False)}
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
        print("Gemini 호출이 불안정하여 원본 시세·뉴스 기반 데이터로 저장합니다.")
        return _fallback_report(raw, prev)

    if raw["kospiClose"] and raw["kospiClose"] != "-":
        parsed["kospiClose"] = raw["kospiClose"]
        parsed["kospiChange"] = raw["kospiChange"]
    if raw["kosdaqClose"] and raw["kosdaqClose"] != "-":
        parsed["kosdaqClose"] = raw["kosdaqClose"]
        parsed["kosdaqChange"] = raw["kosdaqChange"]
    parsed["dateLabel"] = raw["dateLabel"]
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
