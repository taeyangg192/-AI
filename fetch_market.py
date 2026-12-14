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
                items.append({"source": name, "category": cat, "title": title, "summary": desc})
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
    label = f"{now.year}년 {now.month}월 {now.day}일 ({wk}) {'주말 이슈 브리핑' if is_wknd else '장마감'}"

    prev_k_close = prev.get("kospiClose")
    prev_q_close = prev.get("kosdaqClose")
    fb_k = str(prev_k_close) if prev_k_close and str(prev_k_close) != "0" else "-"
    fb_q = str(prev_q_close) if prev_q_close and str(prev_q_close) != "0" else "-"

    k_info = fetch_index_info("KOSPI", fb_k, str(prev.get("kospiChange") or "0.00%"))
    q_info = fetch_index_info("KOSDAQ", fb_q, str(prev.get("kosdaqChange") or "0.00%"))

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


def summarize(raw: dict[str, Any], prev: dict[str, Any]) -> dict[str, Any]:
    client = genai.Client()
    prompt = f"""
한국 증시 데이터({raw['dateLabel']})를 바탕으로 대시보드용 JSON을 작성하세요.
규칙:
1. kospiClose, kospiChange, kosdaqClose, kosdaqChange는 제공된 원본 값을 그대로 유지하세요.
2. topTheme에는 핵심 주도 테마를 짧게 적고, moneyFlowSummary에는 자금 이동 경로를 간결히 적으세요.
3. stocks에는 top_turnover와 top_gainers에 있는 실제 종목들을 중심으로 8~15개 작성하세요. 거래대금 상위는 categories에 'turnover', 상승률 상위는 'gainer', 상한가(약 +29.5% 이상)는 'limit'를 포함하세요.
4. sectors에는 대장주 -> 후발주 흐름을 섹터별로 정리하세요.
5. news에는 news_candidates 중 핵심 5~8개를 정리하세요.

원본 데이터:
{json.dumps(raw, ensure_ascii=False, indent=2)}

이전 참고:
{json.dumps({"topTheme": prev.get("topTheme", ""), "moneyFlowSummary": prev.get("moneyFlowSummary", "")}, ensure_ascii=False)}
"""

    last_err: Exception | None = None
    parsed: dict[str, Any] | None = None

    for model in MODEL_CANDIDATES:
        for attempt in range(1, 4):
            try:
                res = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config={"response_mime_type": "application/json", "response_schema": MarketReport},
                )
                parsed = json.loads(res.text)
                break
            except Exception as e:
                last_err = e
                print(f"[{model}] 시도 {attempt}/3 실패: {e}")
                if attempt < 3:
                    time.sleep(3 * attempt)
        if parsed is not None:
            break

    if parsed is None:
        raise RuntimeError(f"Gemini 생성 실패: {last_err}")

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
