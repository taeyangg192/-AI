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
        if not now_match:
            now_match = re.search(
                r'class=["\'][^"\']*now_value[^"\']*["\'][^>]*>([^<]+)<', html
            )

        change_match = re.search(
            r'id=["\']change_value_and_rate["\'][^>]*>([\s\S]*?)</span>', html
        )
        if not change_match:
            change_match = re.search(
                r'id=["\']change_sample["\'][^>]*>([\s\S]*?)</span>', html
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

    for page in range(1, 6):
        url = (
            f"https://finance.naver.com/sise/sise_market_sum.naver"
            f"?sosok={sosok}&page={page}"
        )
        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            resp.raise_for_status()
            resp.encoding = resp.apparent_encoding or "euc-kr"
            if "종목명" not in resp.text:
                break
            tables = pd.read_html(StringIO(resp.text))
        except Exception as e:
            print(f"[{market_label} p.{page}] 시세 파싱 경고: {e}")
            break

        target_df = None
        for tbl in tables:
            cols = [str(c).strip() for c in tbl.columns]
            if "종목명" in cols and len(cols) >= 5:
                target_df = tbl.copy()
                target_df.columns = cols
                break

        if target_df is None or target_df.empty:
            break

        df = target_df.dropna(subset=["종목명"]).copy()
        df = df[df["종목명"].astype(str).str.strip() != ""]
        if df.empty:
            break

        amount_col = next(
            (c for c in ["거래대금", "거래량", "전일거래량"] if c in df.columns),
            None,
        )
        chg_col = next(
            (c for c in ["등락률", "전일비"] if c in df.columns),
            None,
        )
        close_col = next(
            (c for c in ["현재가", "체결가"] if c in df.columns),
            None,
        )

        page_added = 0
        for _, r in df.iterrows():
            name = str(r.get("종목명", "")).strip()
            if not name or name in ("N", "합계", "nan", "None"):
                continue

            close_val = (
                pd.to_numeric(
                    str(r.get(close_col, "")).replace(",", "").strip(),
                    errors="coerce",
                )
                if close_col
                else None
            )
            chg_val = (
                pd.to_numeric(
                    str(r.get(chg_col, ""))
                    .replace("%", "")
                    .replace("+", "")
                    .replace("상승", "")
                    .replace("하락", "-")
                    .strip(),
                    errors="coerce",
                )
                if chg_col
                else 0.0
            )
            amount_val = 0.0
            if amount_col:
                parsed_amt = pd.to_numeric(
                    str(r.get(amount_col, "")).replace(",", "").strip(),
                    errors="coerce",
                )
                if pd.notna(parsed_amt):
                    amount_val = float(parsed_amt)

            all_rows.append({
                "name": name,
                "market": market_label,
                "close": (
                    ""
                    if close_val is None or pd.isna(close_val)
                    else str(int(close_val))
                ),
                "chg_rate": 0.0 if pd.isna(chg_val) else float(chg_val),
                "turnover": amount_val,
            })
            page_added += 1

        if page_added == 0:
            break

    if not all_rows:
        return pd.DataFrame(columns=["name", "market", "close", "chg_rate", "turnover"])

    return pd.DataFrame(all_rows).drop_duplicates(subset=["name", "market"])


def load_previous_report() -> dict[str, Any]:
    if os.path.exists("data.json"):
        try:
            with open("data.json", "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict):
                    return loaded
        except Exception:
            pass
    return {}


def get_market_bundle() -> dict[str, Any]:
    now_kst = datetime.now(KST)
    today_str = now_kst.strftime("%Y-%m-%d")
    weekday_kr = ["월", "화", "수", "목", "금", "토", "일"][now_kst.weekday()]
    is_weekend = now_kst.weekday() >= 5
    session_label = "주말 이슈 브리핑" if is_weekend else "장마감"
    date_label = (
        f"{now_kst.year}년 {now_kst.month}월 {now_kst.day}일 "
        f"({weekday_kr}) {session_label}"
    )

    prev = load_previous_report()
    kospi_info = fetch_index_info(
        "KOSPI",
        fallback_close=str(prev.get("kospiClose") or "-"),
        fallback_change=str(prev.get("kospiChange") or "0.00%"),
    )
    kosdaq_info = fetch_index_info(
        "KOSDAQ",
        fallback_close=str(prev.get("kosdaqClose") or "-"),
        fallback_change=str(prev.get("kosdaqChange") or "0.00%"),
    )

    kospi_df = _fetch_naver_sise(0, "KOSPI")
    kosdaq_df = _fetch_naver_sise(1, "KOSDAQ")
    combined_df = pd.concat([kospi_df, kosdaq_df], ignore_index=True)

    top_turnover: list[dict[str, str]] = []
    top_gainers: list[dict[str, str]] = []

    if not combined_df.empty:
        top_turnover_df = combined_df.sort_values(
            by="turnover", ascending=False
        ).head(8)
        top_gainers_df = combined_df.sort_values(
            by="chg_rate", ascending=False
        ).head(10)

        def serialize_rows(sub_df: pd.DataFrame) -> list[dict[str, str]]:
            rows: list[dict[str, str]] = []
            for _, r in sub_df.iterrows():
                chg = float(r.get("chg_rate", 0.0))
                rows.append({
                    "name": str(r.get("name", "")),
                    "market": str(r.get("market", "")),
                    "close": str(r.get("close", "")),
                    "chg_rate": f"{chg:+.2f}%",
                    "turnover": str(r.get("turnover", "")),
                })
            return rows

        top_turnover = serialize_rows(top_turnover_df)
        top_gainers = serialize_rows(top_gainers_df)

    news_items = fetch_news_items(is_weekend=is_weekend, limit_per_feed=6)

    return {
        "date": today_str,
        "dateLabel": date_label,
        "isWeekend": is_weekend,
        "kospiClose": kospi_info["close"],
        "kospiChange": kospi_info["change"],
        "kosdaqClose": kosdaq_info["close"],
        "kosdaqChange": kosdaq_info["change"],
        "top_turnover": top_turnover,
        "top_gainers": top_gainers,
        "news_candidates": news_items,
    }


def summarize_with_gemini(
    raw_data: dict[str, Any], prev_report: dict[str, Any]
) -> dict[str, Any]:
    client = genai.Client()
    mode_text = (
        "오늘은 주말입니다. 직전 영업일 시세 흐름과 주말 주요 뉴스/이슈를 중심으로 다음 주 개장 전 체크할 핵심 이슈를 정리해 주세요."
        if raw_data["isWeekend"]
        else "오늘은 평일 장마감 기준입니다. 당일 거래대금·상승률 상위 종목과 마감 뉴스를 바탕으로 핵심 재료와 수급 이동을 정리해 주세요."
    )

    prompt = f"""
다음은 한국 증시 데이터입니다({raw_data['dateLabel']}).
{mode_text}

작성 조건:
1. kospiClose, kospiChange, kosdaqClose, kosdaqChange는 제공된 원본 지수 값을 그대로 사용하세요.
2. topTheme에는 가장 두드러진 주도 테마/이슈명을 짧고 명확하게(예: 'AI · 사이버보안', '주말 금리·정책 이슈') 적으세요.
3. moneyFlowSummary에는 자금이 어디서 어디로 이동했는지(예: '대형주 → 중소형 테마', '반도체 → 바이오·정책주') 핵심 흐름을 간결히 적으세요. 원본 시세 목록이 비어 있으면 이전 보고서 맥락을 참고하되 비어 있지 않게 작성하세요.
4. stocks 배열에는 주요 종목별 상승/하락 이유(reason), 차트·수급 흐름(chart), 관련 뉴스(news), 태그(tags), categories('turnover', 'gainer', 'limit' 중 해당 값)를 채우세요.
5. sectors 배열에는 대장주 → 후발주(20%대 급등주, 동반 강세주) 흐름을 섹터별로 정리하세요.
6. news 배열에는 news_candidates 중에서 중요도 높은 뉴스 5~8개를 골라 category('마감뉴스' 또는 '주말이슈'), source, title, summary를 채우세요.

원본 데이터:
{json.dumps(raw_data, ensure_ascii=False, indent=2)}

이전 보고서 참고용(비어 있을 때만 보완):
{json.dumps({
    "topTheme": prev_report.get("topTheme", ""),
    "moneyFlowSummary": prev_report.get("moneyFlowSummary", ""),
}, ensure_ascii=False)}
"""

    last_err: Exception | None = None
    parsed: dict[str, Any] | None = None

    for model_name in MODEL_CANDIDATES:
        for attempt in range(1, 4):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config={
                        "response_mime_type": "application/json",
                        "response_schema": MarketReport,
                    },
                )
                parsed = json.loads(response.text)
                break
            except Exception as e:
                last_err = e
                err_str = str(e)
                is_transient = (
                    "503" in err_str
                    or "UNAVAILABLE" in err_str
                    or "429" in err_str
                    or "RESOURCE_EXHAUSTED" in err_str
                )
                print(f"[{model_name}] 시도 {attempt}/3 실패: {e}")
                if is_transient and attempt < 3:
                    time.sleep(4 * attempt)
                    continue
                break
        if parsed is not None:
            break

    if parsed is None:
        raise RuntimeError(f"모든 모델 호출 실패: {last_err}")

    if raw_data.get("kospiClose") and raw_data["kospiClose"] != "-":
        parsed["kospiClose"] = raw_data["kospiClose"]
        parsed["kospiChange"] = raw_data["kospiChange"]
    if raw_data.get("kosdaqClose") and raw_data["kosdaqClose"] != "-":
        parsed["kosdaqClose"] = raw_data["kosdaqClose"]
        parsed["kosdaqChange"] = raw_data["kosdaqChange"]

    parsed["dateLabel"] = raw_data["dateLabel"]
    return parsed


def main() -> None:
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY 환경변수가 설정되어 있지 않습니다.")

    prev_report = load_previous_report()
    raw_data = get_market_bundle()
    report = summarize_with_gemini(raw_data, prev_report)

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("data.json 업데이트 완료:", report.get("dateLabel"))


if __name__ == "__main__":
    main()
