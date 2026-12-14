import json
import os
from datetime import datetime
from io import StringIO
from typing import Any

import pandas as pd
import requests
from google import genai
from pydantic import BaseModel, Field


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


def _fetch_naver_sise(sosok: int, market_label: str) -> pd.DataFrame:
    """네이버 금융 시세 표에서 종목 데이터를 안전하게 수집합니다."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Referer": "https://finance.naver.com/",
    }
    all_rows: list[dict[str, Any]] = []

    for page in range(1, 15):
        url = f"https://finance.naver.com/sise/sise_market_sum.naver?sosok={sosok}&page={page}"
        try:
            resp = requests.get(url, headers=headers, timeout=15)
            resp.raise_for_status()
            resp.encoding = resp.apparent_encoding or "euc-kr"

            if "종목명" not in resp.text:
                break

            tables = pd.read_html(StringIO(resp.text))
        except Exception:
            break

        target_df = None
        for tbl in tables:
            cols = [str(c).strip() for c in tbl.columns]
            if "종목명" in cols and ("거래대금" in cols or "전일거래량" in cols or "현재가" in cols):
                target_df = tbl.copy()
                target_df.columns = cols
                break

        if target_df is None or target_df.empty:
            break

        df = target_df.dropna(subset=["종목명"]).copy()
        df = df[df["종목명"].astype(str).str.strip() != ""]
        if df.empty:
            break

        amount_col = (
            "거래대금"
            if "거래대금" in df.columns
            else ("전일거래량" if "전일거래량" in df.columns else None)
        )

        page_added = 0
        for _, r in df.iterrows():
            name = str(r.get("종목명", "")).strip()
            if not name or name in ("N", "합계", "nan"):
                continue

            close_val = pd.to_numeric(
                str(r.get("현재가", "")).replace(",", "").strip(),
                errors="coerce",
            )
            chg_str = (
                str(r.get("등락률", ""))
                .replace("%", "")
                .replace("+", "")
                .strip()
            )
            chg_val = pd.to_numeric(chg_str, errors="coerce")

            amount_val = 0.0
            if amount_col and amount_col in df.columns:
                parsed_amt = pd.to_numeric(
                    str(r.get(amount_col, "")).replace(",", "").strip(),
                    errors="coerce",
                )
                if pd.notna(parsed_amt):
                    amount_val = float(parsed_amt)

            all_rows.append({
                "name": name,
                "market": market_label,
                "close": "" if pd.isna(close_val) else str(int(close_val)),
                "chg_rate": 0.0 if pd.isna(chg_val) else float(chg_val),
                "turnover": amount_val,
            })
            page_added += 1

        if page_added == 0:
            break

    if not all_rows:
        return pd.DataFrame(columns=["name", "market", "close", "chg_rate", "turnover"])

    return pd.DataFrame(all_rows).drop_duplicates(subset=["name", "market"])


def get_top_movers() -> dict[str, Any]:
    today_str = datetime.now().strftime("%Y-%m-%d")

    kospi_df = _fetch_naver_sise(0, "KOSPI")
    kosdaq_df = _fetch_naver_sise(1, "KOSDAQ")
    combined_df = pd.concat([kospi_df, kosdaq_df], ignore_index=True)

    if combined_df.empty:
        return {
            "date": today_str,
            "top_turnover": [],
            "top_gainers": [],
        }

    top_turnover_df = combined_df.sort_values(by="turnover", ascending=False).head(8)
    top_gainers_df = combined_df.sort_values(by="chg_rate", ascending=False).head(10)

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

    return {
        "date": today_str,
        "top_turnover": serialize_rows(top_turnover_df),
        "top_gainers": serialize_rows(top_gainers_df),
    }


def summarize_with_gemini(raw_data: dict[str, Any]) -> dict[str, Any]:
    client = genai.Client()

    prompt = f"""
다음은 한국 증시 장 마감 기준 데이터입니다({raw_data['date']}).
거래대금 상위 종목과 상승률 상위 종목을 바탕으로, 이해하기 쉽게 한국어로 요약해 주세요.

조건:
1. 각 종목의 상승/하락 이유(재료·뉴스), 차트 및 수급 흐름, 관련 태그를 구체적으로 작성하세요.
2. 같은 섹터에서 대장주와 후발주(20%대 급등주, 동반 강세주)가 어떻게 묶여 움직였는지 sectors 배열에 정리하세요.
3. 지수 종가/등락률은 원본 데이터에 없는 경우 임의 수치를 지어내지 말고 '장마감 집계' 형태로 표기하세요.

원본 데이터:
{json.dumps(raw_data, ensure_ascii=False, indent=2)}
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": MarketReport,
        },
    )
    return json.loads(response.text)


def main() -> None:
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY 환경변수가 설정되어 있지 않습니다.")

    raw_data = get_top_movers()
    report = summarize_with_gemini(raw_data)

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("data.json 업데이트 완료:", report.get("dateLabel"))


if __name__ == "__main__":
    main()
