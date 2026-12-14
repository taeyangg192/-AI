import json
import os
from datetime import datetime
from typing import Any

import FinanceDataReader as fdr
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


def get_top_movers() -> dict[str, Any]:
    today_str = datetime.now().strftime("%Y-%m-%d")
    krx_df = fdr.StockListing("KRX")

    amount_col = "Amount" if "Amount" in krx_df.columns else "거래대금"
    chg_col = (
        "ChgRates"
        if "ChgRates" in krx_df.columns
        else ("ChangesRatio" if "ChangesRatio" in krx_df.columns else None)
    )
    market_col = "Market" if "Market" in krx_df.columns else "시장구분"
    name_col = "Name" if "Name" in krx_df.columns else "종목명"
    close_col = "Close" if "Close" in krx_df.columns else "종가"

    df = krx_df.copy()
    if amount_col in df.columns:
        df[amount_col] = df[amount_col].fillna(0)
        top_turnover = df.sort_values(by=amount_col, ascending=False).head(8)
    else:
        top_turnover = df.head(8)

    if chg_col and chg_col in df.columns:
        df[chg_col] = df[chg_col].fillna(0)
        top_gainers = df.sort_values(by=chg_col, ascending=False).head(10)
    else:
        top_gainers = df.head(10)

    def serialize_rows(sub_df):
        rows = []
        for _, r in sub_df.iterrows():
            rows.append({
                "name": str(r.get(name_col, "")),
                "market": str(r.get(market_col, "")),
                "close": str(r.get(close_col, "")),
                "chg_rate": str(r.get(chg_col, "")) if chg_col else "",
                "turnover": str(r.get(amount_col, "")) if amount_col in sub_df.columns else "",
            })
        return rows

    return {
        "date": today_str,
        "top_turnover": serialize_rows(top_turnover),
        "top_gainers": serialize_rows(top_gainers),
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
