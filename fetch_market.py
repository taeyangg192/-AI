import json
import os
from datetime import datetime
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
    """네이버 금융 시세 페이지에서 종목 목록(종목명, 현재가, 전일비, 등락률, 거래대금)을 가져옵니다."""
    headers = {"User-Agent": "Mozilla/5.0"}
    all_rows: list[dict[str, Any]] = []

    for page in range(1, 25):
        url = f"https://finance.naver.com/sise/sise_market_sum.naver?sosok={sosok}&page={page}"
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()

        tables = pd.read_html(resp.text)
        target_df = None
        for tbl in tables:
            cols = [str(c) for c in tbl.columns]
            if "종목명" in cols and ("거래대금" in cols or "전일거래량" in cols):
                target_df = tbl
                break

        if target_df is None or target_df.empty:
            break

        df = target_df.dropna(subset=["종목명"]).copy()
        df = df[df["종목명"].astype(str).str.strip() != ""]
        if df.empty:
            break

        for _, r in df.iterrows():
            name = str(r.get("종목명", "")).strip()
            if not name or name in ("N", "합계"):
                continue

            close_val = pd.to_numeric(
                str(r.get("현재가", "")).replace(",", "").strip(), errors="coerce"
            )
            chg_str = str(r.get("등락률", "")).replace("%", "").replace("+", "").strip()
            chg_val = pd.to_numeric(chg_str, errors="coerce")

            amount_col = "거래대금" if "거래대금" in df.columns else "전일거래량"
            amount_val = pd.to_numeric(
                str(r.get(amount_col, "")).replace(",", "").strip
