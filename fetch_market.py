import json
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime
from email.utils import parsedate_to_datetime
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

NON_COMMON_KEYWORDS = (
    "인버스", "레버리지", "선물", "ETN", "ETF", "KODEX", "TIGER", "KBSTAR",
    "SOL ", "ACE ", "PLUS ", "RISE ", "HANARO", "KOSEF", "ARIRANG", "WOORI",
    "스팩", "리츠", "채권", "원유", "천연가스", "국고채", "달러", "금현물", "은선물",
)

SECTOR_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("반도체·AI", ("반도체", "하이닉스", "삼성전자", "HBM", "AI", "온디바이스", "서버", "데이터센터", "소프트웨어", "로봇")),
    ("핀테크·결제", ("핀테크", "결제", "페이", "PG", "마이데이터", "STO", "블록체인", "가상자산", "토큰")),
    ("방산·우주", ("방산", "항공", "우주", "미사일", "드론", "탄약", "해군")),
    ("조선·해운·물류", ("조선", "해운", "선박", "물류", "항만", "컨테이너", "운임")),
    ("바이오·제약", ("바이오", "제약", "신약", "임상", "의료", "진단", "헬스케어")),
    ("2차전지·에너지", ("2차전지", "배터리", "양극재", "음극재", "전력", "원전", "태양광", "ESS")),
]


def is_common_stock(name: str) -> bool:
    nm = (name or "").strip()
    if not nm:
        return False
    upper_nm = nm.upper()
    for kw in NON_COMMON_KEYWORDS:
        if kw.upper() in upper_nm:
            return False
    if nm.endswith("우") or re.search(r"\d*우[A-Z]?$", nm):
        return False
    return True


def infer_sector_tag(name: str, hints: list[str] | None = None) -> str:
    blob = f"{name or ''} {' '.join(hints or [])}".lower()
    for sector_name, keywords in SECTOR_RULES:
        for kw in keywords:
            if kw.lower() in blob:
                return sector_name
    for h in hints or []:
        cleaned = re.sub(r"[^가-힣A-Za-z0-9·/ ]", "", str(h or "")).strip()
        if 2 <= len(cleaned) <= 14 and "구간" not in cleaned and "상위" not in cleaned:
            return cleaned
    return "기타·개별주"


def _parse_turnover_million(turnover_str: str) -> float:
    if not turnover_str:
        return 0.0
    s = str(turnover_str).replace(",", "").strip()
    m_won = re.search(r"(\d+(?:\.\d+)?)\s*억", s)
    if m_won:
        return float(m_won.group(1)) * 100.0
    m_mil = re.search(r"(\d+(?:\.\d+)?)\s*백만", s)
    if m_mil:
        return float(m_mil.group(1))
    num = _parse_num(s)
    return float(num) if num is not None and num > 0 else 0.0


class StockItem(BaseModel):
    name: str
    market: str
    pct: str
    isUp: bool
    sectorTag: str = Field(default="기타·개별주", description="종목이 속한 대표 섹터·테마 태그")
    turnoverMillion: float = Field(default=0.0, description="백만 원 단위 거래대금 추정치(없으면 0)")
    signalTag: str = Field(description="선점 1차 후보, 거래대금 상위, 상승률 상위, 상한가 중 하나")
    priceZone: str = Field(description="등락폭 제한 구간(-3.5%~+4.5%), 중기 변동 구간, 단기 급등 구간 등 팩트 기반 위치")
    accumulationClue: str = Field(description="등락률과 거래대금·랭킹 등 관측된 팩트 및 차트/호가 확인 포인트")
    playPlan: str = Field(description="실전 차트·체결·수급 확인 기준 한 줄")
    categories: list[str] = Field(description="turnover, gainer, limit, accumulation, foreign, inst 중 해당 항목")
    tags: list[str]
    summary: str
    reason: str
    chart: str
    news: str
    peers: list[str] = Field(default_factory=list)


class CompressedPick(BaseModel):
    role: str = Field(description="눌림·선점 후보, 주도 섹터 후발주, 대장주 갭 관찰 중 하나")
    name: str = Field(description="종목명")
    market: str = Field(default="KRX")
    pct: str = Field(description="등락률 문자열")
    sectorTag: str = Field(default="기타·개별주", description="종목 섹터 태그")
    reason: str = Field(description="선별 근거 팩트 한 줄")
    htsCheck: str = Field(description="익일 장중 HTS/앱에서 확인할 체크포인트 한 줄")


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
    newsDateLabel: str = Field(default="", description="뉴스 묶음 기준 날짜(예: 12/17 기준)")
    kospiClose: str
    kospiChange: str
    kosdaqClose: str
    kosdaqChange: str
    topTheme: str
    marketDirection: str = Field(default="", description="코스피·코스닥 등락률 기반 한 줄 시장 방향성 태그")
    moneyFlowSummary: str
    supplyNote: str
    foreignTop: list[str] = Field(default_factory=list)
    instTop: list[str] = Field(default_factory=list)
    compressedPicks: list[CompressedPick] = Field(default_factory=list, description="4단계 자동 압축 1차 관심후보 최대 3개")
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


def _extract_pct_float(change_str: str) -> float | None:
    if not change_str:
        return None
    m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*%", str(change_str))
    if not m:
        return None
    try:
        return float(m.group(1))
    except Exception:
        return None


def build_market_direction(kospi_change: str, kosdaq_change: str) -> str:
    k_pct = _extract_pct_float(kospi_change)
    q_pct = _extract_pct_float(kosdaq_change)

    if k_pct is None and q_pct is None:
        return "지수 흐름 확인 중 · 지지·거래대금 기준 보수 대응"

    def tone(v: float | None) -> str:
        if v is None:
            return "보합"
        if v >= 1.0:
            return "강세"
        if v > 0.15:
            return "소폭 강세"
        if v <= -1.0:
            return "약세"
        if v < -0.15:
            return "소폭 약세"
        return "보합"

    k_tone = tone(k_pct)
    q_tone = tone(q_pct)
    k_txt = f"{k_pct:+.2f}%" if k_pct is not None else "-"
    q_txt = f"{q_pct:+.2f}%" if q_pct is not None else "-"

    k_up = (k_pct or 0.0) > 0.15
    q_up = (q_pct or 0.0) > 0.15
    k_dn = (k_pct or 0.0) < -0.15
    q_dn = (q_pct or 0.0) < -0.15

    if k_up and q_up:
        stance = "양지수 동반 상승 · 눌림 선점 유리"
    elif k_dn and q_dn:
        stance = "양지수 동반 약세 · 비중 축소 및 보수 대응"
    elif k_up != q_up or k_dn != q_dn:
        stance = "지수 온도차 장세 · 주도주·수급 선별 대응"
    else:
        stance = "횡보·혼조 장세 · 거래대금·지지 확인 대응"

    return f"코스피 {k_tone}({k_txt}) · 코스닥 {q_tone}({q_txt}) → {stance}"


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


def _fetch_naver_mobile_rank(rank_type: str, market: str, page_size: int = 40) -> list[dict[str, Any]]:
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
            amt = (
                _parse_num(it.get("accumulatedTradingValue"))
                or _parse_num(it.get("accumulatedTradingValueKrwHangeul"))
                or _parse_num(it.get("accumulatedTradingQuantity"))
                or 0.0
            )
            results.append({
                "name": name,
                "market": market,
                "close": close_p,
                "chg_rate": 0.0 if ratio is None else ratio,
                "turnover": amt,
                "is_common": is_common_stock(name),
            })
        return results
    except Exception as e:
        print(f"[{market}/{rank_type}] 랭킹 조회 오류: {e}")
        return []


def _fetch_investor_top(investor_type: str, market: str, limit: int = 8) -> list[str]:
    url = f"https://m.stock.naver.com/api/stocks/investor/{investor_type}/{market}?page=1&pageSize={limit}"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=12)
        if resp.status_code != 200:
            return []
        data = resp.json()
        items = data.get("stocks") if isinstance(data, dict) else []
        out: list[str] = []
        for it in items or []:
            nm = str(it.get("stockName") or "").strip()
            if nm and is_common_stock(nm) and nm not in out:
                out.append(nm)
        return out
    except Exception:
        return []


def fetch_market_stocks() -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], list[str], list[str]]:
    turnover_pool: list[dict[str, Any]] = []
    gainer_pool: list[dict[str, Any]] = []

    for mkt in ("KOSPI", "KOSDAQ"):
        turnover_pool.extend(_fetch_naver_mobile_rank("quant", mkt, 40))
        gainer_pool.extend(_fetch_naver_mobile_rank("up", mkt, 40))

    combined_for_turn = turnover_pool if turnover_pool else gainer_pool
    turnover_dedup: dict[tuple[str, str], dict[str, Any]] = {}
    for idx, r in enumerate(combined_for_turn):
        item_copy = dict(r)
        if item_copy["turnover"] <= 0:
            item_copy["turnover"] = float(1000 - idx)
        turnover_dedup[(item_copy["name"], item_copy["market"])] = item_copy

    common_turn = [x for x in turnover_dedup.values() if x.get("is_common", True)]
    turn_source = common_turn if len(common_turn) >= 5 else list(turnover_dedup.values())
    turn_sorted = sorted(turn_source, key=lambda x: x["turnover"], reverse=True)[:8]

    gainer_dedup: dict[tuple[str, str], dict[str, Any]] = {}
    for r in gainer_pool:
        gainer_dedup[(r["name"], r["market"])] = r
    common_gain = [x for x in gainer_dedup.values() if x.get("is_common", True)]
    gain_source = common_gain if len(common_gain) >= 6 else list(gainer_dedup.values())
    gain_sorted = sorted(gain_source, key=lambda x: x["chg_rate"], reverse=True)[:10]

    all_common_pool = list({
        (r["name"], r["market"]): r
        for r in (turnover_pool + gainer_pool)
        if r.get("is_common", True)
    }.values())

    acc_candidates = [
        r for r in all_common_pool
        if -3.5 <= float(r["chg_rate"]) <= 4.5
    ]
    if len(acc_candidates) < 3:
        acc_candidates = [
            r for r in all_common_pool
            if -5.5 <= float(r["chg_rate"]) <= 6.5
        ]
    acc_sorted = sorted(acc_candidates, key=lambda x: x["turnover"], reverse=True)[:6]

    foreign_names: list[str] = []
    inst_names: list[str] = []
    for mkt in ("KOSPI", "KOSDAQ"):
        for nm in _fetch_investor_top("foreign", mkt, 6):
            if nm not in foreign_names:
                foreign_names.append(nm)
        for nm in _fetch_investor_top("organization", mkt, 6):
            if nm not in inst_names:
                inst_names.append(nm)

    def fmt_list(sub: list[dict[str, Any]], mode: str) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        for idx, r in enumerate(sub):
            c = float(r["chg_rate"])
            amt_num = float(r["turnover"])
            amt_str = f"{int(amt_num):,}백만" if amt_num >= 1000 else f"순위 #{idx + 1}"
            out.append({
                "name": str(r["name"]),
                "market": str(r["market"]),
                "close": str(r["close"]),
                "chg_rate": f"{c:+.2f}%",
                "turnover": amt_str,
                "turnover_million": str(round(amt_num, 1)),
                "pool": mode,
            })
        return out

    return (
        fmt_list(turn_sorted, "turnover"),
        fmt_list(gain_sorted, "gainer"),
        fmt_list(acc_sorted, "accumulation"),
        foreign_names[:6],
        inst_names[:6],
    )


def _extract_kst_date(raw_pub: str) -> str:
    s = (raw_pub or "").strip()
    if not s:
        return ""
    try:
        dt = parsedate_to_datetime(s).astimezone(KST)
        return dt.strftime("%m/%d")
    except Exception:
        m = re.search(r"(\d{1,2})/(\d{1,2})", s)
        if m:
            return f"{int(m.group(1)):02d}/{int(m.group(2)):02d}"
        return ""


def fetch_news_items(is_weekend: bool) -> tuple[list[dict[str, str]], str]:
    items: list[dict[str, str]] = []
    seen: set[str] = set()
    cat = "주말이슈" if is_weekend else "마감뉴스"
    first_date = ""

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
                if not first_date:
                    first_date = _extract_kst_date(it.findtext("pubDate") or "")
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

    now_kst = datetime.now(KST)
    label = f"{first_date or now_kst.strftime('%m/%d')} 기준"
    return items[:15], label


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
    hhmm = now.strftime("%H:%M")
    label = (
        f"{now.year}년 {now.month}월 {now.day}일 ({wk}) "
        f"{'주말 이슈 브리핑' if is_wknd else f'시황 업데이트 ({hhmm} KST)'}"
    )

    prev_k_close = prev.get("kospiClose")
    prev_q_close = prev.get("kosdaqClose")
    fb_k = (
        str(prev_k_close)
        if prev_k_close and str(prev_k_close) not in ("0", "0.00", "-", "조회 대기", "확인 중")
        else "-"
    )
    fb_q = (
        str(prev_q_close)
        if prev_q_close and str(prev_q_close) not in ("0", "0.00", "-", "조회 대기", "확인 중")
        else "-"
    )

    k_info = fetch_index_info("KOSPI", fb_k, str(prev.get("kospiChange") or ""))
    q_info = fetch_index_info("KOSDAQ", fb_q, str(prev.get("kosdaqChange") or ""))

    top_turnover, top_gainers, acc_candidates, foreign_top, inst_top = fetch_market_stocks()
    news_list, news_date_label = fetch_news_items(is_wknd)
    direction_line = build_market_direction(k_info["change"], q_info["change"])

    return {
        "dateLabel": label,
        "newsDateLabel": news_date_label,
        "collectedAt": hhmm,
        "isWeekend": is_wknd,
        "kospiClose": k_info["close"],
        "kospiChange": k_info["change"],
        "kosdaqClose": q_info["close"],
        "kosdaqChange": q_info["change"],
        "marketDirection": direction_line,
        "top_turnover": top_turnover,
        "top_gainers": top_gainers,
        "accumulation_candidates": acc_candidates,
        "foreign_top": foreign_top,
        "inst_top": inst_top,
        "news_candidates": news_list,
    }


def _build_default_compressed_picks(raw: dict[str, Any]) -> list[dict[str, str]]:
    picks: list[dict[str, str]] = []
    used: set[str] = set()

    for item in raw.get("accumulation_candidates", []):
        nm = item.get("name", "")
        if nm and is_common_stock(nm) and nm not in used:
            picks.append({
                "role": "눌림·선점 후보",
                "name": nm,
                "market": item.get("market", "KRX"),
                "pct": item.get("chg_rate", "+0.00%"),
                "sectorTag": infer_sector_tag(nm, [item.get("turnover", "")]),
                "reason": f"등락폭 제한 구간 내 거래대금 {item.get('turnover', '-')} 포착",
                "htsCheck": "분봉 지지선 유지 및 프로그램·외인/기관 순매수 유입 확인",
            })
            used.add(nm)
            break

    for item in raw.get("top_turnover", []):
        nm = item.get("name", "")
        c = _parse_num(item.get("chg_rate")) or 0.0
        if nm and is_common_stock(nm) and nm not in used and 6.0 <= c < 28.0:
            picks.append({
                "role": "주도 섹터 후발주",
                "name": nm,
                "market": item.get("market", "KRX"),
                "pct": item.get("chg_rate", "+0.00%"),
                "sectorTag": infer_sector_tag(nm, [item.get("turnover", "")]),
                "reason": f"거래대금 {item.get('turnover', '-')} 동반 강세 (후속 수급)",
                "htsCheck": "전일 종가·단기 이평선 눌림 지지 및 체결강도 100% 이상 체크",
            })
            used.add(nm)
            break

    for item in raw.get("top_gainers", []):
        nm = item.get("name", "")
        c = _parse_num(item.get("chg_rate")) or 0.0
        if nm and is_common_stock(nm) and nm not in used and c >= 29.0:
            picks.append({
                "role": "대장주 갭 관찰",
                "name": nm,
                "market": item.get("market", "KRX"),
                "pct": item.get("chg_rate", "+0.00%"),
                "sectorTag": infer_sector_tag(nm, [item.get("turnover", "")]),
                "reason": f"상한가 마감 ({item.get('turnover', '거래대금 동반')})",
                "htsCheck": "익일 시초가 갭 형성 후 시가 이탈 여부 및 매물 소화 관찰",
            })
            used.add(nm)
            break

    return picks[:3]


def _fallback_report(raw: dict[str, Any], prev: dict[str, Any]) -> dict[str, Any]:
    stocks: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for item in raw.get("accumulation_candidates", [])[:6]:
        nm = item.get("name", "")
        if not nm or nm in seen_names or not is_common_stock(nm):
            continue
        seen_names.add(nm)
        pct_s = item.get("chg_rate", "+0.00%")
        num_c = _parse_num(pct_s) or 0.0
        t_mil = _parse_turnover_million(item.get("turnover_million") or item.get("turnover") or "")
        stocks.append({
            "name": nm,
            "market": item.get("market", "KRX"),
            "pct": pct_s,
            "isUp": num_c >= 0,
            "sectorTag": infer_sector_tag(nm, [item.get("turnover", "")]),
            "turnoverMillion": t_mil,
            "signalTag": "선점 1차 후보",
            "priceZone": "등락폭 제한 구간(-3.5%~+4.5%)",
            "accumulationClue": f"등락 {pct_s} · 거래대금 {item.get('turnover', '-')} 관측",
            "playPlan": "HTS/앱에서 체결강도·수급·지지선 확인 후 판단",
            "categories": ["accumulation", "turnover"],
            "tags": ["선점 1차 후보", item.get("turnover", "거래대금")],
            "summary": f"종가 {item.get('close', '-')}원 · {item.get('turnover', '')}",
            "reason": f"등락률 {pct_s} 내 거래대금 포착",
            "chart": f"종가 {item.get('close', '-')}원 ({pct_s})",
            "news": "1차 후보군",
            "peers": [],
        })

    for item in raw.get("top_turnover", [])[:6]:
        nm = item.get("name", "")
        if not nm or nm in seen_names:
            continue
        seen_names.add(nm)
        pct_s = item.get("chg_rate", "+0.00%")
        num_c = _parse_num(pct_s) or 0.0
        t_mil = _parse_turnover_million(item.get("turnover_million") or item.get("turnover") or "")
        cats = ["turnover"]
        if is_common_stock(nm) and -5.5 <= num_c <= 6.5:
            cats.append("accumulation")
        if num_c >= 15.0:
            cats.append("gainer")
        if num_c >= 29.5:
            cats.append("limit")
        zone = (
            "등락폭 제한 구간(-3.5%~+4.5%)"
            if "accumulation" in cats
            else ("단기 급등 구간" if num_c >= 10.0 else "중간 등락 구간")
        )
        stocks.append({
            "name": nm,
            "market": item.get("market", "KRX"),
            "pct": pct_s,
            "isUp": num_c >= 0,
            "sectorTag": infer_sector_tag(nm, [item.get("turnover", "")]),
            "turnoverMillion": t_mil,
            "signalTag": "선점 1차 후보" if "accumulation" in cats else "거래대금 상위",
            "priceZone": zone,
            "accumulationClue": f"등락 {pct_s} · 거래대금 {item.get('turnover', '-')} 관측",
            "playPlan": "차트 지지 여부와 호가·체결 흐름 별도 확인",
            "categories": cats,
            "tags": ["거래대금 상위", item.get("turnover", "거래대금")],
            "summary": f"종가 {item.get('close', '-')}원 · {item.get('turnover', '')}",
            "reason": f"거래대금 상위권 ({pct_s})",
            "chart": f"종가 {item.get('close', '-')}원 ({pct_s})",
            "news": "거래대금 상위 종목",
            "peers": [],
        })

    for item in raw.get("top_gainers", [])[:6]:
        nm = item.get("name", "")
        if not nm or nm in seen_names:
            continue
        seen_names.add(nm)
        pct_s = item.get("chg_rate", "+0.00%")
        num_c = _parse_num(pct_s) or 0.0
        t_mil = _parse_turnover_million(item.get("turnover_million") or item.get("turnover") or "")
        cats = ["gainer"]
        if num_c >= 29.5:
            cats.append("limit")
        stocks.append({
            "name": nm,
            "market": item.get("market", "KRX"),
            "pct": pct_s,
            "isUp": num_c >= 0,
            "sectorTag": infer_sector_tag(nm, [item.get("turnover", "")]),
            "turnoverMillion": t_mil,
            "signalTag": "상한가" if num_c >= 29.5 else "상승률 상위",
            "priceZone": "단기 급등 구간",
            "accumulationClue": f"등락 {pct_s} 상승률 상위권",
            "playPlan": "단기 급등 상태이므로 추격 자제 및 눌림 여부 관찰",
            "categories": cats,
            "tags": ["상승률 상위", item.get("market", "KRX")],
            "summary": f"종가 {item.get('close', '-')}원 · {pct_s}",
            "reason": f"상승률 상위 ({pct_s})",
            "chart": f"종가 {item.get('close', '-')}원 ({pct_s})",
            "news": "상승률 상위 종목",
            "peers": [],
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
        "newsDateLabel": raw.get("newsDateLabel") or prev.get("newsDateLabel") or "",
        "kospiClose": raw["kospiClose"],
        "kospiChange": raw["kospiChange"],
        "kosdaqClose": raw["kosdaqClose"],
        "kosdaqChange": raw["kosdaqChange"],
        "topTheme": prev.get("topTheme") or "1차 후보 필터 & 주요 테마",
        "marketDirection": raw.get("marketDirection") or build_market_direction(raw["kospiChange"], raw["kosdaqChange"]),
        "moneyFlowSummary": prev.get("moneyFlowSummary") or "등락폭 제한 구간 거래대금 및 랭킹 팩트 요약",
        "supplyNote": "무료 공개 데이터 기반 1차 필터입니다. 실제 체결강도·수급 반전은 증권사 앱·HTS에서 확인하세요.",
        "foreignTop": raw.get("foreign_top") or prev.get("foreignTop") or [],
        "instTop": raw.get("inst_top") or prev.get("instTop") or [],
        "compressedPicks": _build_default_compressed_picks(raw),
        "stocks": stocks if stocks else (prev.get("stocks") or []),
        "sectors": prev.get("sectors") or [],
        "news": news_out if news_out else (prev.get("news") or []),
    }


def summarize(raw: dict[str, Any], prev: dict[str, Any]) -> dict[str, Any]:
    client = genai.Client()
    prompt = f"""
한국 증시 데이터({raw['dateLabel']})를 바탕으로 1차 후보 선별용 대시보드 JSON을 작성하세요.
규칙:
1. kospiClose, kospiChange, kosdaqClose, kosdaqChange, marketDirection은 제공된 원본 값을 그대로 유지하세요.
2. stocks 배열에는 accumulation_candidates, top_turnover, top_gainers의 실제 종목을 포함하고, 실제 chg_rate를 pct에 넣으세요.
3. 모든 종목에 sectorTag(예: "반도체·AI", "핀테크·결제", "방산·우주", "조선·해운·물류", "바이오·제약", "2차전지·에너지", "기타·개별주")를 명확히 부여하고, turnoverMillion에는 백만 원 단위 거래대금 숫자를 넣으세요.
4. 'accumulation' 카테고리는 인버스·ETF·ETN·우선주가 아닌 일반 보통주 중 등락률이 -3.5% ~ +4.5%(또는 accumulation_candidates)인 종목에만 넣으세요. 인버스·ETF·ETN·우선주 및 +8% 이상 급등주에는 절대 'accumulation'을 넣지 마세요.
5. compressedPicks 배열에는 아래 3가지 역할별로 인버스·ETF·ETN·우선주를 제외한 일반 보통주만 최대 3개 뽑아 정리하세요:
   - role 1: "눌림·선점 후보"
   - role 2: "주도 섹터 후발주"
   - role 3: "대장주 갭 관찰"
   각 항목의 htsCheck에는 "익일 장중 HTS/앱에서 확인할 차트·체결·수급 체크포인트 1줄"만 담백하게 적으세요.
6. 거래대금 상위는 'turnover', 상승률 상위는 'gainer', +29.5% 이상은 'limit'를 넣으세요.
7. 뉴스 기사에서만 나온 종목은 stocks가 아니라 news의 relatedStocks에 넣으세요.
8. sectors에는 주요 테마·섹터별 대장주 -> 후발주 서열을 items에 정리하세요.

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

    fb = _fallback_report(raw, prev)
    if parsed is None:
        return fb

    if raw["kospiClose"] and raw["kospiClose"] != "-":
        parsed["kospiClose"] = raw["kospiClose"]
        parsed["kospiChange"] = raw["kospiChange"]
    elif prev.get("kospiClose") and prev.get("kospiClose") not in ("-", "조회 대기", "확인 중"):
        parsed["kospiClose"] = prev["kospiClose"]
        parsed["kospiChange"] = prev.get("kospiChange") or ""

    if raw["kosdaqClose"] and raw["kosdaqClose"] != "-":
        parsed["kosdaqClose"] = raw["kosdaqClose"]
        parsed["kosdaqChange"] = raw["kosdaqChange"]
    elif prev.get("kosdaqClose") and prev.get("kosdaqClose") not in ("-", "조회 대기", "확인 중"):
        parsed["kosdaqClose"] = prev["kosdaqClose"]
        parsed["kosdaqChange"] = prev.get("kosdaqChange") or ""

    parsed["dateLabel"] = raw["dateLabel"]
    if raw.get("newsDateLabel"):
        parsed["newsDateLabel"] = raw["newsDateLabel"]
    elif prev.get("newsDateLabel"):
        parsed["newsDateLabel"] = prev["newsDateLabel"]

    parsed["marketDirection"] = raw.get("marketDirection") or build_market_direction(
        parsed.get("kospiChange", ""), parsed.get("kosdaqChange", "")
    )

    turn_names = {x["name"] for x in raw.get("top_turnover", [])}
    acc_names = {x["name"] for x in raw.get("accumulation_candidates", [])}
    stocks_list = parsed.get("stocks") or []

    for st in stocks_list:
        cats = list(st.get("categories") or [])
        nm = str(st.get("name") or "")
        num_pct = _parse_num(st.get("pct")) or 0.0

        if not st.get("sectorTag"):
            st["sectorTag"] = infer_sector_tag(nm, st.get("tags") or [])
        if not st.get("turnoverMillion"):
            st["turnoverMillion"] = _parse_turnover_million(st.get("summary") or st.get("accumulationClue") or "")

        if nm in turn_names and "turnover" not in cats:
            cats.append("turnover")

        if (not is_common_stock(nm)) or num_pct >= 8.0:
            cats = [c for c in cats if c != "accumulation"]
            if "선점" in str(st.get("signalTag") or ""):
                st["signalTag"] = "상한가" if num_pct >= 29.5 else ("상승률 상위" if num_pct >= 15.0 else "거래대금 상위")
            if "제한 구간" in str(st.get("priceZone") or ""):
                st["priceZone"] = "단기 급등 구간" if num_pct >= 10.0 else "지수·변동 구간"
        elif nm in acc_names and "accumulation" not in cats:
            cats.append("accumulation")

        st["categories"] = cats
        if not st.get("signalTag"):
            st["signalTag"] = "선점 1차 후보" if "accumulation" in cats else "거래대금 상위"
        if not st.get("priceZone"):
            st["priceZone"] = "등락폭 제한 구간(-3.5%~+4.5%)" if "accumulation" in cats else "주요 시세 구간"
        if not st.get("accumulationClue"):
            st["accumulationClue"] = "등락률·거래대금 데이터 기준 1차 포착 (차트·체결 별도 확인)"
        if not st.get("playPlan"):
            st["playPlan"] = "지지선·체결강도·수급 확인 후 접근 여부 판단"

    existing_names = {s.get("name") for s in stocks_list}
    for item in raw.get("accumulation_candidates", []):
        nm = item.get("name", "")
        if nm and is_common_stock(nm) and nm not in existing_names:
            pct_s = item.get("chg_rate", "+0.00%")
            num_c = _parse_num(pct_s) or 0.0
            t_mil = _parse_turnover_million(item.get("turnover_million") or item.get("turnover") or "")
            stocks_list.insert(0, {
                "name": nm,
                "market": item.get("market", "KRX"),
                "pct": pct_s,
                "isUp": num_c >= 0,
                "sectorTag": infer_sector_tag(nm, [item.get("turnover", "")]),
                "turnoverMillion": t_mil,
                "signalTag": "선점 1차 후보",
                "priceZone": "등락폭 제한 구간(-3.5%~+4.5%)",
                "accumulationClue": f"등락 {pct_s} · 거래대금 {item.get('turnover', '-')} 관측",
                "playPlan": "HTS/앱에서 체결강도·수급·지지선 확인 후 판단",
                "categories": ["accumulation", "turnover"],
                "tags": ["선점 1차 후보", item.get("turnover", "거래대금")],
                "summary": f"종가 {item.get('close', '-')}원 · {item.get('turnover', '')}",
                "reason": f"등락률 {pct_s} 내 거래대금 포착",
                "chart": f"종가 {item.get('close', '-')}원 ({pct_s})",
                "news": "1차 후보군",
                "peers": [],
            })
            existing_names.add(nm)

    parsed["stocks"] = stocks_list if stocks_list else fb.get("stocks", [])

    valid_picks = [
        p for p in (parsed.get("compressedPicks") or [])
        if p and is_common_stock(str(p.get("name") or ""))
    ]
    if len(valid_picks) < 2:
        valid_picks = _build_default_compressed_picks(raw)
    for vp in valid_picks:
        if not vp.get("sectorTag"):
            vp["sectorTag"] = infer_sector_tag(vp.get("name", ""))
    parsed["compressedPicks"] = valid_picks[:3]

    parsed["foreignTop"] = [x for x in (parsed.get("foreignTop") or fb.get("foreignTop") or []) if is_common_stock(x)][:6]
    parsed["instTop"] = [x for x in (parsed.get("instTop") or fb.get("instTop") or []) if is_common_stock(x)][:6]

    if not parsed.get("supplyNote"):
        parsed["supplyNote"] = fb["supplyNote"]
    if not parsed.get("news") and fb.get("news"):
        parsed["news"] = fb["news"]
    if not parsed.get("sectors") and prev.get("sectors"):
        parsed["sectors"] = prev["sectors"]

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
