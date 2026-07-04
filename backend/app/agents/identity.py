from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from app.providers.sec_edgar import best_title_match, company_name_match_score


@dataclass(frozen=True)
class SymbolCandidate:
    ticker: str
    title: str
    provider: str
    provider_label: str
    source_id: str
    score: int
    date_context: str


@dataclass(frozen=True)
class IdentityDecision:
    title: str
    cik: Optional[str]
    ticker: Optional[str]
    is_public: bool
    ticker_status: str
    ipo_status: str


def best_company_search_match(
    company_name: str,
    results: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    return best_title_match(company_name, results, title_key="title")


def alpha_vantage_symbol_candidates(
    company_name: str,
    rows: List[Dict[str, Any]],
    source_id: str,
) -> List[SymbolCandidate]:
    candidates: List[SymbolCandidate] = []
    for index, row in enumerate(rows[:5]):
        ticker = row.get("1. symbol")
        title = row.get("2. name") or row.get("1. symbol")
        if not ticker or not title:
            continue
        candidates.append(
            SymbolCandidate(
                ticker=str(ticker).upper(),
                title=str(title),
                provider="alpha_vantage",
                provider_label="Alpha Vantage",
                source_id=source_id,
                score=symbol_candidate_score(
                    company_name,
                    " ".join(
                        [
                            str(title),
                            str(row.get("3. type") or ""),
                            str(row.get("4. region") or ""),
                        ]
                    ),
                    index,
                    row.get("9. matchScore"),
                ),
                date_context="Current Alpha Vantage symbol search",
            )
        )
    return candidates


def select_symbol_candidate(
    candidates: List[SymbolCandidate],
    min_score: int = 50,
) -> Optional[SymbolCandidate]:
    if not candidates:
        return None
    best = max(candidates, key=lambda candidate: candidate.score)
    return best if best.score >= min_score else None


def symbol_candidate_score(
    company_name: str,
    searchable_text: str,
    index: int,
    provider_match_score: Any = None,
) -> int:
    text = searchable_text.lower()
    text_match_score = min(company_name_match_score(company_name, searchable_text), 35)
    provider_score = _provider_match_score(provider_match_score)
    score = max(0, 20 - index * 4)
    if provider_score is not None:
        score = max(score, int(provider_score * 70) - index * 5)
    score += text_match_score
    if company_name.lower() in text:
        score += 12
    if "common stock" in text or "equity" in text:
        score += 5
    if "united states" in text or "usa" in text or "us" in text:
        score += 3
    return score


def _provider_match_score(value: Any) -> Optional[float]:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if parsed < 0:
        return 0
    if parsed > 1:
        return 1
    return parsed


def decide_identity(
    company_name: str,
    search_match: Optional[Dict[str, Any]],
    ticker_data: Dict[str, Any],
    exact_ticker_data: Optional[Dict[str, Any]] = None,
) -> IdentityDecision:
    search_cik = search_match.get("cik") if search_match else None
    search_title = search_match.get("title") if search_match else None

    confirmed_data = _confirmed_ticker_data(None, exact_ticker_data) or _confirmed_ticker_data(
        search_cik, ticker_data
    )
    confirmed_cik = confirmed_data.get("cik") if confirmed_data else None
    confirmed_ticker = confirmed_data.get("ticker") if confirmed_data else None
    confirmed_title = confirmed_data.get("title") if confirmed_data else None

    is_public = bool(confirmed_cik and confirmed_ticker)
    fallback_cik = ticker_data.get("cik")
    fallback_title = ticker_data.get("title")
    cik = confirmed_cik if is_public else search_cik or fallback_cik
    title = confirmed_title if is_public else search_title or fallback_title or company_name
    ticker_status = "confirmed" if is_public else "unavailable"

    if is_public:
        ipo_status = "public"
    elif cik:
        ipo_status = "confidential_or_unavailable"
    else:
        ipo_status = "no_public_filing_found"

    return IdentityDecision(
        title=title,
        cik=cik,
        ticker=confirmed_ticker if is_public else None,
        is_public=is_public,
        ticker_status=ticker_status,
        ipo_status=ipo_status,
    )


def _confirmed_ticker_data(
    search_cik: Optional[str],
    data: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if not data:
        return None
    cik = data.get("cik")
    ticker = data.get("ticker")
    if not cik or not ticker:
        return None
    if search_cik and cik != search_cik:
        return None
    return data
