import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus

import httpx

from app.core.config import get_settings
from app.db.database import AsyncSessionLocal
from app.providers.base import ProviderResponse
from app.services.cache import cache_service


class SECEdgarClient:
    base_url = "https://data.sec.gov"
    company_tickers_cache_key = "sec_edgar:company_tickers:v1"
    company_tickers_ttl_seconds = 60 * 60 * 24

    def __init__(self) -> None:
        self.settings = get_settings()
        self.headers = {
            "User-Agent": self.settings.sec_user_agent,
            "Accept-Encoding": "gzip, deflate",
        }

    async def _get_json(self, url: str) -> Dict[str, Any]:
        async with httpx.AsyncClient(timeout=self.settings.provider_timeout_seconds) as client:
            response = await client.get(url, headers=self.headers)
            response.raise_for_status()
            return response.json()

    async def _get_text(self, url: str) -> str:
        async with httpx.AsyncClient(timeout=self.settings.provider_timeout_seconds) as client:
            response = await client.get(url, headers=self.headers)
            response.raise_for_status()
            return response.text

    async def _post_json(self, url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        headers = {**self.headers, "Content-Type": "application/json"}
        async with httpx.AsyncClient(timeout=self.settings.provider_timeout_seconds) as client:
            response = await client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            return response.json()

    async def company_search(self, company_name: str) -> ProviderResponse:
        encoded = quote_plus(company_name)
        url = (
            "https://www.sec.gov/cgi-bin/browse-edgar"
            f"?action=getcompany&company={encoded}&owner=exclude&output=atom&count=40"
        )
        try:
            text = await self._get_text(url)
            return ProviderResponse(
                provider="sec_edgar",
                data={"results": parse_company_search_atom(text)},
                source_url=url,
            )
        except Exception as exc:
            return ProviderResponse(
                provider="sec_edgar",
                data={"results": []},
                source_url=url,
                error=str(exc),
            )

    async def company_tickers(self) -> ProviderResponse:
        url = "https://www.sec.gov/files/company_tickers.json"
        try:
            async with AsyncSessionLocal() as db:
                cached = await cache_service.get(db, self.company_tickers_cache_key)
                if cached is not None:
                    return ProviderResponse(
                        provider="sec_edgar",
                        data=cached,
                        source_url=url,
                        cache_hit=True,
                    )
        except Exception:
            pass

        try:
            data = await self._get_json(url)
            try:
                async with AsyncSessionLocal() as db:
                    await cache_service.set(
                        db,
                        self.company_tickers_cache_key,
                        "sec_edgar",
                        data,
                        ttl_seconds=self.company_tickers_ttl_seconds,
                    )
            except Exception:
                pass
            return ProviderResponse(provider="sec_edgar", data=data, source_url=url)
        except Exception as exc:
            return ProviderResponse(provider="sec_edgar", data={}, source_url=url, error=str(exc))

    async def find_cik(self, company_name: str) -> ProviderResponse:
        tickers = await self.company_tickers()
        if tickers.error:
            return tickers
        exact_ticker = normalize_company_name(company_name)
        for row in tickers.data.values():
            if normalize_company_name(str(row.get("ticker", ""))) == exact_ticker:
                cik = str(row.get("cik_str", "")).zfill(10)
                return ProviderResponse(
                    provider="sec_edgar",
                    data={"cik": cik, "ticker": row.get("ticker"), "title": row.get("title")},
                    source_url=tickers.source_url,
                    cache_hit=tickers.cache_hit,
                )
        best_row = best_title_match(company_name, list(tickers.data.values()), title_key="title")
        if best_row:
            cik = str(best_row.get("cik_str", "")).zfill(10)
            return ProviderResponse(
                provider="sec_edgar",
                data={"cik": cik, "ticker": best_row.get("ticker"), "title": best_row.get("title")},
                source_url=tickers.source_url,
                cache_hit=tickers.cache_hit,
            )
        return ProviderResponse(
            provider="sec_edgar",
            data={"cik": None, "ticker": None, "title": None},
            source_url=tickers.source_url,
            cache_hit=tickers.cache_hit,
        )

    async def lookup_ticker(self, symbol: str) -> ProviderResponse:
        tickers = await self.company_tickers()
        if tickers.error:
            return tickers
        needle = normalize_company_name(symbol)
        for row in tickers.data.values():
            ticker = normalize_company_name(str(row.get("ticker", "")))
            if ticker == needle:
                cik = str(row.get("cik_str", "")).zfill(10)
                return ProviderResponse(
                    provider="sec_edgar",
                    data={"cik": cik, "ticker": row.get("ticker"), "title": row.get("title")},
                    source_url=tickers.source_url,
                    cache_hit=tickers.cache_hit,
                )
        return ProviderResponse(
            provider="sec_edgar",
            data={"cik": None, "ticker": None, "title": None},
            source_url=tickers.source_url,
            cache_hit=tickers.cache_hit,
        )

    async def full_text_search(
        self,
        query: str,
        forms: Optional[List[str]] = None,
        start: int = 0,
        size: int = 10,
    ) -> ProviderResponse:
        url = "https://efts.sec.gov/LATEST/search-index"
        payload = {
            "q": query,
            "forms": forms or [],
            "from": start,
            "size": min(size, 100),
        }
        try:
            data = await self._post_json(url, payload)
            return ProviderResponse(provider="sec_edgar", data=data, source_url=url)
        except Exception as exc:
            return ProviderResponse(provider="sec_edgar", data={}, source_url=url, error=str(exc))

    async def submissions(self, cik: str) -> ProviderResponse:
        normalized = str(cik).zfill(10)
        url = f"{self.base_url}/submissions/CIK{normalized}.json"
        try:
            data = await self._get_json(url)
            return ProviderResponse(provider="sec_edgar", data=data, source_url=url)
        except Exception as exc:
            return ProviderResponse(provider="sec_edgar", data={}, source_url=url, error=str(exc))

    async def company_facts(self, cik: str) -> ProviderResponse:
        normalized = str(cik).zfill(10)
        url = f"{self.base_url}/api/xbrl/companyfacts/CIK{normalized}.json"
        try:
            data = await self._get_json(url)
            return ProviderResponse(provider="sec_edgar", data=data, source_url=url)
        except Exception as exc:
            return ProviderResponse(provider="sec_edgar", data={}, source_url=url, error=str(exc))

    async def latest_filings_by_form(self, cik: str, form: str) -> ProviderResponse:
        submissions = await self.submissions(cik)
        if submissions.error:
            return submissions
        recent = submissions.data.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        matches = []
        for index, current_form in enumerate(forms):
            if str(current_form).upper() == form.upper():
                matches.append(
                    {
                        "form": current_form,
                        "filing_date": recent.get("filingDate", [None])[index],
                        "accession_number": recent.get("accessionNumber", [None])[index],
                        "primary_document": recent.get("primaryDocument", [None])[index],
                    }
                )
        return ProviderResponse(
            provider="sec_edgar",
            data={"cik": cik, "form": form, "filings": matches},
            source_url=submissions.source_url,
        )


sec_edgar_client = SECEdgarClient()

COMPANY_SUFFIXES = {
    "inc",
    "incorporated",
    "corp",
    "corporation",
    "co",
    "company",
    "llc",
    "ltd",
    "limited",
    "plc",
    "holdings",
    "holding",
    "group",
}


def normalize_company_name(value: Optional[str]) -> str:
    if not value:
        return ""
    normalized = "".join(char.lower() if char.isalnum() else " " for char in value)
    return " ".join(normalized.split())


def strip_company_suffixes(value: str) -> str:
    tokens = [token for token in normalize_company_name(value).split() if token not in COMPANY_SUFFIXES]
    return " ".join(tokens)


def company_identity_terms(company_name: str) -> List[str]:
    normalized = normalize_company_name(company_name)
    stripped = strip_company_suffixes(normalized)

    seen: set[str] = set()
    terms: List[str] = []
    for term in [company_name, normalized, stripped]:
        current = normalize_company_name(term)
        if current and current not in seen:
            seen.add(current)
            terms.append(current)
        stripped_current = strip_company_suffixes(current)
        if stripped_current and stripped_current not in seen:
            seen.add(stripped_current)
            terms.append(stripped_current)
    return terms


def company_name_match_score(company_name: str, title: Optional[str]) -> int:
    normalized_title = normalize_company_name(title)
    if not normalized_title:
        return 0

    title_core = strip_company_suffixes(normalized_title)
    title_tokens = set(normalized_title.split())
    core_tokens = set(title_core.split())
    best_score = 0

    for term in company_identity_terms(company_name):
        term_core = strip_company_suffixes(term)
        term_tokens = set(term.split())
        core_term_tokens = set(term_core.split())

        if normalized_title == term or title_core == term_core:
            return 100
        if normalized_title.startswith(f"{term} ") or normalized_title.endswith(f" {term}"):
            best_score = max(best_score, 92)
        if title_core.startswith(f"{term_core} ") or title_core.endswith(f" {term_core}"):
            best_score = max(best_score, 90)
        if term and term in normalized_title:
            best_score = max(best_score, 84)
        if term_core and term_core in title_core:
            best_score = max(best_score, 82)
        if term_tokens and term_tokens.issubset(title_tokens):
            best_score = max(best_score, 80 if len(term_tokens) > 1 else 45)
        if core_term_tokens and core_term_tokens.issubset(core_tokens):
            best_score = max(best_score, 78 if len(core_term_tokens) > 1 else 40)

    return best_score


def best_title_match(
    company_name: str,
    rows: List[Dict[str, Any]],
    *,
    title_key: str = "title",
) -> Optional[Dict[str, Any]]:
    best_row: Optional[Dict[str, Any]] = None
    best_score = 0

    for row in rows:
        score = company_name_match_score(company_name, row.get(title_key))
        if score > best_score:
            best_score = score
            best_row = row

    if best_row:
        return best_row
    if len(rows) == 1:
        return rows[0]
    return None


def parse_company_search_atom(text: str) -> List[Dict[str, Optional[str]]]:
    if not text.strip():
        return []

    def local_name(tag: str) -> str:
        return tag.rsplit("}", 1)[-1]

    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return []

    results: List[Dict[str, Optional[str]]] = []
    for entry in root.iter():
        if local_name(entry.tag) != "entry":
            continue
        title = None
        cik = None
        href = None
        for child in entry.iter():
            name = local_name(child.tag)
            if name == "title" and child.text and not title:
                title = child.text.strip()
            if name == "cik" and child.text and not cik:
                cik = child.text.strip().zfill(10)
            if name == "link" and not href:
                href = child.attrib.get("href")
        if title or cik:
            results.append({"title": title, "cik": cik, "url": href})
    return results
