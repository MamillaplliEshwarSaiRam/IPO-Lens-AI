from app.agents.identity import (
    SymbolCandidate,
    alpha_vantage_symbol_candidates,
    decide_identity,
    select_symbol_candidate,
)


def test_symbol_search_candidate_normalizes_provider_result() -> None:
    candidates = alpha_vantage_symbol_candidates(
        "Google",
        [
            {
                "1. symbol": "googl",
                "2. name": "Alphabet Inc Class A",
                "3. type": "Equity",
                "4. region": "United States",
                "9. matchScore": "0.92",
            }
        ],
        "source-1",
    )

    assert candidates[0].ticker == "GOOGL"
    assert candidates[0].provider == "alpha_vantage"
    assert candidates[0].score >= 50


def test_symbol_search_candidate_without_match_signal_is_weak() -> None:
    candidates = alpha_vantage_symbol_candidates(
        "Stripe",
        [
            {
                "1. symbol": "RANDOM",
                "2. name": "Unrelated Public Company",
                "3. type": "Equity",
                "4. region": "United States",
            }
        ],
        "source-1",
    )

    assert select_symbol_candidate(candidates) is None


def test_identity_requires_confirmed_ticker_before_public_status() -> None:
    decision = decide_identity(
        "Google",
        search_match=None,
        ticker_data={"cik": None, "ticker": None, "title": None},
    )

    assert decision.is_public is False
    assert decision.ticker is None
    assert decision.ipo_status == "no_public_filing_found"


def test_identity_marks_public_after_exact_sec_ticker_confirmation() -> None:
    decision = decide_identity(
        "Google",
        search_match={"cik": "0001678226", "title": "google"},
        ticker_data={"cik": None, "ticker": None, "title": None},
        exact_ticker_data={"cik": "0001652044", "ticker": "GOOGL", "title": "Alphabet Inc."},
    )

    assert decision.title == "Alphabet Inc."
    assert decision.cik == "0001652044"
    assert decision.ticker == "GOOGL"
    assert decision.is_public is True
    assert decision.ipo_status == "public"


def test_symbol_candidate_selection_rejects_weak_matches() -> None:
    candidate = select_symbol_candidate(
        [
            SymbolCandidate(
                ticker="RANDOM",
                title="Unrelated Public Company",
                provider="alpha_vantage",
                provider_label="Alpha Vantage",
                source_id="source-1",
                score=10,
                date_context="Current Alpha Vantage symbol search",
            )
        ]
    )

    assert candidate is None
