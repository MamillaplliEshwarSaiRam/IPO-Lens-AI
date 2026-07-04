import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.db.models import Base
from app.providers.sec_edgar import SECEdgarClient
from app.services.cache import cache_service, make_cache_key
from app.services.rate_limiter import RateLimiter


def test_rate_limiter_blocks_after_limit() -> None:
    limiter = RateLimiter(max_calls=2, window_seconds=60)
    assert limiter.allow("newsapi")
    assert limiter.allow("newsapi")
    assert not limiter.allow("newsapi")


@pytest.mark.asyncio
async def test_cache_set_and_get(tmp_path) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/cache.db")
    Session = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    key = make_cache_key("mock", {"company": "Anthropic"})
    async with Session() as db:
        assert await cache_service.get(db, key) is None
        await cache_service.set(db, key, "mock", {"ok": True}, ttl_seconds=60)
        cached = await cache_service.get(db, key)
        assert cached == {"ok": True}


@pytest.mark.asyncio
async def test_sec_company_tickers_cache_stores_full_mapping(tmp_path, monkeypatch) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/sec_cache.db")
    Session = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    monkeypatch.setattr("app.providers.sec_edgar.AsyncSessionLocal", Session)
    client = SECEdgarClient()
    calls = 0
    full_mapping = {
        "0": {"cik_str": 1652044, "ticker": "GOOGL", "title": "Alphabet Inc."},
        "1": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
    }

    async def fake_get_json(url: str):
        nonlocal calls
        calls += 1
        return full_mapping

    monkeypatch.setattr(client, "_get_json", fake_get_json)

    first = await client.company_tickers()
    second = await client.company_tickers()

    assert first.data == full_mapping
    assert first.cache_hit is False
    assert second.data == full_mapping
    assert second.cache_hit is True
    assert calls == 1


@pytest.mark.asyncio
async def test_sec_find_cik_resolves_exact_ticker_from_cached_mapping(tmp_path, monkeypatch) -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/ticker_cache.db")
    Session = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    monkeypatch.setattr("app.providers.sec_edgar.AsyncSessionLocal", Session)
    client = SECEdgarClient()

    async def fake_get_json(url: str):
        return {
            "0": {"cik_str": 1652044, "ticker": "GOOGL", "title": "Alphabet Inc."},
            "1": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
        }

    monkeypatch.setattr(client, "_get_json", fake_get_json)

    response = await client.find_cik("googl")

    assert response.data == {"cik": "0001652044", "ticker": "GOOGL", "title": "Alphabet Inc."}
