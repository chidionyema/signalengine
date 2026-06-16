import datetime
import random

from signal_engine.data.ingest.news_ingest import ingest_news_batch

TEMPLATES = [
    "{sym} sees increased institutional interest amid regulatory clarity",
    "{sym} trading volume surges on new exchange listing",
    "{sym} network upgrade proposal divides developer community",
    "{sym} correlation with equity markets reaches 6-month high",
    "{sym} futures open interest hits record levels",
    "{sym} on-chain metrics show distribution phase",
    "{sym} protocol upgrade goes live, DeFi TVL jumps",
    "{sym} ETF flows reverse after three weeks of inflows",
    "{sym} volatility regime shift signals potential trend change",
    "{sym} miner outflows spike to 12-month high",
]

def ingest_simulated_news(
    symbols: list[str],
    n_items: int = 10,
    start: datetime.datetime | None = None,
) -> int:
    """Ingest ``n_items`` simulated news items for the given symbols.

    RELOCATED TO TESTS: This is for development and offline testing only.
    It generates plausible-looking headlines with no actual market relevance.
    """
    start = start or datetime.datetime.now(datetime.UTC)
    rng = random.Random(42)  # deterministic for reproducibility

    items = []
    for i in range(n_items):
        sym = rng.choice(symbols)
        headline = rng.choice(TEMPLATES).format(sym=sym)
        body = f"Full article body for {sym}: {headline}. " * 3
        ts = start + datetime.timedelta(hours=i)
        items.append({
            "symbol": sym,
            "timestamp_utc": ts,
            "as_of": ts,
            "headline": headline,
            "body": body,
        })

    return ingest_news_batch(items, source="simulated")
