"""SEC EDGAR-backed repository implementations.

Free, official, public -- no auth, no ToS issues (unlike proprietary
analyst-rating providers such as Schwab Equity Ratings, Morningstar, CFRA,
or Argus, which have no historical API at all). Point-in-time correctness
is the whole reason this project uses SEC data over a hand-curated ticker
list: a 10-K's data isn't "known to the market" until its filing date, and
a "biggest N companies" universe built from *today's* well-known names
carries survivorship bias baked in, no matter how careful the ranking
logic on top of it is.
"""

from __future__ import annotations

import json
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

from finance_rsi.data.repositories import FundamentalsRepository, PointInTimeFundamentals, UniverseRepository

_UA = "finance-rsi-research contact@example.com"  # SEC requires an identifying User-Agent
_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
_FRAMES_URL = "https://data.sec.gov/api/xbrl/frames/{taxonomy}/{concept}/{unit}/CY{year}Q2I.json"

# Broad SIC-code ranges per sector. Not exhaustive (SIC classification is a
# blunt instrument -- a real production system would want a proper GICS
# mapping), but comprehensive enough to bucket the giants of each sector
# without hand-picking a single ticker.
SECTOR_SIC_RANGES: dict[str, list[tuple[int, int]]] = {
    "Technology": [(3570, 3579), (3660, 3699), (7370, 7379)],
    "Utilities": [(4900, 4999)],
    # 6798 (Real Estate Investment Trusts) is the SIC code that actually
    # matters here and sits just outside 6500-6599 -- missing it meant
    # this sector came back empty in a first pass despite REITs being
    # some of the largest public-float filers that existed.
    "RealEstate": [(6500, 6599), (6798, 6798), (1520, 1549)],
    "Healthcare": [(2830, 2836), (8000, 8099)],
    "Financials": [(6000, 6199), (6300, 6411)],
}


def _http_get_json(url: str) -> dict | None:
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.load(resp)
    except Exception:
        return None


_ticker_cik_map_cache: dict[str, int] | None = None


def _load_ticker_to_cik_map() -> dict[str, int]:
    """Shared by both repositories below (fundamentals lookup needs
    ticker->CIK, universe screening needs CIK->ticker) -- module-level and
    process-cached rather than duplicated as a private method on one
    class that the other then reaches into."""
    global _ticker_cik_map_cache
    if _ticker_cik_map_cache is None:
        data = _http_get_json(_TICKERS_URL) or {}
        _ticker_cik_map_cache = {v["ticker"]: v["cik_str"] for v in data.values()}
    return _ticker_cik_map_cache


def _primary_ticker_by_cik() -> dict[int, str]:
    """A single CIK can be registered under several tickers -- common
    stock, preferred share classes, rights, warrants (e.g. NextEra shows
    up as both "NEE" and "NEE-PS"). Naively reversing ticker->CIK keeps
    whichever happens to appear last in iteration order, which surfaced
    preferred/rights tickers (NEE-PS, DUK-PA, CELG-RI, WFC-PZ...) in a
    "biggest companies" universe instead of the common stock. Prefer the
    shortest hyphen-free ticker per CIK; if a company genuinely has no
    plain ticker (e.g. Berkshire Hathaway, only BRK-A/BRK-B), it's
    excluded from the universe rather than risk picking a non-common
    security -- a known, deliberate gap, not a bug.
    """
    by_cik: dict[int, list[str]] = defaultdict(list)
    for ticker, cik in _load_ticker_to_cik_map().items():
        by_cik[cik].append(ticker)

    primary: dict[int, str] = {}
    for cik, tickers in by_cik.items():
        plain = [t for t in tickers if "-" not in t and "." not in t]
        if plain:
            primary[cik] = min(plain, key=len)
    return primary


class SecEdgarFundamentalsRepository(FundamentalsRepository):
    """Point-in-time EPS/net income/equity from SEC XBRL Company Facts,
    disk-cached per ticker (each fetch returns a company's full filing
    history, so one fetch serves every as-of date that ticker is ever
    queried for)."""

    def __init__(self, cache_dir: str | Path = "/tmp/sec_facts_cache") -> None:
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._memory_cache: dict[str, dict] = {}

    def _company_facts(self, ticker: str) -> dict | None:
        if ticker in self._memory_cache:
            return self._memory_cache[ticker]
        cache_file = self._cache_dir / f"{ticker}.json"
        if cache_file.exists():
            facts = json.loads(cache_file.read_text())
        else:
            cik = _load_ticker_to_cik_map().get(ticker.upper())
            if cik is None:
                return None
            facts = _http_get_json(_FACTS_URL.format(cik=cik))
            time.sleep(0.15)
            if facts is not None:
                cache_file.write_text(json.dumps(facts))
        if facts is not None:
            self._memory_cache[ticker] = facts
        return facts

    @staticmethod
    def _latest_annual_before(facts: dict, concept: str, as_of: str, unit: str) -> tuple[float, str] | None:
        try:
            records = facts["facts"]["us-gaap"][concept]["units"][unit]
        except KeyError:
            return None
        candidates = [
            r for r in records
            if r.get("form") == "10-K" and r.get("filed", "9999") < as_of and r.get("fp") == "FY"
        ]
        if not candidates:
            return None
        best = max(candidates, key=lambda r: r["filed"])
        return best["val"], best["filed"]

    def get(self, ticker: str, as_of: str) -> PointInTimeFundamentals | None:
        facts = self._company_facts(ticker)
        if facts is None:
            return None
        eps = self._latest_annual_before(facts, "EarningsPerShareDiluted", as_of, "USD/shares")
        ni = self._latest_annual_before(facts, "NetIncomeLoss", as_of, "USD")
        eq = self._latest_annual_before(facts, "StockholdersEquity", as_of, "USD")
        if eps is None or ni is None or eq is None or eq[0] <= 0:
            return None
        return PointInTimeFundamentals(
            ticker=ticker, as_of=as_of, eps_diluted=eps[0], net_income=ni[0], stockholders_equity=eq[0]
        )


class SecFramesUniverseRepository(UniverseRepository):
    """Point-in-time sector membership ranked by SEC's EntityPublicFloat
    (self-reported market value of shares held by non-affiliates -- the
    closest free, comprehensive proxy to market cap), cross-checked
    against Assets to discard obvious filer unit/decimal errors (seen in
    practice: a micro-cap reporting a $953 billion float).

    Built from SEC's "frames" API, which returns every filer's value for a
    concept in one request -- thousands of companies, zero hand-curation,
    including ones that later delisted or went bankrupt (SEC keeps their
    historical filings). This is what actually avoids survivorship bias:
    not just point-in-time *fundamentals* (the other repository already
    had that), but a point-in-time *candidate pool* to rank in the first
    place.
    """

    _MAX_FLOAT_TO_ASSETS_RATIO = 50.0
    """Cross-check bound: a real company's public float and total assets
    are almost never more than ~50x apart. Ratios beyond that are XBRL
    unit/decimal filer errors, not real outliers -- discard, don't cap
    (unlike the ROE cap in ranking.py, where the underlying number is real
    and just needs winsorizing; here the number is simply wrong)."""

    def __init__(self, cache_dir: str | Path = "/tmp/sec_frames_cache") -> None:
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._sic_cache: dict[int, int | None] = {}
        self._all_sectors_memo: dict[tuple[str, int], dict[str, list[str]]] = {}

    def sectors(self) -> list[str]:
        return list(SECTOR_SIC_RANGES.keys())

    def _frame(self, taxonomy: str, concept: str, unit: str, year: int) -> dict:
        cache_file = self._cache_dir / f"{taxonomy}_{concept}_{unit}_{year}.json"
        if cache_file.exists():
            return json.loads(cache_file.read_text())
        data = _http_get_json(_FRAMES_URL.format(taxonomy=taxonomy, concept=concept, unit=unit, year=year))
        data = data or {"data": []}
        cache_file.write_text(json.dumps(data))
        return data

    def _sic_for_cik(self, cik: int) -> int | None:
        if cik in self._sic_cache:
            return self._sic_cache[cik]
        cache_file = self._cache_dir / f"sic_{cik}.json"
        if cache_file.exists():
            sic = json.loads(cache_file.read_text()).get("sic")
        else:
            data = _http_get_json(_SUBMISSIONS_URL.format(cik=cik)) or {}
            time.sleep(0.1)
            sic_str = data.get("sic")
            sic = int(sic_str) if sic_str else None
            cache_file.write_text(json.dumps({"sic": sic}))
        self._sic_cache[cik] = sic
        return sic

    @staticmethod
    def _sector_for_sic(sic: int) -> str | None:
        for sector, ranges in SECTOR_SIC_RANGES.items():
            if any(low <= sic <= high for low, high in ranges):
                return sector
        return None

    def get_candidates(self, sector: str, as_of: str, top_n: int) -> list[str]:
        return self.get_candidates_all_sectors(as_of, top_n)[sector]

    def get_candidates_all_sectors(
        self, as_of: str, top_n: int, *, scan_limit: int = 800
    ) -> dict[str, list[str]]:
        """More efficient than calling get_candidates per sector: sorts the
        full float frame once and buckets every sector in a single pass,
        since the same SIC lookups would otherwise be repeated per call.
        Memoized per (as_of, top_n) -- a TopPickSelector loops over all
        sectors for the same rebalance date, and re-scanning/re-bucketing
        the (already disk-cached) frame data on every one of those calls
        is pure waste.
        """
        memo_key = (as_of, top_n)
        if memo_key in self._all_sectors_memo:
            return self._all_sectors_memo[memo_key]

        year = int(as_of[:4])
        float_frame = self._frame("dei", "EntityPublicFloat", "USD", year)
        assets_frame = self._frame("us-gaap", "Assets", "USD", year)
        assets_by_cik = {r["cik"]: r["val"] for r in assets_frame.get("data", [])}

        candidates = []
        for r in float_frame.get("data", []):
            cik, float_val = r["cik"], r["val"]
            assets_val = assets_by_cik.get(cik)
            if not assets_val or float_val <= 0:
                continue
            ratio = float_val / assets_val
            if ratio > self._MAX_FLOAT_TO_ASSETS_RATIO or ratio < (1 / self._MAX_FLOAT_TO_ASSETS_RATIO):
                continue  # discard implausible filer data-entry errors
            candidates.append((cik, float_val, r.get("entityName", "")))

        candidates.sort(key=lambda c: -c[1])

        buckets: dict[str, list[str]] = defaultdict(list)
        cik_to_ticker = _primary_ticker_by_cik()

        for cik, _float_val, _name in candidates[:scan_limit]:
            if all(len(v) >= top_n for v in buckets.values()) and len(buckets) == len(SECTOR_SIC_RANGES):
                break
            ticker = cik_to_ticker.get(cik)
            if ticker is None:
                continue
            sic = self._sic_for_cik(cik)
            if sic is None:
                continue
            sector_name = self._sector_for_sic(sic)
            if sector_name is None or len(buckets[sector_name]) >= top_n:
                continue
            buckets[sector_name].append(ticker)

        result = {s: buckets.get(s, []) for s in SECTOR_SIC_RANGES}
        self._all_sectors_memo[memo_key] = result
        return result
