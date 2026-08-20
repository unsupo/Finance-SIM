#!/usr/bin/env python3
"""CLI wrapper around finance_rsi.data.sec_edgar.SecEdgarFundamentalsRepository
-- prints point-in-time fundamentals (EPS, net income, equity, ROE) for one
ticker as of a given date.

The actual fetching/point-in-time logic lives in the package, not here.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from finance_rsi.data.sec_edgar import SecEdgarFundamentalsRepository  # noqa: E402


def main() -> None:
    ticker = sys.argv[1]
    as_of = sys.argv[2] if len(sys.argv) > 2 else "2016-08-01"
    result = SecEdgarFundamentalsRepository().get(ticker, as_of)
    if result is None:
        print(json.dumps(None))
        return
    payload = asdict(result)
    payload["roe"] = result.roe
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
