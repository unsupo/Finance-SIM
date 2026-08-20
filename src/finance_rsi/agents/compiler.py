"""Turns raw LLM output from ``StrategyCompilerAgent`` into a runnable
NautilusTrader ``Strategy`` instance.

Split into three composable, independently testable stages -- extracting
markdown code fences and normalizing common LLM-output quirks is a
different concern from finding the compiled StrategyConfig/Strategy
subclasses, which is different again from instantiating one with sensible
default field values. Originally this was ~110 lines inline inside
``RsiLoopController.step()``; it's here now specifically so
``testbed/adapters.py``'s ``AgentGeneratedStrategyAdapter`` can compile an
agent's proposal through the exact same pipeline the loop uses, rather than
a second, drifting copy of the same logic.
"""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy, StrategyConfig

from finance_rsi.utils.sanitize import safe_exec_strategy_module


def extract_and_sanitize_strategy_source(compiled_code: str) -> str:
    """Strip markdown code fences and rewrite known LLM-output quirks
    (wrong method/attribute names the compiler agent tends to hallucinate)
    into valid NautilusTrader API calls."""
    strategy_source = compiled_code
    if "```python" in strategy_source:
        strategy_source = strategy_source.split("```python")[1].split("```")[0].strip()
    elif "```" in strategy_source:
        strategy_source = strategy_source.split("```")[1].split("```")[0].strip()

    strategy_source = re.sub(
        r"self\.config\s*(?::\s*[\w.]+)?\s*=\s*\w+",
        "# self.config assignment removed",
        strategy_source,
    )
    strategy_source = re.sub(r"\bbar\.ts\b", "bar.ts_event", strategy_source)
    strategy_source = re.sub(r"(?<!Client)(?<!Venue)OrderId", "ClientOrderId", strategy_source)
    strategy_source = strategy_source.replace("VenueId", "Venue")
    strategy_source = strategy_source.replace(".is_initialized", ".initialized")
    strategy_source = strategy_source.replace(".balance()", ".balance(account.base_currency)")
    strategy_source = strategy_source.replace(".balance_total()", ".balance_total(account.base_currency)")
    strategy_source = strategy_source.replace(".venue_id", ".venue")
    strategy_source = strategy_source.replace("account.base_currency", "self.instrument.quote_currency")
    strategy_source = strategy_source.replace(".value.as_double()", ".value")
    strategy_source = strategy_source.replace("side=side", "order_side=side")
    strategy_source = strategy_source.replace("side=order_side", "order_side=order_side")
    strategy_source = strategy_source.replace("qty=", "quantity=")
    strategy_source = strategy_source.replace(").value", ").as_double()")
    strategy_source = re.sub(
        r"Decimal\(str\((account\.balance_total\([^)]+\))\)\)",
        r"\1.as_decimal()",
        strategy_source,
    )
    strategy_source = re.sub(
        r"Decimal\(str\((account\.balance_free\([^)]+\))\)\)",
        r"\1.as_decimal()",
        strategy_source,
    )


    if "PositionState" in strategy_source:
        strategy_source = strategy_source.replace(", PositionState", "")
        strategy_source = strategy_source.replace("PositionState, ", "")
        strategy_source = strategy_source.replace("import PositionState", "import PositionSide")
        mock_class = (
            "\nfrom enum import Enum\nclass PositionState(Enum):\n    OPEN = 1\n    CLOSED = 2\n    ACTIVE = 1\n"
        )
        strategy_source = mock_class + strategy_source

    has_instrument_id_import = any(
        "import" in line and "InstrumentId" in line for line in strategy_source.splitlines()
    )
    if "InstrumentId" in strategy_source and not has_instrument_id_import:
        strategy_source = "from nautilus_trader.model.identifiers import InstrumentId\n" + strategy_source

    return strategy_source


def compile_strategy_classes(strategy_source: str) -> tuple[type[StrategyConfig], type[Strategy]]:
    """Exec the sanitized source in a restricted namespace (see
    ``utils/sanitize.py``) and locate the StrategyConfig/Strategy subclasses
    it defines."""
    namespace = safe_exec_strategy_module(strategy_source)

    config_cls: type[StrategyConfig] | None = None
    strategy_cls: type[Strategy] | None = None
    for _name, val in namespace.items():
        if isinstance(val, type):
            if issubclass(val, StrategyConfig) and val is not StrategyConfig:
                config_cls = val
            elif issubclass(val, Strategy) and val is not Strategy:
                strategy_cls = val

    if not config_cls or not strategy_cls:
        raise ValueError("Strategy or StrategyConfig subclass not found in compiled strategy module")

    return config_cls, strategy_cls


def instantiate_strategy(
    strategy_cls: type[Strategy],
    config_cls: type[StrategyConfig],
    *,
    instrument_id: InstrumentId,
    bar_type: BarType,
) -> Strategy:
    """Instantiate a compiled strategy, filling any config field beyond
    instrument_id/bar_type with a type-directed default heuristic -- an LLM
    frequently emits a required field with no default, and this keeps the
    loop running instead of hard-failing on that alone."""
    config_args: dict[str, Any] = {"instrument_id": instrument_id, "bar_type": bar_type}
    import msgspec
    required_fields = set()
    try:
        for f in msgspec.structs.fields(config_cls):
            if f.default is msgspec.NODEFAULT and f.default_factory is msgspec.NODEFAULT:
                required_fields.add(f.name)
    except Exception:
        required_fields = set(config_cls.__annotations__.keys())

    for name in required_fields:
        if name in config_args:
            continue
        type_val = config_cls.__annotations__.get(name)
        if type_val is None:
            continue
        type_str = str(type_val)
        if name in ("venue", "venue_id"):
            from nautilus_trader.model.identifiers import Venue

            config_args[name] = Venue("SIM")
        elif "Decimal" in type_str or "float" in type_str:
            config_args[name] = Decimal("0.1")
        elif "int" in type_str:
            config_args[name] = 10
        elif "str" in type_str:
            config_args[name] = ""
        elif "AccountId" in type_str:
            from nautilus_trader.model.identifiers import AccountId

            config_args[name] = AccountId("SIM-1")
        elif "Venue" in type_str:
            from nautilus_trader.model.identifiers import Venue

            config_args[name] = Venue("SIM")

    config_instance = config_cls(**config_args)
    return strategy_cls(config_instance)
