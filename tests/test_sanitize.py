from __future__ import annotations

import pytest

from finance_rsi.utils.sanitize import (
    SanitizationError,
    safe_exec_strategy_module,
    validate_strategy_source,
)

VALID_STRATEGY_SOURCE = """
from decimal import Decimal
from nautilus_trader.trading.strategy import Strategy, StrategyConfig

class GeneratedConfig(StrategyConfig, frozen=True):
    trade_size: Decimal = Decimal("0.1")

class GeneratedStrategy(Strategy):
    def __init__(self, config):
        super().__init__(config)
"""


def test_valid_strategy_source_passes():
    result = validate_strategy_source(VALID_STRATEGY_SOURCE)
    assert result.ok
    assert result.violations == []


def test_valid_strategy_source_executes_and_defines_classes():
    namespace = safe_exec_strategy_module(VALID_STRATEGY_SOURCE)
    assert "GeneratedStrategy" in namespace
    assert "GeneratedConfig" in namespace


def test_syntax_error_is_reported_not_raised():
    result = validate_strategy_source("def broken(:\n")
    assert not result.ok
    assert "SyntaxError" in result.violations[0]


@pytest.mark.parametrize(
    "source",
    [
        "import os\nos.system('echo hi')\n",
        "import subprocess\n",
        "import socket\n",
        "eval('1+1')\n",
        "exec('x=1')\n",
        "__import__('os')\n",
        "x = ().__class__.__bases__[0].__subclasses__()\n",
        "open('/etc/passwd')\n",
    ],
)
def test_malicious_or_disallowed_source_is_rejected(source):
    result = validate_strategy_source(source)
    assert not result.ok
    assert result.violations


@pytest.mark.parametrize(
    "source",
    [
        "import os\n",
        "eval('1')\n",
    ],
)
def test_safe_exec_raises_sanitization_error_for_disallowed_source(source):
    with pytest.raises(SanitizationError):
        safe_exec_strategy_module(source)


def test_allowed_scientific_imports_pass():
    result = validate_strategy_source("import numpy\nimport pandas\nfrom decimal import Decimal\n")
    assert result.ok


def test_future_annotations_import_is_allowed():
    result = validate_strategy_source("from __future__ import annotations\n")
    assert result.ok
