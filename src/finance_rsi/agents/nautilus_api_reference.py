"""Real NautilusTrader indicator signatures, introspected live from the
installed package -- grounding for the Strategy Compiler prompt instead of
relying on the model's memorized/guessed API surface.

NautilusTrader's indicators are Cython extension types, so plain
`inspect.signature()` on `__init__` just returns the useless
`(self, /, *args, **kwargs)` every Cython constructor reports -- but Cython
classes conventionally put the *real* constructor signature as the first
line of the class docstring (numpydoc style), which does reflect the actual
parameters. `update_raw` (the method most often called with the wrong
argument count in observed failures, e.g. AverageTrueRange needing
high/low/close, not one value) is a regular method and *does* introspect
correctly via `inspect.signature()`.

This is computed fresh on every call rather than cached to a prompt file:
it's cheap (introspecting ~45 classes takes a fraction of a second) and
guarantees the reference can never drift from whatever nautilus_trader
version is actually installed, which a static file could silently do after
a `pip install --upgrade nautilus_trader`.
"""

from __future__ import annotations

import inspect

import nautilus_trader.indicators as _indicators_module

# Base/factory/enum types importable from the indicators namespace but not
# themselves concrete indicators meant to be instantiated in strategy code.
_NON_INDICATOR_NAMES = frozenset({"Indicator", "MovingAverage", "MovingAverageFactory", "MovingAverageType"})


def build_indicator_reference() -> str:
    """Returns a compact, alphabetically sorted text block of real
    `ClassName(constructor args)` + `update_raw(args)` signatures for every
    concrete indicator in `nautilus_trader.indicators`."""
    lines: list[str] = []
    classes = inspect.getmembers(_indicators_module, inspect.isclass)
    for name, cls in sorted(classes, key=lambda item: item[0]):
        if name in _NON_INDICATOR_NAMES:
            continue
        doc_first_line = (cls.__doc__ or "").strip().split("\n", 1)[0].strip()
        if doc_first_line.startswith(f"{name}("):
            lines.append(doc_first_line)
        else:
            # Not every class follows the docstring-signature convention;
            # say so explicitly rather than silently omitting the class or
            # (worse) fabricating a plausible-looking but wrong signature.
            lines.append(f"{name}(...)  # signature unavailable from docstring, verify before use")

        if hasattr(cls, "update_raw"):
            try:
                sig = inspect.signature(cls.update_raw)
                params = ", ".join(p for p in sig.parameters if p != "self")
                lines.append(f"  .update_raw({params})")
            except (TypeError, ValueError):
                pass

    return "\n".join(lines)
