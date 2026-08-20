"""Static validation and restricted execution for agent-generated strategy code.

This is a best-effort allowlist check, not a real sandbox: it catches
accidental and obviously malicious code (arbitrary imports, filesystem/
network access, dunder-based sandbox escapes, dynamic eval/exec) via AST
inspection before anything is executed, and executes validated code with a
stripped-down `__builtins__`. It does not protect against a determined
attacker with unbounded compute/memory -- that requires OS-level isolation
(subprocess with resource limits, a restricted user, or a container), which
is out of scope for Phase 1. Treat this as a guardrail against a
malfunctioning LLM output, not a security boundary against adversarial code.
"""

from __future__ import annotations

import ast
import builtins as _builtins_module
from dataclasses import dataclass, field

# Modules an agent-generated strategy is allowed to import. Anything else
# (os, sys, subprocess, socket, shutil, ctypes, pickle, importlib, ...) is
# rejected before the code ever runs.
ALLOWED_IMPORT_PREFIXES = (
    "__future__",
    "finance_rsi",
    "nautilus_trader",
    "decimal",
    "dataclasses",
    "typing",
    "math",
    "statistics",
    "collections",
    "enum",
    "datetime",
    "numpy",
    "pandas",
)

# Builtins dynamic-execution / introspection escape hatches are always
# blocked, regardless of the import allowlist above.
FORBIDDEN_NAMES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "input",
        "globals",
        "locals",
        "vars",
        "breakpoint",
        "exit",
        "quit",
        "help",
    }
)

# Attribute access patterns commonly used to climb out of a restricted
# namespace back to real builtins (e.g. ().__class__.__bases__[0].__subclasses__()).
FORBIDDEN_ATTRIBUTES = frozenset(
    {
        "__globals__",
        "__builtins__",
        "__subclasses__",
        "__bases__",
        "__mro__",
        "__base__",
        "__code__",
        "__closure__",
        "__loader__",
        "__spec__",
        "__import__",
    }
)


def _is_allowed_import(module_name: str) -> bool:
    return any(
        module_name == prefix or module_name.startswith(prefix + ".")
        for prefix in ALLOWED_IMPORT_PREFIXES
    )


def _restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
    if not _is_allowed_import(name):
        raise ImportError(f"Import of {name!r} is not permitted in generated strategy code")
    return _builtins_module.__import__(name, globals, locals, fromlist, level)


_SAFE_BUILTINS = {
    name: getattr(_builtins_module, name)
    for name in (
        "hasattr",
        "getattr",
        "setattr",
        "abs",
        "all",
        "any",
        "bool",
        "dict",
        "enumerate",
        "filter",
        "float",
        "int",
        "isinstance",
        "issubclass",
        "len",
        "list",
        "map",
        "max",
        "min",
        "print",
        "range",
        "reversed",
        "round",
        "set",
        "sorted",
        "str",
        "sum",
        "super",
        "tuple",
        "zip",
    )
    if hasattr(_builtins_module, name)
}
_SAFE_BUILTINS.update(
    {
        "True": True,
        "False": False,
        "None": None,
        "Exception": Exception,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "KeyError": KeyError,
        "StopIteration": StopIteration,
        # Required by the `class` statement and `import` statement
        # bytecode respectively; not reachable as a bare Name reference
        # from source (validate_strategy_source blocks explicit
        # `__import__` calls), and re-checked against the allowlist here
        # as defense in depth.
        "__build_class__": _builtins_module.__build_class__,
        "__import__": _restricted_import,
    }
)


class SanitizationError(ValueError):
    """Raised when agent-generated code fails static validation."""

    def __init__(self, violations: list[str]) -> None:
        self.violations = violations
        super().__init__("Strategy code failed sanitization:\n" + "\n".join(violations))


@dataclass(frozen=True)
class SanitizationResult:
    ok: bool
    violations: list[str] = field(default_factory=list)


def validate_strategy_source(source: str) -> SanitizationResult:
    """Statically validate generated strategy source. Never executes it."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return SanitizationResult(ok=False, violations=[f"SyntaxError: {exc}"])

    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not _is_allowed_import(alias.name):
                    violations.append(f"Disallowed import: {alias.name!r} (line {node.lineno})")
        elif isinstance(node, ast.ImportFrom):
            module_name = node.module or ""
            if not _is_allowed_import(module_name):
                violations.append(f"Disallowed import: {module_name!r} (line {node.lineno})")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            violations.append(f"Disallowed name: {node.id!r} (line {node.lineno})")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRIBUTES:
            violations.append(f"Disallowed attribute access: {node.attr!r} (line {node.lineno})")

    return SanitizationResult(ok=not violations, violations=violations)


def safe_exec_strategy_module(source: str, module_name: str = "generated_strategy") -> dict:
    """Validate then exec agent-generated source into a fresh namespace.

    Returns the resulting module namespace (a dict) so the caller can pull
    out the Strategy/StrategyConfig classes it defines.
    """
    result = validate_strategy_source(source)
    if not result.ok:
        raise SanitizationError(result.violations)

    import sys
    import types

    namespace: dict = {"__name__": module_name, "__builtins__": _SAFE_BUILTINS}
    
    # Create and register a mock module in sys.modules so python's dataclasses
    # module can inspect the namespace of classes compiled dynamically via exec.
    mock_module = types.ModuleType(module_name)
    mock_module.__dict__.update(namespace)
    sys.modules[module_name] = mock_module

    code = compile(source, filename=f"<{module_name}>", mode="exec")
    try:
        exec(code, namespace)  # noqa: S102 -- validated + restricted-builtins exec, by design
        mock_module.__dict__.update(namespace)
    except Exception as e:
        # Clean up on failure
        sys.modules.pop(module_name, None)
        raise e
        
    return namespace
