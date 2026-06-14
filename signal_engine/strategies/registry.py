"""Strategy registry — the discovery primitive for the library (spec Part 4).

M1 hardcoded `strategy = TimeSeriesMomentum()` in the orchestrator. That does not scale to the
~50 strategies the spec calls for. This registry lets every strategy self-register by family and
name, so the harness can enumerate, filter and instantiate them uniformly without the orchestrator
importing each one by hand.

Determinism boundary (spec Part 7): this module is plain code. Registration happens at import
time; nothing here calls an LLM. A strategy class registers itself with `@register`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

from signal_engine.strategies.base import Strategy

# Recognised strategy families (spec Part 4). Used to tag and filter the library.
FAMILIES = frozenset(
    {"technical", "fundamental", "event"}
)

_REGISTRY: dict[str, type[Strategy]] = {}
_FAMILY: dict[str, str] = {}


def register(family: str) -> Callable[[type[Strategy]], type[Strategy]]:
    """Class decorator: register a Strategy implementation under its `meta.name`.

    The family must be one of FAMILIES. Registration is keyed by the instance's `meta.name`;
    a duplicate name is a programming error and raises, because a silent overwrite would let two
    strategies collide in the trial log and corrupt the multiple-testing count.
    """
    if family not in FAMILIES:
        raise ValueError(f"Unknown strategy family {family!r}; must be one of {sorted(FAMILIES)}")

    def _decorate(cls: type[Strategy]) -> type[Strategy]:
        instance = cls()  # instantiate once to read meta.name; cheap, no I/O in __init__
        name = instance.meta.name
        if name in _REGISTRY:
            raise ValueError(
                f"Strategy name {name!r} already registered by {_REGISTRY[name].__name__}; "
                "names must be unique (they key the trial log)."
            )
        _REGISTRY[name] = cls
        _FAMILY[name] = family
        return cls

    return _decorate


def get(name: str) -> Strategy:
    """Instantiate a registered strategy by name."""
    if name not in _REGISTRY:
        raise KeyError(f"No strategy registered as {name!r}. Known: {sorted(_REGISTRY)}")
    return _REGISTRY[name]()


def family_of(name: str) -> str:
    return _FAMILY[name]


def all_names(family: str | None = None) -> list[str]:
    """Sorted list of registered strategy names, optionally filtered by family.

    Sorted so enumeration order is deterministic (the trial log and result hash depend on it).
    """
    names = sorted(_REGISTRY)
    if family is not None:
        names = [n for n in names if _FAMILY[n] == family]
    return names


def instantiate_all(family: str | None = None) -> Iterator[Strategy]:
    """Yield a fresh instance of every registered strategy (optionally one family)."""
    for name in all_names(family):
        yield _REGISTRY[name]()


def load_library() -> None:
    """Import the strategy library so every @register decorator runs.

    Importing the `library` subpackage triggers registration as a side effect. Kept as an explicit
    call (not an import-time side effect of this module) so tests can assert on an empty registry.
    """
    import signal_engine.strategies.library  # noqa: F401  (import for side effects)
