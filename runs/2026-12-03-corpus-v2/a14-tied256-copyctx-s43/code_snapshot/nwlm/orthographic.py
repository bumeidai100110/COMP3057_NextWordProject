"""Compatibility re-export of the unified realizer (v3).

The previous counterfactual second realizer lived here alongside the frozen
concatenating :func:`nwlm.morphology.realize`. Per the v3 morphology cleanup
the two rule sets are merged into :mod:`nwlm.realization`; this module keeps
the historical ``realize_orthographic`` name as a thin alias so existing
import sites keep working. No separate orthographic rules are implemented
here anymore.
"""

from __future__ import annotations

from .realization import realize, realize_all  # noqa: F401

__all__ = ["realize_orthographic", "realize", "realize_all"]


def realize_orthographic(lemma: str, form: str) -> str | None:
    """Alias for :func:`nwlm.realization.realize`."""
    return realize(lemma, form)
