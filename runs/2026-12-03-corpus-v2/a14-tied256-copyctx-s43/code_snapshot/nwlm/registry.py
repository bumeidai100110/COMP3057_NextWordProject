"""Variant registry and construction factory.

Adding a new arm means: implement one model module, register one
``VariantSpec`` here, and add its CLI choice. The training loop and the
existing shipped variants never change again.

The four shipped variants keep their exact submodule and parameter names, so
every historical checkpoint continues to load and forward bit-identically.
Pending slots for the S1/S2/S3/S4 arms are registered up front so their names
are reserved; their business logic lands after C1, once P1 (assembly offline
recomputation) and the C0/C1 tying comparison are settled.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch.nn as nn

from .config import Config
from .errors import ConfigError, InvariantError
from .models import LSTMLanguageModel

ModelBuilder = Callable[[int, Config], nn.Module]
VariantStatus = Literal["implemented", "pending"]


@dataclass(frozen=True)
class VariantSpec:
    """Static description of one training arm."""

    name: str
    use_attention: bool
    use_copy: bool
    description: str
    status: VariantStatus
    builder: ModelBuilder | None = None


def _default_builder(vocab_size: int, cfg: Config) -> nn.Module:
    return LSTMLanguageModel(vocab_size, cfg)


def _pending_builder(name: str) -> ModelBuilder:
    def _build(_vocab_size: int, cfg: Config) -> nn.Module:
        raise InvariantError(
            f"variant {name!r} is registered as pending; no builder is wired "
            f"yet. Expected: an implemented S1/S2/S3/S4 arm after C1. "
            f"Actual: status='pending' for config={cfg.to_resolved_dict()}. "
            "Next step: land the arm implementation and register its builder "
            "before launching this variant."
        )

    return _build


_REGISTRY: dict[str, VariantSpec] = {
    spec.name: spec
    for spec in (
        VariantSpec(
            name="basic",
            use_attention=False,
            use_copy=False,
            description="Plain LSTM readout baseline.",
            status="implemented",
            builder=_default_builder,
        ),
        VariantSpec(
            name="attn",
            use_attention=True,
            use_copy=False,
            description="Dual-view attention readout on top of the LSTM.",
            status="implemented",
            builder=_default_builder,
        ),
        VariantSpec(
            name="copy",
            use_attention=False,
            use_copy=True,
            description="Copy head over the final LSTM state.",
            status="implemented",
            builder=_default_builder,
        ),
        VariantSpec(
            name="both",
            use_attention=True,
            use_copy=True,
            description="Attention readout plus copy head.",
            status="implemented",
            builder=_default_builder,
        ),
        # --- Reserved slots: implement after C1, in order c -> b -> a. ---
        VariantSpec(
            name="s3_additive_output",
            use_attention=False,
            use_copy=False,
            description="Pillar c: additive output layer; builder pending.",
            status="pending",
            builder=_pending_builder("s3_additive_output"),
        ),
        VariantSpec(
            name="s2_copy_lemma",
            use_attention=False,
            use_copy=True,
            description="Pillar b: copy nomination lemma + gated auxiliary loss.",
            status="pending",
            builder=_pending_builder("s2_copy_lemma"),
        ),
        VariantSpec(
            name="s1a_inter_serial",
            use_attention=True,
            use_copy=False,
            description="Pillar a: inter-layer attention, serial combination.",
            status="pending",
            builder=_pending_builder("s1a_inter_serial"),
        ),
        VariantSpec(
            name="s1b_inter_residual_gated",
            use_attention=True,
            use_copy=False,
            description="Pillar a: inter-layer attention, residual gating.",
            status="pending",
            builder=_pending_builder("s1b_inter_residual_gated"),
        ),
        VariantSpec(
            name="s4_stack",
            use_attention=True,
            use_copy=True,
            description="Pillar a+b+c three-pillar stack.",
            status="pending",
            builder=_pending_builder("s4_stack"),
        ),
    )
}


def known_variants() -> list[str]:
    """Every registered variant name, shipped and pending."""
    return list(_REGISTRY)


def shipped_variants() -> list[str]:
    """Registered variants that have an implemented builder."""
    return [name for name, spec in _REGISTRY.items() if spec.status == "implemented"]


def get_spec(name: str) -> VariantSpec:
    """Return the spec for ``name``; reject an unknown variant fail-closed."""
    if name not in _REGISTRY:
        raise ConfigError(
            f"Unknown variant: {name!r}. Expected one of "
            f"{sorted(_REGISTRY)}. Actual: no registration entry. "
            "Next step: spell an existing variant, or register the new arm in "
            "nwlm/registry.py before launching."
        )
    return _REGISTRY[name]


def apply_flags(cfg: Config, variant: str) -> Config:
    """Return a copy of ``cfg`` with the variant's attention/copy switches set."""
    spec = get_spec(variant)
    from dataclasses import replace

    return replace(cfg, use_attention=spec.use_attention, use_copy=spec.use_copy)


def build_variant_model(vocab_size: int, cfg: Config, variant: str) -> nn.Module:
    """Factory entry point: build the model registered for ``variant``."""
    spec = get_spec(variant)
    if spec.builder is None:
        raise InvariantError(
            f"variant {variant!r} has no builder. Expected: a registered "
            f"callable. Actual: builder=None, status={spec.status}. "
            "Next step: wire the arm builder into its VariantSpec."
        )
    return spec.builder(vocab_size, cfg)
