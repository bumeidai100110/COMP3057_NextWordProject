"""Exception hierarchy for the nwlm training path.

Every raised error below carries a message stating the expected value, the
actual value and the next step to take. The hierarchy deliberately also
inherits from the closest builtin exception (``ValueError`` /
``FileNotFoundError`` / ``RuntimeError`` / ``AssertionError``) so existing
callers that catch those builtins keep working while the new typed hierarchy
becomes the public contract.
"""

from __future__ import annotations


class NwlmError(Exception):
    """Base class for all nwlm-specific errors."""


class ConfigError(NwlmError, ValueError):
    """Configuration failed validation, or an unknown/invalid field was given.

    Expected: a configuration whose fields match the training-path schema.
    Actual: a rejected value, unknown key, or out-of-range setting.
    Next step: fix the CLI flags / config file before launching the run.
    """


class DataError(NwlmError, FileNotFoundError):
    """Corpus, vocabulary or data-directory input could not be read.

    Expected: an existing, readable data directory with a valid vocabulary.
    Actual: a missing path, unreadable file, or malformed vocabulary entry.
    Next step: verify the data path and vocabulary file, then re-run.
    """


class CheckpointError(NwlmError, RuntimeError):
    """Checkpoint save/load failed: missing, corrupt, mismatched or half-loaded.

    Expected: a complete checkpoint whose variant, backend and config match the
    current run, with a supported ``schema_version``.
    Actual: a missing file, missing required key, variant/backend/config
    mismatch, unsupported schema, or partial state dict.
    Next step: use a checkpoint from the matching arm/backend, or start a fresh
    run; do not resume from a partially loaded state.
    """


class InvariantError(NwlmError, AssertionError):
    """An internal invariant that should never fail was violated.

    Expected: an internal condition guaranteed by the model construction or
    training loop.
    Actual: a dimension, storage-sharing, or state assumption that did not hold.
    Next step: treat this as a code defect; capture the model/config and the
    failing forward pass before rerunning.
    """
