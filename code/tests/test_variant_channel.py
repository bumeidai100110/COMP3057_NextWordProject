"""Variant channel tests for the detached launch chain.

The queue strips ``--variant`` out of COMP3057_EXTRA and forwards it through
``COMP3057_VARIANT``; the supervisor reads that env var instead of hard-coding
``both``. These tests cover both the env seam and a mirror of the supervisor's
final train.py command assembly, so a wrong variant would fail at the command
level rather than only at helper level.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
_TOOLS_DIR = _CODE_DIR / "tools"
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import train_queue  # noqa: E402


def _arm(arm_id: str, args: list[str]) -> dict:
    return {
        "id": arm_id,
        "script": "code/train.py",
        "run_dir": f"runs/x/{arm_id}",
        "args": args,
        "lock_mhz": 1900,
    }


def _ps1_train_argv(env: dict[str, str]) -> list[str]:
    """Mirror the train.py argv assembled by ``arch_arm.ps1``.

    The supervisor rebuilds variant/seed/early-stop/output/results from env and
    appends the remaining switches from COMP3057_EXTRA.
    """
    argv = [
        "code/train.py",
        "--variant",
        env["COMP3057_VARIANT"],
        "--seed",
        env["COMP3057_SEED"],
        "--early-stop-metric",
        "all",
        "--output-dir",
        "<ckpt>",
        "--results-dir",
        "<res>",
    ]
    extra = env["COMP3057_EXTRA"]
    if extra:
        argv += extra.split(" ")
    return argv


class VariantChannelTests(unittest.TestCase):
    def test_variant_lifted_to_env_and_removed_from_extra(self) -> None:
        env = train_queue._wrapper_env(
            _arm(
                "X_attn",
                ["--variant", "attn", "--tie-weights", "--seed", "42"],
            )
        )
        self.assertEqual(env["COMP3057_VARIANT"], "attn")
        self.assertNotIn("--variant", env["COMP3057_EXTRA"].split())
        self.assertIn("--tie-weights", env["COMP3057_EXTRA"].split())

    def test_final_command_variant_per_arm(self) -> None:
        arms = [
            (
                "A15_tied256_basic_s42",
                ["--variant", "basic", "--seed", "42", "--tie-weights", "--hidden-dim", "256"],
                "basic",
                True,
                False,
            ),
            (
                "A16_tied256_attn_s42",
                ["--variant", "attn", "--seed", "42", "--tie-weights", "--hidden-dim", "256"],
                "attn",
                True,
                False,
            ),
            (
                "A17_tied256_copy_s42",
                ["--variant", "copy", "--seed", "42", "--tie-weights", "--hidden-dim", "256"],
                "copy",
                True,
                False,
            ),
            (
                "A18_tied256_basic_interlyr_s42",
                [
                    "--variant", "basic", "--seed", "42", "--tie-weights",
                    "--hidden-dim", "256", "--interlayer-attn",
                ],
                "basic",
                True,
                True,
            ),
            (
                "A19_untied256_basic_s42",
                [
                    "--variant", "basic", "--seed", "42", "--embed-dim", "256",
                    "--hidden-dim", "256", "--tied-output-init", "uniform_01",
                ],
                "basic",
                False,
                False,
            ),
        ]

        resolved: list[dict[str, object]] = []
        for arm_id, args, exp_variant, exp_tie, exp_inter in arms:
            env = train_queue._wrapper_env(_arm(arm_id, args))
            argv = _ps1_train_argv(env)
            variant_index = argv.index("--variant")
            variant = argv[variant_index + 1]
            self.assertEqual(variant, exp_variant, arm_id)
            self.assertEqual("--tie-weights" in argv, exp_tie, arm_id)
            self.assertEqual("--interlayer-attn" in argv, exp_inter, arm_id)
            self.assertNotIn("--variant", env["COMP3057_EXTRA"].split(), arm_id)
            resolved.append({"arm": arm_id, "argv": argv, "variant": variant})

        self.assertEqual(
            [row["variant"] for row in resolved],
            ["basic", "attn", "copy", "basic", "basic"],
        )

        a18 = next(row for row in resolved if row["arm"].startswith("A18"))
        self.assertIn("--interlayer-attn", a18["argv"])
        a19 = next(row for row in resolved if row["arm"].startswith("A19"))
        self.assertNotIn("--tie-weights", a19["argv"])


if __name__ == "__main__":
    unittest.main()
