"""Regression: manifest / metrics / stats JSON payloads survive Path objects.

The A13 lemma arm crashed at startup because ``lemma_map_path`` reached the
manifest as a ``Path`` and ``json.dump`` rejected it. The fix normalizes
``Path`` to ``str`` at the shared ``save_json`` choke point (and in
``Config.to_dict``); these tests pin both layers so a leaked ``Path`` can
never abort a run before the first epoch.

CPU-only; nothing is written under ``runs/`` and no training is launched.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.config import Config  # noqa: E402
from nwlm.manifest import collect_manifest  # noqa: E402
from nwlm.models import build_model  # noqa: E402
from nwlm.utils import jsonable, save_json  # noqa: E402


def _lemma_cfg(map_path: Path) -> Config:
    return Config(
        tie_weights=True,
        use_attention=True,
        use_copy=True,
        embed_dim=8,
        hidden_dim=8,
        dropout=0.0,
        lemma_form=True,
        lemma_vocab_size=8,
        lemma_map_path=map_path,
    )


class ManifestSerializationTests(unittest.TestCase):
    def test_lemma_arm_writes_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            results_dir = tmp / "results"
            map_path = tmp / "lemma_map.json"

            cfg = _lemma_cfg(map_path)
            model = build_model(32, cfg)
            manifest = collect_manifest(cfg, model, "both")

            save_json(manifest, results_dir / "run_manifest.json")
            loaded = json.loads((results_dir / "run_manifest.json").read_text("utf-8"))

            self.assertIn("command_line", loaded)
            self.assertIsInstance(loaded["command_line"], list)
            self.assertIn("total", loaded["parameters"])
            self.assertIsInstance(loaded["parameters"]["total"], int)
            self.assertIn("lemma_form", loaded["config"])
            self.assertTrue(loaded["config"]["lemma_form"])
            self.assertIn("lemma_map_path", loaded["config"])
            self.assertIsInstance(loaded["config"]["lemma_map_path"], str)
            self.assertTrue(loaded["config"]["lemma_map_path"].endswith("lemma_map.json"))

            lemma_stats = {
                "lemma_vocab_size": 8,
                "lemma_target_fallback_tokens": 3,
                "lemma_target_count": 128,
            }
            save_json(lemma_stats, results_dir / "lemma_stats.json")
            stats_loaded = json.loads(
                (results_dir / "lemma_stats.json").read_text("utf-8")
            )
            self.assertEqual(stats_loaded["lemma_vocab_size"], 8)

    def test_manifest_with_path_objects_is_jsonable(self) -> None:
        nested = {
            "lemma_map_path": Path("runs/lemma/v5/map.json"),
            "output_dir": Path("runs/arm/checkpoints"),
            "nested": {
                "subset_file": Path("data/subsets/half.json"),
                "tokens": [1, 2, 3],
                "tuple_pair": (Path("a/b.txt"), "keep"),
            },
            "plain": "unchanged",
            "count": 7,
        }

        normalized = jsonable(nested)

        self.assertEqual(normalized["lemma_map_path"], str(Path("runs/lemma/v5/map.json")))
        self.assertEqual(normalized["output_dir"], str(Path("runs/arm/checkpoints")))
        self.assertEqual(
            normalized["nested"]["subset_file"], str(Path("data/subsets/half.json"))
        )
        self.assertEqual(normalized["nested"]["tokens"], [1, 2, 3])
        self.assertEqual(
            normalized["nested"]["tuple_pair"], [str(Path("a/b.txt")), "keep"]
        )
        self.assertEqual(normalized["plain"], "unchanged")
        self.assertEqual(normalized["count"], 7)
        # The normalized payload must round-trip through json without error.
        json.dumps(normalized, ensure_ascii=False)


if __name__ == "__main__":
    unittest.main()
