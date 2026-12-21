"""Offline generator for the static irregular form maps consumed by the
unified realizer :mod:`nwlm.realization`.

The generator scans the Stage-1 vocabulary, asks lemminflect for every
inflection table it knows for each oracle lemma, keeps only surfaces that are
attested in the training vocabulary, and splits each into:

* ``IRREGULAR_PAST`` -- preterite / past-participle surfaces not produced by the
  regular ``-ed`` rule;
* ``IRREGULAR_S`` -- plural / 3sg surfaces not produced by the regular ``-s``
  rule;
* ``IRREGULAR_COMP`` -- irregular comparative / superlative surfaces.

Output: ``code/nwlm/irregular_data.py`` with sorted, deterministic literals.
No network access is required; lemminflect dictionaries are bundled offline.

Usage::

    & 'D:\\Anything\\python\\python.exe' code\\tools\\generate_irregular_data.py
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from nwlm.config import Config  # noqa: E402
from nwlm.data import prepare_data  # noqa: E402
from nwlm.morphology import is_word_surface  # noqa: E402
from nwlm.realization import (  # noqa: E402
    regular_ed,
    regular_er,
    regular_est,
    regular_ing,
    regular_s,
)

OUTPUT = CODE_ROOT / "nwlm" / "irregular_data.py"

VBD_VBN = {"VBD", "VBN"}
NNS_VBZ = {"NNS", "VBZ"}
JJR_RBR = {"JJR", "RBR"}
JJS_RBS = {"JJS", "RBS"}


def _render_map(title: str, mapping: dict[str, list[str] | dict[str, str]]) -> str:
    lines = [f"{title}: dict[str, object] = {{"]
    for key in sorted(mapping):
        value = mapping[key]
        lines.append(f"    {key!r}: {value!r},")
    lines.append("}")
    return "\n".join(lines)


def main() -> int:
    from lemminflect import getAllInflections, getAllLemmas

    cfg = Config(min_freq=3)
    data = prepare_data(cfg, verbose=False)
    word_types = {token for token in data.vocab.itos if is_word_surface(token)}

    irregular_past_vbd: dict[str, set[str]] = defaultdict(set)
    irregular_past_vbn: dict[str, set[str]] = defaultdict(set)
    irregular_s: dict[str, set[str]] = defaultdict(set)
    irregular_ing: dict[str, set[str]] = defaultdict(set)
    irregular_comp: dict[str, dict[str, str]] = {}

    for surface in sorted(word_types):
        lemmas_by_pos = getAllLemmas(surface) or {}
        for pos, lemmas in lemmas_by_pos.items():
            for lemma in lemmas:
                # Hyphenated constructed readings (``over-come``) are not real
                # lemmas; the unhyphenated headword owns the family instead.
                if "-" in lemma:
                    continue
                inflections = getAllInflections(lemma, pos) or {}
                for tag, surfaces in inflections.items():
                    if surface not in surfaces:
                        continue
                    # The base headword itself is listed inside NNS / RBR / RBS
                    # by lemminflect; it is not an irregular inflected form.
                    if surface == lemma and tag not in VBD_VBN:
                        continue
                    if tag in VBD_VBN:
                        if surface != regular_ed(lemma):
                            if tag == "VBD":
                                irregular_past_vbd[lemma].add(surface)
                            else:
                                irregular_past_vbn[lemma].add(surface)
                    elif tag in NNS_VBZ:
                        if surface != regular_s(lemma):
                            irregular_s[lemma].add(surface)
                    elif tag in JJR_RBR:
                        if surface != regular_er(lemma):
                            irregular_comp.setdefault(lemma, {})["er"] = surface
                    elif tag in JJS_RBS:
                        if surface != regular_est(lemma):
                            irregular_comp.setdefault(lemma, {})["est"] = surface
                    elif tag == "VBG":
                        if surface != regular_ing(lemma):
                            irregular_ing[lemma].add(surface)

    def _ordered_past(lemma: str) -> list[str]:
        # Preterite surfaces first, past participles second; dedup preserving
        # that order so the single-string realizer returns the preterite.
        vbd = sorted(irregular_past_vbd.get(lemma, set()))
        vbn = sorted(irregular_past_vbn.get(lemma, set()) - set(vbd))
        return vbd + vbn

    past_lemmas = sorted(set(irregular_past_vbd) | set(irregular_past_vbn))
    past_out = {lemma: _ordered_past(lemma) for lemma in past_lemmas}
    s_out = {lemma: sorted(surfaces) for lemma, surfaces in sorted(irregular_s.items())}
    ing_out = {lemma: sorted(surfaces) for lemma, surfaces in sorted(irregular_ing.items())}
    comp_out = {lemma: dict(sorted(forms.items())) for lemma, forms in sorted(irregular_comp.items())}

    header = '''"""Static irregular form maps for the unified realizer.

This file is generated offline by
``code/tools/generate_irregular_data.py`` from the lemminflect dictionary and
the Stage-1 training vocabulary. Do not edit by hand; regenerate after a
vocabulary change.

* ``IRREGULAR_PAST``: lemma -> preterite / past-participle surfaces not formed
  by the regular ``-ed`` rule.
* ``IRREGULAR_S``: lemma -> plural / 3sg surfaces not formed by the regular
  ``-s`` rule.
* ``IRREGULAR_COMP``: lemma -> ``{"er": ..., "est": ...}`` irregular comparison.
"""

from __future__ import annotations

'''
    body = "\n\n".join(
        [
            _render_map("IRREGULAR_PAST", past_out),
            _render_map("IRREGULAR_S", s_out),
            _render_map("IRREGULAR_ING", ing_out),
            _render_map("IRREGULAR_COMP", comp_out),
        ]
    )
    OUTPUT.write_text(header + body + "\n", encoding="utf-8")
    print(
        f"wrote {OUTPUT.relative_to(CODE_ROOT)}: "
        f"past={len(past_out)} s={len(s_out)} ing={len(ing_out)} comp={len(comp_out)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
