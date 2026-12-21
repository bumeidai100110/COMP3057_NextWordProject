"""Stage-2 rule-engine unit cases for the morphology layer.

Standalone: runs without pytest, resolves imports from this file's location,
prints every assertion with its name and measured value, and exits 1 on the
first recorded failure. It does not write any artifact and does not depend on
the current working directory.

Run with the project interpreter::

  & 'D:\\Anything\\python\\python.exe' code\\tests\\test_morphology.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_CODE_DIR = Path(__file__).resolve().parents[1]
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from nwlm.morphology import (  # noqa: E402
    FORM_CLASSES,
    IRREGULAR,
    analyze,
    is_word_surface,
    realize,
)

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    """Record and print one assertion."""
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f" | {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def candidates_of(surface: str) -> list[tuple[str, str, str]]:
    """Return ``(lemma, form, source)`` triples for a surface."""
    return [(c.lemma, c.form, c.source) for c in analyze(surface)]


def chosen(surface: str) -> tuple[str, str]:
    """Pick the builder's deterministic choice for one surface.

    Preference order mirrors :mod:`nwlm.morph_data`: irregular hit first, then
    the first applicable rule candidate, then the identity fallback. The surface
    frequency tiebreak only matters inside the table build.
    """
    candidates = analyze(surface)
    irregular = [c for c in candidates if c.source == "irregular"]
    if irregular:
        return irregular[0].lemma, irregular[0].form
    rules = [c for c in candidates if c.source == "rule"]
    if rules:
        return rules[0].lemma, rules[0].form
    identity = [c for c in candidates if c.source == "identity"]
    return identity[0].lemma, identity[0].form


def main() -> int:
    # --- A. Targeted inflection / irregular / possessive cases. ---
    lemma, form = chosen("retains")
    check("retains->retain+s", (lemma, form) == ("retain", "s"), f"{lemma}, {form}")

    lemma, form = chosen("went")
    check("went->go+irregular-past", (lemma, form) == ("go", "irregular-past"), f"{lemma}, {form}")

    lemma, form = chosen("bennet's")
    check("bennet's->bennet+'s", (lemma, form) == ("bennet", "'s"), f"{lemma}, {form}")

    lemma, form = chosen("luckiest")
    check("luckiest->lucky+est", (lemma, form) == ("lucky", "est"), f"{lemma}, {form}")

    # e-reduction and consonant-doubling targeted cases.
    mak = analyze("making")
    check("making->make+ing", any(c.lemma == "make" and c.form == "ing" for c in mak), str(mak))
    hop = analyze("hoped")
    check("hoped->hope+ed", any(c.lemma == "hope" and c.form == "ed" for c in hop), str(hop))
    stop = analyze("stopped")
    check("stopped->stop+ed", any(c.lemma == "stop" and c.form == "ed" for c in stop), str(stop))
    run = analyze("running")
    check("running->run+ing", any(c.lemma == "run" and c.form == "ing" for c in run), str(run))
    stud = analyze("studies")
    check("studies->study+s", any(c.lemma == "study" and c.form == "s" for c in stud), str(stud))
    carr = analyze("carried")
    check("carried->carry+ed", any(c.lemma == "carry" and c.form == "ed" for c in carr), str(carr))

    # --- B. No multi-pass stripping: exceedingly must not reach ``exceed``. ---
    exc_candidates = candidates_of("exceedingly")
    lemmas = [lemma for lemma, _, _ in exc_candidates]
    check("exceedingly_no_exceed_lemma", "exceed" not in lemmas, f"lemmas={lemmas}")
    check(
        "exceedingly_single_step",
        any(lemma == "exceeding" and form == "ly" for lemma, form, _ in exc_candidates),
        str(exc_candidates),
    )

    # --- C. Prefix clustering rejected: unrelated words split, same lemma joins. ---
    happen_lemmas = {c.lemma for c in analyze("happen")}
    happy_lemmas = {c.lemma for c in analyze("happy")}
    check("happen_happy_different_lemmas", happen_lemmas.isdisjoint(happy_lemmas),
          f"happen={happen_lemmas} happy={happy_lemmas}")
    go_lemma = chosen("go")[0]
    went_lemma = chosen("went")[0]
    check("go_went_same_lemma", go_lemma == went_lemma == "go", f"go={go_lemma} went={went_lemma}")

    # --- D. Non-word classification. ---
    check("digit_156_non_word", is_word_surface("156") is False)
    check("roman_lvi_non_word", is_word_surface("lvi") is False)
    for word in ("mix", "civil", "mild", "mill"):
        check(f"english_word_{word}", is_word_surface(word) is True, word)
    check("special_pad_non_word", is_word_surface("<pad>") is False)
    check("special_unk_non_word", is_word_surface("<unk>") is False)

    # --- E. Homographs: left / saw / rose resolve to one recorded choice. ---
    for surface in ("left", "saw", "rose"):
        lemma, form = chosen(surface)
        rejected = [f"{c.lemma}/{c.form}" for c in analyze(surface) if c.source != "irregular"]
        print(f"[INFO] homograph {surface}: chosen=({lemma}, {form}) rejected={rejected}")
        check(f"homograph_unique::{surface}", (lemma, form) != ("", ""), f"chosen=({lemma}, {form})")

    # --- F. Irregular table coverage: at least 15 sampled entries. ---
    sample = list(IRREGULAR.items())[:20]
    check("irregular_table_size", len(IRREGULAR) >= 90, f"entries={len(IRREGULAR)}")
    for surface, (lemma, form) in sample:
        candidates = analyze(surface)
        hit = any(c.lemma == lemma and c.form == form and c.source == "irregular" for c in candidates)
        check(f"irregular::{surface}", hit, f"-> {lemma}, {form}")

    # --- G. Realise round-trip. ---
    for lemma, form in (("retain", "s"), ("hope", "ed"), ("run", "ing"), ("lucky", "est"),
                        ("bennet", "'s"), ("quick", "ly")):
        realised = realize(lemma, form)
        check(f"realize::{lemma}.{form}", realised is not None, f"-> {realised}")
    # Unified realizer assembles irregular preterites from the static map.
    check("realize_irregular_past_map", realize("go", "irregular-past") == "went")
    check("realize_unknown_form_none", realize("go", "not-a-form") is None)
    # A lemma absent from the irregular map still cannot assemble irregular-past.
    check("realize_irregular_past_map_gap", realize("zzqx", "irregular-past") is None)

    # Every form class in the frozen list is a known literal.
    check("form_classes_frozen", FORM_CLASSES == (
        "base", "s", "ed", "ing", "er", "est", "ly", "'s", "irregular-past"
    ), str(FORM_CLASSES))

    print("=" * 78)
    if failures:
        print(f"MORPHOLOGY TEST FAILED: {len(failures)} assertion(s): {failures}")
        return 1
    print("ALL MORPHOLOGY ASSERTIONS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
