#!/usr/bin/env python3
"""Regression test: group-partial prefilter selection against the ToL taxonomy.

Pins the behavior of ``_pick_group_filter`` (and through it
``BioclipClassifier.classify_partial_prefilter``): when the viewer pins a
group but not the species, birdid must score the photo against ONLY that
group's species. The filter must be chosen by the pinned VALUE, not by the
rank the viewer happened to write it under, because the ToL taxonomy's rank
placement of a name can differ from the ladder's.

Regression (the reported bug): a snake pinned as order=Squamata collapsed the
whole partial run onto ONE species at ~100% (``Stenodactylus leptocosymbotes``
- the single spurious species ToL carries under an ORDER named Squamata),
instead of the ~8,475-species CLASS Squamata the name really denotes there.

Runs standalone (no pytest):  python3 test_partial_prefilter.py
No network, no model load (the ToL classifier is faked).
"""
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import birdid  # noqa: E402  (sys.path must be set first)
from birdid import _RANK_NAMES, _pick_group_filter, BioclipClassifier

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS: {name}")
    else:
        FAILURES.append(name)
        print(f"  FAIL: {name} {detail}")


class _R:
    """Rank sentinels mirroring pybioclip's Rank enum, passed through
    _pick_group_filter to the fake classifier unchanged."""
    GENUS = "genus"
    FAMILY = "family"
    ORDER = "order"
    CLASS = "class"
    PHYLUM = "phylum"
    KINGDOM = "kingdom"


RANKS = {name: getattr(_R, name.upper()) for name in _RANK_NAMES}


class FakeTol:
    """Mimics pybioclip's TreeOfLifeClassifier label lookup for the ranks
    birdid uses, reproducing the real ToL quirk that broke Squamata: the name
    exists BOTH as an order (1 spurious species) and as a class (thousands)."""

    def __init__(self):
        self.labels = {
            ("order", "Squamata"): {"Stenodactylus leptocosymbotes"},
            ("class", "Squamata"): {f"lizard {i}" for i in range(8475)},
            ("family", "Colubridae"): {f"colubrid {i}" for i in range(1594)},
            ("genus", "Dendrelaphis"): {
                "Dendrelaphis formosus", "Dendrelaphis kopsteini",
                "Dendrelaphis pictus"},
            ("phylum", "Chordata"): {f"chordate {i}" for i in range(50000)},
            ("kingdom", "Animalia"): {f"animal {i}" for i in range(1000000)},
        }
        self.applied = None
        # stale sentinels: the method's `finally` must clear them after a
        # partial, or the next whole-tree predict stays restricted.
        self._subset_txt_embeddings = "STALE"
        self._subset_txt_names = "STALE"

    def create_taxa_filter(self, rank, values):
        value = values[0]
        key = (str(rank), value)
        if key not in self.labels:
            raise ValueError(f"Unknown {rank} received: {value}")
        return [True] * len(self.labels[key])

    def apply_filter(self, mask):
        # recover which (rank, value) the applied mask came from by its size
        # (sizes are unique in the fake, mirroring the real label subsets)
        self.applied = next(
            (key for key, ids in self.labels.items()
             if len(ids) == len(mask)), None)


def _prefilter(ranks):
    """Full empty ladder with only the given ranks filled (viewer shape).
    `ranks` is a dict of rank-name -> value (e.g. {"order": "Squamata"})."""
    return {name: ranks.get(name, "") for name in _RANK_NAMES}


def test_pick_group_filter():
    print("\n== _pick_group_filter (filter selection) ==")
    tol = FakeTol()

    # --- the regression: Squamata pinned as an ORDER must resolve to the
    # CLASS (8475 species), not the degenerate 1-species ORDER entry ---
    mask, used_rank, used_value = _pick_group_filter(
        tol, _prefilter({"order": "Squamata", "class": "Reptilia",
                         "phylum": "Chordata", "kingdom": "Animalia"}), RANKS)
    check("Squamata order pin resolves to the CLASS (largest subset)",
          used_rank == "class" and used_value == "Squamata" and len(mask) == 8475,
          f"{used_rank=} {used_value=} {len(mask) if mask is not None else None}")

    # --- a genuine family pin stays at the family ---
    mask, used_rank, used_value = _pick_group_filter(
        tol, _prefilter({"family": "Colubridae", "order": "Squamata"}), RANKS)
    check("Colubridae pin stays at the family",
          used_rank == "family" and len(mask) == 1594,
          f"{used_rank=} {len(mask) if mask is not None else None}")

    # --- a genuine genus pin stays at the genus (a deep pin must not widen) ---
    mask, used_rank, used_value = _pick_group_filter(
        tol, _prefilter({"genus": "Dendrelaphis", "family": "Colubridae"}), RANKS)
    check("Dendrelaphis genus pin stays at the genus",
          used_rank == "genus" and len(mask) == 3,
          f"{used_rank=} {len(mask) if mask is not None else None}")

    # --- a value absent from ToL widens up the ladder (Reptilia -> phylum) ---
    mask, used_rank, used_value = _pick_group_filter(
        tol, _prefilter({"class": "Reptilia", "phylum": "Chordata",
                         "kingdom": "Animalia"}), RANKS)
    check("unknown class Reptilia widens to phylum Chordata",
          used_rank == "phylum" and used_value == "Chordata",
          f"{used_rank=} {used_value=}")

    # --- nothing valid -> whole tree fallback signal ---
    mask, used_rank, used_value = _pick_group_filter(
        tol, _prefilter({"class": "Reptilia"}), RANKS)
    check("no valid label -> (None, None, None)",
          mask is None and used_rank is None and used_value is None,
          f"{mask=} {used_rank=} {used_value=}")

    # --- empty ladder -> whole tree fallback signal ---
    mask, used_rank, used_value = _pick_group_filter(tol, {}, RANKS)
    check("empty ladder -> (None, None, None)",
          mask is None and used_rank is None and used_value is None,
          f"{mask=}")


def test_classify_partial_prefilter():
    print("\n== classify_partial_prefilter (end-to-end, mocked ToL) ==")
    with tempfile.TemporaryDirectory() as tmp:
        cls = BioclipClassifier(Namespace(cache_dir=tmp, device="cpu"))
    cls._Rank = _R
    tol = FakeTol()
    cls._load_tol = lambda: tol
    cls._classify_tol = lambda image, tax: {
        "species": "a squamate", "scientific": "X y", "confidence": 0.42,
        "alternatives": [], "reasoning": "mocked"}

    # The ladder the viewer writes for a snake pinned as Squamata.
    ladder = _prefilter({"order": "Squamata", "class": "Reptilia",
                         "phylum": "Chordata", "kingdom": "Animalia"})
    res = cls.classify_partial_prefilter("img", None, ladder)
    check("Squamata pin applies the CLASS filter (not the 1-species order)",
          tol.applied == ("class", "Squamata"), f"applied={tol.applied}")
    check("reasoning names the class Squamata prefilter",
          "class 'Squamata'" in res["reasoning"], res["reasoning"])
    check("result flows through from the restricted search",
          res["species"] == "a squamate" and res["confidence"] == 0.42,
          str(res))

    # The subset reset: after a partial, the classifier must not stay filtered
    # for the next (whole-tree) predict.
    check("ToL subset reset after the partial",
          tol._subset_txt_embeddings is None and tol._subset_txt_names is None,
          str((tol._subset_txt_embeddings, tol._subset_txt_names)))


if __name__ == "__main__":
    test_pick_group_filter()
    test_classify_partial_prefilter()
    if FAILURES:
        print(f"\nRESULT: {len(FAILURES)} FAILED: {', '.join(FAILURES)}")
        sys.exit(1)
    print("\nRESULT: ALL TESTS PASSED")
