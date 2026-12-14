#!/usr/bin/env python3
"""Regression test: the viewer's 'this is a bird' re-flag (bird:asBird).

The viewer can mark a capture the coarse pre-filter excluded as 'non-bird' as
a bird (writes ``bird:asBird=true``, mirroring ``bird:multiBird``). This pins
the pipeline side of that contract:

1) ``sidecar_as_bird`` reads the request flag.
2) ``classify_capture`` turns an asBird 'non-bird' capture into PENDING (so a
   normal run queues it instead of skipping it), while an asBird capture that
   is already identified ('done') or frozen ('confirmed') is untouched.
3) ``write_sidecar`` PRESERVES ``bird:asBird`` across every re-run (single,
   multi, --analyze-all) — it is a re-runnable REQUEST, not a verdict.
4) ``BioclipClassifier.classify(..., force_bird=True)`` skips the coarse
   bird/non-bird gate and routes straight to the bird ladder.

Runs standalone (no pytest):  python3 test_asbird.py
Uses only the pipeline's own writers/readers — no network, no models, no
eBird data. lxml is a pipeline dependency (pulled by bootstrap).
"""
import sys
import tempfile
from datetime import datetime
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import birdid  # noqa: E402  (sys.path must be set first)

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS: {name}")
    else:
        FAILURES.append(name)
        print(f"  FAIL: {name} {detail}")


def cfg():
    """The config object write_sidecar consults (dc_fields off = birdid writes
    only its bird:* fields, matching the viewer's runs)."""
    return type("C", (), {"dc_fields": False})


def set_as_bird(sidecar: Path):
    """Simulate the viewer's exiftool flag write: add <bird:asBird>true</...>
    to the sidecar, in place."""
    root = birdid._xmp_tree(sidecar)
    desc = birdid._find(root, "//rdf:Description")[0]
    birdid._set_text(desc, "asBird", birdid.BIRD_NS, "true")
    birdid._write_xmp(sidecar, root)


def write_non_bird(sidecar: Path):
    """A coarse pre-filter 'non-bird' verdict (the sidecar shape the pipeline
    writes for a photo whose coarse category is not a bird)."""
    birdid.write_sidecar(
        sidecar,
        {"species": "Mammal", "scientific": "", "confidence": 0.93,
         "alternatives": [], "reasoning": "BioCLIP-2: subject category 'mammal'"},
        "DE", 5, datetime(2026, 5, 3), "non-bird", cfg())


def cap_for(sidecar: Path):
    """A Capture whose sidecar() is exactly `sidecar`."""
    cap = birdid.Capture(sidecar.stem, sidecar.parent)
    return cap


def test_sidecar_as_bird_reads_the_flag():
    print("\n-- sidecar_as_bird reads the flag --")
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        # absent -> False
        s0 = base / "plain.xmp"
        write_non_bird(s0)
        check("no flag -> False", birdid.sidecar_as_bird(s0) is False)
        # true -> True
        s1 = base / "flagged.xmp"
        write_non_bird(s1)
        set_as_bird(s1)
        check("bird:asBird=true -> True", birdid.sidecar_as_bird(s1) is True)
        # false -> False (a cleared flag)
        s2 = base / "cleared.xmp"
        write_non_bird(s2)
        set_as_bird(s2)
        root = birdid._xmp_tree(s2)
        desc = birdid._find(root, "//rdf:Description")[0]
        birdid._set_text(desc, "asBird", birdid.BIRD_NS, "false")
        birdid._write_xmp(s2, root)
        check("bird:asBird=false -> False",
              birdid.sidecar_as_bird(s2) is False)


def test_classify_capture_queues_asbird_non_bird():
    print("\n-- classify_capture: asBird re-queues a non-bird --")
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        # non-bird WITHOUT the flag stays non-bird (skipped on a normal run).
        plain = base / "plain.xmp"
        write_non_bird(plain)
        check("non-bird, no flag -> non-bird",
              birdid.classify_capture(cap_for(plain)) == "non-bird")
        # non-bird WITH the flag is a pending request (queued + bird ladder).
        flagged = base / "flagged.xmp"
        write_non_bird(flagged)
        set_as_bird(flagged)
        check("non-bird + asBird -> pending",
              birdid.classify_capture(cap_for(flagged)) == "pending")
        # an asBird capture that got identified reads done, NOT pending — the
        # flag only matters while the coarse stage would exclude it.
        done = base / "done.xmp"
        birdid.write_sidecar(
            done,
            {"species": "Coal Tit", "scientific": "Periparus ater",
             "confidence": 0.96, "alternatives": [], "reasoning": "bird ladder"},
            "DE", 5, datetime(2026, 5, 3), "done", cfg())
        set_as_bird(done)
        check("asBird + done -> done (not re-queued)",
              birdid.classify_capture(cap_for(done)) == "done")
        # a frozen (user-confirmed) asBird capture stays confirmed.
        frozen = base / "frozen.xmp"
        birdid.write_sidecar(
            frozen,
            {"species": "Coal Tit", "scientific": "Periparus ater",
             "confidence": 0.96, "alternatives": []},
            "DE", 5, datetime(2026, 5, 3), "done", cfg())
        birdid._set_confirmed(frozen, "Coal Tit", "Periparus ater")
        set_as_bird(frozen)
        check("asBird + confirmed -> confirmed",
              birdid.classify_capture(cap_for(frozen)) == "confirmed")


def test_write_sidecar_preserves_the_flag():
    print("\n-- write_sidecar preserves bird:asBird across re-runs --")
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        s = base / "flag.xmp"
        write_non_bird(s)
        set_as_bird(s)

        # A re-run (single-bird, whole-image result) must keep the request.
        birdid.write_sidecar(
            s,
            {"species": "Coal Tit", "scientific": "Periparus ater",
             "confidence": 0.96, "alternatives": ["Great Tit"],
             "reasoning": "bird ladder"},
            "DE", 5, datetime(2026, 5, 3), "done", cfg())
        check("single-bird re-run keeps the flag",
              birdid.sidecar_as_bird(s) is True,
              birdid._xmp_tree(s).findtext(f"{{{birdid.BIRD_NS}}}asBird"))

        # A MULTI run (regions produced) must keep it too — the flag is
        # orthogonal to the regions machinery.
        s2 = base / "multi.xmp"
        write_non_bird(s2)
        set_as_bird(s2)
        birdid.write_sidecar(
            s2,
            {"species": "Great Cormorant", "confidence": 0.5, "alternatives": []},
            "EUROPE", 11, datetime(2026, 11, 21), "done", cfg(),
            regions=[{"x": 0.10, "y": 0.10, "w": 0.40, "h": 0.30, "manual": False,
                      "topSpecies": "Great Cormorant", "topConfidence": 0.97,
                      "status": "done",
                      "species": ["Great Cormorant", "European Shag"],
                      "confidence": [0.97, 0.87]}])
        check("multi run keeps the flag",
              birdid.sidecar_as_bird(s2) is True)

        # A capture WITHOUT the flag must not gain one.
        s3 = base / "nof.xmp"
        write_non_bird(s3)
        birdid.write_sidecar(
            s3, {"species": "Coal Tit", "confidence": 0.96, "alternatives": []},
            "DE", 5, datetime(2026, 5, 3), "done", cfg())
        check("no flag stays absent", birdid.sidecar_as_bird(s3) is False)


def test_classify_force_bird_routing():
    print("\n-- classify(force_bird=True) skips the coarse gate --")

    calls = {"classify_bird": [], "score": [], "encode": 0}

    class Stub:
        """A stand-in for BioclipClassifier exposing only what classify() uses,
        recording which path it took."""
        args = type("A", (), {"analyze_all": False})()

        def _report(self, *a, **k):
            pass

        def _encode_image(self, image):
            calls["encode"] += 1
            return "feat"

        def _score_names(self, feat, labels, k, **kw):
            calls["score"].append((labels, k))
            # non-bird coarse category
            return [("a photo of a mammal", 0.93)]

        def _classify_bird_crop(self, feat, image, ladder, region, month,
                                detector_crop=True):
            return self._classify_bird(feat, ladder, region, month)

        def _classify_bird(self, feat, ladder, region, month):
            calls["classify_bird"].append((ladder, region, month))
            return {"species": "Coal Tit", "confidence": 0.96,
                    "alternatives": [], "reasoning": "bird ladder"}

    # force_bird=True: straight to the ladder, coarse stage never scored.
    stub = Stub()
    r = birdid.BioclipClassifier.classify(
        stub, "/tmp/x.jpg", [("DE", [("Coal Tit", "")])], {}, "DE", 5, None,
        force_bird=True)
    check("force_bird routes to the bird ladder",
          len(calls["classify_bird"]) == 1
          and r["species"] == "Coal Tit" and "status" not in r,
          str(calls))
    check("force_bird never scores the coarse labels",
          len(calls["score"]) == 0, str(calls))

    # force_bird=False (default): the coarse gate runs and a non-bird subject
    # comes back as 'non-bird' (the default behavior is untouched).
    calls["score"] = []
    calls["classify_bird"] = []
    stub2 = Stub()
    r2 = birdid.BioclipClassifier.classify(
        stub2, "/tmp/x.jpg", [("DE", [("Coal Tit", "")])], {}, "DE", 5, None)
    check("default path keeps the coarse non-bird gate",
          len(calls["score"]) == 1 and r2["status"] == "non-bird"
          and len(calls["classify_bird"]) == 0,
          str(r2))


def test_classify_force_bird_wins_over_analyze_all_gate():
    print("\n-- force_bird wins over the --analyze-all coarse fallback --")
    # With --analyze-all the non-bird fallback would do a whole-tree search;
    # force_bird must still go to the bird ladder (a user assertion outranks
    # the global analyze-all preference).
    calls = {"bird": 0, "tol": 0, "score": 0}

    class Stub:
        args = type("A", (), {"analyze_all": True})()

        def _report(self, *a, **k):
            pass

        def _encode_image(self, image):
            return "feat"

        def _score_names(self, feat, labels, k, **kw):
            calls["score"] += 1
            return [("a photo of a landscape", 0.95)]

        def _classify_bird_crop(self, feat, image, ladder, region, month,
                                detector_crop=True):
            return self._classify_bird(feat, ladder, region, month)

        def _classify_bird(self, feat, ladder, region, month):
            calls["bird"] += 1
            return {"species": "Coal Tit", "confidence": 0.96,
                    "alternatives": [], "reasoning": "bird ladder"}

    stub = Stub()
    birdid.BioclipClassifier.classify(
        stub, "/tmp/x.jpg", [("DE", [("Coal Tit", "")])], {}, "DE", 5, None,
        force_bird=True)
    check("force_bird -> bird ladder even with --analyze-all",
          calls["bird"] == 1 and calls["score"] == 0 and calls["tol"] == 0,
          str(calls))


def main():
    test_sidecar_as_bird_reads_the_flag()
    test_classify_capture_queues_asbird_non_bird()
    test_write_sidecar_preserves_the_flag()
    test_classify_force_bird_routing()
    test_classify_force_bird_wins_over_analyze_all_gate()
    print("\n" + ("ALL TESTS PASSED" if not FAILURES
                  else f"{len(FAILURES)} FAILURE(S)"))
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
