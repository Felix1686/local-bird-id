#!/usr/bin/env python3
"""Regression tests for the two ID-quality fixes:

1) REGION GUARD — ``_classify_bird`` never emits a wider-tier (out-of-region)
   species as a confident primary. When the base region scores below
   --expand-threshold and the ladder widens to a pool where a species NOT on
   the base list wins (e.g. Olive-headed Lorikeet for a Thai photo), the
   primary stays the base region's top scorer, the out-of-region species is
   kept as an alternative, and the result is marked 'low-confidence' so it is
   reviewed instead of silently accepted.

2) DETECTOR CROP — ``classify`` routes a bird photo through the detector's
   best-box crop when the detector is available (and not disabled), falling
   back to the full frame otherwise. The crop measurably beats the full 30MP
   frame on close-ups (see eval_ab.py).

Runs standalone (no pytest):  python3 test_region_guard.py
Uses only stubs — no network, no models, no eBird data.
"""
import sys
import tempfile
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


# --- region guard ----------------------------------------------------------

def test_region_guard_out_of_region_winner():
    print("\n-- region guard: a wider-tier winner is never a confident primary --")

    class Stub:
        args = type("A", (), {"expand_threshold": 0.35})()

        def _report(self, *a, **k):
            pass

        def _embed_progress(self, *a, **k):
            pass

        def _score_names(self, feat, names, k, **kw):
            # distinguish the ladder stage by its first candidate
            if names and names[0] == "In-Region A":
                # base region (TH ±1mo): top 32% < expand threshold
                return [("In-Region A", 0.32), ("In-Region B", 0.20),
                        ("In-Region C", 0.12), ("In-Region D", 0.10)]
            # wider pool (AS-SOUTHEAST): an out-of-region species wins big
            return [("Olive-headed Lorikeet", 0.70), ("Cinereous Bulbul", 0.10),
                    ("Ridgetop Swiftlet", 0.05), ("Bornean Babbler", 0.04)]

    ladder = [
        ("TH ±1mo", [("In-Region A", ""), ("In-Region B", ""),
                     ("In-Region C", ""), ("In-Region D", "")]),
        ("AS-SOUTHEAST ±1mo", [("Olive-headed Lorikeet", ""),
                               ("Cinereous Bulbul", ""),
                               ("Ridgetop Swiftlet", ""),
                               ("Bornean Babbler", "")]),
    ]
    r = birdid.BioclipClassifier._classify_bird(Stub(), "feat", ladder, "TH", 12)

    check("primary stays the base-region top (not the out-of-region winner)",
          r["species"] == "In-Region A", str(r))
    check("confidence is the base-region score, not the widened one",
          abs(r["confidence"] - 0.32) < 1e-6, str(r))
    check("status is 'low-confidence' (never a confident primary)",
          r.get("status") == "low-confidence", str(r))
    check("out-of-region species is kept as an alternative",
          "Olive-headed Lorikeet" in r["alternatives"], str(r))
    check("reasoning explains the guard",
          "not on the TH ±1mo list" in r["reasoning"], r["reasoning"])


def test_region_guard_in_region_winner_still_confident():
    print("\n-- region guard: a base-region winner stays confident --")

    class Stub:
        args = type("A", (), {"expand_threshold": 0.35})()

        def _report(self, *a, **k):
            pass

        def _embed_progress(self, *a, **k):
            pass

        def _score_names(self, feat, names, k, **kw):
            return [("Red-bearded Bee-eater", 0.95), ("Blue-bearded Bee-eater", 0.03),
                    ("Ashy Bulbul", 0.01), ("Verditer Flycatcher", 0.01)]

    ladder = [
        ("TH ±1mo", [("Red-bearded Bee-eater", ""), ("Blue-bearded Bee-eater", ""),
                     ("Ashy Bulbul", ""), ("Verditer Flycatcher", "")]),
        ("AS-SOUTHEAST ±1mo", [("Red-bearded Bee-eater", ""),
                               ("Olive-headed Lorikeet", "")]),
    ]
    r = birdid.BioclipClassifier._classify_bird(Stub(), "feat", ladder, "TH", 12)

    check("confident base-region primary is unchanged (no low-confidence status)",
          r["species"] == "Red-bearded Bee-eater"
          and abs(r["confidence"] - 0.95) < 1e-6
          and "status" not in r, str(r))


# --- detector crop ---------------------------------------------------------

def test_classify_crop_routes_through_detector_box():
    print("\n-- classify() bird photo routes through the detector crop --")

    calls = {"encode": [], "bird_feat": []}

    class FakeDet:
        def detect(self, image):
            calls["detect"] = calls.get("detect", 0) + 1
            return [{"x": 0.1, "y": 0.1, "w": 0.5, "h": 0.5, "score": 0.83}]

    class Stub:
        args = type("A", (), {"analyze_all": False, "no_detector_crop": False})()
        detector = FakeDet()
        # bind the REAL crop logic (only stubs _encode/_score/_classify_bird)
        _classify_bird_crop = birdid.BioclipClassifier._classify_bird_crop

        def _report(self, *a, **k):
            pass

        def _encode_image(self, image):
            calls["encode"].append(str(image))
            return f"feat:{Path(image).name}"

        def _score_names(self, feat, labels, k, **kw):
            return [("a photo of a bird", 0.98)]

        def _classify_bird(self, feat, ladder, region, month):
            calls["bird_feat"].append(feat)
            return {"species": "Red-bearded Bee-eater", "confidence": 0.9,
                    "alternatives": [], "reasoning": "bird ladder"}

    # a real tiny JPEG so _crop_to_temp can open + crop it
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "photo.JPG"
        from PIL import Image as PILImage
        PILImage.new("RGB", (64, 64), (30, 60, 90)).save(p)

        r = birdid.BioclipClassifier.classify(
            Stub(), p, [("TH ±1mo", [("Red-bearded Bee-eater", "")])],
            {}, "TH", 12, None)
        # the coarse full-frame encode happened, then the crop was encoded and
        # classified -> the fine stage saw the CROP feature, not the full frame
        check("detector was run once", calls.get("detect", 0) == 1, str(calls))
        check("fine stage classified the crop, not the full frame",
              len(calls["bird_feat"]) == 1
              and calls["bird_feat"][0].startswith("feat:birdid-crop-"),
              str(calls))
        check("result flows through", r["species"] == "Red-bearded Bee-eater",
              str(r))


def test_classify_no_detector_uses_full_frame():
    print("\n-- classify() without a detector stays on the full frame --")

    calls = {"encode": [], "bird_feat": []}

    class Stub:
        args = type("A", (), {"analyze_all": False, "no_detector_crop": False})()
        detector = None
        _classify_bird_crop = birdid.BioclipClassifier._classify_bird_crop

        def _report(self, *a, **k):
            pass

        def _encode_image(self, image):
            calls["encode"].append(str(image))
            return f"feat:{Path(image).name}"

        def _score_names(self, feat, labels, k, **kw):
            return [("a photo of a bird", 0.98)]

        def _classify_bird(self, feat, ladder, region, month):
            calls["bird_feat"].append(feat)
            return {"species": "Coal Tit", "confidence": 0.9,
                    "alternatives": [], "reasoning": "bird ladder"}

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "photo.JPG"
        from PIL import Image as PILImage
        PILImage.new("RGB", (64, 64), (30, 60, 90)).save(p)

        r = birdid.BioclipClassifier.classify(
            Stub(), p, [("TH ±1mo", [("Coal Tit", "")])], {}, "TH", 12, None)
        check("fine stage used the full-frame feature",
              calls["bird_feat"] == ["feat:photo.JPG"], str(calls))
        check("result flows through", r["species"] == "Coal Tit", str(r))


def test_classify_no_detector_crop_flag_uses_full_frame():
    print("\n-- --no-detector-crop disables the crop even with a detector --")

    calls = {"bird_feat": [], "detect": 0}

    class FakeDet:
        def detect(self, image):
            calls["detect"] += 1
            return [{"x": 0.1, "y": 0.1, "w": 0.5, "h": 0.5, "score": 0.83}]

    class Stub:
        args = type("A", (), {"analyze_all": False, "no_detector_crop": True})()
        detector = FakeDet()
        _classify_bird_crop = birdid.BioclipClassifier._classify_bird_crop

        def _report(self, *a, **k):
            pass

        def _encode_image(self, image):
            return f"feat:{Path(image).name}"

        def _score_names(self, feat, labels, k, **kw):
            return [("a photo of a bird", 0.98)]

        def _classify_bird(self, feat, ladder, region, month):
            calls["bird_feat"].append(feat)
            return {"species": "Coal Tit", "confidence": 0.9,
                    "alternatives": [], "reasoning": "bird ladder"}

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "photo.JPG"
        from PIL import Image as PILImage
        PILImage.new("RGB", (64, 64), (30, 60, 90)).save(p)

        birdid.BioclipClassifier.classify(
            Stub(), p, [("TH ±1mo", [("Coal Tit", "")])], {}, "TH", 12, None)
        check("detector never ran and the full frame was classified",
              calls["detect"] == 0
              and calls["bird_feat"] == ["feat:photo.JPG"], str(calls))


def main():
    test_region_guard_out_of_region_winner()
    test_region_guard_in_region_winner_still_confident()
    test_classify_crop_routes_through_detector_box()
    test_classify_no_detector_uses_full_frame()
    test_classify_no_detector_crop_flag_uses_full_frame()
    print("\n" + ("ALL TESTS PASSED" if not FAILURES
                  else f"{len(FAILURES)} FAILURE(S)"))
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
