#!/usr/bin/env python3
"""eval_ab.py — A/B: full-frame vs detector-crop classification, judged against
user-confirmed IDs, using the pipeline's own classifier (BioCLIP-2 + RT-DETR).

Purpose
-------
Quantify the two known failure modes on real photo days:
  1. wrong-region species (the region-widening ladder walks TH -> SEA -> Asia),
  2. close-up quality (full 30MP frames are squeezed to 224x224; Merlin crops).

Per capture it runs the pipeline's own code on up to four variants:
  full        full frame, normal widening ladder   (reproduces birdid_report.csv)
  full_TH     full frame, TH +/-1mo only           (region-restriction simulation)
  crop        detector crop, normal widening ladder
  crop_TH     detector crop + TH +/-1mo only       (the combined fix)

It scores each against the capture's <bird:confirmed> XMP field (ground truth).

Incremental
-----------
Classification results are cached in a JSON file keyed by day+capture+variant,
so running again after confirming more photos only computes the new captures
(the heavy model load happens once per run, then only missing entries are
computed). Point it at the whole 2612-Singapore tree and re-run as you confirm.

Usage
-----
  pipeline/.venv/bin/python pipeline/eval_ab.py --root /path/to/2612-Singapore
  pipeline/.venv/bin/python pipeline/eval_ab.py --root <day-dir> --targets "Red-bearded Bee-eater,Ashy Bulbul"
  ... --variants full,crop        # fewer variants, faster
  ... --out /tmp/eval_ab.json     # results cache location
  ... --limit 12 --seed 7         # per-stratum sample for a quick pass

A day folder (or any subfolder) is recognized by a birdid_report.csv plus
*.xmp sidecars. Region/month are read from the report rows.
"""
import argparse
import csv
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import birdid as B  # the pipeline module itself

# repo root (resolved, not hardcoded) so the eval works from any checkout location
DATA = Path(os.environ.get("BIRDID_DATA", str(Path(__file__).resolve().parent.parent)))

# --- helpers ---------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True,
                    help="photo root: a single day folder OR a tree of day folders")
    ap.add_argument("--targets", default="",
                    help="comma list of confirmed species to evaluate (default: all)")
    ap.add_argument("--variants", default="full,full_TH,crop,crop_TH",
                    help="comma list of variants to run (default: all four)")
    ap.add_argument("--out", default="eval_ab_results.json",
                    help="results cache file (incremental; default ./eval_ab_results.json)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "npu", "auto"])
    ap.add_argument("--limit", type=int, default=0,
                    help="per-day/per-stratum sample cap (0 = no limit)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--detect-floor", type=float, default=0.15,
                    help="crop uses the top bird box with score >= this (default 0.15); "
                         "0.55 is the pipeline's production threshold, reported separately")
    return ap.parse_args()


def discover_days(root: Path) -> list[Path]:
    root = Path(root)
    if (root / "birdid_report.csv").is_file():
        return [root]
    return sorted(p for p in root.rglob("birdid_report.csv"))


def read_report(day: Path) -> dict[str, dict]:
    rows = {}
    with open(day / "birdid_report.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            base = re.sub(r"\.(JPG|jpg|CR2|cr2|CR3|cr3|jpeg)$", "",
                          os.path.basename(r.get("file") or ""))
            rows[base] = r
    return rows


def read_confirmed(day: Path) -> dict[str, str]:
    conf = {}
    for xp in day.glob("*.xmp"):
        t = open(xp, encoding="utf-8", errors="replace").read()
        m = re.search(r"<bird:confirmed>([^<]+)</bird:confirmed>", t)
        if m:
            conf[xp.stem] = m.group(1).strip()
    return conf


def viewable(day: Path, base: str) -> Path | None:
    for ext in (".JPG", ".jpg", ".jpeg", ".png"):
        p = day / (base + ext)
        if p.is_file():
            return p
    return None


def region_month(report: dict) -> tuple[str, int]:
    for r in report.values():
        region = (r.get("region") or "").strip()
        mm = (r.get("month") or "").strip()
        if region and mm.isdigit():
            return region.upper(), int(mm)
    return "TH", 12


def load_cache(path: Path) -> dict:
    if path.is_file():
        try:
            return json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            pass
    return {"results": {}}


def save_cache(path: Path, cache: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(cache, indent=1))
    tmp.replace(path)


# --- classification --------------------------------------------------------

class Runner:
    def __init__(self, args):
        self.args = args
        db = B.SpeciesDB(DATA / "ebird/regions", DATA / "ebird/regions_generated")
        db.load()
        self.db = db
        self.c_args = SimpleNamespace(cache_dir=str(B._default_cache_dir()),
                                      device=args.device,
                                      expand_threshold=0.35,
                                      multi_min_confidence=0.55)
        self.clf = B.BioclipClassifier(self.c_args)
        self.det = B.make_detector(self.c_args, classifier=self.clf)
        self._ladders = {}

    def prime(self, regions: list[str]):
        """Pre-embed every species any day in `regions` can score (base + wider
        pools, all months), so per-photo classification never embeds on the fly.
        One batched pass; skips species already in the on-disk cache."""
        if not regions:
            return
        needed = B._cache_union(self.db, regions)
        self.clf._cache._ensure_loaded()
        n_miss = sum(1 for n in needed
                     if n not in self.clf._cache._index)
        if n_miss == 0:
            print(f"  cache already primed ({len(needed)} species)", flush=True)
            return
        print(f"  priming species-embedding cache: {n_miss} missing of "
              f"{len(needed)} (one-time, may take a few minutes)", flush=True)
        t0 = time.time()
        self.clf._cache.matrix_for(
            needed, self.clf._load_coarse(),
            on_progress=lambda n, i, t: None)
        print(f"  cache primed in {time.time()-t0:.0f}s", flush=True)

    def ladders(self, region: str, month: int):
        key = (region, month)
        if key not in self._ladders:
            widen = B._build_ladder(self.db, region, month, 1, [], [])
            th = [(f"{region} ±1mo", self.db.candidates(region, month, 1))]
            self._ladders[key] = (widen, th)
        return self._ladders[key]

    def compute(self, day: Path, base: str, region: str, month: int,
                variants: list[str]) -> dict:
        """Classify one capture into all requested variants."""
        img = viewable(day, base)
        out = {"region": region, "month": month, "img_mtime": img.stat().st_mtime_ns,
               "ts": time.time(), "box": False, "box_score": None,
               "det_at_55": False}
        widen, th = self.ladders(region, month)
        feats = {}
        if "full" in variants or "full_TH" in variants:
            feats["full"] = self.clf._encode_image(str(img))
        try:
            boxes = self.det.detect(img)
        except Exception:
            boxes = []
        if boxes:
            b = boxes[0]
            out["box"] = b["score"] >= self.args.detect_floor
            out["box_score"] = round(b["score"], 3)
            out["det_at_55"] = b["score"] >= 0.55
            crop = B._crop_to_temp(img, b["x"], b["y"], b["w"], b["h"], margin=0.06)
            try:
                if "crop" in variants or "crop_TH" in variants:
                    feats["crop"] = self.clf._encode_image(str(crop))
            finally:
                crop.unlink(missing_ok=True)
        for v in variants:
            if v in ("full", "crop"):
                if v in feats:
                    out[v] = self._rank(feats[v], widen)
                else:
                    out[v] = None
            elif v in ("full_TH", "crop_TH"):
                key = v[:-3]          # full_TH -> full, crop_TH -> crop
                if key in feats:
                    out[v] = self._rank(feats[key], th)
                else:
                    out[v] = None
        return out

    def _rank(self, img_feat, ladder):
        r = self.clf._classify_bird(img_feat, ladder, "TH", 12)
        return [r["species"], round(r["confidence"], 3), r["alternatives"]]


# --- reporting -------------------------------------------------------------

def _sp(rec, v):
    return rec.get(v)[0] if rec.get(v) else None


def summarize(cache: dict, targets: set[str] | None, variants: list[str],
              detail: bool) -> str:
    lines = []
    recs = [r for r in cache["results"].values()
            if r.get("confirmed") and (not targets or r["confirmed"] in targets)]
    if not recs:
        return "(no confirmed captures in the cache yet)"
    n = len(recs)
    lines.append(f"\n== {n} confirmed captures ==")
    for v in variants:
        ok = sum(1 for r in recs if _sp(r, v) == r["confirmed"])
        lines.append(f"  {v:10s}: {ok:4d}/{n}  ({ok/n:6.1%})")
    lines.append("\nconfirmed species inside top-4 (primary+alternatives):")
    for v in variants:
        hit = sum(1 for r in recs if r.get(v) and r["confirmed"] in [r[v][0]] + r[v][2])
        lines.append(f"  {v:10s}: {hit:4d}/{n}  ({hit/n:6.1%})")
    det = sum(1 for r in recs if r.get("box"))
    det55 = sum(1 for r in recs if r.get("det_at_55"))
    lines.append(f"\ndetector box found (floor {0.15}): {det}/{n}   (>=0.55 prod threshold: {det55}/{n})")

    if detail:
        lines.append("\nper-species accuracy:")
        by = defaultdict(list)
        for r in recs:
            by[r["confirmed"]].append(r)
        for sp_name in sorted(by, key=lambda k: -len(by[k])):
            rows = by[sp_name]
            accs = "  ".join(f"{v}={sum(1 for r in rows if _sp(r, v) == sp_name)}/{len(rows)}"
                             for v in variants)
            lines.append(f"  {sp_name:28s} {accs}")
        lines.append("\ncaptures where the variants disagree (flag *** = any variant got it):")
        for r in sorted(recs, key=lambda x: (x.get("day", ""), x.get("capture", ""))):
            vs = {v: _sp(r, v) for v in variants}
            unique = set(x for x in vs.values() if x)
            if len(unique) == 1 and r["confirmed"] not in unique:
                continue
            flag = "***" if any(x == r["confirmed"] for x in vs.values()) else "   "
            parts = [f"{v}={str(vs[v])[:16]}" for v in variants]
            lines.append(f"{flag} {r.get('day','')}/{r.get('capture','')} "
                         f"box={'Y' if r.get('box') else '-'} " + "  ".join(parts)
                         + f"  <- {r['confirmed']}")
    return "\n".join(lines)


# --- main ------------------------------------------------------------------

def main():
    args = parse_args()
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    targets = {t.strip() for t in args.targets.split(",") if t.strip()} or None
    days = discover_days(Path(args.root))
    if not days:
        sys.exit(f"no birdid_report.csv found under {args.root}")
    cache = load_cache(Path(args.out))
    results = cache["results"]

    runner = Runner(args)
    print(f"device: {runner.clf.device} | detector: "
          f"{runner.det.name if runner.det else 'none'}", flush=True)

    # prime the cache for every region the days will need (one batched pass)
    regions = []
    for day in days:
        region, _m = region_month(read_report(day))
        if region not in regions:
            regions.append(region)
    runner.prime(regions)

    t0 = time.time()
    n_new = 0
    random.seed(args.seed)
    for day in days:
        report = read_report(day)
        confirmed = read_confirmed(day)
        region, month = region_month(report)
        # order captures deterministically, apply per-day cap
        bases = [b for b in confirmed if b in report and viewable(day, b)]
        if targets:
            bases = [b for b in bases if confirmed[b] in targets]
        if args.limit:
            random.shuffle(bases)
            bases = bases[:args.limit]
        for base in bases:
            key = f"{day.name}:{base}"
            rec = results.get(key)
            mtime = viewable(day, base).stat().st_mtime_ns
            if rec and rec.get("img_mtime") == mtime:
                for v in variants:
                    if v not in rec:
                        rec[v] = None
                continue
            rec = runner.compute(day, base, region, month, variants)
            rec["confirmed"] = confirmed[base]
            rec["day"] = day.name
            rec["capture"] = base
            rec["original"] = {"species": report[base].get("species", ""),
                               "confidence": report[base].get("confidence", ""),
                               "status": report[base].get("status", "")}
            results[key] = rec
            n_new += 1
            if n_new % 20 == 0:
                print(f"  ...{n_new} new captures ({day.name})  "
                      f"{time.time()-t0:.0f}s", flush=True)
        save_cache(Path(args.out), cache)

    save_cache(Path(args.out), cache)
    print(f"\ncomputed {n_new} new captures in {time.time()-t0:.0f}s; "
          f"total in cache: {len(results)}", flush=True)
    print(summarize(cache, targets, variants, detail=True))


if __name__ == "__main__":
    main()
