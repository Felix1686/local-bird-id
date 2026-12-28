#!/usr/bin/env python3
"""
Bird Photo Identification Assistant  (birdid.py)

Point it at a folder of photos and it will, for every image it hasn't already
tagged:

  1. read EXIF GPS + timestamp  (exiftool, batched)
  2. resolve location:
       - embedded GPS if present, else the mean GPS of the surrounding folder
         (a day's photos are usually taken within a small area), else a GPS
         track file (.gpx/.LOG/.TES) found in the photo folders, matched to
         each photo by capture time, else --region
     and pick the month (EXIF date, else parsed from folder names like
     "260128-Botanic_Garden" / "2601-Singapur")
  3. build a candidate shortlist from the offline eBird region x month tables,
     optionally boosted by an eBird checklist export (*_observations.csv) that
     sits in the photo folder
  4. classify the photo with BioCLIP 2 (pybioclip; CPU, or the AMD NPU via
     ONNX/VitisAI when --device auto detects one) and get a ranked
     species + confidence
  5. write ONE XMP sidecar per capture (readable by any photo-management
     program):  <base>.xmp
     (never <base>.jpg.xmp / <base>.cr2.xmp)
  6. keep a resumable manifest + CSV report, and show a live TUI

Originals (CR2/CR3/JPEG/...) are NEVER modified - only `.xmp` sidecars and the
manifest are written. A RAW + JPEG pair of the same capture is processed ONCE
(on the viewable file) and produces a single shared sidecar.

Data management (see pipeline/ebird_data.py):
  birdid.py --list [country|region]    what's available to download
  birdid.py --download <code>          fill in the missing region tables from
                                       real eBird observations (skips parts you
                                       already have; needs --api key; no key =
                                       keep the curated seed)
  birdid.py --update <code>            refresh only the tables whose eBird data
                                       is newer (each table records the date of
                                       the eBird data itself, not the download
                                       date); default target = current year,
                                       so 2025 data is refreshed with 2026
  birdid.py --cache build|clean|update [REGION...]
                                       manage the species-embedding cache: build
                                       precomputes a region's embeddings so a
                                       run encodes nothing on the fly; clean
                                       removes a region's data (or stale species
                                       no table uses); update syncs the cache
                                       with the current eBird tables
  birdid.py --api [<key>]              store / show the eBird API key
                                       (--api clear removes it)
  birdid.py --status                   machine-readable JSON snapshot of the
                                       install + data state (no network)
  birdid.py --version                  show the pipeline version and exit
  birdid.py --initialize               one-time: download taxonomy + BioCLIP 2
                                       backends + the int8 ONNX image encoder
                                       so everything works offline
  birdid.py --download-detector        (optional) download the dedicated ONNX
                                       multi-bird detector (a separate, opt-in
                                       download - BioCLIP-only users needn't)
                                       and auto-installs the onnxruntime that
                                       runs it
  birdid.py --onnx-encoder             OPT-IN: use the int8 ONNX CPU image
                                       encoder (torch is the default; installing
                                       onnxruntime for the ONNX multi-bird
                                       detector does NOT flip the encoder)
  birdid.py --no-onnx-encoder          force the pybioclip CPU encoder (no
                                       int8 ONNX fast path) even when opted in

Requirements:
  - exiftool, python3 (PIL, lxml, requests)
  - pybioclip (BioCLIP 2) - the only classifier backend

Usage:
  birdid.py /path/to/photos [--region DE] [options]

See --help for all options. Examples:
  birdid.py ~/Pictures/birds --dry-run              # just scan + plan
  birdid.py ~/Pictures/birds                        # process everything
  birdid.py ~/Pictures/birds --force                # re-ID an already-tagged
                                                    # folder in place (keeps the
                                                    # existing sidecars, overwrites
                                                    # only the bird-ID fields, and
                                                    # never foreign dc:subject/
                                                    # dc:description content)
  birdid.py ~/Pictures/birds --max 10 --no-tui      # first 10, plain output
  birdid.py ~/Pictures/birds --burst                # combine a rapid series of
                                                    # shots of the same bird into
                                                    # one stronger ID (opt-in:
                                                    # --burst / --burst-gap /
                                                    # --burst-sim; the per-capture
                                                    # mode stays the default)
"""

import argparse
import bisect
import csv
import glob
import io
import json
import os
import errno
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from ebird_data import (COARSE_LABELS, TAXONOMY_2023, TAXONOMY_2026,
                        country_continent_map,
                        country_subcontinent_map)   # shared with --initialize/--download

# --------------------------------------------------------------------------
# Config / defaults
# --------------------------------------------------------------------------

# data dir: defaults to <repo>/ebird (the bundled eBird data), so a fresh
# clone works without any --data-dir override. Override with --data-dir, or
# set BIRDID_DATA_DIR (the packaged/AUR launcher uses it to point at a
# user-writable copy when the shipped data is installed read-only).
DEFAULT_DATA_DIR = (os.environ.get("BIRDID_DATA_DIR")
                    or str(Path(__file__).resolve().parent.parent / "ebird"))
DEFAULT_REGION = "DE"

# The pipeline's own release version. This is the user-facing version number
# (`birdid --version`, `--status`'s "version") AND the provenance marker written
# into every XMP sidecar (bird:pipelineVersion) and the manifest/report rows, so
# a photo's sidecar records exactly which birdid wrote it. BUMP THIS on every
# release; a sidecar that carries an older value was written by an older birdid.
PIPELINE_VERSION = "1.8.4"


def _git_commit_short() -> str | None:
    """Short SHA of the checkout running this file, or None outside a git repo.

    The repo root is the parent of pipeline/ (the launcher's --doctor uses the
    same layout). Never raises: a packaged/installed copy without a .git is the
    normal case and just yields None.
    """
    try:
        repo = Path(__file__).resolve().parent.parent
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=2)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:  # noqa: BLE001 - no git / no repo is not an error
        pass
    return None


def _pipeline_version_string() -> str:
    """`--version` text: 'local-bird-id 1.0.0 (commit <sha>)' when in git."""
    commit = _git_commit_short()
    base = f"local-bird-id {PIPELINE_VERSION}"
    return f"{base} (commit {commit})" if commit else base


def _default_cache_dir() -> Path:
    """Central per-user BioCLIP 2 species-embedding cache.

    Lives under the XDG cache home (~/.cache/birdid/embeddings) - NOT inside
    the photo folders, the repo, or the eBird data dir - so the derived cache
    files never end up in your photo software's tree. Override with --cache-dir.
    """
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "birdid" / "embeddings"

# Centralized eBird checklist exports (one file per checklist, e.g.
# S123456789_observations.csv). Override with --checklists-dir or
# BIRDID_CHECKLISTS_DIR; created by --initialize.
DEFAULT_CHECKLISTS_DIR = os.environ.get(
    "BIRDID_CHECKLISTS_DIR") or str(Path.home() / ".config" / "birdid" / "checklists")

# Avibase species-page URL. The Clements v2026 checklist carries each species'
# 'taxon concept ID' (e.g. 'avibase-0DF27D63'); we surface the link for the
# highest-confidence guess so the user can look up full details there.
# Short form https://avibase.ca/<id> redirects to the full bsc-eoc.org page.
AVIBASE_URL = "https://avibase.ca/"

# Image extensions the scanner understands. Keep the first two groups as the
# "viewable" set used for vision input; the rest are RAW-only (embedded preview).
VIEWABLE_EXTS = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp"}
RAW_EXTS = {".cr2", ".cr3", ".nef", ".arw", ".dng", ".orf", ".rw2", ".tif", ".tiff"}
ALL_EXTS = VIEWABLE_EXTS | RAW_EXTS

# Region bounding boxes (lat, lon). Photos without GPS fall back to --region.
# Order matters: `region_for` returns the FIRST box that contains the point, so
# the tightest (country -> subcontinent -> continent) must come first.
REGION_BBOXES = {
    "DE": (47.0, 55.0, 5.5, 15.0),     # Germany
    "SG": (1.1, 1.5, 103.5, 104.2),    # Singapore
    "TH": (5.5, 20.5, 97.0, 106.0),    # Thailand
    # subcontinent / continent pools (GPS resolves to the widest pool)
    "SEA": (-11.0, 29.0, 92.0, 141.0),    # Southeast Asia
    "EUROPE": (34.0, 72.0, -11.0, 45.0),  # Europe
    "NA": (5.0, 84.0, -170.0, -50.0),     # North America
    "SA": (-56.0, 12.5, -82.0, -34.0),    # South America
    "AF": (-35.0, 37.5, -18.0, 52.0),     # Africa
    "AS": (-11.0, 78.0, 26.0, 180.0),     # Asia
    "OC": (-50.0, 22.0, 110.0, 180.0),    # Oceania (excl. Antarctica)
}

# Low-confidence fallback: when the base country list yields no confident
# answer, re-score against the union with a wider regional pool. Birds don't
# respect borders, so a species photographed just across a border (or missed by
# the curated country table) still gets a chance. Pools are ordinary region
# tables (same CSV format) covering the surrounding countries. Explicit country
# -> pool overrides come first; every other country then maps to its
# subcontinent, else its continent pool, via the bundled continents reference
# (ebird/continents.csv).

# Continent / region-box codes that must NEVER be read as ISO country codes in
# the country -> wider-pool map. continents.csv also uses these as ISO keys
# (AF=Afghanistan, NA=Namibia, SA=Saudi Arabia, AS=American Samoa), which
# collided with the same-named GPS boxes below and silently scored e.g. a Ghana
# photo (box AF = Africa) against ASIAN species. Excluding them here makes an
# undownloaded continent box report "no data for this region" instead of a
# wrong continent pool.
CONTINENT_CODES = {"NA", "SA", "AF", "AS", "OC", "AN", "EUROPE", "SEA"}


def _build_region_pools() -> dict[str, str]:
    """Country code -> wider pool code for the two-tier fallback.

    Tightest pool first: a country's subcontinent (MY -> AS-SOUTHEAST/SEA),
    then its continent (MY -> AS). Continent codes are excluded as KEYS so a
    GPS box (AF/SA/NA/AS/OC) never resolves through a same-named ISO country.
    SG/TH -> SEA uses the aliased (curated) subcontinent name; every other
    country keeps its subcontinent (e.g. DE -> EU-WEST -> EUROPE via the tree).
    """
    pools: dict[str, str] = {}
    for code, pool in country_subcontinent_map().items():
        if code not in CONTINENT_CODES and code not in pools:
            pools[code] = pool
    for code, pool in country_continent_map().items():
        if code not in CONTINENT_CODES and code not in pools:
            pools[code] = pool
    pools.update({"SG": "SEA", "TH": "SEA"})
    return pools


REGION_POOLS = _build_region_pools()


def _wider_pool_chain(region: str) -> list[str]:
    """Ordered wider pool codes for a region: its subcontinent, then its
    continent (deduped). REGION_POOLS holds the (aliased) subcontinent for
    most countries (DE -> EU-WEST, SG/TH -> SEA); country_continent_map()
    supplies the continent (so SEA-aliased SG/TH still resolve to AS as a
    second tier). Used by SpeciesDB.tier_codes to walk up to ANY loaded pool,
    so a country with no table of its own still falls back to its continent
    seed (e.g. DE -> EUROPE) instead of being flagged no-data."""
    out: list[str] = []
    seen: set[str] = set()
    for code in (REGION_POOLS.get(region), country_continent_map().get(region)):
        if code and code not in seen:
            seen.add(code)
            out.append(code)
    return out


BIRD_NS = "http://ns.birdpipeline/1.0/"

# Darwin Core XMP namespace (the URI ExifTool/Exiv2/IMatch's bundled ExifTool
# declare for the DarwinCore XMP schema — chosen over the canonical
# http://rs.tdwg.org/dwc/terms/ so the mirror reads as clean `XMP-dwc:*` with
# zero config in the photo toolchain birdid already speaks to).
DWC_NS = "http://rs.tdwg.org/dwc/index.htm"

# The Metadata Working Group "Regions" namespace — the standard XMP mechanism
# for regions with bounding boxes (Windows Photo Gallery, GIMP, Darktable, ...).
# The URI is the MWG schema (exiftool's XMP.pm registers 'mwg-rs' ->
# http://www.metadataworkinggroup.com/schemas/regions/). A multi-bird capture
# mirrors its bird:regions boxes here as mwg-rs:RegionInfo/RegionList, so
# generic XMP tools read the boxes even though the per-bird candidate lists
# live in the bird: namespace.
MWG_RS_NS = "http://www.metadataworkinggroup.com/schemas/regions/"
# The EXIF namespace for the DEFINITIVE capture time. birdid writes the capture
# time twice: bird:datetime = the naive LOCAL wall-clock time (display + local
# day grouping, what the camera showed), and exif:DateTimeOriginal = the
# self-describing value with its UTC offset (see capture_datetime_utc), the
# standard tag any XMP tool can normalize to UTC.
EXIF_NS = "http://ns.adobe.com/exif/1.0/"
# The Photoshop XMP namespace - the standard home for the reverse-geocoded
# City / State (region) / Country place names (what exiftool's -geolocate=
# write mode produces too, so a sidecar written by either tool reads the same).
PHOTOSHOP_NS = "http://ns.adobe.com/photoshop/1.0/"
# The IPTC Core XMP namespace - the standard home for the ISO country code
# (XMP-iptcCore:CountryCode, the same tag exiftool's geolocation writes).
IPTC_CORE_NS = "http://iptc.org/std/Iptc4xmpCore/1.0/xmlns/"
# The Dublin Core XMP namespace - the standard home for dc:description /
# dc:subject keywords (the opt-in --dc-fields block) and dc:Creator (the
# photographer, mirrored from the image's Artist/Creator so the sidecar carries
# who shot the photo without a re-read of the original).
DC_NS = "http://purl.org/dc/elements/1.1/"
# The Adobe XMP namespaces for the mirrored shot metadata (v1.4.0):
#   xmp   = the XMP core namespace — xmp:Rating (0-5 stars) and xmp:Label (the
#           color label, e.g. "Red") that IMatch/Lightroom/digiKam also write;
#   tiff  = XMP-tiff:Make / Model (the camera body);
#   aux   = XMP-aux:Lens (the lens name).
# These are the STANDARD tags the viewer reads from the sidecar (it never reads
# the original for them), and the tags other XMP tools understand.
XMP_NS = "http://ns.adobe.com/xap/1.0/"
TIFF_NS = "http://ns.adobe.com/tiff/1.0/"
AUX_NS = "http://ns.adobe.com/exif/1.0/aux/"

# The controlled vocabulary value birdid writes for the confirmation status.
# Not in the canonical HISPID/ABCD integer list, but the convention for exactly
# this case: a human verified the identification. Its presence ALSO freezes the
# sidecar (see sidecar_frozen) — even --force must not rewrite a record a
# person has verified. The freeze check keys on ANY non-empty value (birdid
# only writes this on --confirm, and other software's dwc data is treated as a
# human verdict too), so DWC_CONFIRM_STATUS is what birdid writes, not what it
# matches against.
DWC_CONFIRM_STATUS = "verified by Person"


def _is_write_error(e: BaseException) -> bool:
    """True when the exception is a filesystem WRITE rejection.

    The distinguishing feature of a write rejection is that it recurs for
    every file (a read-only mount refuses EROFS for everything, a full disk
    ENOSPC for everything, an unwritable tree EACCES/EPERM for everything),
    so retrying the write - or writing an 'error' sidecar to record it -
    only produces a cascade of identical failures. Callers use it to:

      * stop a run early on EROFS/ENOSPC (no result can ever be saved), and
      * report the real cause (read-only mount / no permission / disk full)
        instead of a bare '[Errno 13] Permission denied'.
    """
    if isinstance(e, PermissionError):
        return True
    if isinstance(e, OSError) and e.errno in (
            errno.EROFS, errno.EACCES, errno.EPERM, errno.ENOSPC, errno.EDQUOT):
        return True
    return False


def _write_rejection_hint() -> str:
    """Actionable sentence for the end summary when the destination refused a
    write: the usual cause is an external drive mounted read-only."""
    return ("If this is an external drive it is probably mounted READ-ONLY - "
            "remount it read-write ('mount -o remount,rw <mountpoint>') or "
            "copy the photos to a writable folder, then rerun.")

# --------------------------------------------------------------------------
# eBird region x month data
# --------------------------------------------------------------------------

class SpeciesDB:
    """Loads region tables: region,species,status,month_mask (12 chars, Jan..Dec).

    Two sources, cleanly separated:
      - `curated_dir` (committed seeds, e.g. regions/EUROPE.csv, regions/SEA.csv),
      - `generated_dir` (gitignored, API-derived from `birdid --download`).
    A generated table for a region REPLACES the curated one (preferred); the
    curated seed remains the fallback when no generated table exists.

    Layout: CSVs are found recursively, and `--download` writes the smallest
    division into a continent/subcontinent tree, e.g.
    regions_generated/AS/AS-SOUTHEAST/SG.csv. A CSV's region is its `region`
    field (not the filename). In addition, every directory that contains CSVs
    acts as a region (its name, uppercased) whose candidate set is the union of
    all CSVs beneath it - so AS-SOUTHEAST/, AS/ and a country stored as a
    directory of subnational tables are all queryable, and the two-tier
    fallback can walk country -> subcontinent -> continent.
    """

    def __init__(self, curated_dir: Path, generated_dir: Path | None = None):
        self.curated_dir = Path(curated_dir)
        self.generated_dir = Path(generated_dir) if generated_dir else None
        # region -> (month index 0..11) -> list[(species, status)]
        self._table: dict[str, dict[int, list[tuple[str, str]]]] = {}
        # region -> "curated" | "generated"
        self._source: dict[str, str] = {}
        # region -> file (or dir) it came from + which base it lives under
        self._region_file: dict[str, Path] = {}
        self._region_base: dict[str, Path] = {}

    @staticmethod
    def _parse_csv(csv_path: Path) -> tuple[str, list[tuple[int, str, str]]]:
        """(region, [(month_index, species, status), ...]) from one CSV.

        The region is the first non-comment `region` field; comment lines may
        contain commas so we always key off the first field.
        """
        region = ""
        rows: list[tuple[int, str, str]] = []
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if not row:
                    continue
                if (row.get("region") or "").lstrip().startswith("#"):
                    continue
                species = (row.get("species") or "").strip()
                if not species:
                    continue
                if not region:
                    region = (row.get("region") or "").strip().upper()
                status = (row.get("status") or "resident").strip()
                mask = (row.get("month_mask") or "").strip()
                if len(mask) != 12:
                    continue
                for i, ch in enumerate(mask):
                    if ch == "1":
                        rows.append((i, species, status))
        return region, rows

    @staticmethod
    def _add_rows(bucket: dict[int, list[tuple[str, str]]],
                  rows: list[tuple[int, str, str]]):
        for i, species, status in rows:
            bucket.setdefault(i, []).append((species, status))

    def _load_dir(self, base_dir: Path, source: str, override: bool):
        if not base_dir.is_dir():
            return
        csv_paths = sorted(p for p in base_dir.rglob("*.csv") if p.is_file())
        contents: dict[Path, tuple[str, list]] = {}
        for p in csv_paths:
            region, rows = self._parse_csv(p)
            if region:
                contents[p] = (region, rows)

        # explicit CSV regions (a generated table replaces the curated one)
        for p, (region, rows) in contents.items():
            if override:
                self._table.pop(region, None)
            self._add_rows(self._table.setdefault(region, {}), rows)
            self._region_file[region] = p
            self._region_base[region] = base_dir
            self._source[region] = source

        # dir-union regions: every directory below the base that contains CSVs
        # is a region = union of all CSVs beneath it. An explicit CSV for the
        # same name (e.g. a pooled AS-SOUTHEAST.csv) takes precedence.
        dirs: dict[str, Path] = {}
        for p in contents:
            for anc in p.parents:
                if anc == base_dir:
                    break
                dirs.setdefault(anc.name.upper(), anc)
        for region in sorted(dirs):
            if region in self._table:
                continue
            rows: list[tuple[int, str, str]] = []
            d = dirs[region]
            for p, (_, pr) in contents.items():
                if d in p.parents:
                    rows.extend(pr)
            if rows:
                self._add_rows(self._table.setdefault(region, {}), rows)
                self._region_file[region] = d
                self._region_base[region] = base_dir
                self._source[region] = source

    def load(self):
        if self.curated_dir.is_dir():
            self._load_dir(self.curated_dir, "curated", override=False)
        if self.generated_dir and self.generated_dir.is_dir():
            self._load_dir(self.generated_dir, "generated", override=True)
        if not self._table:
            raise FileNotFoundError(
                f"no region tables loaded from {self.curated_dir} "
                f"(expected curated seeds like EUROPE.csv / SEA.csv)")

    def candidates(self, region: str, month: int, grace: int = 0
                   ) -> list[tuple[str, str]]:
        """Species plausibly present in `region` during `month` (1..12).

        `grace` widens the window to months [month-grace, month+grace],
        wrapping across the year - a species whose month_mask is off by a month
        or two still counts (birds rarely carry a calendar).
        """
        region = region.upper()
        months = self._table.get(region, {})
        grace = max(0, int(grace))
        seen = set()
        out: list[tuple[str, str]] = []
        for i in range(month - 1 - grace, month + grace):
            for sp, st in months.get(i % 12, []):
                if sp.lower() not in seen:
                    seen.add(sp.lower())
                    out.append((sp, st))
        return out

    def tier_codes(self, region: str) -> list[str]:
        """Ordered region codes from the base region up (narrowest first),
        mirroring the tree walk pool_tiers does: for a country table stored at
        <CONT>/<SUB>/<COUNTRY>.csv this yields the subcontinent, then the
        continent. Regions without a tree placement walk the wider pool chain
        (subcontinent -> continent, via REGION_POOLS / the continents
        reference) and include EVERY level that is a loaded table, so a fresh
        install with only the curated continent seeds (EUROPE / SEA) still
        covers a country with no table of its own (DE -> EUROPE) instead of
        flagging it no-data. A region with neither a table nor a loaded pool
        ancestor yields just the base region."""
        region = region.upper()
        base_dir = self._region_base.get(region)
        path = self._region_file.get(region)
        codes: list[str] = []
        if path is not None and base_dir is not None:
            seen = set()
            p = path.parent if path.is_file() else path
            for anc in [p] + list(p.parents):
                if anc == base_dir:
                    break
                r = anc.name.upper()
                if r in self._table and r != region and r not in seen:
                    seen.add(r)
                    codes.append(r)
        if not codes:
            # Flat file at the base level (legacy layout) or no tree ancestors:
            # walk the wider pool chain, appending every level that is loaded.
            for pool_code in _wider_pool_chain(region):
                if pool_code in self._table and pool_code not in codes:
                    codes.append(pool_code)
        return [region] + codes

    def pool_tiers(self, region: str, month: int, grace: int = 0
                   ) -> list[list[tuple[str, str]]]:
        """Ordered wider candidate lists (wider than the base region), walking
        up the directory tree. See tier_codes() for the region codes."""
        return [self.candidates(code, month, grace)
                for code in self.tier_codes(region)[1:]]

    def expanded(self, region: str, month: int, grace: int = 0
                 ) -> list[tuple[str, str]]:
        """Base candidates + all wider pools (walk up the tree), deduped.

        Used as the low-confidence fallback so species that occur just across a
        border (or were missed by the curated country table) still get a chance.
        """
        region = region.upper()
        seen = set()
        out: list[tuple[str, str]] = []
        grps = [self.candidates(region, month, grace)] + self.pool_tiers(region, month, grace)
        for grp in grps:
            for sp, st in grp:
                if sp.lower() not in seen:
                    seen.add(sp.lower())
                    out.append((sp, st))
        return out

    def source(self, region: str) -> str:
        """'curated' | 'generated' | '' for a region."""
        return self._source.get(region.upper(), "")

    def regions(self):
        return sorted(self._table)

    def installed_tables(self) -> list[str]:
        """The region tables the user actually installed — what the management
        UI should show and 'update all' should refresh. Includes every region
        with an explicit <CODE>.csv table (a downloaded country or pool, or a
        curated seed), plus a country split into subnational tables. EXCLUDES
        derived dir-union aggregates: the subcontinent/continent folders that
        exist only as tree layout for a downloaded country (e.g. EU-WEST /
        EUROPE created by a single DE.csv) are queryable fallbacks, not
        independently installed tables — 'updating' one would re-download the
        whole subcontinent/continent."""
        sub_codes = set(country_subcontinent_map().values())
        out: list[str] = []
        for reg in self.regions():
            rf = self._region_file.get(reg)
            if rf is None:
                continue
            if rf.is_file():
                out.append(reg)          # explicit <CODE>.csv (country/pool/seed)
                continue
            # dir-union: only a country split into subnational tables counts
            # (its <COUNTRY>/ dir sits directly under a subcontinent dir).
            # Scaffold dirs (a subcontinent or continent folder created by the
            # tree layout of other tables) have a continent dir or the base as
            # their parent, so they are not installed tables.
            if rf.parent.name in sub_codes:
                out.append(reg)
        return sorted(out)


# v2026 'category' values that carry a real English common name for a bird
# taxon; everything else in the integrated checklist is noise for name lookup
# (subspecies rows, family rows, the citation header).
_V2026_SKIP_CATEGORIES = {"subspecies", "family", ""}


def find_taxonomy(data_dir: Path) -> Path | None:
    """Best available taxonomy: the eBird API v2023 file, else the bundled
    Clements v2026 integrated checklist (for installs without API access)."""
    for name in (TAXONOMY_2023, TAXONOMY_2026):
        p = Path(data_dir) / name
        if p.is_file():
            return p
    return None


# The Clements v2026 integrated checklist is ~12.7 MB / 36k rows. load_taxonomy,
# load_avibase and load_taxonomy_hierarchy each parse it in full, so a normal
# run parsed it twice and a --confirm run twice too. Cache each loader's result
# keyed by (loader, path, mtime) - a rerun within the same process reads the
# file once, and a changed file (a refresh) still invalidates the entry.
_loader_cache: dict[tuple, tuple[int, object]] = {}


def _cached_loader(path: Path | None, loader):
    if not path:
        return loader(path)
    try:
        sig = path.stat().st_mtime_ns
    except OSError:
        return loader(path)                 # unreadable -> don't cache
    key = (loader.__name__, str(path))
    hit = _loader_cache.get(key)
    if hit is not None and hit[0] == sig:
        return hit[1]
    val = loader(path)
    _loader_cache[key] = (sig, val)
    return val


def load_taxonomy(path: Path | None) -> dict[str, str]:
    """Common-name -> scientific-name map from either eBird taxonomy format.
    (Result is cached per file+mtime; see _cached_loader.)"""
    return _cached_loader(path, _load_taxonomy_uncached)


def _load_taxonomy_uncached(path: Path | None) -> dict[str, str]:
    """Common-name -> scientific-name map from either eBird taxonomy format.

    Handles both the eBird API CSV (COMMON_NAME / SCIENTIFIC_NAME, v2023) and
    the Clements v2026 integrated checklist (English name / scientific name +
    category), so installs without API/network access can use the bundled file.
    """
    tax: dict[str, str] = {}
    if not path:
        return tax
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if not row:
                    continue
                common = (row.get("COMMON_NAME") or row.get("English name") or "").strip()
                sci = (row.get("SCIENTIFIC_NAME") or row.get("scientific name") or "").strip()
                if not common or not sci:
                    continue
                if row.get("COMMON_NAME") is None:   # Clements v2026 format
                    if (row.get("category") or "").strip() in _V2026_SKIP_CATEGORIES:
                        continue
                tax[common] = sci
    except OSError:
        pass
    return tax


# normalize_species rebuilt its lowercase + reverse lookup dicts on EVERY call
# (per capture, per checklist species, per central-checklist entry - hundreds
# of times a run, each building two dicts over the ~18k-name taxonomy). Cache
# them per taxonomy dict (identity-checked so a GC'd + id-reused dict can never
# serve a stale entry; the strong reference also keeps the taxonomy alive).
_normalize_map_cache: dict[int, tuple[dict, dict, dict]] = {}


def _normalize_maps(tax: dict[str, str]) -> tuple[dict, dict]:
    entry = _normalize_map_cache.get(id(tax))
    if entry is None or entry[0] is not tax:
        lower = {k.lower(): (k, v) for k, v in tax.items()}
        rev = {v.lower(): k for k, v in tax.items()}
        entry = (tax, lower, rev)
        _normalize_map_cache[id(tax)] = entry
    return entry[1], entry[2]


def normalize_species(name: str, tax: dict[str, str]):
    """Return (common_name, scientific_name), tolerating case or a scientific name."""
    name = (name or "").strip()
    if not name or name.lower() in ("unknown", "none", "n/a"):
        return "unknown", ""
    if name in tax:
        return name, tax[name]
    lower, rev = _normalize_maps(tax)
    if name.lower() in lower:
        return lower[name.lower()]
    # maybe the model answered with the scientific name instead
    if name.lower() in rev:
        common = rev[name.lower()]
        return common, tax[common]
    # tolerate the model dropping a leading qualifier, e.g. "Blue Tit" -> the
    # canonical "Eurasian Blue Tit", "Blackcap" -> "Eurasian Blackcap".
    if len(name) >= 5:
        nl = name.lower()
        for common, sci in tax.items():
            cl = common.lower()
            if cl != nl and cl.endswith(nl):
                return common, sci
    return name, ""


# --------------------------------------------------------------------------
# Viewer Catalogue-of-Life store (dwc auto-import resolution, v1.5.0)
# --------------------------------------------------------------------------
# The viewer's OPTIONAL whole-tree-of-life taxonomy store (Catalogue of Life)
# is a read-only SQLite database in the viewer's per-user app-data dir. The
# pipeline uses it to resolve dwc-imported species names that the bundled eBird
# taxonomy does not know (mammals, plants, a "Cat" BioCLIP label, ...). It is
# purely optional: a missing store simply disables the CoL fallback. The
# pipeline never writes to it.

def _dwc_taxonomy_store(override: str | None = None):
    """Path of the viewer's optional Catalogue of Life taxonomy store, or None.

    ``--dwc-taxonomy`` (or ``$BIRDID_DWC_TAXONOMY``) overrides the
    auto-discovered per-user app-data location (Linux / macOS / Windows in
    that order). A store that does not exist yields None — resolution then
    never falls back to CoL. """
    if not override:
        override = os.environ.get("BIRDID_DWC_TAXONOMY")
    if override:
        p = Path(override).expanduser()
        return p if p.is_file() else None
    for cand in (
            Path.home() / ".local/share/com.birdid.viewer/taxonomy/tree-of-life.sqlite",
            Path.home() / "Library/Application Support/com.birdid.viewer/taxonomy/tree-of-life.sqlite",
            Path.home() / "AppData/Roaming/com.birdid.viewer/taxonomy/tree-of-life.sqlite"):
        if cand.is_file():
            return cand
    return None


def _resolve_col_species(db, name: str):
    """Resolve a species name in the viewer's Catalogue of Life store.

    Returns ``(scientific, {kingdom..genus ladder})`` or None. The vernacular
    (common-name) table is tried first, then the taxon (scientific-name)
    table — both key on the same whitespace-collapsed lowercase form the
    viewer stores. The ladder is the store's lineage row for that species.
    Read-only and best-effort: any error (missing table, unreadable file,
    no match) yields None, never an exception. """
    if not db:
        return None
    key = " ".join((name or "").strip().lower().split())
    if not key:
        return None
    try:
        import sqlite3
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            row = con.execute(
                "SELECT scientific, lineage_id FROM vernacular WHERE name = ?",
                (key,)).fetchone()
            if not row:
                row = con.execute(
                    "SELECT name, lineage_id FROM taxon WHERE name = ?",
                    (key,)).fetchone()
            if not row:
                return None
            sci, lid = row[0], row[1]
            lin = con.execute(
                'SELECT kingdom, phylum, class, "order", family, genus '
                "FROM lineage WHERE id = ?", (lid,)).fetchone()
            ladder = {}
            if lin:
                for rank, val in zip(
                        ("kingdom", "phylum", "class", "order", "family", "genus"), lin):
                    if val:
                        ladder[rank] = str(val)
            return sci, ladder
        finally:
            con.close()
    except Exception:
        return None


# --------------------------------------------------------------------------
# Avibase (from the bundled Clements v2026 checklist)
# --------------------------------------------------------------------------

def load_avibase(data_dir: Path) -> tuple[dict[str, str], dict[str, str]]:
    """(sci-name -> Avibase id, common-name -> Avibase id).

    The Avibase taxon concept ID only exists in the bundled Clements v2026
    integrated checklist ('taxon concept ID' column, e.g. 'avibase-0DF27D63');
    the eBird API v2023 taxonomy has no such column. The stored id is the bare
    form ('0DF27D63') used by both the short link (avibase.ca/<id>) and the
    full page (species.jsp?avibaseid=<id>). Both dicts are empty when the v2026
    file isn't present, so the link is simply omitted. (Result cached per
    file+mtime; see _cached_loader.)"""
    return _cached_loader(Path(data_dir) / TAXONOMY_2026, _load_avibase_uncached)


def _load_avibase_uncached(p: Path) -> tuple[dict[str, str], dict[str, str]]:
    by_sci: dict[str, str] = {}
    by_common: dict[str, str] = {}
    if not p.is_file():
        return by_sci, by_common
    try:
        with open(p, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if not row:
                    continue
                if (row.get("category") or "").strip() != "species":
                    continue
                cid = (row.get("taxon concept ID") or "").strip()
                if not cid.startswith("avibase-"):
                    continue
                cid = cid[len("avibase-"):]        # store the bare id (0DF27D63)
                sci = (row.get("scientific name") or "").strip()
                common = (row.get("English name") or "").strip()
                if sci:
                    by_sci[sci] = cid
                if common:
                    by_common[common] = cid
    except OSError:
        pass
    return by_sci, by_common


def avibase_url_for(by_sci: dict[str, str], by_common: dict[str, str],
                    scientific: str, common: str) -> str:
    """Avibase page URL for the top guess; '' when the id is unknown."""
    cid = by_sci.get(scientific or "") or by_common.get(common or "") or ""
    return f"{AVIBASE_URL}{cid}" if cid else ""

# --------------------------------------------------------------------------
# EXIF
# --------------------------------------------------------------------------

def read_exif(path: Path) -> dict:
    """lat/lon (signed decimals) + altitude + capture datetime via exiftool.

    ``datetime`` is the NAIVE local wall-clock capture time (DateTimeOriginal,
    CreateDate as fallback). ``alt`` is signed meters above sea level (None
    when the photo has no GPS altitude). ``datetime_utc`` is the DEFINITIVE
    capture time as a self-describing ISO-8601 string (local time + offset, or
    ``...Z`` when derived from GPS) — see ``capture_datetime_utc``; None when
    no timezone evidence exists (the capture time then stays naive in
    ``bird:datetime``)."""
    cmd = ["exiftool", "-json", "-n",
           "-GPSLatitude", "-GPSLongitude",
           "-GPSLatitudeRef", "-GPSLongitudeRef",
           "-GPSAltitude", "-GPSAltitudeRef",
           "-DateTimeOriginal", "-CreateDate",
           "-OffsetTimeOriginal", "-GPSDateTime",
           str(path)]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        raise RuntimeError(f"exiftool failed: {e}") from e
    if not out.strip():
        raise RuntimeError("exiftool returned no output")
    d = json.loads(out)[0]

    lat = _gps(d, "GPSLatitude", "GPSLatitudeRef")
    lon = _gps(d, "GPSLongitude", "GPSLongitudeRef")
    dt = None
    for tag in ("DateTimeOriginal", "CreateDate"):
        raw = d.get(tag)
        if raw and raw not in ("0000:00:00 00:00:00", "-", ""):
            try:
                dt = datetime.strptime(str(raw)[:19], "%Y:%m:%d %H:%M:%S")
                break
            except ValueError:
                continue
    return {"lat": lat, "lon": lon, "alt": _gps_alt(d), "datetime": dt,
            "datetime_utc": capture_datetime_utc(dt, d.get("OffsetTimeOriginal"),
                                                 d.get("GPSDateTime"))}


def _gps(d: dict, val_tag: str, ref_tag: str):
    try:
        v = d.get(val_tag)
        if v is None or v in ("-", ""):
            return None
        val = float(v)
    except (TypeError, ValueError):
        return None
    ref = str(d.get(ref_tag, ""))
    if ref in ("S", "W", "South", "West"):
        val = -abs(val)
    return val


def _gps_alt(d: dict) -> float | None:
    """Signed meters above sea level from EXIF GPSAltitude (+Ref), or None.

    EXIF stores altitude as a non-negative value with GPSAltitudeRef 0 = above
    / 1 = below sea level; some cameras instead store a signed value with
    ref 0. Both conventions collapse here to one signed number, which is what
    the sidecar writer needs (it re-derives the ref from the sign)."""
    try:
        v = d.get("GPSAltitude")
        if v is None or v in ("-", ""):
            return None
        val = float(v)
    except (TypeError, ValueError):
        return None
    ref = str(d.get("GPSAltitudeRef", "")).strip().lower()
    if ref in ("1", "below sea level"):
        val = -abs(val)
    return val


def _parse_exif_offset(raw) -> timedelta | None:
    """EXIF OffsetTimeOriginal ("+01:00", "+0100", "-05") -> timedelta, or None."""
    s = str(raw or "").strip()
    if not s:
        return None
    sign = 1
    if s[0] in "+-":
        if s[0] == "-":
            sign = -1
        s = s[1:]
    s = s.replace(":", "")
    if len(s) == 4 and s.isdigit():
        return sign * timedelta(hours=int(s[:2]), minutes=int(s[2:]))
    if len(s) == 2 and s.isdigit():
        return sign * timedelta(hours=int(s))
    return None


def capture_datetime_utc(dt: datetime | None, offset_raw, gps_raw) -> str | None:
    """The capture's DEFINITIVE date/time as a self-describing ISO-8601 string,
    or None when no timezone evidence exists.

    EXIF ``DateTimeOriginal`` is a naive local wall-clock time (no timezone), so
    on its own it is ambiguous. This resolves it:

      * ``OffsetTimeOriginal`` present -> the local time plus its offset, e.g.
        ``2026-11-21T15:29:41+01:00`` (any consumer can normalize to UTC by
        subtracting the offset);
      * else ``GPSDateTime`` (an absolute UTC ``...Z``) -> ``2026-11-21T14:29:41Z``;
      * else -> None: keep the naive local time in ``bird:datetime`` and write no
        ``exif:DateTimeOriginal`` (a naive standard tag would be just as
        ambiguous as the bird field).
    """
    if dt is None:
        return None
    off = _parse_exif_offset(offset_raw)
    if off is not None:
        total = int(off.total_seconds())
        sign = "+" if total >= 0 else "-"
        total = abs(total)
        return (dt.strftime("%Y-%m-%dT%H:%M:%S")
                + f"{sign}{total // 3600:02d}:{(total % 3600) // 60:02d}")
    g = str(gps_raw or "").strip().replace("T", " ").replace("Z", "")
    try:
        gdt = datetime.strptime(g[:19], "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    return gdt.strftime("%Y-%m-%dT%H:%M:%SZ")


def region_for(lat, lon, default: str) -> str:
    if lat is not None and lon is not None:
        for code, (s, n, w, e) in REGION_BBOXES.items():
            if s <= lat <= n and w <= lon <= e:
                return code
    return default


EXIF_CHUNK = 500   # files per exiftool call in read_exif_batch


def _exif_one_chunk(paths: list[Path]) -> dict[str, dict]:
    """One exiftool call for a chunk of files -> {resolved_path_str: meta}."""
    meta_map: dict[str, dict] = {}
    if not paths:
        return meta_map
    cmd = ["exiftool", "-json", "-n",
           "-GPSLatitude", "-GPSLongitude",
           "-GPSLatitudeRef", "-GPSLongitudeRef",
           "-GPSAltitude", "-GPSAltitudeRef",
           "-DateTimeOriginal", "-CreateDate",
           "-OffsetTimeOriginal", "-GPSDateTime",
           # The camera + photographer shot metadata (v1.4.0): Make/Model/
           # LensModel/FNumber/ExposureTime/ISO/FocalLength from the image's
           # EXIF, Artist from its EXIF/XMP, and the embedded xmp:Rating +
           # xmp:Label — the values the sidecar mirror (fill-if-absent) carries
           # so the viewer shows shot details + a rating without re-reading the
           # photo. Bare EXIF tag names (no -G1): the JSON keys come back as
           # "Make", "Rating", etc. for the EXIF and the embedded XMP alike.
           "-Make", "-Model", "-LensModel", "-FNumber", "-ExposureTime",
           "-ISO", "-FocalLength", "-Artist",
           "-XMP-dc:Creator", "-XMP-xmp:Rating", "-XMP-xmp:Label"] + [str(p) for p in paths]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=300).stdout
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        raise RuntimeError(f"exiftool batch failed: {e}") from e
    try:
        rows = json.loads(out) if out.strip() else []
    except json.JSONDecodeError:
        rows = []
    for d in rows:
        src = str(Path(d.get("SourceFile", "")).resolve())
        lat = _gps(d, "GPSLatitude", "GPSLatitudeRef")
        lon = _gps(d, "GPSLongitude", "GPSLongitudeRef")
        dt = None
        for tag in ("DateTimeOriginal", "CreateDate"):
            raw = d.get(tag)
            if raw and raw not in ("0000:00:00 00:00:00", "-", ""):
                try:
                    dt = datetime.strptime(str(raw)[:19], "%Y:%m:%d %H:%M:%S")
                    break
                except ValueError:
                    continue
        # The GPS/track phase works in UTC: GPS track files (.gpx/.LOG/.TES)
        # log UTC, and track-builder geotags by the photo's absolute time. Use
        # GPSDateTime when the photo carries it (the camera's GPS clock - the
        # same clock the trackers log, so they align with zero drift), else the
        # local DateTimeOriginal shifted by OffsetTimeOriginal. Kept separate
        # from `datetime` (the naive LOCAL wall clock) because that stays the
        # display / bird:datetime value.
        utc_dt = None
        gps_raw = d.get("GPSDateTime")
        if gps_raw and str(gps_raw).strip() not in ("-", ""):
            try:
                g = str(gps_raw).strip().replace("T", " ").replace("Z", "")
                utc_dt = datetime.strptime(g[:19], "%Y:%m:%d %H:%M:%S")
            except ValueError:
                utc_dt = None
        utc_off = _parse_exif_offset(d.get("OffsetTimeOriginal"))
        if utc_dt is None and dt is not None and utc_off is not None:
            utc_dt = dt - utc_off
        meta_map[src] = {"lat": lat, "lon": lon, "alt": _gps_alt(d),
                         "datetime": dt,
                         "utc_dt": utc_dt,
                         "utc_offset": utc_off,
                         "datetime_utc": capture_datetime_utc(
                             dt, d.get("OffsetTimeOriginal"), d.get("GPSDateTime")),
                         "rating": _xmp_rating(d.get("Rating")),
                         "label": _clean_text(d.get("Label")),
                         "camera": _camera_meta(d),
                         "photographer": _photographer_meta(d)}
    return meta_map


def _xmp_rating(v):
    """The image's embedded xmp:Rating (0-5) as an int, or None when absent /
    unparseable. The pipeline mirrors it into the sidecar fill-if-absent."""
    if v is None:
        return None
    try:
        n = int(float(v))
    except (TypeError, ValueError):
        return None
    return n if 0 <= n <= 5 else None


def _clean_text(v):
    """A trimmed non-empty string, else None (an XMP tag present-but-empty is
    the same as absent for the fill-if-absent mirror)."""
    s = str(v or "").strip()
    return s or None


def _camera_meta(d: dict) -> dict:
    """The camera/lens/exposure block from the image's EXIF -> a dict of only
    the values that are actually present ("" / missing / 0 are dropped). The
    numeric exposure values survive as numbers under their lower-camel keys."""
    camera: dict = {}
    for key, out in (("Make", "make"), ("Model", "model"), ("LensModel", "lens")):
        v = _clean_text(d.get(key))
        if v:
            camera[out] = v
    for key, out in (("FNumber", "fnumber"), ("ExposureTime", "exposureTime"),
                     ("ISO", "iso"), ("FocalLength", "focalLength")):
        v = d.get(key)
        if v is not None and str(v).strip() not in ("", "-", "0"):
            try:
                camera[out] = float(v)
            except (TypeError, ValueError):
                pass
    return camera


def _photographer_meta(d: dict) -> str | None:
    """The photographer from the image's Artist / Creator metadata, or None.
    Mirrors the confirmation flow's read_artist (same tag set, same strip of a
    leading BOM / copyright glyph)."""
    for tag in ("Artist", "Creator"):
        v = d.get(tag)
        if v and str(v).strip():
            return str(v).strip().lstrip("\ufeff© \t")
    return None


def read_exif_batch(paths: list[Path], on_progress=None) -> dict[str, dict]:
    """Chunked exiftool calls -> {resolved_path_str: meta} (identical merged
    result to one giant call, but reports per-chunk progress and avoids one
    enormous command line).

    meta = {"lat": float|None, "lon": float|None, "alt": float|None,
            "datetime": datetime|None}.
    Missing/broken files yield an empty meta dict.
    on_progress(done, total) is called after every chunk if given.
    """
    meta_map: dict[str, dict] = {}
    if not paths:
        return meta_map
    total = len(paths)
    done = 0
    for start in range(0, total, EXIF_CHUNK):
        meta_map.update(_exif_one_chunk(paths[start:start + EXIF_CHUNK]))
        done += min(EXIF_CHUNK, total - start)
        if on_progress:
            on_progress(done, total)
    return meta_map


def compute_dir_gps(meta_map: dict[str, dict]) -> dict[Path, tuple[float, float]]:
    """Mean GPS per directory, computed from files that DO have coordinates."""
    sums: dict[Path, list[float]] = defaultdict(lambda: [0.0, 0.0, 0])
    for p_str, m in meta_map.items():
        if m.get("lat") is not None and m.get("lon") is not None:
            d = Path(p_str).parent
            s = sums[d]
            s[0] += m["lat"]; s[1] += m["lon"]; s[2] += 1
    return {d: (s[0] / s[2], s[1] / s[2]) for d, s in sums.items() if s[2] > 0}


def compute_nearby_gps(meta_map: dict[str, dict]) -> dict[Path, list[tuple]]:
    """Per-folder, time-ordered GPS from photos that have REAL embedded GPS.

    {folder: [(datetime, lat, lon), ...]} sorted by time, built only from files
    whose lat/lon came out of EXIF (never folder-mean / tracker / other nearby).
    A target photo with no GPS and no track match can then borrow the position
    of a sibling taken within the nearby window (see resolve_location)."""
    per: dict[Path, list] = defaultdict(list)
    for p_str, m in meta_map.items():
        if m.get("lat") is not None and m.get("lon") is not None \
                and m.get("datetime") is not None:
            per[Path(p_str).resolve().parent].append(
                (m["datetime"], m["lat"], m["lon"]))
    for lst in per.values():
        lst.sort(key=lambda e: e[0])
    return dict(per)


def _nearby_lookup(nearby_map: dict | None, folder: Path, t: datetime,
                   window: timedelta):
    """Position borrowed from the nearest-in-time embedded-GPS sibling(s) of
    ``folder``, or None when no sibling is within ``window`` of ``t``.

    Interpolates between the two bracketing siblings when both are within the
    window (a photo taken between two geotagged ones is between them in space
    too), else uses the single one in range. Returns (lat, lon) or None."""
    lst = (nearby_map or {}).get(folder)
    if not lst or window is None:
        return None
    lo = hi = None
    for dt, lat, lon in lst:
        if dt <= t:
            lo = (dt, lat, lon)
        if hi is None and dt >= t:
            hi = (dt, lat, lon)
    cand = []
    if lo is not None and t - lo[0] <= window:
        cand.append(lo)
    if hi is not None and hi[0] - t <= window:
        cand.append(hi)
    if not cand:
        return None
    if len(cand) == 1:
        return cand[0][1], cand[0][2]
    t0, lat0, lon0 = lo
    t1, lat1, lon1 = hi
    span = (t1 - t0).total_seconds()
    if span <= 0:
        return lat0, lon0
    f = (t - t0).total_seconds() / span
    return lat0 + (lat1 - lat0) * f, lon0 + (lon1 - lon0) * f


def resolve_location(path: Path, meta: dict,
                     dir_gps: dict[Path, tuple[float, float]],
                     tracker_map: dict | None = None,
                     nearby_map: dict | None = None,
                     nearby_window: timedelta | None = None):
    """(lat, lon, source, alt) - embedded GPS, else a GPS track-file match (by
    capture time), else time-adjacent GPS from a sibling photo within
    ``nearby_window``, else folder-mean GPS, else (None, None, 'none', None).

    source is one of "embedded" / "tracker" / "nearby" / "folder-mean" / "none".
    The first three are the REAL per-photo positions (embedded and tracker are
    the photo's own; nearby is borrowed from a sibling within ``nearby_window``)
    and the only ones written to the sidecar. ``alt`` is signed meters above sea
    level (embedded EXIF or the matched track point's elevation; None when the
    source has none - nearby, folder-mean and no-GPS never have one).
    ``tracker_map`` maps str(resolved photo folder) -> _TrackerInfo (see
    build_tracker_registry); ``nearby_map`` maps folder -> sorted
    [(datetime, lat, lon)] (see compute_nearby_gps). ``nearby_window`` is a
    timedelta; None disables the nearby fallback.
    """
    if meta.get("lat") is not None and meta.get("lon") is not None:
        return meta["lat"], meta["lon"], "embedded", meta.get("alt")
    folder = path.resolve().parent
    if tracker_map:
        info = tracker_map.get(str(folder))
        if info is not None:
            loc = info.lookup(meta.get("utc_dt") or meta.get("datetime"))
            if loc is not None:
                return loc[0], loc[1], "tracker", loc[2]
    if nearby_window is not None and meta.get("datetime") is not None:
        loc = _nearby_lookup(nearby_map, folder, meta["datetime"], nearby_window)
        if loc is not None:
            return loc[0], loc[1], "nearby", None
    d = folder
    seen = set()
    while d not in seen and d != d.parent:
        seen.add(d)
        if d in dir_gps:
            lat, lon = dir_gps[d]
            return lat, lon, "folder-mean", None
        d = d.parent
    return None, None, "none", None


_FOLDER_YYMMDD = re.compile(r"(?:^|[^0-9])(\d{6})(?:[-_]|$)")
_FOLDER_YYMM = re.compile(r"(?:^|[^0-9])(\d{4})(?:[-_]|$)")


def folder_date(path: Path) -> datetime | None:
    """Guess a capture date from folder names like '260128-Botanic_Garden'
    (YYMMDD) inside '2601-Singapur' (YYMM). Returns None if nothing parses."""
    # YYMMDD from the capture's own folder, then YYMM from its parent. The YYMM
    # fallback must also look at the capture's own folder and grandparent: a
    # flat layout ('2601-Singapur/IMG_0001.jpg') or one sublevel deeper
    # ('2601-Singapur/sub/IMG_0001.jpg') has the YYMM folder one or two levels
    # up - the old code only checked the great-grandparent, so those layouts
    # silently lost the date and fell back to 'today'.
    for d, full in ((path.parent, True), (path.parent.parent, True),
                    (path.parent, False), (path.parent.parent, False),
                    (path.parent.parent.parent, False)):
        m = _FOLDER_YYMMDD.search(d.name) if full else _FOLDER_YYMM.search(d.name)
        if not m:
            continue
        s = m.group(1)
        try:
            if full and len(s) == 6:
                return datetime(2000 + int(s[0:2]), int(s[2:4]), int(s[4:6]))
            if len(s) == 4:
                return datetime(2000 + int(s[0:2]), int(s[2:4]), 1)
        except ValueError:
            continue
    return None


# --------------------------------------------------------------------------
# GPS TRACK FALLBACK  (.gpx / .LOG / .TES)
# --------------------------------------------------------------------------
# A dedicated GPS tracker may sit in the photo folder: a Canon GP-E2 logger
# writes .LOG (NMEA $GPRMC), a Holux logger writes .TES (16-byte binary), or
# anything writes .gpx. When photos carry no GPS tag, the track is used as the
# GPS source by interpolating each photo's capture time between the bracketing
# track points, with a spatial-jump guard so a discontinuity is never crossed
# (so the region resolves from coordinates instead of silently falling back).
# All three formats carry a full date+time in every point (.TES packs a 32-bit
# datetime per record), so matching is purely by absolute time. A constant
# time offset (trackers usually log UTC, camera clocks usually local) is
# auto-aligned from the photos themselves.

TRACKER_PRIORITY = (".gpx", ".log", ".tes")   # plain preference order
TRACKER_TOL_SECONDS = 600.0                    # max |photo - track| gap to match
TRACKER_SCAN_DEPTH = 4                         # folder + ancestors to search
# Per-folder GPX output parity with the standalone track-builder's defaults
# (bin/track-builder: --meters 5 / --burst-seconds 15 / --pad-seconds 0):
# waypoints are the folder's embedded-GPS photos, collapsed to one per burst
# (within this many meters AND seconds of the previous kept one), and the
# movement line is the track clipped to the photo window with no extra padding.
TRACKB_DEDUP_METERS = 5.0
TRACKB_DEDUP_BURST_SECONDS = 15.0
TRACKB_PAD_SECONDS = 0.0
# Source-priority track merge (track-builder parity, bin/track-builder
# apply_merge): a folder may have several track files for the same outing
# (.gpx + .LOG + .TES). The .gpx is the precise primary line; .LOG/.TES points
# only fill holes where the nearest primary point is farther than
# max(median .gpx cadence * TRACKER_GAP_FACTOR, TRACKER_MIN_GAP_SECONDS)
# seconds — so a dense backup never duplicates the primary, but real gaps
# (recorder off / lost fix) get filled from any format. Exact-timestamp
# duplicates are collapsed.
TRACKER_GAP_FACTOR = 5.0
TRACKER_MIN_GAP_SECONDS = 2.0
# Spatial discontinuity threshold: when the two TRACK points that bracket a
# photo's capture time are farther apart than this, the track has a real jump
# (the recorder was turned off, or the photographer drove somewhere else). A
# photo between them must NOT be interpolated across the jump - it geotags from
# the nearer contiguous segment instead, so it is never assigned a position on
# the wrong side of the gap. Walking speed (~80 m/min) and even cycling never
# come close; a drive between two parks always does.
TRACKER_JUMP_KM = 1.5
# Time-adjacent ("nearby") GPS fallback: a photo with no GPS tag and no track
# match borrows the position of a sibling photo in the same folder that HAS
# embedded GPS and was taken within +/-NEARBY_WINDOW_MINUTES of it (position
# interpolated between the two bracketing siblings when both are in range).
# 0 disables the fallback entirely.
NEARBY_WINDOW_MINUTES = 10


def _parse_iso_time(s):
    """ISO-8601 string -> naive datetime (wall-clock kept, tz dropped, not
    converted: a UTC GPX is compared to local camera clocks via the offset
    alignment, never by forcing a timezone)."""
    s = (s or "").strip()
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt.replace(tzinfo=None) if dt.tzinfo else dt


def parse_gpx_track(path: Path) -> list | None:
    """[(datetime, lat, lon, alt|None)] from GPX <trkpt> points that carry a
    <time>; `alt` is the <ele> elevation in meters (None when the point has
    none).

    Streams with ET.iterparse and clears each <trkpt> as it is consumed, so a
    long multi-thousand-point track never materialises as a full XML tree in
    memory (the old ElementTree.parse held the whole document: a 100k-point
    GPX spiked ~109 MB)."""
    try:
        import xml.etree.ElementTree as ET
        context = ET.iterparse(path, events=("end",))
        pts = []
        for _event, elem in context:
            tag = elem.tag.rsplit("}", 1)[-1]   # strip {namespace} prefix
            if tag != "trkpt":
                # Never clear anything else: a leaf (e.g. <time>) is still
                # needed by its parent trkpt, and the root must not be cleared
                # while iterating. Only the trkpt subtree is freed below, which
                # removes its children anyway.
                continue
            lat = elem.get("lat")
            lon = elem.get("lon")
            if lat is None or lon is None:
                elem.clear()
                continue
            t = None
            alt = None
            for ch in elem:
                if ch.tag.endswith("time"):
                    t = _parse_iso_time(ch.text)
                elif ch.tag.endswith("ele"):
                    # GPX elevation, meters above sea level (signed; usually
                    # positive). Becomes exif:GPSAltitude when this point is
                    # the photo's track match.
                    try:
                        alt = float(ch.text)
                    except (TypeError, ValueError):
                        alt = None
            if t is not None:
                try:
                    pts.append((t, float(lat), float(lon), alt))
                except ValueError:
                    pass
            elem.clear()          # free the point's subtree before the next
    except Exception:             # noqa: BLE001 - any broken/misleading file is 'no track'
        return None
    pts.sort(key=lambda p: p[0])
    return pts or None


def _nmea_degmin(v: float) -> float | None:
    """NMEA ddmm.mmmm (or dddmm.mmmm) -> decimal degrees, or None if invalid.

    NMEA latitudes/longitudes are 'degrees * 100 + minutes' (e.g. 4736.8319 =
    47 degrees 36.8319 minutes = 47.613865), NOT decimal degrees - a naive
    float()/100 treats the whole value as degrees and is off by the minute
    term (up to ~0.5 degree ~55 km near the equator, ~27 km at German
    latitudes)."""
    deg = int(v / 100)
    minutes = v - deg * 100
    if not (0 <= minutes < 60):
        return None
    return deg + minutes / 60.0


def parse_log_track(path: Path) -> list | None:
    """Canon GP-E2 .LOG: NMEA $GPRMC/$GNRMC sentences (UTC time + date +
    position, ddmm.mmmm). Each fix is paired with a $GPGGA/$GNGGA sentence that
    carries the altitude (field 9, meters above MSL), so the matching RMC
    point's altitude is that of the GGA with the same UTC timestamp. A point
    whose file has no GGA sentence (or an invalid fix) keeps altitude None."""
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return None
    # Altitude by UTC time (hhmmss.ss): the paired RMC line uses the same value.
    alt_by_time = {}
    for line in lines:
        if not (line.startswith("$GPGGA") or line.startswith("$GNGGA")):
            continue
        f = line.split(",")
        if len(f) < 10 or f[6] == "0":   # fix quality 0 = no fix, no altitude
            continue
        try:
            alt_by_time[f[1]] = float(f[9])
        except (ValueError, IndexError):
            continue
    pts = []
    for line in lines:
        if not (line.startswith("$GPRMC") or line.startswith("$GNRMC")):
            continue
        f = line.split(",")
        if len(f) < 10 or f[2] != "A":
            continue
        t, d = f[1], f[9]
        if len(t) < 6 or len(d) != 6:
            continue
        try:
            hh, mm, ss = int(t[0:2]), int(t[2:4]), int(t[4:6])
            dd, mo, yy = int(d[0:2]), int(d[2:4]), int(d[4:6])
            lat = _nmea_degmin(float(f[3]))
            lon = _nmea_degmin(float(f[5]))
            if lat is None or lon is None:
                continue
            lat *= 1 if f[4] == "N" else -1
            lon *= 1 if f[6] == "E" else -1
        except (ValueError, IndexError):
            continue
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            continue
        try:
            dt = datetime(2000 + yy, mo, dd, hh, mm, ss)
        except ValueError:
            continue
        pts.append((dt, lat, lon, alt_by_time.get(t)))
    pts.sort(key=lambda p: p[0])
    return pts or None


def parse_tes_track(path: Path) -> list | None:
    """Holux .TES: 16-byte records, each one a full track point.
       flags u16 | dt u32 | lat i32/1e7 | lon i32/1e7 | alt i16.
       `dt` is a bit-packed absolute timestamp (sec 6b, min 6b, hour 5b,
       day 5b, month 4b, year 6b + 2000), so the recording DATE is stored in
       the file itself — no inference from the photos is needed. Every record
       is a real point: the first one just carries the segment-start flag
       (0x03) and is NOT a header to skip.
       Returns [(datetime, lat, lon, alt)] or None."""
    try:
        data = path.read_bytes()
    except OSError:
        return None
    n = len(data)
    if n % 16 != 0 or n < 16:
        return None
    pts = []
    for i in range(0, n, 16):
        _flags, dt, lat, lon, alt = struct.unpack("<HIiih", data[i:i + 16])
        sec = dt & 0x3F
        mn = (dt >> 6) & 0x3F
        hour = (dt >> 12) & 0x1F
        day = (dt >> 17) & 0x1F
        month = (dt >> 22) & 0x0F
        year = 2000 + ((dt >> 26) & 0x3F)
        try:
            t = datetime(year, month, day, hour, mn, sec)
        except ValueError:
            continue
        la = lat / 1e7
        lo = lon / 1e7
        if not (-90 <= la <= 90 and -180 <= lo <= 180):
            continue
        pts.append((t, la, lo, alt))
    if not pts:
        return None
    pts.sort(key=lambda p: p[0])
    return pts


def _median(xs):
    """Median of a list of numbers (None for empty) — no `statistics` dep."""
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return None
    mid = n // 2
    return xs[mid] if n % 2 else (xs[mid - 1] + xs[mid]) / 2.0


def _merge_tracker_points(sources, factor=TRACKER_GAP_FACTOR,
                          min_gap=TRACKER_MIN_GAP_SECONDS):
    """Merge several track sources into one line (track-builder apply_merge).

    `sources` = [(kind, points), ...] where kind is "gpx" | "log" | "tes" and
    points are [(datetime, lat, lon, alt|None)]. The .gpx points are the
    precise primary line; .log/.tes points only fill holes where the nearest
    primary point is farther than ``max(median .gpx cadence * factor,
    min_gap)`` seconds. Exact-timestamp duplicates collapse, then the line is
    re-sorted. With no .gpx source every secondary point is kept (deduped) —
    there is no primary to duplicate.

    Returns ``(points, n_primary, n_fill, n_skip)``.
    """
    primary = [p for kind, pts in sources if kind == "gpx" for p in pts]
    filler_lists = [pts for kind, pts in sources if kind != "gpx"]
    base, seen = [], set()
    for p in sorted(primary, key=lambda p: p[0]):
        if p[0] in seen:
            continue
        seen.add(p[0])
        base.append(p)
    if not base:
        out, s2 = [], set()
        for pts in filler_lists:
            for p in pts:
                if p[0] not in s2:
                    s2.add(p[0])
                    out.append(p)
        out.sort(key=lambda p: p[0])
        return out, 0, len(out), 0
    times = [p[0] for p in base]
    deltas = [(b - a).total_seconds() for a, b in zip(times, times[1:])]
    deltas = [d for d in deltas if d > 0]
    cadence = _median(deltas) or 1.0
    tracker_gap = max(cadence * factor, min_gap)
    kept, n_skip = [], 0
    for pts in filler_lists:
        for p in pts:
            i = bisect.bisect_left(times, p[0])
            near = None
            if i < len(times):
                near = abs((times[i] - p[0]).total_seconds())
            if i > 0:
                d = abs((times[i - 1] - p[0]).total_seconds())
                if near is None or d < near:
                    near = d
            if near is None or near > tracker_gap:
                if p[0] not in seen:
                    seen.add(p[0])
                    kept.append(p)
            else:
                n_skip += 1
    merged = base + kept
    merged.sort(key=lambda p: p[0])
    return merged, len(base), len(kept), n_skip


def _tracker_nearest(times, target, tol):
    """Index of the nearest time in the sorted `times` list within `tol`
    seconds of `target`, else None."""
    i = bisect.bisect_left(times, target)
    best = None
    for j in (i - 1, i):
        if 0 <= j < len(times):
            d = abs((times[j] - target).total_seconds())
            if d <= tol and (best is None or d < best[0]):
                best = (d, j)
    return best[1] if best else None


def _align_tracker_offset(times, photo_times, tol):
    """Best constant offset (seconds) to ADD to photo times so the most fall
    within `tol` of a track time. Steps of 15 minutes cover every timezone with
    a residual inside `tol`; ties prefer the offset nearest zero (assumes the
    same clock unless a different offset clearly fits better). Returns the
    offset, or None when nothing aligns at any offset."""
    times = sorted(times)
    best = None
    best_score = 0
    for off in range(-14 * 3600, 14 * 3600 + 1, 900):
        score = 0
        for pt in photo_times:
            if _tracker_nearest(times, pt + timedelta(seconds=off), tol) is not None:
                score += 1
        if score > best_score or (score == best_score and best is not None
                                  and abs(off) < abs(best)):
            best_score = score
            best = off
    if best_score == 0:
        return None
    res = []
    for pt in photo_times:
        t = pt + timedelta(seconds=best)
        j = _tracker_nearest(times, t, tol)
        if j is not None:
            res.append((times[j] - t).total_seconds())
    # Sub-step refinement: the MEDIAN residual (track-builder's reported
    # "median clock delta"), not the mean — a photo that sits BETWEEN two
    # track points (e.g. a burst shot) contributes a large nearest-point gap
    # that is not a clock error, and a handful of those would skew a mean.
    if res:
        res = sorted(res)
        n = len(res)
        med = res[n // 2] if n % 2 else (res[n // 2 - 1] + res[n // 2]) / 2
        best += int(round(med))
    return best


def _haversine_km(la1, lo1, la2, lo2) -> float:
    """Great-circle distance in km between two (lat, lon) points."""
    from math import asin, cos, radians, sin, sqrt
    dlat = radians(la2 - la1)
    dlon = radians(lo2 - lo1)
    h = (sin(dlat / 2) ** 2
         + cos(radians(la1)) * cos(radians(la2)) * sin(dlon / 2) ** 2)
    return 2 * 6371.0 * asin(sqrt(h))


class _TrackerInfo:
    """A parsed GPS track, aligned to the photos' clock, ready to geotag.

    When several track files were merged for one folder (see
    `_merge_tracker_points`), `points` is the merged line, `path`/`kind` name
    the primary (.gpx) source and `sources` lists every contributing file.
    """

    __slots__ = ("folder", "path", "kind", "points", "times", "offset",
                 "sources")

    def __init__(self, folder: Path, path: Path, kind: str, points):
        self.folder = folder              # resolved folder the tracker lives in
        self.path = path
        self.kind = kind                  # "gpx" | "log" | "tes" | "merged"
        # sorted [(datetime, lat, lon, alt|None)]
        self.points = sorted(points, key=lambda p: p[0])
        self.times = [p[0] for p in self.points]
        self.offset = 0.0
        self.sources = [path.name]        # contributing file basenames

    def lookup(self, dt):
        """(lat, lon, alt) for a capture time, or None if outside the track.

        Position is INTERPOLATED between the two bracketing track points (the
        standard geotagging approach), not snapped to the nearest point. When
        those two points are farther apart than ``TRACKER_JUMP_KM`` the track is
        discontinuous there (recorder off / photographer drove away): the photo
        geotags from the NEARER contiguous segment's endpoint instead, so a
        photo just before the jump never gets a position on the far side.
        Altitude interpolates too (None when either bracket lacks one)."""
        if dt is None or not self.times:
            return None
        t = dt + timedelta(seconds=self.offset)
        # The photo must be within tolerance of some track point (outside the
        # recording, e.g. after the track ends) - same gate as before.
        if _tracker_nearest(self.times, t, TRACKER_TOL_SECONDS) is None:
            return None
        # Outside both ends: the track's first/last point is the only evidence.
        if t <= self.times[0]:
            p = self.points[0]
            return p[1], p[2], p[3]
        if t >= self.times[-1]:
            p = self.points[-1]
            return p[1], p[2], p[3]
        i = bisect.bisect_right(self.times, t) - 1   # bracketing index i, i+1
        a, b = self.points[i], self.points[i + 1]
        span = (b[0] - a[0]).total_seconds()
        if span <= 0:
            return a[1], a[2], a[3]
        if _haversine_km(a[1], a[2], b[1], b[2]) > TRACKER_JUMP_KM:
            # A real spatial jump between the bracketing points: never cross it.
            near = a if (t - a[0]).total_seconds() <= span / 2 else b
            return near[1], near[2], near[3]
        frac = (t - a[0]).total_seconds() / span
        lat = a[1] + (b[1] - a[1]) * frac
        lon = a[2] + (b[2] - a[2]) * frac
        alt = None
        if a[3] is not None and b[3] is not None:
            alt = a[3] + (b[3] - a[3]) * frac
        elif a[3] is not None:
            alt = a[3]
        elif b[3] is not None:
            alt = b[3]
        return lat, lon, alt


def _normalize_track_dirs(tracks_dir):
    """Normalize --tracks-dir (None | str | Path | a list of them) to a list
    of Paths. Invalid entries are dropped by the caller (iterdir guards)."""
    if tracks_dir is None:
        return []
    if isinstance(tracks_dir, (list, tuple)):
        return [Path(d) for d in tracks_dir if d is not None]
    return [Path(tracks_dir)]


def _track_window_overlap(span, w0, w1, pad):
    """Seconds of overlap between a track's [t0,t1] time span and a photo
    window [w0,w1] padded by `pad` seconds — the time-span fit used to pick the
    right track for a folder. 0 means no overlap even with the pad applied."""
    pad = timedelta(seconds=pad)
    a0 = w0 - pad
    a1 = w1 + pad
    return max(0.0, (min(a1, span[1]) - max(a0, span[0])).total_seconds())


def _tracker_source_label(proximity):
    """Human label for where a track candidate was found: 0 = the photo folder
    itself, 1..TRACKER_SCAN_DEPTH-1 = that many ancestor levels up (scan root
    within range), TRACKER_SCAN_DEPTH = the dedicated --tracks-dir."""
    if proximity == 0:
        return "same folder"
    if proximity < TRACKER_SCAN_DEPTH:
        return f"ancestor {proximity}"
    return "--tracks-dir"


def _is_self_named_output(path: Path) -> bool:
    """True for birdid's own per-folder GPX output: `<dir>/<dir>.gpx`.

    Mirrors track-builder's skip rule (bin/track-builder, collect_trackers) so
    the pipeline never reads its own previously-written track back in as an
    input candidate on a later run."""
    if path.suffix.lower() != ".gpx":
        return False
    return path.stem.lower() == path.parent.name.lower()


def build_tracker_registry(pending, meta_map, tracks_dir=None):
    """Build the per-folder GPS-track registry for the pending captures.

    Returns (registry, notes): `registry` maps str(resolved photo folder) ->
    _TrackerInfo for every capture folder that has a usable tracker; `notes`
    lists one human-readable line per folder (the track chosen for it, or why
    none was — these surface in the run log / dry-run as the assignment).

    Tracks come from the photo tree itself (a folder's own track file, or one
    in an ancestor up to TRACKER_SCAN_DEPTH — e.g. the scan root) AND from
    `tracks_dir`, a dedicated GPS folder (like track-builder's --gpx-dir) that
    keeps the day's .gpx/.LOG/.TES outside the photo tree. For each folder the
    track is chosen by TIME SPAN: every candidate whose points fall within
    tolerance of a photo (at the auto-aligned clock offset) is used, and when
    several align they are MERGED track-builder style — the .gpx points are
    the precise primary line and .LOG/.TES points fill only the real holes
    (see `_merge_tracker_points`), so the folder gets the most complete track
    without duplicating the dense line. A folder's own stale track never
    blocks the correct day's track in the root / tracks-dir. Format
    preference (.gpx > .LOG > .TES) and proximity break ties. All three
    formats carry full date+time in every point (.TES packs a 32-bit datetime
    per record), so matching is purely by time plus the auto-aligned offset.
    """
    track_dirs = _normalize_track_dirs(tracks_dir)

    folder_dts: dict[str, list] = defaultdict(list)
    folder_files: dict[str, list] = defaultdict(list)
    for cap in pending:
        # Accepts Capture objects (the classify run) or plain photo Paths (the
        # --upgrade-sidecars pass, which has no Capture wrapper).
        p = cap.primary() if hasattr(cap, "primary") else Path(cap)
        folder = str(p.resolve().parent)
        folder_files[folder].append(p)
        meta = meta_map.get(str(p.resolve()), {})
        if meta.get("utc_dt") or meta.get("datetime"):
            folder_dts[folder].append(meta.get("utc_dt") or meta["datetime"])
    folder_window = {
        f: (min(dts), max(dts)) for f, dts in folder_dts.items() if dts
    }

    parsers = {".gpx": parse_gpx_track, ".log": parse_log_track,
               ".tes": parse_tes_track}

    # every candidate track file per folder, with its proximity: the folder's
    # tree (level 0..TRACKER_SCAN_DEPTH-1) plus the dedicated tracks_dir.
    folder_cands: dict[str, list] = defaultdict(list)
    for folder in folder_files:
        d = Path(folder)
        for level in range(TRACKER_SCAN_DEPTH):
            try:
                entries = sorted(d.iterdir())
            except OSError:
                entries = []
            for cand in entries:
                if (cand.is_file() and not _is_self_named_output(cand)
                        and cand.suffix.lower() in TRACKER_PRIORITY):
                    folder_cands[folder].append((cand, level))
            if d == d.parent:
                break
            d = d.parent
        for td in track_dirs:
            try:
                entries = sorted(td.iterdir())
            except OSError:
                entries = []
            for cand in entries:
                if (cand.is_file() and not _is_self_named_output(cand)
                        and cand.suffix.lower() in TRACKER_PRIORITY):
                    folder_cands[folder].append((cand, TRACKER_SCAN_DEPTH))

    # parse each distinct track file at most once (shared across folders)
    parse_cache: dict[str, list | None] = {}

    def _parsed(path: Path):
        key = str(path.resolve())
        if key not in parse_cache:
            parser = parsers.get(path.suffix.lower())
            parse_cache[key] = parser(path) if parser else None
        return parse_cache[key]

    common = os.path.commonpath(list(folder_files)) if folder_files else ""

    def _folder_note(folder: str) -> str:
        try:
            rel = os.path.relpath(folder, common)
            return rel if rel != "." else Path(folder).name
        except ValueError:
            return Path(folder).name

    registry: dict[str, _TrackerInfo] = {}
    notes: list[str] = []
    for folder in folder_files:
        # dedupe candidates by resolved path, keeping the nearest proximity
        best: dict[str, tuple] = {}
        for cand, prox in folder_cands.get(folder, []):
            key = str(cand.resolve())
            if key not in best or prox < best[key][1]:
                best[key] = (cand, prox)
        cand_list: list = []
        for cand, prox in best.values():
            raw = _parsed(cand)
            if not raw:
                notes.append(f"track {cand.name}: no usable "
                             f"{cand.suffix.lower()[1:]} track data - not used")
                continue
            overlap = 0.0
            w = folder_window.get(folder)
            if w:
                overlap = _track_window_overlap(
                    (raw[0][0], raw[-1][0]), w[0], w[1], TRACKER_TOL_SECONDS)
            cand_list.append((cand, prox, overlap, raw))
        # best time-span match first: any overlap beats none (a stale local
        # track never blocks the right day's track in root / --tracks-dir);
        # ties: nearer source, then .gpx > .log > .tes, then most overlap
        cand_list.sort(key=lambda c: (0 if c[2] > 0 else 1, c[1],
                                      TRACKER_PRIORITY.index(
                                          c[0].suffix.lower()),
                                      -c[2], c[0].name.lower()))
        dts = folder_dts.get(folder, [])
        if not dts:
            notes.append(f"{_folder_note(folder)}: photos have no capture "
                         "time - no tracker used")
            continue
        # Gate every candidate under ONE clock (the best aligning source's
        # offset — all trackers log UTC, the camera has one clock). Secondary
        # sources merge only when they also align on that same clock, so a
        # different-timezone file never pollutes the line.
        primary_off: float | None = None
        aligned: list = []                # (cand, prox, overlap, raw)
        for cand, prox, overlap, raw in cand_list:
            off = _align_tracker_offset([p[0] for p in raw], dts,
                                        TRACKER_TOL_SECONDS)
            if off is None:
                notes.append(f"track {cand.name} ({cand.suffix.lower()[1:]}): "
                             f"no photo falls within {TRACKER_TOL_SECONDS:g}s "
                             f"of any track point - not used for "
                             f"{_folder_note(folder)}")
                continue
            if primary_off is None:
                primary_off = off
            elif cand.suffix.lower() != ".gpx":
                cand_times = [p[0] for p in raw]
                if not any(_tracker_nearest(
                        cand_times, pt + timedelta(seconds=primary_off),
                        TRACKER_TOL_SECONDS) is not None for pt in dts):
                    notes.append(f"track {cand.name} "
                                 f"({cand.suffix.lower()[1:]}): aligns only at "
                                 f"a different clock (offset {off:g}s vs "
                                 f"{primary_off:g}s) - not merged for "
                                 f"{_folder_note(folder)}")
                    continue
            aligned.append((cand, prox, overlap, raw))
        if not aligned:
            if not cand_list:
                notes.append(f"{_folder_note(folder)}: no GPS track file found "
                             "(no .gpx/.LOG/.TES in the folder tree or "
                             "--tracks-dir)")
            continue
        if len(aligned) == 1:
            cand, prox, overlap, raw = aligned[0]
            chosen = _TrackerInfo(cand.resolve().parent, cand,
                                  cand.suffix.lower()[1:], raw)
            chosen_prox = prox
            chosen_overlap = overlap
        else:
            # Source-priority merge: .gpx primary line, .LOG/.TES hole-fill.
            merged, n_primary, n_fill, n_skip = _merge_tracker_points(
                [(cand.suffix.lower()[1:], raw)
                 for cand, _p, _o, raw in aligned])
            primary_cand = next(
                (c for c in aligned if c[0].suffix.lower() == ".gpx"),
                aligned[0])
            cand, prox, overlap, _ = primary_cand
            chosen = _TrackerInfo(cand.resolve().parent, cand,
                                  "merged" if n_fill else
                                  cand.suffix.lower()[1:], merged)
            chosen.sources = [c.name for c, _p, _o, _r in aligned]
            chosen_prox = prox
            chosen_overlap = overlap
            notes.append(f"track merge: {len(aligned)} source(s) for "
                         f"{_folder_note(folder)} -> {n_primary} primary "
                         f".gpx point(s), {n_fill} gap-fill point(s), "
                         f"{n_skip} too-close point(s) skipped")
        chosen.offset = primary_off or 0.0
        n_match = 0
        for p in folder_files.get(folder, []):
            meta = meta_map.get(str(p.resolve()), {})
            if meta.get("lat") is not None and meta.get("lon") is not None:
                continue
            if meta.get("datetime") and chosen.lookup(meta["datetime"]) is not None:
                n_match += 1
        registry[folder] = chosen
        match_desc = (f"time-match {int(round(chosen_overlap // 60))}m"
                      if chosen_overlap else "aligned by clock offset")
        if len(aligned) > 1:
            src_desc = " + ".join(chosen.sources)
            notes.append(f"track {src_desc} (merged {chosen.kind}): GPS for "
                         f"{n_match} GPS-less photo(s) in {_folder_note(folder)} "
                         f"[{match_desc}, {_tracker_source_label(chosen_prox)}]")
        else:
            notes.append(f"track {chosen.path.name} ({chosen.kind}): GPS for "
                         f"{n_match} GPS-less photo(s) in {_folder_note(folder)} "
                         f"[{match_desc}, {_tracker_source_label(chosen_prox)}]")
    return registry, notes


# --------------------------------------------------------------------------
# per-folder GPX output (track-builder parity)
# --------------------------------------------------------------------------
# Each folder that got an assigned GPS track also gets `<folder>/<folder>.gpx`:
# the track's points clipped to the folder's photo window (the "where you
# moved" line) plus a waypoint per embedded-GPS photo (burst-deduped). This is
# the persistent artifact the standalone track-builder produces; the pipeline
# now writes the same thing as a side output of a normal run, using UTC capture
# times (GPSDateTime) so the window and waypoint times sit exactly on the track
# clock. Disabled with --no-track-gpx.

def _gpx_output_name(folder: Path) -> str:
    """`<folder>/<folder>.gpx` — track-builder's per-folder output name."""
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", folder.name).strip("-") or "track"
    return f"{name}.gpx"


def _fmt_track_time(t) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def write_folder_gpx(folder: Path, info: _TrackerInfo, photo_dts,
                     photo_positions, pad=TRACKB_PAD_SECONDS,
                     creator=None) -> tuple[Path, int, int] | None:
    """Write the folder's per-folder GPX track exactly like track-builder does.

    Output is ``<folder>/<folder-name>.gpx``: the chosen track's points CLIPPED
    to the folder's photo window (converted to the tracker clock via
    ``info.offset`` and padded by ``pad`` seconds) form the ``<trkseg>``
    movement line, and each embedded-GPS photo (burst-deduped) is a ``<wpt>``
    at its GPSDateTime. Times are the TRACKER's clock (usually UTC), matching
    the source file. ``photo_dts`` are the folder's capture datetimes in UTC
    (used to clip the window); ``photo_positions`` is an iterable of
    (name, dt, lat, lon, alt) with dt in UTC (alt may be None).

    Returns ``(out_path, n_line, n_wpt)``, or None when there is nothing to
    write (no capture times, or no track point inside the window).
    """
    dts = [dt for dt in photo_dts if dt is not None]
    if not dts or not info or not info.points:
        return None
    pad = timedelta(seconds=pad)
    w0 = min(dts) + timedelta(seconds=info.offset) - pad
    w1 = max(dts) + timedelta(seconds=info.offset) + pad
    times = info.times
    lo = bisect.bisect_left(times, w0)
    hi = bisect.bisect_right(times, w1)
    line = info.points[lo:hi]
    if not line:
        return None

    waypoints = _trackb_waypoints([
        (name, dt, lat, lon, alt) for name, dt, lat, lon, alt in photo_positions
        if lat is not None and lon is not None and dt is not None])

    out = folder / _gpx_output_name(folder)
    name = folder.name or "track"
    lats = [p[1] for p in line]
    lons = [p[2] for p in line]
    creator = creator or f"birdid {PIPELINE_VERSION}"
    src_desc = " + ".join(getattr(info, "sources", None) or [info.path.name])
    desc = (f"{name} - {len(waypoints)} photo(s), track from {src_desc}")
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<gpx version="1.1" creator="{escape(creator)}" '
        'xmlns="http://www.topografix.com/GPX/1/1" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
        'xsi:schemaLocation="http://www.topografix.com/GPX/1/1 '
        'http://www.topografix.com/GPX/1/1/gpx.xsd">',
        "  <metadata>",
        f"    <name>{escape(name)}</name>",
        f"    <desc>{escape(desc)}</desc>",
        f"    <time>{_fmt_track_time(line[0][0])}</time>",
        f'    <bounds minlat="{min(lats):.8f}" minlon="{min(lons):.8f}" '
        f'maxlat="{max(lats):.8f}" maxlon="{max(lons):.8f}"/>',
        "  </metadata>",
        "  <trk>",
        f"    <name>{escape(name)}</name>",
        "    <type>photo-track</type>",
        "    <trkseg>",
    ]
    for t, la, lo, alt in line:
        lines.append(f'      <trkpt lat="{la:.8f}" lon="{lo:.8f}">')
        if alt is not None:
            lines.append(f"        <ele>{alt:.1f}</ele>")
        lines.append(f"        <time>{_fmt_track_time(t)}</time>")
        lines.append("      </trkpt>")
    lines.append("    </trkseg>")
    lines.append("  </trk>")
    for wp_name, dt, la, lo, alt in waypoints:
        lines.append(f'  <wpt lat="{la:.8f}" lon="{lo:.8f}">')
        lines.append(f"    <name>{escape(wp_name)}</name>")
        if alt is not None:
            lines.append(f"    <ele>{alt:.1f}</ele>")
        # waypoint time in the TRACKER clock too, so the points sit on the line
        lines.append(f"    <time>{_fmt_track_time(dt + timedelta(seconds=info.offset))}</time>")
        lines.append("  </wpt>")
    lines.append("</gpx>")
    try:
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except OSError:
        return None
    return out, len(line), len(waypoints)


def _trackb_waypoints(pos):
    """Sort (name, dt, lat, lon, alt) waypoints by time and collapse burst
    sequences exactly like track-builder's dedup() (bin/track-builder): drop a
    waypoint within TRACKB_DEDUP_METERS AND TRACKB_DEDUP_BURST_SECONDS of the
    previous KEPT one (keeps the earlier). Returns the sorted, deduped list."""
    pos = sorted(pos, key=lambda p: p[1])
    out = []
    for p in pos:
        if out:
            last = out[-1]
            if ((p[1] - last[1]).total_seconds() <= TRACKB_DEDUP_BURST_SECONDS
                    and _haversine_km(last[2], last[3], p[2], p[3]) * 1000.0
                    <= TRACKB_DEDUP_METERS):
                continue
        out.append(p)
    return out


def _whole_local_day_window(photos):
    """Track-builder's tracker-only day window: (w0, w1) in UTC covering the
    WHOLE local day of the folder's photos (bin/track-builder
    wall_clock_day_window). `photos` = [(naive_local_dt, utc_offset|None), ...].
    Uses the most common local date and the most common UTC offset (0 when none
    is known). None when there are no photos."""
    if not photos:
        return None
    offs = [o for _l, o in photos if o is not None]
    if offs:
        counts = {}
        for o in offs:
            counts[o] = counts.get(o, 0) + 1
        off = max(counts, key=counts.get)
    else:
        off = timedelta(0)
    counts = {}
    for local, _o in photos:
        if local is None:
            continue
        d = local.date()
        counts[d] = counts.get(d, 0) + 1
    if not counts:
        return None
    best = max(counts.values())
    date = min(d for d, c in counts.items() if c == best)
    w0 = datetime(date.year, date.month, date.day)
    w1 = w0 + timedelta(days=1)
    return w0 - off, w1 - off


class _FolderTrackCollector:
    """Per-folder accumulator for the per-folder GPX output (track-builder
    parity).

    The classify run (and --upgrade-sidecars) resolve each photo's location
    inside a loop; this collects, for every folder that got a _TrackerInfo, the
    capture datetimes and the embedded-GPS photo positions, so the GPX track can
    be written once after the loop (or reported in --dry-run) without touching
    build_tracker_registry's pure model.

    Mirrors track-builder: the movement line is the chosen track clipped to the
    folder's photo window, and the <wpt> waypoints are the folder's
    embedded-GPS photos (burst-deduped) each at its GPSDateTime. Photos without
    embedded GPS never become waypoints — their position, if any, is already
    written to their own sidecar, and a waypoint for each of hundreds of
    captures would just clutter the track. A folder with NO embedded GPS at all
    falls back to track-builder's whole-local-day window (no waypoints,
    full-day line)."""

    def __init__(self, tracker_map):
        self.tracker_map = tracker_map or {}
        self.gps_dts: dict[str, list] = defaultdict(list)   # embedded-GPS UTC times
        self.pos: dict[str, list] = defaultdict(list)       # (name, utc_dt, lat, lon, alt)
        self.local: dict[str, list] = defaultdict(list)     # (naive_local, utc_offset|None)
        # resolved paths already added - the track phase pre-populates the
        # collector for EVERY capture up front, and the identification loop
        # re-adds the pending ones, so without this every geotagged photo
        # would appear twice as a waypoint (and its time twice in the window).
        self._seen: set[str] = set()

    def add(self, path: Path, meta: dict, lat, lon, gps_src, alt):
        folder = str(path.resolve().parent)
        if folder not in self.tracker_map:
            return
        key = str(path.resolve())
        if key in self._seen:
            return
        self._seen.add(key)
        # Embedded-GPS photos are the track-builder waypoints: the track files
        # and the camera's GPS share one clock, so GPSDateTime aligns directly.
        if (meta.get("lat") is not None and meta.get("lon") is not None
                and not (meta["lat"] == 0.0 and meta["lon"] == 0.0)):
            gdt = meta.get("utc_dt")
            if gdt:
                self.gps_dts[folder].append(gdt)
                self.pos[folder].append(
                    (path.stem, gdt, meta["lat"], meta["lon"], meta.get("alt")))
        # every capture's local clock + offset -> whole-local-day window fallback
        if meta.get("datetime"):
            self.local[folder].append((meta["datetime"], meta.get("utc_offset")))

    def emit(self, dry_run=False) -> list[str]:
        """Write the per-folder GPX files (or report them in --dry-run).

        Returns a list of log lines (one per folder): what was written / would
        be written, or why not."""
        lines = []
        for folder, info in self.tracker_map.items():
            folder_p = Path(folder)
            gdt = self.gps_dts.get(folder)
            if gdt:
                dts = sorted(gdt)
                pos = _trackb_waypoints(self.pos.get(folder, []))
            else:
                # no embedded GPS: whole-local-day window, no waypoints
                day = _whole_local_day_window(self.local.get(folder, []))
                if day is None:
                    lines.append(f"[track-gpx] {folder_p.name}: photos have no "
                                 "capture time - no GPX track written")
                    continue
                dts = [day[0], day[1]]
                pos = []
            if dry_run:
                out = folder_p / _gpx_output_name(folder_p)
                n_wpt = len(pos)
                src_desc = " + ".join(getattr(info, "sources", None)
                                      or [info.path.name])
                lines.append(f"[track-gpx] would write {out} ({n_wpt} photo "
                             f"waypoint(s), track from {src_desc})")
                continue
            res = write_folder_gpx(folder_p, info, dts, pos)
            if res is None:
                lines.append(f"[track-gpx] {folder_p.name}: no track points "
                             "inside the photo window - no GPX written")
                continue
            out, n_line, n_wpt = res
            src_desc = " + ".join(getattr(info, "sources", None)
                                  or [info.path.name])
            lines.append(f"[track-gpx] wrote {out} ({n_line} track point(s) "
                         f"from {src_desc}, {n_wpt} photo waypoint(s))")
        return lines


CHECKLIST_PATTERNS = ("*_observations.csv", "*checklist*.csv", "*ebird*.csv")


def find_checklist(directory: Path, root: Path) -> Path | None:
    """Locate an optional eBird checklist export near the photos."""
    for base in (directory, root):
        try:
            for pat in CHECKLIST_PATTERNS:
                for p in sorted(base.glob(pat)):
                    return p
        except OSError:
            continue
    return None


def load_checklist(path: Path) -> list[str]:
    """Species common names from an eBird export (header: Species,...)."""
    species: list[str] = []
    if not path:
        return species
    try:
        seen: set[str] = set()
        with open(path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                name = (row.get("Species") or "").strip()
                if name and name.lower() not in seen:
                    seen.add(name.lower())
                    species.append(name)
    except OSError:
        pass
    return species


# --------------------------------------------------------------------------
# Centralized eBird checklist exports (one file per checklist, with a date)
# --------------------------------------------------------------------------

def _parse_checklist_date(s: str) -> datetime | None:
    """Parse an eBird 'Observation Date' cell, e.g. 'Jan 28, 2026'."""
    s = (s or "").strip()
    if not s:
        return None
    for fmt in ("%b %d, %Y", "%B %d, %Y", "%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


class CentralChecklists:
    """Centralized eBird checklist exports: species by (year, month).

    One file per exported checklist (e.g. ``S123456789_observations.csv``) in a
    single folder (default ``~/.config/birdid/checklists/``). Each row carries a
    ``Species`` and an ``Observation Date``. A persistent index
    (``<dir>/index.json``) remembers each file's mtime+size and its parsed
    entries, so on reruns only new/changed files are re-read; the rest are
    served from the cached index. Folders are usually one-per-date, so entries
    are keyed by the checklist's (year, month) and matched to a capture's
    ``folder_date()`` (feature 2).
    """

    INDEX_NAME = "index.json"

    def __init__(self, checklists_dir: Path | None, taxonomy: dict[str, str]):
        self.dir = Path(checklists_dir) if checklists_dir else None
        self.taxonomy = taxonomy
        # (year, month) -> list[(species, status)]
        self.by_month: dict[tuple[int, int], list[tuple[str, str]]] = {}
        self.loaded = 0          # species loaded from central checklists
        self.index: dict = {}    # path -> {mtime, size, entries}
        self._changed = False
        if self.dir:
            self._load()

    # -- persistence -------------------------------------------------------

    def _index_path(self) -> Path:
        return self.dir / self.INDEX_NAME

    def _read_index(self):
        try:
            return json.loads(self._index_path().read_text()) or {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _write_index(self):
        try:
            self._index_path().write_text(
                json.dumps(self.index, indent=1, ensure_ascii=False))
        except OSError:
            pass

    # -- loading -----------------------------------------------------------

    def _load(self):
        if not self.dir.is_dir():
            return
        self.index = self._read_index()
        try:
            for pat in CHECKLIST_PATTERNS:
                for p in sorted(self.dir.glob(pat)):
                    self._load_file(p)
        except OSError:
            pass
        if self._changed:
            self._write_index()

    def _load_file(self, path: Path):
        try:
            st = path.stat()
            sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            return
        key = str(path)
        cached = self.index.get(key)
        if cached and (cached.get("mtime_ns"), cached.get("size")) == sig:
            self._apply_entries(cached.get("entries") or [])
            return
        entries = self._parse_file(path)
        self.index[key] = {"mtime_ns": sig[0], "size": sig[1], "entries": entries}
        self._changed = True
        self._apply_entries(entries)

    def _parse_file(self, path: Path) -> list[list]:
        """-> [[species, 'YYYY-MM-DD', status], ...] (raw, for the index)."""
        rows: list[list] = []
        try:
            with open(path, newline="", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    name = (row.get("Species") or "").strip()
                    if not name:
                        continue
                    date_cell = (row.get("Observation Date") or "").strip()
                    overflow = row.get(None)
                    if overflow:
                        # An UNQUOTED 'Jan 28, 2026' (the format this code's
                        # docs advertise) is split by the CSV parser: the date
                        # reads 'Jan 28' and the ', 2026' lands in DictReader's
                        # overflow bucket - every row was silently skipped.
                        # Rejoin; the comma was consumed as a field delimiter.
                        # Quoted dates (the real eBird export quotes them) have
                        # no overflow and are untouched.
                        date_cell = (date_cell + "," +
                                     ",".join(str(x) for x in overflow)).strip()
                    d = _parse_checklist_date(date_cell)
                    if d is None:
                        continue
                    rows.append([name, d.strftime("%Y-%m-%d"), "central-checklist"])
        except OSError:
            pass
        return rows

    def _apply_entries(self, entries: list[list]):
        for name, date_str, status in entries:
            try:
                d = datetime.strptime(date_str, "%Y-%m-%d")
            except ValueError:
                continue
            common = normalize_species(name, self.taxonomy)[0]
            self.by_month.setdefault((d.year, d.month), []).append((common, status))
            self.loaded += 1

    def species_for(self, year: int, month: int) -> list[tuple[str, str]]:
        """Central-checklist species for a (year, month), deduped."""
        return self.by_month.get((year, month), [])

    def report(self) -> str:
        if not self.dir or not self.dir.is_dir():
            return "central checklists: none"
        return (f"central checklists: {len(self.index)} file(s), "
                f"{self.loaded} species (index: {self._index_path()})")


# --------------------------------------------------------------------------
# Per-folder reports + parent index (feature 1)
# --------------------------------------------------------------------------

def _report_cols() -> list[str]:
    return ["capture", "file", "viewable", "region", "month", "species",
            "scientific_name", "confidence", "status", "gps", "region_source",
            "date_source", "alternatives", "reasoning", "avibase_url",
            "datetime", "central_added", "central_outside"]


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    cols = _report_cols()
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _read_existing_report(path: Path) -> dict[str, dict]:
    """Existing per-folder report rows keyed by capture base name."""
    rows: dict[str, dict] = {}
    if not path.is_file():
        return rows
    try:
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                base = (r.get("capture") or "").strip()
                if base:
                    rows[base] = r
    except OSError:
        pass
    return rows


def _manifest_to_row(base: str, entry: dict) -> dict:
    files = entry.get("files") or []
    primary = files[0] if files else ""
    viewable = Path(primary).name if primary else ""
    month = entry.get("month")
    conf = entry.get("confidence")
    return {
        "capture": base, "file": primary, "viewable": viewable,
        "region": entry.get("region", ""),
        "month": f"{month:02d}" if isinstance(month, int) else "",
        "species": entry.get("species", ""),
        "scientific_name": entry.get("scientific", ""),
        "confidence": f"{conf:.2f}" if isinstance(conf, (int, float)) else "",
        "status": entry.get("status", ""),
        "gps": entry.get("gps", ""),
        "date_source": entry.get("date_source", ""),
        "alternatives": "; ".join(entry.get("alternatives") or []),
        "reasoning": entry.get("reasoning", ""),
        "avibase_url": entry.get("avibase_url", ""),
        "datetime": entry.get("datetime", ""),
        "central_added": entry.get("central_added", ""),
        "central_outside": entry.get("central_outside", ""),
    }


def write_folder_reports(root: Path, manifest: dict, report_rows: list[dict]):
    """Write a full-snapshot report per folder + a parent index per subfolder.

    Feature 1: every folder that has captures gets its own ``birdid_report.csv``
    (a full snapshot: this run + previously recorded). Every folder that has
    subfolders-with-reports gets a ``birdid_index.csv`` pointing at each
    subfolder's report/index with summary counts, so a rerun picks up new
    folders and running on a subfolder alone also works. The run-root manifest
    stays the resumable store; ``--report <path>`` still writes a flat
    aggregate on top.
    """
    written: list[str] = []

    # this run's rows, keyed by capture base per folder
    run_by_folder: dict[Path, dict[str, dict]] = defaultdict(dict)
    for row in report_rows:
        folder = Path(row["file"]).parent
        run_by_folder[folder][row["capture"]] = row

    # manifest entries grouped by folder (captures ever processed for this root)
    manifest_by_folder: dict[Path, dict[str, dict]] = defaultdict(dict)
    for sidecar_str, entry in manifest.items():
        sidecar = Path(sidecar_str)
        manifest_by_folder[sidecar.parent][sidecar.stem] = entry

    # folders of interest: this run's folders + manifest folders + root
    folders = set(run_by_folder) | set(manifest_by_folder)
    # include existing report/index folders under root (from earlier runs)
    if root.is_dir():
        for p in root.rglob("birdid_report.csv"):
            folders.add(p.parent)
        for p in root.rglob("birdid_index.csv"):
            folders.add(p.parent)
    folders = {f for f in folders if f == root or root in f.parents}

    # 1) per-folder full snapshots: existing report <- manifest <- this run
    for folder in sorted(folders):
        merged = _read_existing_report(folder / "birdid_report.csv")
        for base, entry in manifest_by_folder.get(folder, {}).items():
            merged.setdefault(base, _manifest_to_row(base, entry))
        for base, row in run_by_folder.get(folder, {}).items():
            merged[base] = row
        if not merged:
            continue
        path = folder / "birdid_report.csv"
        _write_csv(path, [merged[b] for b in sorted(merged)])
        written.append(str(path))

    # 2) parent index: every folder with subfolders that have a report/index
    report_dirs = {f for f in folders if (f / "birdid_report.csv").is_file()}
    index_dirs = {f for f in folders if (f / "birdid_index.csv").is_file()}
    all_dirs = set()
    for d in report_dirs | index_dirs:
        p = d
        while True:
            all_dirs.add(p)
            if p == root or p.parent == p:
                break
            p = p.parent
    # a folder gets an index iff it has a subfolder in all_dirs
    will_index = {f for f in all_dirs
                  if any(d.parent == f and d != f for d in all_dirs)}
    # deepest first so a child index exists before the parent references it
    for folder in sorted(all_dirs, key=lambda p: -len(p.parts)):
        subdirs = sorted({d for d in all_dirs if d.parent == folder and d != folder})
        if not subdirs:
            continue

        def subtree_counts(folder_d: Path) -> dict:
            """Aggregate report counts over folder_d and its whole subtree."""
            rows = _read_existing_report(folder_d / "birdid_report.csv")
            counts = {"captures": len(rows), "done": 0, "error": 0,
                      "pending": 0, "species": 0}
            species = set()
            for r in rows.values():
                st = r.get("status", "")
                if st in ("done", "non-bird"):
                    counts["done"] += 1
                elif st == "error":
                    counts["error"] += 1
                else:
                    counts["pending"] += 1
                if r.get("species"):
                    species.add(r["species"])
            counts["species"] = len(species)
            for child in {d for d in all_dirs if d.parent == folder_d}:
                c = subtree_counts(child)
                for k in ("captures", "done", "error", "pending"):
                    counts[k] += c[k]
                counts["species"] += c["species"]
            return counts

        rows = []
        for sub in subdirs:
            report = sub / "birdid_report.csv"
            index = sub / "birdid_index.csv"
            counts = subtree_counts(sub)
            rows.append({
                "folder": sub.name,
                "report": report.relative_to(folder).as_posix() if sub in report_dirs else "",
                "index": index.relative_to(folder).as_posix() if sub in will_index else "",
                **counts,
            })
        path = folder / "birdid_index.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["folder", "report", "index",
                                              "captures", "done", "error",
                                              "pending", "species"])
            w.writeheader()
            w.writerows(rows)
        written.append(str(path))

    return written

# --------------------------------------------------------------------------
# Classifier backends
# --------------------------------------------------------------------------

# Compute-device selection: prefer the AMD NPU when it is present and usable,
# otherwise run the BioCLIP 2 image encoder on the CPU. Nothing here imports
# onnxruntime at module load — the NPU path is only reached when a VitisAI EP
# (Ryzen AI Software) is actually installed, so a stock install runs on CPU
# exactly as before.

def _npu_hardware_present() -> bool:
    """True when the OS exposes an AMD NPU device (/dev/accel/accel* — the
    amdxdna driver creates these). Pure probe, no heavy imports."""
    try:
        return bool(glob.glob("/dev/accel/accel*"))
    except Exception:
        return False


def _vitisai_available() -> bool:
    """True when an onnxruntime with the AMD VitisAI execution provider (the
    NPU runtime, shipped by Ryzen AI Software) is importable."""
    try:
        import onnxruntime  # type: ignore
        return "VitisAIExecutionProvider" in onnxruntime.get_available_providers()
    except Exception:
        return False


def detect_device(requested: str = "auto") -> tuple[str, str]:
    """Resolve the compute device for the BioCLIP 2 image encoder.

    Returns (device, note); device is 'npu' or 'cpu' and note is a short
    human-readable explanation of the choice.
      auto  -> 'npu' iff the NPU is present AND the VitisAI EP is usable;
              otherwise 'cpu'.
      npu   -> 'npu' (with the EP present); falls back to 'cpu' when the EP is
              missing, with a note explaining why.
      cpu   -> always 'cpu'.
    """
    hw = _npu_hardware_present()
    va = _vitisai_available()
    if requested == "cpu":
        return "cpu", "device: cpu (forced with --device cpu)"
    if requested == "npu" and not hw:
        return "cpu", "device: cpu (--device npu requested but no AMD NPU found)"
    if hw and va:
        return "npu", "device: npu (AMD VitisAI EP)"
    if hw:
        return "cpu", ("device: cpu (AMD NPU present but the VitisAI EP is not "
                       "installed - see 'birdid --help' / README for the Ryzen "
                       "AI Software packages)")
    return "cpu", "device: cpu (no AMD NPU detected)"


class Classifier:
    """Base interface: classify one photo against a candidate species list.

    Returns a dict with at least:
        {"species": common name, "confidence": 0..1,
         "alternatives": [names], "reasoning": str}
    """

    name = "base"

    def __init__(self, args):
        self.args = args
        # optional callable(stage, message) for live background feedback (wired
        # to the TUI in main()); long steps (model load, encoding, pool re-score)
        # report so a run never looks stalled/crashed.
        self.progress: "callable | None" = None
        # optional callable(stage, done, total, message) for per-step progress
        # bars (cache build, ...) - independent of the text `progress` channel.
        self.progress_bar: "callable | None" = None

    def _report(self, stage: str, message: str):
        if getattr(self, "progress", None):
            self.progress(stage, message)

    def _report_bar(self, stage: str, done: int, total: int, message: str = ""):
        if getattr(self, "progress_bar", None):
            self.progress_bar(stage, done, total, message)

    def describe(self) -> str:
        return self.name

    def close(self):
        pass

    def classify(self, image: Path, ladder: list[tuple[str, list[tuple[str, str]]]],
                 tax: dict[str, str], region: str, month: int, dt: datetime) -> dict:
        raise NotImplementedError


# --------------------------------------------------------------------------
# Shared BioCLIP 2 backbone + on-disk species-embedding cache
# --------------------------------------------------------------------------
#
# BioCLIP's CustomLabelsClassifier encodes EVERY species against all 80
# ImageNet prompt templates (~2.7 s/species on this CPU) each time it is
# constructed - and the old code constructed one per photo AND per pool
# expansion (each also re-loading the ~4.5 s model). For a 369-photo folder
# that was tens of minutes of repeated work. The fix has two halves:
#
#   1. ONE shared compiled backbone (model + tokenizer) for the whole run.
#   2. A reusable on-disk cache of the final per-species embedding vectors
#      (bit-identical to the 80-template mean), so a species is encoded once
#      ever, not once per photo.

_BACKBONE: dict = {"model": None}   # single shared compiled BioCLIP 2 model


def _load_backbone():
    """Shared BioCLIP 2 backbone (model + tokenizer + preprocess) for the whole
    run - a single ~4.5 s model load instead of one per classifier."""
    if _BACKBONE["model"] is None:
        from bioclip.predict import BaseClassifier, create_bioclip_tokenizer
        backbone = BaseClassifier()
        backbone.tokenizer = create_bioclip_tokenizer(backbone.model_str)
        _BACKBONE["model"] = backbone
    return _BACKBONE["model"]


def _encode_text_name(backbone, name: str) -> np.ndarray:
    """One species' text embedding - bit-identical to
    CustomLabelsClassifier._get_txt_embeddings([name]): the 80 ImageNet
    template prompts, tokenized + encoded, L2-normalized per prompt, then the
    normalized mean."""
    import torch
    from bioclip.predict import OPENA_AI_IMAGENET_TEMPLATE
    txts = [t(name) for t in OPENA_AI_IMAGENET_TEMPLATE]
    txts = backbone.tokenizer(txts).to(backbone.device)
    with torch.no_grad():
        feats = backbone.model.encode_text(txts)
        feats = torch.nn.functional.normalize(feats, dim=-1).mean(dim=0)
        feats = feats / feats.norm()
    return feats.cpu().numpy().astype(np.float32)


_APPEND_CHUNK = 100   # species encoded before one matrix rebuild + disk save


class SpeciesEmbeddingCache:
    """Reusable on-disk per-species text-embedding cache.

    Layout in a central cache dir (default ~/.cache/birdid/embeddings, override
    with --cache-dir - kept out of the photo folders, the repo and the eBird
    data dir so no derived files land in your photo software's tree):
      index.json      {"model": <bioclip model str>, "names": [n, ...]}
      embeddings.npy  float32 [N, D]   (row i == embedding of names[i];
                                        D = model embedding dim, 768 for
                                        BioCLIP 2 - read from the file, not
                                        hardcoded)

    Embeddings are computed on demand (one species at a time, ~2.7 s each on
    this CPU) and appended to the matrix, so a species is encoded exactly once
    ever across all runs and all folders. Different BioCLIP models are keyed
    separately (a stale matrix for another model is rebuilt).
    """

    def __init__(self, cache_dir: Path | None):
        self.dir = cache_dir
        self._names: list[str] = []
        self._index: dict[str, int] = {}
        self._matrix: np.ndarray | None = None
        self._model: str | None = None

    # -- persistence --------------------------------------------------------

    def _ensure_loaded(self):
        if self._matrix is not None:
            return
        if self.dir is None:
            self._matrix = np.zeros((0, 0), dtype=np.float32)
            return
        npy, js = self.dir / "embeddings.npy", self.dir / "index.json"
        if npy.is_file() and js.is_file():
            try:
                meta = json.loads(js.read_text(encoding="utf-8"))
                m = np.load(str(npy))
                names = meta.get("names") or []
                # Accept any 2-D matrix: the embedding dim is whatever the model
                # produced (768 for BioCLIP 2), read from the file - never
                # assumed, so a saved cache is reused instead of recomputed.
                if m.ndim == 2 and len(names) == m.shape[0]:
                    self._matrix = m.astype(np.float32)
                    self._names = list(names)
                    self._index = {n: i for i, n in enumerate(self._names)}
                    self._model = meta.get("model")
                    return
            except Exception:
                pass
        self._matrix = np.zeros((0, 0), dtype=np.float32)

    def _reset(self):
        self._names = []
        self._index = {}
        self._matrix = np.zeros((0, 0), dtype=np.float32)
        self._model = None

    def _save(self):
        if self.dir is None:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        # np.save appends '.npy' when the name lacks it, so the temp file is
        # 'embeddings.tmp' -> 'embeddings.tmp.npy' (the index.json.tmp keeps
        # its own suffix). Write both, then atomically replace.
        tmp_n = self.dir / "embeddings.tmp"
        tmp_j = self.dir / "index.json.tmp"
        np.save(str(tmp_n), self._matrix)
        with open(tmp_j, "w", encoding="utf-8") as f:
            json.dump({"model": self._model, "names": self._names}, f)
        os.replace(self.dir / "embeddings.tmp.npy", self.dir / "embeddings.npy")
        os.replace(tmp_j, self.dir / "index.json")

    # -- lookup / compute ---------------------------------------------------

    def embed(self, name: str, backbone) -> np.ndarray:
        """Embedding for one species name, computing + persisting on first use."""
        self._ensure_loaded()
        model = getattr(backbone, "model_str", None)
        if self._model != model:
            self._reset()
            self._model = model
        if name in self._index:
            return self._matrix[self._index[name]]
        vec = _encode_text_name(backbone, name)
        self._append(name, vec)
        return vec

    def _append(self, name: str, vec: np.ndarray):
        self._append_block([name], [vec])

    def _append_block(self, names: list[str], vecs: list[np.ndarray]):
        """Append a batch of (name, vec) rows with ONE matrix rebuild and ONE
        disk save for the whole block.

        The old _append() saved the entire growing .npy to disk on EVERY
        species (np.save + two os.replace per name) - a ~1500-species
        `--cache build` did 1500 full rewrites of a multi-MB file. Batching
        keeps the on-disk layout identical (same index.json / embeddings.npy
        format, still atomically replaced) and crash-resumability (at most a
        block of _APPEND_CHUNK in-progress species is lost on a crash)."""
        block = np.vstack([v.reshape(1, -1).astype(np.float32) for v in vecs])
        self._matrix = (block if self._matrix.shape[0] == 0
                        else np.vstack([self._matrix, block]))
        for n in names:
            self._names.append(n)
            self._index[n] = len(self._names) - 1
        self._save()

    def matrix_for(self, names: list[str], backbone,
                   on_progress=None) -> np.ndarray:
        """[DIM, n] column-stacked embeddings for `names` in order - identical
        to CustomLabelsClassifier._get_txt_embeddings(list(names)). Missing
        species are encoded now (on_progress(name, i, total) if given)."""
        self._ensure_loaded()
        model = getattr(backbone, "model_str", None)
        if self._model != model:
            self._reset()          # different model -> rebuild for this one
            self._model = model
        miss = [n for n in names if n not in self._index]
        if miss:
            pending_n: list[str] = []
            pending_v: list[np.ndarray] = []
            for j, n in enumerate(miss, 1):
                if on_progress:
                    on_progress(n, j, len(miss))
                pending_n.append(n)
                pending_v.append(_encode_text_name(backbone, n))
                if len(pending_n) >= _APPEND_CHUNK or j == len(miss):
                    self._append_block(pending_n, pending_v)
                    pending_n, pending_v = [], []
        cols = [self._matrix[self._index[n]] for n in names]
        return np.stack(cols, axis=1)

    def names(self) -> list[str]:
        """Every cached species name, in matrix row order (the order they were
        first encoded). Used by --cache build/clean to report + prune."""
        self._ensure_loaded()
        return list(self._names)

    def retain(self, keep: set[str]) -> int:
        """Drop every cached species not in `keep` (case-insensitive), keeping
        the surviving rows in their original order; the COARSE_LABELS coarse
        prompts are ALWAYS kept (the classifier needs them for every photo), so
        they survive even a keep-set that omits them. Rewrites both files and
        returns the number of species removed. No model needed."""
        self._ensure_loaded()
        if not self._names:
            return 0
        keep_l = {k.lower() for k in keep}
        keep_l.update(c.lower() for c in COARSE_LABELS)
        new_names = [n for n in self._names if n.lower() in keep_l]
        removed = len(self._names) - len(new_names)
        if not removed:
            return 0
        pos = {n: i for i, n in enumerate(self._names)}
        self._matrix = self._matrix[[pos[n] for n in new_names]]
        self._names = new_names
        self._index = {n: i for i, n in enumerate(new_names)}
        self._save()
        return removed


def _cache_needed_species(db: SpeciesDB, region: str, grace: int = 1
                          ) -> list[str]:
    """Every species the classifier could ever score for `region`.

    The union over ALL months of the base region plus every wider tier pool
    (subcontinent, then continent), each with the month window grace-widened -
    the same candidate sets the ladder and the low-confidence fallback use, so
    `--cache build <region>` precomputes exactly what a run over that region
    will need, and `--cache clean <region>` / `--cache update` know exactly
    which cached species belong to that region.
    """
    out: list[str] = []
    seen: set[str] = set()
    for code in db.tier_codes(region):
        for month in range(1, 13):
            for sp, _st in db.candidates(code, month, grace):
                if sp.lower() not in seen:
                    seen.add(sp.lower())
                    out.append(sp)
    return out


def _cache_union(db: SpeciesDB, regions: list[str]) -> list[str]:
    """Ordered list of every species a run over `regions` can need: the union
    of each region's _cache_needed_species plus the COARSE_LABELS coarse
    prompts (scored for every photo regardless of region)."""
    out: list[str] = []
    seen: set[str] = set()
    for reg in regions:
        for sp in _cache_needed_species(db, reg):
            if sp.lower() not in seen:
                seen.add(sp.lower())
                out.append(sp)
    for c in COARSE_LABELS:
        if c.lower() not in seen:
            seen.add(c.lower())
            out.append(c)
    return out


def run_cache(data_dir: Path, cache_dir: Path, tokens: list[str]):
    """`--cache build | clean | update [REGION...]`.

    All three work on the central per-species embedding cache and accept
    region codes from `db.regions()` (countries like DE, subcontinents like
    EU-WEST or AS-SOUTHEAST, or continents like EUROPE); no region = every
    loaded region. COARSE_LABELS are never removed.

      build   precompute embeddings for the region(s)' species (base + wider
              pools), so a later run over that region encodes nothing on the
              fly. Loads the BioCLIP 2 backbone; skips already-cached species.
      clean   GET RID of data. With regions: remove exactly that region's
              species (base + its wider pools) from the cache and keep every
              other species - shared species it also uses are dropped too
              (they are part of its cached data) and re-encoded on demand if
              another region needs them. No region: drop the stale species no
              loaded table can use any more (e.g. after an eBird refresh). No
              model needed.
      update  sync the cache with the current eBird tables: drop species no
              longer in any loaded table AND encode species the region(s) now
              need that aren't cached yet (incremental - only the delta). The
              "is my cache still current?" command. No-arg = whole cache.
    """
    cmd = tokens[0].lower() if tokens else ""
    if cmd not in ("build", "clean", "update"):
        given = tokens[0] if tokens else ""
        raise ValueError(
            f"unknown --cache subcommand {given!r} "
            "(expected: --cache build [REGION...]  |  --cache clean [REGION...]  "
            "|  --cache update [REGION...])")
    requested = [t.upper() for t in tokens[1:]]

    db = SpeciesDB(data_dir / "regions", data_dir / "regions_generated")
    db.load()
    available = set(db.regions())
    if requested:
        bad = [r for r in requested if r not in available]
        if bad:
            raise ValueError(
                f"unknown region code(s): {', '.join(bad)} "
                f"(available: {', '.join(sorted(available))})")
        regions = requested
    else:
        regions = sorted(available)     # all loaded regions

    # what each requested region needs, and the union over EVERY loaded region
    # (the "any current table can use this species" reference for pruning)
    need_of = {reg: set(_cache_needed_species(db, reg)) for reg in regions}
    every_need = set(COARSE_LABELS)
    for reg in sorted(available):
        every_need |= set(_cache_needed_species(db, reg))
    every_l = {n.lower() for n in every_need}

    cache = SpeciesEmbeddingCache(cache_dir)

    # A terminal shows the encoding counter in place (\r, same line); a piped
    # stdout (the viewer streams output line-by-line) gets a newline-terminated
    # line per species instead, so --cache build progress arrives live.
    in_place = sys.stdout.isatty()

    def _prog(name: str, i: int, total: int):
        if in_place:
            sys.stdout.write(f"\r  encoding {i:>3}/{total:<3}  {name[:52]:<52}")
            sys.stdout.flush()
        else:
            print(f"  encoding {i:>3}/{total:<3}  {name[:52]:<52}", flush=True)

    if cmd == "build":
        needed = _cache_union(db, regions)
        backbone = _load_backbone()
        t0 = time.time()
        print(f"birdid: --cache build {', '.join(regions)} "
              f"({len(needed)} species needed, "
              f"{len(cache.names())} already cached)")
        cache.matrix_for(needed, backbone, on_progress=_prog)
        if in_place:
            sys.stdout.write("\n")
            sys.stdout.flush()
        print(f"birdid: cache ready at {cache.dir} "
              f"({len(cache.names())} species, {time.time() - t0:.0f}s)")

    elif cmd == "clean":
        if not requested:
            # no-arg clean: drop the stale species NO loaded table can use
            # (species from tables that have since been refreshed / removed)
            before = len(cache.names())
            keep = {n for n in cache.names() if n.lower() in every_l}
            removed = cache.retain(keep)
            print(f"birdid: --cache clean (all loaded regions): kept "
                  f"{before - removed}/{before} species "
                  f"({removed} stale removed)")
        else:
            # region clean: get rid of THAT region's cached data - drop the
            # union of its needed species (base + its wider pools), keep every
            # other species. Shared species that the region also needs are
            # dropped too (they are part of its cached data) and simply
            # re-encoded if another region needs them again.
            requested_need = set()
            for reg in regions:
                requested_need |= need_of[reg]
            drop_l = {d.lower() for d in requested_need}
            before = len(cache.names())
            keep = {n for n in cache.names() if n.lower() not in drop_l}
            removed = cache.retain(keep)
            print(f"birdid: --cache clean {', '.join(regions)}: removed "
                  f"{removed} species belonging to that region, kept everything "
                  f"else ({before - removed} species remain)")
            if not removed:
                print("        (none of that region's species were cached)")

    else:                               # update
        # 1) drop species no loaded table can use any more (stale after a
        #    refresh) - no model needed
        before = len(cache.names())
        keep = {n for n in cache.names() if n.lower() in every_l}
        removed = cache.retain(keep)
        # 2) encode the species the requested region(s) now need that aren't
        #    cached yet - incremental, only the delta
        needed = _cache_union(db, regions)
        cached_l = {n.lower() for n in cache.names()}
        miss = [n for n in needed if n.lower() not in cached_l]
        t0 = time.time()
        if miss:
            backbone = _load_backbone()
            print(f"birdid: --cache update: {removed} stale dropped, encoding "
                  f"{len(miss)} newly-needed species...")
            cache.matrix_for(miss, backbone, on_progress=_prog)
            sys.stdout.write("\n")
            sys.stdout.flush()
        if removed or miss:
            print(f"birdid: cache updated at {cache.dir}: dropped {removed} "
                  f"stale, added {len(miss)} -> {len(cache.names())} species "
                  f"({time.time() - t0:.0f}s)")
        else:
            print(f"birdid: --cache update: cache is up to date "
                  f"({len(cache.names())} species, no changes)")


def _hub_cache_root() -> Path:
    """The huggingface_hub cache root (honors HF_HOME / HF_HUB_CACHE), used by
    --status to probe which model files are already downloaded WITHOUT ever
    hitting the network (a management status must never trigger a download)."""
    env = os.environ.get("HF_HUB_CACHE")
    if env:
        return Path(env)
    home = os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
    return Path(home) / "hub"


def _hub_cached_file(repo_id: str, filename: str) -> bool:
    """True when `repo_id`'s `filename` is already in the local HF cache
    (pure path-probe under `models--<org>--<name>/snapshots/*/`; offline-safe)."""
    repo_dir = _hub_cache_root() / ("models--" + repo_id.replace("/", "--"))
    snapshots = repo_dir / "snapshots"
    if not snapshots.is_dir():
        return False
    try:
        return any((snap / filename).is_file() for snap in snapshots.iterdir())
    except OSError:
        return False


def _onnxruntime_importable() -> bool:
    """True when the `onnxruntime` package is importable by THIS interpreter —
    the very same one that will run the ONNX detector (probe via
    `importlib.util.find_spec`, the same light pattern as the pybioclip check;
    no module is loaded, so this is safe in --status)."""
    import importlib.util
    try:
        return importlib.util.find_spec("onnxruntime") is not None
    except Exception:
        return False


# Native (ctypes) ONNX Runtime: the standalone libonnxruntime.so from the pinned
# ONNX Runtime release, driven directly via ctypes (pipeline/onnx_native.py) —
# NO Python-version coupling, so the automated detector works even on CPythons
# where onnxruntime publishes no wheel (e.g. Python 3.15 on Fedora 45: upstream
# has neither a cp315 wheel nor an sdist, so pip can never succeed there). The
# tarball is unpacked to ~/.cache/birdid/onnx/<version>/ and `pip install
# onnxruntime` remains the fallback on platforms without a native tarball.
_NATIVE_ORT_VERSION = "1.32.0"
_NATIVE_ORT_URL = ("https://github.com/microsoft/onnxruntime/releases/"
                   f"download/v{_NATIVE_ORT_VERSION}/onnxruntime-linux-")
# machine() -> (tarball arch tag, member path of the .so inside the tarball)
_NATIVE_ORT_PLATFORMS = {
    "x86_64": ("x64", "lib/libonnxruntime.so"),
    "aarch64": ("aarch64", "lib/libonnxruntime.so"),
}


def _native_onnx_dir() -> Path:
    """Per-user native ONNX Runtime cache dir (~/.cache/birdid/onnx/<ver>)."""
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "birdid" / "onnx" / _NATIVE_ORT_VERSION


def _native_onnx_lib() -> Path | None:
    """Path of the downloaded native libonnxruntime.so, or None when absent."""
    lib = _native_onnx_dir() / "libonnxruntime.so"
    return lib if lib.is_file() else None


def _onnx_runtime_ready() -> bool:
    """True when an ONNX Runtime usable by THIS interpreter is present: either
    the `onnxruntime` pip package imports, or the pinned native
    libonnxruntime.so is cached (ctypes-driven; works on ANY CPython). Pure
    importlib/file probes — safe in --status, never raises."""
    return _onnxruntime_importable() or _native_onnx_lib() is not None


def _onnx_detector_ready() -> bool:
    """True when automated multi-bird box DETECTION is available: the ONNX
    detector model file is downloaded AND an ONNX Runtime usable by this
    interpreter is present — the `onnxruntime` pip package OR the cached native
    libonnxruntime.so. A downloaded model without a runtime does NOT count:
    without it there is no automated box source, and --multi falls back to
    identifying only the user-drawn boxes (flagged photos with neither are
    skipped)."""
    return (_hub_cached_file(
        "onnx-community/rtdetr_r18vd", "onnx/model_int8.onnx")
        and _onnx_runtime_ready())


def run_status(data_dir: Path, cache_dir: Path, checklists_dir: Path):
    """`--status`: a machine-readable JSON snapshot of the install + data state.

    The viewer's management panel and feature gating consume this — it is the
    single authoritative "what is installed / downloaded" source. Prints ONE
    JSON document to stdout and NOTHING else, so a caller can parse the entire
    stdout as the object. Everything here is local (no network, no model load):
    region tables, the species-embedding cache index, the API key file and the
    HF-cache model probes. `backends.bio_clip` is the "the AI backends are
    ready to classify" signal the viewer uses to gate the multi-bird UI, and
    `backends.onnx_detector` is the "automated multi-bird box detection is
    available" signal — TRUE only when the ONNX model file is downloaded AND a
    usable ONNX Runtime is present (the `onnxruntime` pip package OR the native
    libonnxruntime.so cached by --download-detector; `backends.onnx_native_lib`
    reports which). It does NOT gate the --multi run option (that
    works without it, on user-drawn boxes); it only says whether --multi can
    AUTO-detect bird boxes."""
    import importlib.util
    import json as _json
    from ebird_data import POOLS, get_api_key, load_countries

    db = SpeciesDB(data_dir / "regions", data_dir / "regions_generated")
    db.load()
    # Only real installed tables: explicit <CODE>.csv files (downloaded
    # countries/pools + curated seeds) and countries split into subnational
    # tables. Derived dir-union scaffolds (EU-WEST / EUROPE created purely by
    # a downloaded DE.csv's tree layout) are queryable fallbacks but not
    # installed tables, so they must not appear here or the viewer's
    # 'update all' would re-download a whole subcontinent/continent for them.
    by_src: dict[str, list[str]] = {"curated": [], "generated": []}
    for reg in db.installed_tables():
        by_src.setdefault(db.source(reg), []).append(reg)
    curated = sorted(by_src["curated"])
    generated = sorted(by_src["generated"])

    try:
        cache_species = len(SpeciesEmbeddingCache(cache_dir).names())
    except Exception:
        cache_species = 0

    key = get_api_key()
    countries = load_countries(data_dir)

    try:
        pybioclip = importlib.util.find_spec("bioclip") is not None
    except Exception:
        pybioclip = False
    bio_clip = _hub_cached_file(
        "imageomics/bioclip-2", "open_clip_model.safetensors")
    onnx_encoder = _hub_cached_file(
        "fushanbobfan/bioclip2-vitl14-image-onnx",
        "bioclip2_vitl14_image_int8.onnx") or _DEFAULT_ONNX_ENCODER.is_file()
    onnx_detector = _onnx_detector_ready()
    onnx_native_lib = _native_onnx_lib() is not None
    tol = (_hub_cache_root() / "datasets--imageomics--TreeOfLife-200M").is_dir()

    doc = {
        "version": PIPELINE_VERSION,
        "commit": _git_commit_short(),
        "data_dir": str(data_dir),
        "cache_dir": str(cache_dir),
        "checklists_dir": str(checklists_dir),
        "default_region": DEFAULT_REGION,
        "api_key": {
            "configured": bool(key),
            "tail": key[-4:] if key else None,
        },
        "regions": {
            "curated": curated,
            "generated": generated,
        },
        "cache": {
            "path": str(cache_dir),
            "species": cache_species,
        },
        "backends": {
            "pybioclip": pybioclip,
            "bio_clip": bio_clip,
            "onnx_encoder": onnx_encoder,
            "onnx_detector": onnx_detector,
            "onnx_native_lib": onnx_native_lib,
            "tol": tol,
        },
        "countries": sorted(
            ({"code": c, "name": n} for c, n in countries.items()),
            key=lambda x: x["name"].lower()),
        "pools": sorted(
            ({"code": c, "name": info["name"]} for c, info in POOLS.items()),
            key=lambda x: x["code"]),
    }
    print(_json.dumps(doc))


def _build_ladder(db: SpeciesDB, region: str, month: int, grace: int,
                  checklist: list[tuple[str, str]],
                  central_list: list[tuple[str, str]]
                  ) -> list[tuple[str, list[tuple[str, str]]]]:
    """Staged candidate ladder for one capture.

    The base region is ALWAYS scored with the month window already widened to
    [month-grace, month+grace] (strict ∪ ±grace): a species photographed at a
    season boundary (e.g. Asian Openbill in early January, whose month_mask
    starts in February) only appears once the window is widened - so stopping
    on a strict-only softmax can mis-ID a confident-looking wrong species
    (White-shouldered Starling 76% instead of Asian Openbill 95%). The
    --expand-threshold therefore does NOT gate the month grace, only widening
    to wider REGION tiers - and each wider tier is likewise grace-widened, for
    the same season-boundary reason.

    Order: (base ±grace) -> (tier1 ±grace) -> (tier2 ±grace) -> ... with
    every stage = checklist + central + that level's grace-widened region
    candidates, deduped. The classifier scores the small base set first and
    only walks up the region tree while the top score stays below
    --expand-threshold.
    """
    g = max(0, int(grace))
    ladder: list[tuple[str, list[tuple[str, str]]]] = []
    for code in db.tier_codes(region):
        level = db.candidates(code, month, g)
        seen = set()
        stage: list[tuple[str, str]] = []
        for grp in (checklist, central_list, level):
            for s, st in grp:
                if s.lower() not in seen:
                    seen.add(s.lower())
                    stage.append((s, st))
        label = code if not g else f"{code} ±{g}mo"
        ladder.append((label, stage))
    return ladder


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two embedding vectors (features are already
    L2-normalized by BioCLIP, so this is their dot product; the norm handles
    the general case). Used as the same-bird gate inside a burst."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# ONNX BioCLIP 2 image encoder (the fushanbobfan ViT-L/14 int8 export; MIT,
# same base model as imageomics/bioclip-2, fp32 export verified to match
# PyTorch to 8.2e-06). Downloaded by `--download-backends` / `--initialize`
# into the huggingface cache like the BioCLIP weights; resolve the local path
# with _encoder_onnx_path(). Override with $BIRDID_ONNX_IMAGE_ENCODER.
_ENCODER_REPO = "fushanbobfan/bioclip2-vitl14-image-onnx"
_ENCODER_FILE = "bioclip2_vitl14_image_int8.onnx"
_DEFAULT_ONNX_ENCODER = Path.home() / ".cache" / "birdid" / "onnx" / \
    "bioclip2_vitl14_image_int8.onnx"


def run_download_encoder() -> Path:
    """Download the optional int8 ONNX BioCLIP 2 image encoder into the
    huggingface cache (needs network once, like --initialize). Returns the
    local path. This is the same BioCLIP 2 weights in ONNX form (MIT), so it
    rides along with `--download-backends` rather than being a separate
    model download."""
    import huggingface_hub
    # a stale HF_HUB_OFFLINE=1 must not block a deliberate download
    had_offline = os.environ.pop("HF_HUB_OFFLINE", None)
    try:
        try:
            path = huggingface_hub.hf_hub_download(
                repo_id=_ENCODER_REPO, filename=_ENCODER_FILE)
        except Exception as e:
            raise RuntimeError(
                f"ONNX image encoder download failed: {e} (needs network, "
                f"once)") from e
    finally:
        if had_offline is not None:
            os.environ["HF_HUB_OFFLINE"] = had_offline
    print(f"birdid: ONNX image encoder downloaded -> {path}")
    print("  (BioCLIP 2 ViT-L/14 image tower, int8, MIT; ~0.99 cosine to the")
    print("   PyTorch encoder - the fast CPU path, OPT-IN: on the CPU it is")
    print("   used only with 'birdid --onnx-encoder' (or by setting")
    print("   $BIRDID_ONNX_IMAGE_ENCODER); torch stays the default. The NPU")
    print("   path always uses it.")
    print("  To use it on the CPU: pip install onnxruntime, then run with --onnx-encoder")
    return Path(path)


def _encoder_onnx_path() -> Path | None:
    """Local path of the ONNX image encoder, or None when unavailable.
    $BIRDID_ONNX_IMAGE_ENCODER wins if set; otherwise the cached copy of the
    default repo file; otherwise a file manually placed at the legacy default
    location. None when the file is absent (not yet downloaded, or offline
    with no cache)."""
    env = os.environ.get("BIRDID_ONNX_IMAGE_ENCODER")
    if env:
        p = Path(env).expanduser()
        return p if p.is_file() else None
    try:
        import huggingface_hub
        return Path(huggingface_hub.hf_hub_download(
            repo_id=_ENCODER_REPO, filename=_ENCODER_FILE))
    except Exception:
        pass
    legacy = _DEFAULT_ONNX_ENCODER
    return legacy if legacy.is_file() else None


class NpuImageEncoder:
    """BioCLIP 2 image encoder via ONNX Runtime.

    On the NPU (``providers=["VitisAIExecutionProvider", "CPUExecutionProvider"]``)
    only the ViT forward moves to the NPU. The same class with
    ``providers=["CPUExecutionProvider"]`` is the fast CPU path (int8
    MatMulInteger kernels; measured ~3x faster per encode than the
    torch.compile CPU encoder, ~2x end-to-end).

    Preprocessing is pybioclip's OWN transform (the shared backbone's
    ``.preprocess`` — ToTensor, Resize 224, the ImageNet mean/std) so the
    embedding lives in the same space as the on-disk per-species text-embedding
    cache and rankings stay consistent with the CPU path. The output is
    L2-normalized float32, exactly like
    ``create_image_features_for_image(..., normalize=True)``.

    The int8 quantized export (cosine ~0.99 vs the fp32 torch encoder) is what
    the VitisAI EP runs best, so NPU results are near-identical to CPU, not
    bit-identical.

    Input contract of the export: (N,3,224,224) float32 -> (N,768) embedding.
    """

    def __init__(self, onnx_path: Path, backbone,
                 providers: list[str] | None = None):
        import onnxruntime  # type: ignore
        if providers is None:
            providers = ["VitisAIExecutionProvider", "CPUExecutionProvider"]
        self._session = onnxruntime.InferenceSession(str(onnx_path),
                                                     providers=providers)
        self._in_name = self._session.get_inputs()[0].name
        self._backbone = backbone   # provides .preprocess (pybioclip transform)

    def encode_image(self, image: str | Path) -> np.ndarray:
        """One L2-normalized image embedding (float32 [DIM]) on the NPU."""
        import PIL.Image
        img = PIL.Image.open(image).convert("RGB")
        # pybioclip's exact transform -> [1,3,224,224] float32 on CPU.
        inp = self._backbone.preprocess(img).unsqueeze(0).cpu().numpy()
        out = self._session.run(None, {self._in_name: inp})[0]
        feat = np.asarray(out).reshape(-1).astype(np.float32)
        n = float(np.linalg.norm(feat))
        return feat / n if n > 0.0 else feat


_RANK_NAMES = ("genus", "family", "order", "class", "phylum", "kingdom")


def _pick_group_filter(tol, prefilter, ranks):
    """Select the ToL filter for a group-partial pin (see
    BioclipClassifier.classify_partial_prefilter).

    The pinned VALUE is the group's identity, and the ToL taxonomy's rank
    placement of that name can differ from the rank the viewer stored in the
    sidecar ladder: the viewer writes a snake pin as order=Squamata, but ToL
    lists Squamata as a CLASS with thousands of species and carries just ONE
    spurious species under an ORDER also named Squamata. A filter built on the
    ladder's rank alone therefore collapses the prediction onto that degenerate
    one-species subset - every photo in the partial run comes back as the same
    species at ~100%. So each pinned value is looked up at EVERY ToL rank and
    the LARGEST matching subset is used: the most inclusive valid reading of
    the name (a genuine deep pin like a genus still wins, because its value is
    a valid label only at that rank).

    Returns (mask, used_rank, used_value) for the deepest pinned value that
    matches any ToL rank, or (None, None, None) when no pinned value is a valid
    ToL label (the caller then falls back to the whole tree). `ranks` maps the
    rank names above to the caller's pybioclip Rank enum values."""
    for rank_name in _RANK_NAMES:
        value = (prefilter or {}).get(rank_name)
        if not value:
            continue
        best = None
        best_rank = None
        best_size = 0
        for up_rank in _RANK_NAMES:
            try:
                candidate = tol.create_taxa_filter(ranks[up_rank], [value])
            except ValueError:
                # this rank has no such label - try the next rank up
                continue
            size = int(candidate.sum()) if hasattr(candidate, "sum") \
                else sum(1 for b in candidate if b)
            if size and size > best_size:
                best, best_rank, best_size = candidate, up_rank, size
        if best is not None:
            return best, best_rank, value
    return None, None, None


class BioclipClassifier(Classifier):
    """BioCLIP 2 (pybioclip) - text-conditioned species classifier. The image
    encoder runs on the CPU by default, or on the AMD NPU via ONNX/VitisAI
    when --device auto detects one (see detect_device); the text side is
    always the shared on-disk species-embedding cache.

    Two-stage design (matches the project goal for birds + macro subjects):
      stage 1 (coarse, cheap): softmax over broad categories (bird / reptile /
        insect / ...) - decides whether the subject is a bird.
      stage 2 (fine):
        - bird   -> the staged candidate ladder (region/month/checklist priors)
                    -> ranked percentages.
        - non-bird -> by default the bird pre-filter records the coarse
                    category (status 'non-bird') and SKIPS the fine stage, so
                    non-bird shots cost almost nothing. With --analyze-all the
                    subject is fully analysed via TreeOfLifeClassifier at
                    SPECIES rank (whole tree of life, ~1.6M species).

    Performance: one shared compiled backbone for the whole run, and every
    species' text embedding comes from an on-disk cache (bit-identical to the
    80-ImageNet-template mean), so a photo's fine-stage cost is a single image
    encode + softmax regardless of candidate-list size - no repeated model
    loads, no repeated per-species text encodes.

    Requires:  pip install pybioclip   (pulls torch + torchvision; the
    BioCLIP 2 weights and TreeOfLife datafiles download on first use).
    """

    name = "bioclip"

    def __init__(self, args):
        super().__init__(args)
        try:
            import bioclip  # noqa: F401  (distribution: pybioclip, module: bioclip)
        except ImportError as e:
            raise RuntimeError(
                "pybioclip is not installed - run once:\n"
                "  pip install pybioclip\n"
                "(this pulls in torch + torchvision; model weights download "
                "on first use)") from e
        self._coarse = None
        self._cache = SpeciesEmbeddingCache(Path(args.cache_dir))
        self._tol = None
        self._Rank = None
        # Compute device: NPU when requested/present+usable, else CPU. Stored
        # so main() can print the one-line verdict. The ONNX encoder is built
        # lazily (only when device == 'npu' AND the .onnx exists); a stock
        # install has neither, so _encode_image stays on the CPU path.
        self.device, self.device_note = detect_device(getattr(args, "device", "auto"))
        self._npu_enc = None
        self._npu_tried = False
        self._onnx_cpu = None
        self._onnx_cpu_tried = False

    def _load_coarse(self):
        if self._coarse is None:
            self._coarse = _load_backbone()
        return self._coarse

    def _npu_encoder(self):
        """Lazily build the ONNX image encoder (NPU) when it is usable. Returns
        None when the device isn't the NPU, the .onnx is missing, or the EP
        fails - in every case the caller falls back to the CPU encoder, so a
        misconfigured NPU never breaks a run."""
        if self.device != "npu" or self._npu_tried:
            return self._npu_enc
        self._npu_tried = True
        onnx_path = _encoder_onnx_path()
        if onnx_path is None:
            self._report("device", f"NPU selected but image encoder "
                                   f"{_ENCODER_FILE} not found - using the "
                                   "CPU encoder (download it with the "
                                   "README's 'birdid --download-backends' "
                                   "or set $BIRDID_ONNX_IMAGE_ENCODER)")
            return None
        try:
            self._npu_enc = NpuImageEncoder(onnx_path, self._load_coarse())
            self._report("device", f"NPU image encoder active "
                                   f"({onnx_path.name})")
        except Exception as e:      # noqa: BLE001 - EP failures must degrade
            self._report("device", f"NPU image encoder failed ({e}) - using "
                                   "the CPU encoder")
            self._npu_enc = None
        return self._npu_enc

    def _onnx_encoder_opted_in(self) -> bool:
        """The int8 ONNX CPU encoder is strictly opt-in: torch stays the
        default so onnxruntime can be installed for the dedicated ONNX
        multi-bird detector without silently re-flipping the encoder to int8.
        Opt in with --onnx-encoder or by setting $BIRDID_ONNX_IMAGE_ENCODER;
        --no-onnx-encoder still forces torch."""
        return bool(getattr(self.args, "onnx_encoder", False) or
                    os.environ.get("BIRDID_ONNX_IMAGE_ENCODER"))

    def _cpu_onnx_encoder(self):
        """Lazily build the int8 ONNX image encoder on the CPU when usable.
        Returns None when the user hasn't opted in (torch is the default),
        when --no-onnx-encoder is set, when onnxruntime / the .onnx is
        missing, or when the session fails - in every case the caller falls
        back to the pybioclip CPU encoder, so the fast path never breaks a
        run."""
        if self._onnx_cpu_tried:
            return self._onnx_cpu
        self._onnx_cpu_tried = True
        if getattr(self.args, "no_onnx_encoder", False):
            self._report("device", "ONNX CPU image encoder disabled "
                                   "(--no-onnx-encoder) - using pybioclip")
            return None
        if not self._onnx_encoder_opted_in():
            # torch is the default even when onnxruntime is installed (it may
            # be present only for the dedicated ONNX multi-bird detector).
            return None
        onnx_path = _encoder_onnx_path()
        if onnx_path is None:
            self._report("device", "int8 ONNX CPU encoder requested "
                                   "(--onnx-encoder) but model not found "
                                   "(run 'birdid --download-backends') - "
                                   "using pybioclip")
            return None
        try:
            import onnxruntime  # noqa: F401  (clearer message than a bare failure)
        except ImportError:
            self._report("device", "int8 ONNX CPU encoder requested "
                                   "(--onnx-encoder) but onnxruntime is not "
                                   "installed ('pip install onnxruntime') - "
                                   "using pybioclip")
            return None
        try:
            self._onnx_cpu = NpuImageEncoder(
                onnx_path, self._load_coarse(),
                providers=["CPUExecutionProvider"])
            self._report("device", f"ONNX CPU image encoder active "
                                   f"({onnx_path.name})")
        except Exception as e:      # noqa: BLE001 - fast path must degrade
            self._report("device", f"ONNX CPU image encoder failed ({e}) - "
                                   "using the pybioclip CPU encoder")
            self._onnx_cpu = None
        return self._onnx_cpu

    def _encode_image(self, image: str) -> np.ndarray:
        """One normalized image embedding (float32 [DIM]) - the image side
        of the softmax, encoded exactly once per photo.

        Uses the ONNX NPU encoder when the device resolved to the NPU and the
        encoder is usable; else the int8 ONNX encoder on the CPU when it is
        available (onnxruntime + model file); else the pybioclip CPU encoder
        (identical semantics, near-identical results)."""
        enc = self._npu_encoder()
        if enc is not None:
            return enc.encode_image(image)
        enc = self._cpu_onnx_encoder()
        if enc is not None:
            return enc.encode_image(image)
        feat = self._load_coarse().create_image_features_for_image(
            image, normalize=True)
        return feat.cpu().numpy().astype(np.float32)

    def _probs_for(self, img_feat: np.ndarray, names: list[str],
                   on_progress=None) -> np.ndarray:
        """Full softmax probability vector over `names` (float32 [len(names)]),
        bit-identical to CustomLabelsClassifier.create_probabilities: the
        text matrix comes from the shared cache and the logit scale is applied
        to the image features BEFORE the matmul, exactly as pybioclip does.
        Shared by _score_names (top-k) and classify_burst (full distribution
        for cross-frame averaging)."""
        import torch
        backbone = self._load_coarse()
        txt = self._cache.matrix_for(names, backbone, on_progress=on_progress)
        img_t = torch.from_numpy(img_feat[None, :]).to(backbone.device)
        txt_t = torch.from_numpy(txt).to(backbone.device)
        with torch.no_grad():
            logits = (backbone.model.logit_scale.exp() * img_t) @ txt_t
            return torch.softmax(logits, dim=1)[0].cpu().numpy().astype(np.float32)

    def _score_names(self, img_feat: np.ndarray, names: list[str], k: int,
                     on_progress=None) -> list[tuple[str, float]]:
        """softmax(scale * img_feat @ txt_embeddings) over `names`, top-k."""
        probs = self._probs_for(img_feat, names, on_progress=on_progress)
        kk = min(k, probs.size)
        order = np.argsort(probs)[::-1][:kk]
        return [(names[int(i)], float(probs[i])) for i in order]

    def _embed_progress(self, name: str, i: int, total: int):
        # routed to the per-step bar (not a log line per species - that got
        # noisy for a ~1500-species first build)
        self._report_bar("cache", i, total,
                         f"encoding species embedding: {name} "
                         f"(one-time, cached on disk afterwards)")

    def _load_tol(self):
        if self._tol is None:
            from bioclip.predict import TreeOfLifeClassifier
            from bioclip import Rank
            self._Rank = Rank
            self._tol = TreeOfLifeClassifier()
        return self._tol

    def _classify_tol(self, image: str, tax) -> dict:
        """Whole-tree-of-life species ID (no regional prefilter) - shared by
        --analyze-all non-bird subjects and no-data regions. The full tree is
        one heavy model: the first call pays a ~2-4 min load, then every photo
        is species-ID'd over the whole tree (no regional shortlist), which is
        slower per photo and lands lower-confidence than a regional ladder
        (more lookalikes)."""
        tol = self._load_tol()
        rows = tol.predict(image, rank=self._Rank.SPECIES, k=3)
        if isinstance(rows, list):
            row = rows[0] if rows else {}
        else:
            row = rows
        # row keys: file_name, kingdom..genus, species (sci), common_name, score.
        # pybioclip's `species` is the exact binomial scientific name (e.g.
        # "Felis catus"); `common_name` is its vernacular (often empty, and
        # occasionally non-English). Resolve against the eBird bird taxonomy
        # first - trying both the bioclip common name AND the bioclip
        # scientific name, since either may be the key eBird uses:
        #   - a BIRD (e.g. a no-data-region fallback) gets its common name AND
        #     scientific name from eBird, exactly as the ladder path does;
        #   - anything not in eBird (a non-bird) keeps the exact scientific
        #     name as the primary label, so the viewer's confirm lookup
        #     resolves it there and supplies the common name from the
        #     taxonomy store.
        sci = str(row.get("species") or "").strip()
        common = str(row.get("common_name") or "").strip()
        p = float(row.get("score", 0.0))
        bird_common, bird_sci = normalize_species(common, tax)
        if not bird_sci and sci:
            bird_common, bird_sci = normalize_species(sci, tax)
        if bird_sci:
            common, sci = bird_common, bird_sci
        elif sci:
            common = sci
        else:
            common = common or "unknown"
        return {
            "species": common,
            "scientific": sci,
            "confidence": round(p, 4),
            "alternatives": [],
            "reasoning": f"BioCLIP-2: whole tree of life -> {common}"
                         f"{f' ({sci})' if sci and sci != common else ''}"
                         f" {p*100:.0f}%",
        }

    def classify_no_prefilter(self, image, tax, region: str) -> dict:
        """Identify a photo whose resolved region has no downloaded eBird data,
        by falling back to the whole tree of life (no regional prefilter)."""
        self._report("classify", f"no eBird data for '{region}': searching "
                                 "whole tree of life (no prefilter)")
        result = self._classify_tol(str(image), tax)
        result["reasoning"] = (f"BioCLIP-2: no eBird data for region "
                               f"'{region}'; whole tree of life (no "
                               f"prefilter) -> {result['species']} "
                               f"{result['confidence']*100:.0f}%")
        # REGION GUARD: the whole-tree search has no regional filter, so the
        # result is not region-verified - never a confident primary.
        result["status"] = "low-confidence"
        return result

    def classify_partial_prefilter(self, image, tax, prefilter: dict) -> dict:
        """Re-identify a GROUP-partial capture: the viewer pinned the subject's
        group (mammal / insect / plant / an "other" rank like the order
        Squamata or the class Chondrichthyes) but not the species, so birdid
        scores the photo against ONLY that group's species instead of the whole
        tree. `prefilter` is the full dwc:Taxon ladder
        (``{'genus':..., 'family':..., 'order':..., 'class':...,
        'phylum':..., 'kingdom':...}``, missing ranks empty) from the sidecar.

        ``_pick_group_filter`` selects the filter: each pinned value is looked
        up at EVERY ToL rank (not just the rank the viewer wrote it under) and
        the LARGEST matching subset wins, so a pin whose name ToL places at a
        higher rank than the ladder does still restricts correctly — e.g. the
        viewer writes a snake as order=Squamata, but ToL lists Squamata as a
        CLASS (with thousands of species) and carries only one spurious species
        as an order; a rank-only lookup would collapse every photo in the run
        onto that one species at ~100%. A ladder value that matches no ToL rank
        (e.g. the COL class 'Reptilia') widens up the ladder (genus -> family
        -> order -> class -> phylum -> kingdom). The filtered embedding subset
        MUST be reset afterwards: pybioclip caches it on the classifier object,
        so without the reset the very next whole-tree predict would silently be
        restricted to this group too."""
        tol = self._load_tol()
        ranks = {name: getattr(self._Rank, name.upper()) for name in _RANK_NAMES}
        mask, used_rank, used_value = _pick_group_filter(tol, prefilter, ranks)
        if mask is None:
            self._report("classify", "no ToL label matches the partial "
                                     "group - falling back to the whole tree")
            return self._classify_tol(str(image), tax)
        used = (used_rank, used_value)
        try:
            tol.apply_filter(mask)
            self._report("classify", f"group-partial prefilter "
                                     f"{used[0]} '{used[1]}'")
            result = self._classify_tol(str(image), tax)
            result["reasoning"] = (f"BioCLIP-2: partial group prefilter "
                                   f"({used[0]} '{used[1]}') -> "
                                   f"{result['species']} "
                                   f"{result['confidence']*100:.0f}%")
            return result
        finally:
            # pybioclip caches the filtered subset on the classifier - reset so
            # later whole-tree predicts (no-data, --analyze-all, the next
            # partial with a different group) use the full tree again.
            tol._subset_txt_embeddings = None
            tol._subset_txt_names = None

    def warm(self):
        """Load the heavy BioCLIP 2 weights + precompute the coarse-stage
        embeddings up front (not lazily on the first photo), reporting progress
        + elapsed so the first-run build reads as 'working', not 'crashed'."""
        t0 = time.time()
        self._report("classify", "loading BioCLIP 2 model (first load ~2-4 min, "
                                 "subsequent runs fast)...")
        backbone = self._load_coarse()
        self._report("classify", "warming species-embedding cache "
                                 "(one-time per species)...")
        self._cache.matrix_for(COARSE_LABELS, backbone,
                               on_progress=self._embed_progress)
        self._report("classify", f"BioCLIP 2 model + cache ready in "
                                 f"{time.time() - t0:.0f}s")

    def classify(self, image, ladder, tax, region, month, dt, force_bird=False,
                 detector_crop=True):
        image = str(image)

        # --- stage 1: coarse category (one shared image encode) ---
        self._report("classify", f"encoding {Path(image).name} (coarse pass)")
        img_feat = self._encode_image(image)

        # The viewer flagged this capture as a bird (bird:asBird=true): a
        # RE-RUNNABLE REQUEST that overrides the coarse bird/non-bird gate, so a
        # photo the pre-filter once excluded as 'non-bird' still gets the full
        # bird ladder on the next run. The coarse stage is skipped — its whole
        # job is the gate we are told to ignore — while the shared image encode
        # above is still reused by the ladder.
        if force_bird:
            self._report("classify", f"bird:asBird - user flagged "
                                     f"{Path(image).name} as a bird; forcing "
                                     f"the bird ladder")
            return self._classify_bird_crop(img_feat, image, ladder, region,
                                            month, detector_crop)

        coarse = self._score_names(img_feat, COARSE_LABELS, 1)
        cat_raw, coarse_conf = coarse[0]
        cat = str(cat_raw).replace("a photo of a ", "").replace("a photo of ", "")
        self._report("classify", f"subject category '{cat}' ({coarse_conf*100:.0f}%)")

        # --- stage 2: fine species ---
        if cat == "bird":
            return self._classify_bird_crop(img_feat, image, ladder, region,
                                            month, detector_crop)

        # non-bird subject (landscape / person / macro ...). The bird pre-filter
        # records the coarse category cheaply and skips the full analysis, so a
        # big collection of non-bird shots is handled without the expensive
        # tree-of-life search. --analyze-all disables this and analyses the
        # subject fully (whole tree of life) as before.
        if not getattr(self.args, "analyze_all", False):
            return {
                "species": cat if cat else "unknown",
                "scientific": "",
                "confidence": round(coarse_conf, 4),
                "alternatives": [],
                "status": "non-bird",
                "reasoning": (f"BioCLIP-2: subject category '{cat}' (non-bird); "
                              f"skipped by the bird pre-filter - rerun with "
                              f"--analyze-all to identify it"),
            }

        self._report("classify", "non-bird subject + --analyze-all: searching "
                                "whole tree of life")
        result = self._classify_tol(str(image), tax)
        result["reasoning"] = (f"BioCLIP-2: subject category '{cat}' (non-bird); "
                               f"TreeOfLife species -> {result['species']} "
                               f"{result['confidence']*100:.0f}%")
        # REGION GUARD (non-bird): a whole-tree-of-life result is NOT
        # region-verified - the tree is searched globally with no regional
        # filter, so e.g. a Thai rat snake can come back as an African or
        # American species ('Oxybelis fulgidus' done 0.51). Never a confident
        # primary: mark it low-confidence for review.
        result["status"] = "low-confidence"
        return result

    def _classify_bird_crop(self, img_feat, image, ladder, region, month,
                            detector_crop=True):
        """Bird-ladder classification, optionally over the detector's best crop.

        The full 30MP frame, squeezed to 224x224, makes a close-up look like a
        DIFFERENT bird (Red-bearded Bee-eater -> Olive-headed Lorikeet /
        Red-throated Barbet). When the detector is available (and not disabled
        with --no-detector-crop) and finds a bird box, the fine-stage softmax
        runs on the box's CROP instead, which was measured to lift top-1
        accuracy on close-ups (~+9pp on the bee-eater/bulbul set). Falls back
        to the full-frame embedding when there is no detector, it is disabled,
        or no box is found - so the detector only ever adds information."""
        if detector_crop and not getattr(self.args, "no_detector_crop", False):
            detector = getattr(self, "detector", None)
            if detector is not None:
                try:
                    boxes = detector.detect(image)
                except Exception:       # noqa: BLE001 - never break a run
                    boxes = []
                if boxes:
                    box = boxes[0]
                    self._report("classify",
                                 f"bird box found (score {box['score']:.2f}); "
                                 f"classifying the crop")
                    crop = _crop_to_temp(Path(image), box["x"], box["y"],
                                         box["w"], box["h"])
                    try:
                        crop_feat = self._encode_image(str(crop))
                    finally:
                        crop.unlink(missing_ok=True)
                    return self._classify_bird(crop_feat, ladder, region, month)
        return self._classify_bird(img_feat, ladder, region, month)

    def _classify_bird(self, img_feat: np.ndarray, ladder, region: str,
                       month: int) -> dict:
        """Staged candidate ladder (see _build_ladder): the image is encoded
        once and every stage is a cached-embedding softmax over a growing
        candidate set (base ±month grace -> wider region tiers), stopping at
        the first stage whose top score clears --expand-threshold. The base
        region is always scored with the month-grace window already applied;
        the threshold only gates walking up the region tree. Per-photo cost is
        one image encode + a few cheap matrix products - independent of how
        many species the ladder eventually covers."""
        if not ladder:
            ladder = [(f"{region}", [])]
        # Skip stages that carry no candidates (a region code with no table -
        # e.g. DE has no country seed, only its REGION_POOLS pool tier has
        # candidates). Scoring an empty stage as softmax(['unknown']) would
        # yield a 100% 'unknown' that stops the ladder. Only if NO stage has
        # any candidates do we fall back to the single 'unknown' stage.
        ladder = [st for st in ladder if st[1]] or [(f"{region}", [])]
        n_stages = len(ladder)
        first_label = ladder[0][0]
        first = [s for s, _st in ladder[0][1]] or ["unknown"]
        # base_names = the FIRST (narrowest) stage's candidate species. A
        # winner from a WIDER tier that is not in this set is an out-of-region
        # guess and is never emitted as a confident primary (see the guard
        # below). A species shared with the base stage - e.g. a central /
        # checklist bird that also lives in a wider pool - stays in-region.
        base_names = {s.lower() for s, _st in ladder[0][1]}
        self._report("classify", f"scoring {len(first)} eBird candidates "
                                 f"({first_label})")
        best: tuple | None = None     # (score, species, alternatives, stage_i)
        first_ranked: list | None = None
        stop_i = 0
        first_p = 0.0
        for i, (label, stage) in enumerate(ladder):
            names = [s for s, _st in stage] or ["unknown"]
            ranked = self._score_names(img_feat, names, 4,
                                       on_progress=self._embed_progress)
            p, species = ranked[0][1], ranked[0][0]
            if i == 0:
                first_p = p
                first_ranked = ranked
            if best is None or p > best[0]:
                best = (p, species, [n for n, _ in ranked[1:4]], i)
            if p >= self.args.expand_threshold or i == n_stages - 1:
                stop_i = i
                break
            nxt_label, nxt_stage = ladder[i + 1]
            nxt_n = len([s for s, _st in nxt_stage])
            self._report("classify", f"top score {p*100:.0f}% below "
                                     f"{self.args.expand_threshold:.2f} - "
                                     f"expanding to '{nxt_label}' "
                                     f"({nxt_n} candidates)")
        p, species, alts, win_i = best
        stop_label = ladder[stop_i][0]

        # REGION GUARD: the winner came from a WIDER regional tier (a species
        # not on the base region's list) - e.g. Olive-headed Lorikeet at 70%
        # after TH scored < 0.35 and the ladder widened to AS-SOUTHEAST. That
        # is an out-of-region assignment, never a confident verdict. The
        # primary stays the base region's top scorer (whatever it is, however
        # low), the out-of-region species is kept as an alternative, and the
        # capture is marked low-confidence so the user reviews it instead of
        # silently accepting a bird that does not occur there.
        widened = (win_i > 0 and species.lower() not in base_names)
        if widened:
            wp, wspecies, _walts, _ = best
            bp, bspecies = first_ranked[0][1], first_ranked[0][0]
            alts = [n for n, _ in first_ranked[1:4] if n != bspecies]
            if wspecies and wspecies not in alts:
                alts.append(wspecies)
            reasoning = (f"BioCLIP-2: bird category; top {first_p*100:.0f}% on "
                         f"the {first_label} list below "
                         f"{self.args.expand_threshold:.2f}, widened to "
                         f"{stop_label} (stage {stop_i + 1}/{n_stages}); best "
                         f"{wspecies} {wp*100:.0f}% is not on the {first_label} "
                         f"list, so the primary stays in-region: {bspecies} "
                         f"{bp*100:.0f}% (low confidence - review)")
            return {
                "species": bspecies,
                "confidence": round(bp, 4),
                "alternatives": alts,
                "status": "low-confidence",
                "reasoning": reasoning,
            }

        if stop_i == 0 and win_i == 0:
            reasoning = (f"BioCLIP-2: bird category; softmax over "
                         f"{len(first)} eBird candidates "
                         f"({first_label}) -> {species} {p*100:.0f}%")
        else:
            reasoning = (f"BioCLIP-2: bird category; top {first_p*100:.0f}% on "
                         f"the {first_label} list below "
                         f"{self.args.expand_threshold:.2f}, widened to "
                         f"{stop_label} (stage {stop_i + 1}/{n_stages}) "
                         f"-> {species} {p*100:.0f}%")
        return {
            "species": species,
            "confidence": round(p, 4),
            "alternatives": alts,
            "reasoning": reasoning,
        }

    def classify_burst(self, frames, ladder, tax, region, month, sim=0.8):
        """Identify a burst: several frames taken of (probably) the same bird.

        Opt-in burst mode (--burst). Each frame's primary image is encoded
        ONCE, and that embedding doubles as the same-bird similarity signal.
        The coarse bird/non-bird stage runs per frame first - a person
        walking through a burst is recorded as non-bird, never averaged into
        a bird posterior. Frames the coarse stage calls bird are then checked
        against the EARLIEST frame via cosine similarity of the embeddings:
        only frames >= `sim` count as the same bird (the gate that stops a
        rapid sequence which actually cut between different subjects from
        being merged). Frames passing the gate are scored with a FULL softmax
        over the SHARED candidate ladder (the union of every ladder stage, so
        every frame sees the same denominator) and the per-frame distributions
        are combined by LOGIT averaging (the normalized geometric mean of the
        per-frame softmax vectors): the per-frame log-probabilities are
        averaged and one softmax applied - a species that is top in every
        frame dominates, and N looks at the same bird ACCUMULATE evidence, so
        confidence rises with N and usually beats any single frame (unlike a
        plain arithmetic mean of the probabilities, which only smooths and
        lands below the best frame).

        Returns {str(primary.resolve()): result} for every member frame:
          - frames that passed the gate -> the SAME shared averaged result
          - frames that failed it        -> their own single-frame result (a
            different bird, or a non-bird -> the normal coarse result)
        The caller writes each frame's sidecar from this map; a frame absent
        from it was never grouped and takes the normal per-capture path.
        """
        results: dict[str, dict] = {}
        bird: list = []                     # (capture, image_feat) bird frames
        for cap in frames:
            path = str(cap.primary().resolve())
            self._report("classify", f"encoding {cap.primary().name} "
                                     f"(burst, {len(frames)} frames)")
            feat = self._encode_image(str(cap.primary()))
            coarse = self._score_names(feat, COARSE_LABELS, 1)
            cat_raw, coarse_conf = coarse[0]
            cat = str(cat_raw).replace("a photo of a ", "").replace("a photo of ", "")
            if cat == "bird":
                bird.append((cap, feat))
                continue
            # a non-bird frame inside a burst: normal single-frame handling,
            # so its sidecar stays a non-bird record, not a merged guess.
            if not getattr(self.args, "analyze_all", False):
                results[path] = {
                    "species": cat if cat else "unknown", "scientific": "",
                    "confidence": round(coarse_conf, 4),
                    "alternatives": [], "status": "non-bird",
                    "reasoning": (f"BioCLIP-2: subject category '{cat}' "
                                  f"(non-bird, burst frame); skipped by the "
                                  f"bird pre-filter"),
                }
            else:
                r = self._classify_tol(str(cap.primary()), tax)
                r["reasoning"] = (f"BioCLIP-2: subject category '{cat}' "
                                  f"(non-bird, burst frame); TreeOfLife -> "
                                  f"{r['species']} {r['confidence']*100:.0f}%")
                # REGION GUARD: whole-tree result, not region-verified.
                r["status"] = "low-confidence"
                results[path] = r

        def single(cap, feat):
            # one frame's own fine-stage result (the burst gave no shared
            # evidence: too few bird frames, or the same-bird gate failed).
            r = self._classify_bird(feat, ladder, region, month)
            r["reasoning"] = (f"BioCLIP-2: burst frame not merged (no same-bird "
                              f"group) -> {r['species']} {r['confidence']*100:.0f}%")
            return r

        if len(bird) < 2:
            # a 'burst' of a single bird frame: no evidence to combine
            for cap, feat in bird:
                results[str(cap.primary().resolve())] = single(cap, feat)
            return results

        # same-bird gate: cosine against the earliest frame's embedding
        anchor = bird[0][1]
        kept: list = []
        rest: list = []
        for cap, feat in bird:
            (kept if _cosine(feat, anchor) >= sim else rest).append((cap, feat))
        if len(kept) < 2:
            # the gate kept nothing - these are different subjects back-to-back
            for cap, feat in bird:
                results[str(cap.primary().resolve())] = single(cap, feat)
            return results

        # shared candidate ladder: the union of every stage, so each frame's
        # distribution is over the SAME denominator (staging is a per-photo
        # efficiency trick; a burst wants one common set).
        names: list[str] = []
        seen: set = set()
        for _label, stage in ladder:
            for s, _st in stage:
                if s.lower() not in seen:
                    seen.add(s.lower())
                    names.append(s)
        if not names:
            names = ["unknown"]

        self._report("classify", f"burst: merging {len(kept)} same-bird "
                                 f"frames over {len(names)} shared candidates")
        # Evidence accumulation: average the per-frame LOG-probabilities (equal
        # to averaging the raw logits up to one per-frame constant) and take a
        # single softmax = the normalized GEOMETRIC mean of the per-frame
        # distributions. A species that is top in every frame dominates and
        # confidence rises with N - unlike a plain arithmetic mean of the
        # softmax vectors, which only smooths and lands below the best frame.
        mean_logp = None
        for cap, feat in kept:
            probs = self._probs_for(feat, names, on_progress=self._embed_progress)
            logp = np.log(np.maximum(probs, 1e-12))
            mean_logp = logp if mean_logp is None else mean_logp + logp
        mean_logp = mean_logp / len(kept)
        e = np.exp(mean_logp - mean_logp.max())
        avg = e / e.sum()
        order = np.argsort(avg)[::-1]
        top, conf = names[int(order[0])], float(avg[order[0]])
        alts = [names[int(i)] for i in order[1:4] if float(avg[i]) > 0.0]
        shared = {
            "species": top,
            "confidence": round(conf, 4),
            "alternatives": alts,
            "reasoning": (f"BioCLIP-2: burst of {len(kept)} same-bird frames "
                          f"(logit-averaged softmax over {len(names)} shared "
                          f"candidates) -> {top} {conf*100:.0f}%"),
        }
        for cap, feat in kept:
            results[str(cap.primary().resolve())] = shared
        for cap, feat in rest:
            results[str(cap.primary().resolve())] = single(cap, feat)
        return results


def make_classifier(args) -> Classifier:
    return BioclipClassifier(args)


# --------------------------------------------------------------------------
# Multi-bird detection: region proposal for a "contains multiple birds" capture
# --------------------------------------------------------------------------

class Detector:
    """Finds candidate bird regions in one photo.

    ``detect`` returns normalized (0..1) boxes ``{x, y, w, h, score}`` (x/y =
    top-left corner). It is a REGION PROPOSAL stage only — each returned crop
    is then classified by the normal birdid classifier, so a detector needs to
    localize birds, not identify species. Subclasses plug in different
    backends behind the same interface (the built-in zero-shot BioCLIP crop
    scan, or the dedicated ONNX detector from `birdid --download-detector`)."""

    name = "base"

    def __init__(self, args, classifier=None):
        self.args = args
        self.classifier = classifier

    def describe(self) -> str:
        return self.name

    def detect(self, image: Path) -> list[dict]:
        raise NotImplementedError


class BioClipCropDetector(Detector):
    """Zero-shot region proposal with the shared BioCLIP backbone — no extra
    model download.

    Scores a fixed set of plausible crop compositions ("a photo of a bird" vs
    a few distractor texts) and keeps the highest-scoring non-overlapping
    boxes. This is the cheap-to-add default: it reuses the BioCLIP 2 backbone
    already loaded for classification, so multi-bird works out of the box. It
    is weaker on small or heavily-overlapping birds than the dedicated ONNX
    detector (a COCO object localizer behind the same Detector interface,
    opt-in via `birdid --download-detector`)."""

    name = "bioclip-crops"

    # A spread of candidate compositions (normalized 0..1, x/y top-left): the
    # whole frame, halves, quarters, a centered crop. A bird mid-frame is
    # caught by several overlapping windows, so NMS collapses them.
    _CANDIDATES = [
        (0.00, 0.00, 1.00, 1.00),
        (0.00, 0.00, 1.00, 0.60), (0.00, 0.40, 1.00, 0.60),
        (0.00, 0.00, 0.60, 1.00), (0.40, 0.00, 0.60, 1.00),
        (0.10, 0.10, 0.80, 0.80), (0.20, 0.00, 0.60, 0.60),
        (0.20, 0.40, 0.60, 0.60), (0.00, 0.20, 0.50, 0.60),
        (0.50, 0.20, 0.50, 0.60),
    ]
    _PROBES = ["a photo of a bird",
               "a photo of a landscape", "a photo of a building",
               "a photo of a plant", "a photo of a mammal"]

    def __init__(self, args, classifier=None):
        super().__init__(args, classifier)
        self._min_score = float(getattr(args, "multi_min_confidence", 0.55))

    def _score_crop(self, image: Path, x: float, y: float, w: float, h: float):
        crop = _crop_to_temp(image, x, y, w, h, margin=0.06)
        feat = self.classifier._encode_image(str(crop))
        probs = self.classifier._probs_for(feat, list(self._PROBES))
        return float(probs[0])

    def detect(self, image: Path) -> list[dict]:
        scored = []
        for (x, y, w, h) in self._CANDIDATES:
            scored.append({
                "x": x, "y": y, "w": w, "h": h,
                "score": self._score_crop(image, x, y, w, h),
            })
        scored.sort(key=lambda r: r["score"], reverse=True)
        keep = [r for r in scored if r["score"] >= self._min_score]
        return _nms(keep, iou_threshold=0.5)[:8]


def _nms(boxes: list[dict], iou_threshold: float) -> list[dict]:
    """Greedy non-maximum suppression over normalized boxes (keeps the highest
    score, drops any box with IoU above the threshold). Input already
    score-descending."""
    out: list[dict] = []
    for b in boxes:
        if all(_iou(b, k) <= iou_threshold for k in out):
            out.append(b)
    return out


def _iou(a: dict, b: dict) -> float:
    ax0, ay0 = a["x"], a["y"]
    ax1, ay1 = a["x"] + a["w"], a["y"] + a["h"]
    bx0, by0 = b["x"], b["y"]
    bx1, by1 = b["x"] + b["w"], b["y"] + b["h"]
    ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    iy = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    union = a["w"] * a["h"] + b["w"] * b["h"] - inter
    return inter / union if union > 0 else 0.0


def _crop_to_temp(image: Path, x: float, y: float, w: float, h: float,
                  margin: float = 0.06) -> Path:
    """Crop the photo to a normalized box (plus a fractional margin, clamped
    to the frame) and write a temp JPEG for the classifier. Returns the temp
    path (caller may delete it)."""
    from PIL import Image as PILImage
    with PILImage.open(image) as im:
        W, H = im.size
        px, py = max(0.0, x - margin), max(0.0, y - margin)
        pw, ph = min(1.0, x + w + margin) - px, min(1.0, y + h + margin) - py
        left = int(px * W); top = int(py * H)
        right = int(min(1.0, px + pw) * W); bottom = int(min(1.0, py + ph) * H)
        crop = im.crop((left, top, max(left + 1, right), max(top + 1, bottom)))
    import tempfile
    fd, path = tempfile.mkstemp(prefix="birdid-crop-", suffix=".jpg")
    os.close(fd)
    crop.convert("RGB").save(path, "JPEG", quality=92)
    return Path(path)


def _detect_and_classify(detector: Detector, classifier: Classifier, primary: Path,
                         ladder, taxonomy, region, month, dt, args,
                         max_regions: int = 8) -> list[dict]:
    """Run the detector over one capture, then classify each region crop (see
    `_classify_boxes` for the per-box work)."""
    boxes = detector.detect(primary)
    return _classify_boxes(classifier, primary, boxes, ladder, taxonomy, region,
                           month, dt, args, max_regions)


def _classify_boxes(classifier: Classifier, primary: Path, boxes: list[dict],
                    ladder, taxonomy, region, month, dt, args,
                    max_regions: int = 8) -> list[dict]:
    """Classify each proposed box crop with the same regional ladder as the
    whole image and assemble the per-bird region records (normalized box +
    ranked candidate list + status). ``boxes`` is a list of ``{x, y, w, h}``
    proposals (from the detector OR, for a user-drawn capture, the manual boxes
    read back from the sidecar - in which case ``manual=True`` is carried
    through the record so the box stays user-owned). Crop files are temporary
    and removed after each classification.

    A box that is ALREADY USER-CONFIRMED (carries ``confirmed``, read back by
    ``_read_regions``) is a finished verdict: it is passed through UNTOUCHED
    (no re-classification), so a ``--multi`` re-run keeps confirmed regions
    exactly as-is and only classifies the still-unconfirmed ones. Confirmed
    regions are the ONLY per-bird data written on confirmation (see
    ``run_region_confirm``): at classify time a region carries just the
    suggestion (``topSpecies`` + ranked candidates), never a taxonomy ladder.
    """
    # Coarse categories that are NOT birds - a crop that slipped through the
    # detector's bird probe but classifies as e.g. 'plant' is dropped, so a
    # false-positive region never becomes a bogus bird record.
    non_bird = {
        c.replace("a photo of a ", "").replace("a photo of an ", "")
        .replace("a photo of ", "").strip().lower()
        for c in COARSE_LABELS if c != "a photo of a bird"
    }
    regions: list[dict] = []
    for box in boxes[:max_regions]:
        # A confirmed region: pass through exactly as stored (its per-bird
        # confirmed markers + taxonomy ladder must never be re-derived or
        # dropped by a re-run).
        if box.get("confirmed"):
            regions.append(box)
            continue
        crop = _crop_to_temp(primary, box["x"], box["y"], box["w"], box["h"])
        try:
            # detector_crop=False: the input is already the box crop - never
            # crop a crop again.
            r = classifier.classify(crop, ladder, taxonomy, region, month, dt,
                                    detector_crop=False)
        finally:
            try:
                crop.unlink()
            except OSError:
                pass
        if not isinstance(r, dict) or not r.get("species"):
            continue
        if str(r["species"]).strip().lower() in non_bird:
            continue
        species, scientific = normalize_species(str(r["species"]), taxonomy)
        ranked = [species] + [a for a in r.get("alternatives", []) if a and a != species]
        conf = float(r.get("confidence", 0.0))
        confs = [conf] + [
            max(0.05, round(conf - 0.1 * (i + 1), 2)) for i in range(len(ranked) - 1)
        ]
        regions.append({
            "x": box["x"], "y": box["y"], "w": box["w"], "h": box["h"],
            "manual": bool(box.get("manual")),
            "topSpecies": species,
            "topConfidence": confs[0],
            "status": r.get("status") or (
                "done" if confs[0] >= float(getattr(args, "min_confidence", 0.5))
                else "low-confidence"),
            "ranked": list(zip(ranked, confs)),
            "reasoning": r.get("reasoning", ""),
        })
    return regions


def _multi_region_source(force: bool, stored_boxes: list[dict],
                         detector_available: bool) -> str:
    """Decide how --multi derives regions for ONE capture.

    Returns 'stored' (classify the stored region list — NEVER re-run the
    detector), 'detect' (run the detector / ONNX scan), or 'skip' (there is
    nothing to identify).

    The stored list is authoritative whenever it contains a user-drawn/edited
    (``manual``) or user-confirmed (``confirmed``) box — the user is defining
    which birds to identify, so the model must not re-propose regions, even
    under --force. WITHOUT --force, ANY stored list is existing birdid info and
    is reused, never re-scanned: only a capture with NO stored regions gets a
    fresh detection (the user's "rescan only the ones without existing birdid
    info"). --force over an old model-only box list re-runs the detector (a
    fresh identification run), falling back to the stored list when no detector
    is available."""
    manual = any(b.get("manual") for b in stored_boxes)
    confirmed = any(b.get("confirmed") for b in stored_boxes)
    if manual or confirmed:
        return "stored"
    if stored_boxes and (not force or not detector_available):
        return "stored"
    if detector_available:
        return "detect"
    return "skip"


# --------------------------------------------------------------------------
# Optional ONNX multi-bird detector (a dedicated localizer, opt-in download)
# --------------------------------------------------------------------------
# The built-in BioClipCropDetector reuses BioCLIP and needs nothing extra, but
# it is weak on small / heavily-overlapping birds. A dedicated COCO object
# detector proposes better bird regions; the classifier still identifies each
# crop, so the model only needs the 'bird' class. Download it once with
# `birdid --download-detector` (a SEPARATE download from --initialize, so a
# BioCLIP-only user never gets an unexpected model). It needs an ONNX Runtime at
# run time, so the download command ALSO fetches one (native libonnxruntime.so
# driven via ctypes — works on ANY Python — with a pip install into the same
# interpreter as the fallback; see _ensure_onnxruntime below) instead of leaving
# a half-working model behind. Without the model or a runtime there is NO
# automated box source: --multi classifies only the user-drawn boxes (flagged
# photos with neither are skipped), unless --no-detector-model opts back into
# the zero-shot scan. backends.onnx_detector reports whether the automated
# ONNX path is available (model AND runtime both present).

# COCO-trained RT-DETR R18VD (Apache-2.0) exported to ONNX int8. It lives in
# the huggingface cache like the BioCLIP weights, so offline runs read the
# cached copy. Override the local path with $BIRDID_ONNX_DETECTOR.
_DETECTOR_REPO = "onnx-community/rtdetr_r18vd"
_DETECTOR_FILE = "onnx/model_int8.onnx"


def _onnxruntime_wheel_gap_hint() -> str | None:
    """A targeted hint when the running CPython can never install onnxruntime
    from a wheel. onnxruntime publishes prebuilt wheels for CPython 3.11-3.14
    ONLY and no sdist (no source build), so on a newer (or older) interpreter
    pip reports 'No matching distribution found' / 'from versions: none' no
    matter what is tried. Returns a hint string, or None when the interpreter
    is inside the wheel range (the failure is then something else — network,
    platform, ... — and the generic manual-install hint applies)."""
    v = sys.version_info
    if (3, 11) <= (v.major, v.minor) <= (3, 14):
        return None
    return (
        f"onnxruntime has no wheel for Python {v.major}.{v.minor} yet (it "
        f"ships prebuilt wheels for CPython 3.11-3.14 only, and no source "
        f"build), so 'pip install onnxruntime' cannot succeed in this "
        f"interpreter. Either:\n"
        f"  - run birdid under a Python 3.11-3.14 venv (e.g. on Fedora 45: "
        f"'sudo dnf install python3.14', then recreate the venv with "
        f"python3.14), or\n"
        f"  - keep automated multi-bird detection WITHOUT onnxruntime by "
        f"adding --no-detector-model (the weaker built-in zero-shot BioCLIP "
        f"detector).")


def _print_onnxruntime_install_hint() -> None:
    """One actionable hint after a failed onnxruntime install: the wheel-gap
    explanation on too-new Pythons when that is the cause, else the generic
    pip line. (The generic line is useless when NO wheel exists, so the gap
    message must win on those interpreters.)"""
    hint = _onnxruntime_wheel_gap_hint()
    if hint:
        print("  " + hint.replace("\n", "\n  "))
    else:
        print("  Run it yourself:  pip install onnxruntime")


def _try_download_native_onnx() -> bool:
    """Download the pinned native libonnxruntime.so (the ctypes-driven runtime)
    for THIS platform into the per-user cache (~/.cache/birdid/onnx/<ver>/).

    ONNX Runtime publishes a standalone release tarball for linux x86_64 and
    aarch64 only; elsewhere returns False so the caller falls back to pip.
    NEVER raises — any failure (unsupported arch, network, bad tarball) prints
    a warning and returns False (the pip path is then attempted)."""
    import platform
    import shutil
    import tarfile
    import urllib.request

    spec = _NATIVE_ORT_PLATFORMS.get(platform.machine())
    if spec is None:
        return False
    arch_tag, member = spec
    url = f"{_NATIVE_ORT_URL}{arch_tag}-{_NATIVE_ORT_VERSION}.tgz"
    dest = _native_onnx_dir()
    tmp = Path(tempfile.mkdtemp(prefix="birdid-ort-"))
    try:
        tgz = tmp / "ort.tgz"
        with urllib.request.urlopen(url, timeout=120) as r, \
                open(tgz, "wb") as f:
            shutil.copyfileobj(r, f)
        with tarfile.open(tgz, "r:gz") as t:
            try:
                t.extractall(tmp, filter="data")   # py3.12+ tar safety
            except TypeError:
                t.extractall(tmp)                  # py3.10/3.11
        src = (tmp / f"onnxruntime-linux-{arch_tag}-{_NATIVE_ORT_VERSION}"
               / member)
        if not src.is_file():
            raise RuntimeError(f"'{member}' not found in {url}")
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest / "libonnxruntime.so")
        return True
    except Exception as e:      # noqa: BLE001 - fall back to pip, never raise
        print(f"  WARNING: could not download the native ONNX Runtime: {e}")
        return False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _ensure_onnxruntime() -> bool:
    """Make sure an ONNX Runtime is usable by the interpreter running birdid.

    Either runtime is equally usable by the detector: the `onnxruntime` pip
    package, or the pinned native libonnxruntime.so driven via ctypes (which
    has NO Python-version coupling — it works even on interpreters where
    onnxruntime ships no wheel, e.g. Python 3.15 on Fedora 45).

    Order of preference: (1) already-importable package OR cached native lib ->
    no-op True; (2) download the native lib (linux x86_64/aarch64); (3) fall
    back to ``sys.executable -m pip install onnxruntime`` so a pip install
    lands in the SAME venv/interpreter that will execute the detector — never a
    bare ``pip``, which could target the wrong environment. pip's own output is
    streamed to our stdout/stderr so the viewer's manage console shows the
    progress live. Returns whether a runtime is usable afterwards; NEVER raises
    — a failed download/install leaves the downloaded model in place and just
    prints a manual-install hint (without a runtime there is no automated box
    detection, so --multi stays limited to user-drawn boxes)."""
    if _onnx_runtime_ready():
        if _onnxruntime_importable():
            print("  onnxruntime: already installed (no download needed).")
        else:
            print("  ONNX Runtime: native libonnxruntime.so already cached.")
        return True
    if _try_download_native_onnx():
        print("  ONNX Runtime: native libonnxruntime.so downloaded - the "
              "automated detector works on ANY Python here (no pip needed).")
        return True
    print("  onnxruntime: not installed - running  "
          "pip install onnxruntime ...")
    try:
        import subprocess
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "install",
             "--disable-pip-version-check", "onnxruntime"],
            check=False)
    except Exception as e:      # noqa: BLE001 - never break the download
        print(f"  WARNING: could not auto-install onnxruntime: {e}")
        print("  Run it yourself:  pip install onnxruntime")
        return False
    if proc.returncode != 0:
        print(f"  WARNING: 'pip install onnxruntime' exited with code "
              f"{proc.returncode}.")
        _print_onnxruntime_install_hint()
        return False
    if _onnxruntime_importable():
        print("  onnxruntime: installed successfully.")
        return True
    print("  WARNING: pip reported success but onnxruntime still does not "
          "import.")
    print("  Run it yourself:  pip install onnxruntime")
    return False


def run_download_detector() -> Path:
    """Download the optional ONNX multi-bird detector into the huggingface
    cache (needs network once, like --initialize) and make sure the onnxruntime
    it needs is importable (auto ``pip install`` when missing — see
    ``_ensure_onnxruntime``). Returns the local model path."""
    import huggingface_hub
    # a stale HF_HUB_OFFLINE=1 must not block a deliberate download
    had_offline = os.environ.pop("HF_HUB_OFFLINE", None)
    try:
        try:
            path = huggingface_hub.hf_hub_download(
                repo_id=_DETECTOR_REPO, filename=_DETECTOR_FILE)
        except Exception as e:
            raise RuntimeError(
                f"multi-bird detector download failed: {e} (needs network, "
                f"once)") from e
    finally:
        if had_offline is not None:
            os.environ["HF_HUB_OFFLINE"] = had_offline
    print(f"birdid: multi-bird detector downloaded -> {path}")
    print("  (COCO-trained RT-DETR R18VD, int8, Apache-2.0; detects the "
          "'bird' class only - species ID stays with BioCLIP).")
    if _ensure_onnxruntime():
        print("  ONNX detector ready: --multi now auto-detects bird boxes.")
    else:
        print("  Model downloaded, but no ONNX Runtime could be installed - "
              "automated")
        if _onnxruntime_wheel_gap_hint():
            print("  multi-bird detection stays OFF (only user-drawn boxes) "
                  "until a runtime is available (see the hint above).")
        else:
            print("  multi-bird detection stays OFF (only user-drawn boxes) "
                  "until you run:  pip install onnxruntime")


def _detector_onnx_path() -> Path | None:
    """Local path of the optional ONNX detector, or None when unavailable.
    $BIRDID_ONNX_DETECTOR wins if set; otherwise the cached copy of the
    default repo file. None when the file is absent (not yet downloaded, or
    offline with no cache)."""
    env = os.environ.get("BIRDID_ONNX_DETECTOR")
    if env:
        p = Path(env).expanduser()
        return p if p.is_file() else None
    try:
        import huggingface_hub
        return Path(huggingface_hub.hf_hub_download(
            repo_id=_DETECTOR_REPO, filename=_DETECTOR_FILE))
    except Exception:
        return None


class OnnxDetector(Detector):
    """Region proposal via a dedicated ONNX object detector (RT-DETR R18VD,
    COCO-trained, int8) through an ONNX Runtime session.

    Only proposes BIRD regions (COCO class 14) - the classifier still
    identifies the species per crop. Needs the model file AND a runtime;
    ``birdid --download-detector`` fetches the model and the runtime (native
    libonnxruntime.so via ctypes first — works on ANY Python — with the
    ``onnxruntime`` pip package as fallback). If either is missing or the
    session fails, make_detector returns None (no automated proposal) and
    --multi classifies only the user-drawn boxes, so a run never breaks.

    Pre/post-processing mirrors the model's RTDetrImageProcessor exactly:
    input is RGB resized to 640x640 (bilinear) and scaled to [0,1]
    (``do_normalize`` is false for this export); the ``pred_boxes`` output is
    normalized cxcywh, which we convert to xyxy, take class 14 (bird), apply
    sigmoid, threshold and NMS. Because the resize is an aspect stretch,
    normalized boxes map straight onto the original photo."""

    name = "onnx-rtdetr"
    _INPUT = 640
    _BIRD_CLASS = 14

    def __init__(self, args, classifier=None, onnx_path: Path | None = None):
        super().__init__(args, classifier)
        self._session, self._backend = _onnx_session(onnx_path)
        self._min_score = float(getattr(args, "multi_min_confidence", 0.55))

    def detect(self, image: Path) -> list[dict]:
        inp = self._preprocess(image)
        logits, boxes = self._session.run(None, {"pixel_values": inp})
        return self._postprocess(np.asarray(logits), np.asarray(boxes))

    def _preprocess(self, image: Path) -> np.ndarray:
        from PIL import Image as PILImage
        with PILImage.open(image) as im:
            im = im.convert("RGB").resize((self._INPUT, self._INPUT),
                                          PILImage.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        return arr.transpose(2, 0, 1)[None, ...].astype(np.float32)

    def _postprocess(self, logits: np.ndarray, boxes: np.ndarray) -> list[dict]:
        # per-query probability of the bird class (up to 300 queries)
        scores = 1.0 / (1.0 + np.exp(-logits[0, :, self._BIRD_CLASS]))
        cx, cy, w, h = (boxes[0, :, i] for i in range(4))
        x1 = np.clip(cx - w / 2.0, 0.0, 1.0)
        y1 = np.clip(cy - h / 2.0, 0.0, 1.0)
        x2 = np.clip(cx + w / 2.0, 0.0, 1.0)
        y2 = np.clip(cy + h / 2.0, 0.0, 1.0)
        w, h = x2 - x1, y2 - y1
        keep = (scores >= self._min_score) & (w > 0) & (h > 0)
        if not keep.any():
            return []
        order = np.argsort(-scores[keep])
        cand = [
            {"x": float(x1[i]), "y": float(y1[i]),
             "w": float(w[i]), "h": float(h[i]), "score": float(scores[i])}
            for i in np.nonzero(keep)[0][order]
        ]
        return _nms(cand, iou_threshold=0.5)[:8]


def _onnx_session(onnx_path):
    """Create an ONNX Runtime session over the detector model, native-first.

    Returns (session, backend_label). Prefers the cached native
    libonnxruntime.so driven via ctypes (onnx_native.NativeRuntime — works on
    ANY CPython); falls back to the `onnxruntime` pip package. Both expose the
    same ``run(output_names, feeds)`` contract, so OnnxDetector is backend
    agnostic. Raises when neither runtime is usable (make_detector catches it
    and degrades to user-drawn boxes only)."""
    from onnx_native import NativeRuntime
    lib = _native_onnx_lib()
    if lib is not None:
        return NativeRuntime(lib).create_session(onnx_path), "native"
    import onnxruntime  # type: ignore  (optional; make_detector falls back)
    return (onnxruntime.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]), "onnxruntime")


def make_detector(args, classifier=None) -> Detector | None:
    """The region-proposal backend for --multi / flagged captures.

    The ONNX detector (``birdid --download-detector``) is the ONLY automated
    region proposal: it is used when the model file is available AND
    onnxruntime loads it; any failure (missing file / runtime, session error)
    means NO automated proposal. --multi then classifies ONLY the user-drawn /
    confirmed boxes already stored in the sidecar, and a flagged photo with
    neither is skipped (see the --multi loop) — the ONNX model is the sole
    source of automatic box drawing. The built-in zero-shot BioCLIP detector
    remains available ONLY via the explicit ``--no-detector-model`` opt-in (it
    is weak on small / heavily-overlapping birds, so it must never be the
    silent default again).

    The chosen backend's one-line description is set on ``detector.note`` for
    main() to print at startup."""
    if classifier is None:
        return None
    if getattr(args, "no_detector_model", False):
        detector = BioClipCropDetector(args, classifier)
        detector.note = ("built-in zero-shot detector (--no-detector-model; "
                         "automated detection without the ONNX detector is an "
                         "explicit opt-in)")
        return detector
    onnx_path = _detector_onnx_path()
    if onnx_path is None:
        return None
    try:
        detector = OnnxDetector(args, classifier, onnx_path=onnx_path)
        detector.note = (f"dedicated ONNX detector ({onnx_path.name}, "
                         f"{detector._backend} runtime)")
        return detector
    except Exception as e:      # noqa: BLE001 - never break a run
        # A session failure means no automated proposal this run; the --multi
        # loop then classifies manual boxes only (never the zero-shot default).
        print(f"birdid: ONNX detector unavailable ({e}); automated multi-bird "
              f"detection is OFF for this run - only user-drawn boxes will be "
              f"identified (--no-detector-model re-enables the zero-shot scan)")
        return None


# --------------------------------------------------------------------------
# XMP sidecars (merge-aware; safe for any photo-management program)
# --------------------------------------------------------------------------

_XMP_TPL = """<?xml version="1.0" encoding="UTF-8"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
          xmlns:dc="http://purl.org/dc/elements/1.1/"
          xmlns:bird="{bird_ns}">
  <rdf:Description rdf:about="">
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
"""


def _xmp_tree(sidecar: Path):
    from lxml import etree
    # Force the bird namespace to serialise under the stable `bird:` prefix,
    # even when a parsed sidecar used auto-generated prefixes (ns0, ns1, ...).
    # See write_sidecar's normalisation step for the full story.
    etree.register_namespace("bird", BIRD_NS)
    etree.register_namespace("dwc", DWC_NS)
    etree.register_namespace("mwg-rs", MWG_RS_NS)
    etree.register_namespace("dc", DC_NS)
    etree.register_namespace("exif", EXIF_NS)
    etree.register_namespace("photoshop", PHOTOSHOP_NS)
    etree.register_namespace("iptcCore", IPTC_CORE_NS)
    etree.register_namespace("xmp", XMP_NS)
    etree.register_namespace("tiff", TIFF_NS)
    etree.register_namespace("aux", AUX_NS)
    parser = etree.XMLParser(remove_blank_text=False, recover=True)
    if sidecar.exists():
        try:
            return etree.parse(str(sidecar), parser).getroot()
        except etree.XMLSyntaxError:
            pass
    return etree.fromstring(_XMP_TPL.format(bird_ns=BIRD_NS).encode(), parser)


def _write_xmp(sidecar: Path, root):
    """Serialize an XMP tree to `sidecar` in ExifTool's STANDALONE .xmp form:

        <?xml version='1.0' encoding='UTF-8'?>
        <x:xmpmeta ...>
          <rdf:RDF ...>
            <rdf:Description rdf:about=''>
              <bird:species>
                <rdf:Seq>
                  <rdf:li>...</rdf:li>
                </rdf:Seq>
              </bird:species>
              ...

    i.e. a normal, fully indented XML document with the XML declaration up
    front — exactly the shape ExifTool writes for a confirmed capture. Two
    things follow from this:

      * the OS classifies the file as an XML document (the old form had no
        declaration, only the xpacket PI wrapper, so the file manager showed
        it as 'plain text');
      * every element lands on its own readable line (the old lxml
        pretty-print left a rdf:Description's children on one long line).

    ``etree.indent`` first normalizes the whitespace (handling nested
    structures the serializer's built-in pretty-print skips when an element
    carries text), then ``tostring`` on the ROOT element serializes only the
    x:xmpmeta element and its subtree — any sibling xpacket PIs left over from
    the old format are dropped (they are inert to every reader here: the
    pipeline parses via lxml, the viewer via ExifTool)."""
    from lxml import etree
    etree.indent(root, space="  ")
    sidecar.write_bytes(
        etree.tostring(root, xml_declaration=True, encoding="UTF-8"))


def _nsmap():
    from lxml import etree
    return {
        "x": "adobe:ns:meta/",
        "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
        "dc": DC_NS,
        "bird": BIRD_NS,
        "dwc": DWC_NS,
        "mwg-rs": MWG_RS_NS,
        "exif": EXIF_NS,
        "photoshop": PHOTOSHOP_NS,
        "iptcCore": IPTC_CORE_NS,
        "xmp": XMP_NS,
        "tiff": TIFF_NS,
        "aux": AUX_NS,
    }


def _find(root, xpath):
    return root.xpath(xpath, namespaces=_nsmap())


def _top_descs(root):
    """The TOP-LEVEL ``rdf:Description`` blocks of a parsed sidecar — the
    direct children of ``rdf:RDF``. ExifTool scatters a sidecar's namespaces
    over SEVERAL such blocks (an Iptc4xmpCore block, a bird block, a dwc block,
    ...), so a capture-level field can live in ANY of them, never just the
    first. NESTED ``rdf:Description`` blocks (a per-region struct inside
    ``bird:regions``, written by the pipeline's ``_set_regions``) are excluded
    by this scope — a per-region ``bird:confirmed`` must not be read as a
    capture-level one."""
    return _find(root, "//rdf:RDF/rdf:Description")


def _bird_desc(root):
    """The top-level ``rdf:Description`` that carries the capture-level
    ``bird:*`` fields — the block ExifTool writes them into for a
    namespace-scattered sidecar (a plain ``descs[0]`` would land capture-level
    writes in an unrelated first block, e.g. Iptc4xmpCore, splitting the bird
    record). Falls back to the first top-level block for a fresh pipeline sidecar."""
    descs = _top_descs(root)
    if not descs:
        raise RuntimeError("could not locate rdf:Description in sidecar XML")
    for d in descs:
        if any(c.tag.startswith(f"{{{BIRD_NS}}}") for c in d):
            return d
    return descs[0]


def _set_text(parent, tag, ns_uri, value):
    from lxml import etree
    el = parent.find(f"{{{ns_uri}}}{tag}")
    if el is None:
        el = etree.SubElement(parent, f"{{{ns_uri}}}{tag}")
    el.text = str(value)
    return el


def _set_list(parent, tag, ns_uri, values, container):
    """Set a repeated-field (bird:species/confidence) as an rdf:Seq of rdf:li."""
    from lxml import etree
    rdf = _nsmap()["rdf"]
    for old in parent.findall(f"{{{ns_uri}}}{tag}"):
        parent.remove(old)
    el = etree.SubElement(parent, f"{{{ns_uri}}}{tag}")
    seq = etree.SubElement(el, f"{{{rdf}}}{container}")
    for v in values:
        li = etree.SubElement(seq, f"{{{rdf}}}li")
        li.text = str(v)


def _region_summary(r: dict) -> str:
    """The human-readable one-line summary for one region (mirrors the primary
    bird:summary shape: "Coal Tit 43% | Great Tit 33%")."""
    ranked = r.get("ranked") or []
    if not ranked:
        return r.get("topSpecies", "")
    return " | ".join(f"{s} {c*100:.0f}%" for s, c in ranked)


def _set_regions(desc, regions: list[dict]):
    """Write the per-bird region records of a multi-bird capture.

    ``regions`` is a list of ``{x, y, w, h, topSpecies, topConfidence, status,
    ranked: [(species, conf), ...], reasoning}`` — each a normalized (0..1)
    bounding box plus that bird's own ranked candidate list. Two mirrors are
    written:

      * ``bird:regions`` — a Seq of structs (each an rdf:Description) with the
        box + per-bird species/confidence/topSpecies/status, plus
        ``bird:birdCount`` and the ``bird:multiBird`` badge. This is the
        viewer's per-bird data (its own ranked possibilities list).
      * ``mwg-rs:Regions`` — the standard Metadata Working Group mirror:
        RegionList > Region > Area(x,y,w,h normalized) + Name + Type "Bird" +
        Description, so generic XMP tools can read the bounding boxes.

    Idempotent: any existing bird:regions / bird:birdCount / mwg-rs:Regions are
    dropped and rebuilt, so a re-run never accumulates stale regions."""
    from lxml import etree
    rdf = _nsmap()["rdf"]
    mwg = MWG_RS_NS

    # Drop stale per-bird markers + the mwg-rs mirror (bird:multiBird is
    # re-set below).
    for tag in ("regions", "birdCount"):
        for old in desc.findall(f"{{{BIRD_NS}}}{tag}"):
            desc.remove(old)
    for old in desc.findall(f"{{{mwg}}}Regions"):
        desc.remove(old)

    _set_text(desc, "multiBird", BIRD_NS, "true")
    _set_text(desc, "birdCount", BIRD_NS, str(len(regions)))

    # bird:regions — Seq of structs (per-bird ranked candidate lists + box).
    el = etree.SubElement(desc, f"{{{BIRD_NS}}}regions")
    seq = etree.SubElement(el, f"{{{rdf}}}Seq")
    for r in regions:
        li = etree.SubElement(seq, f"{{{rdf}}}li")
        sd = etree.SubElement(li, f"{{{rdf}}}Description")
        _set_text(sd, "x", BIRD_NS, f"{float(r['x']):.4f}")
        _set_text(sd, "y", BIRD_NS, f"{float(r['y']):.4f}")
        _set_text(sd, "w", BIRD_NS, f"{float(r['w']):.4f}")
        _set_text(sd, "h", BIRD_NS, f"{float(r['h']):.4f}")
        if r.get("manual"):
            # A user-drawn/edited box: the --multi run must keep honoring this
            # exact box (skip the detector) instead of regenerating it.
            _set_text(sd, "manual", BIRD_NS, "true")
        _set_text(sd, "topSpecies", BIRD_NS, r.get("topSpecies", ""))
        _set_text(sd, "topConfidence", BIRD_NS, f"{float(r.get('topConfidence', 0)):.2f}")
        _set_text(sd, "status", BIRD_NS, r.get("status", "done"))
        ranked = r.get("ranked") or []
        _set_list(sd, "species", BIRD_NS, [s for s, _ in ranked], "Seq")
        _set_list(sd, "confidence", BIRD_NS,
                  [f"{float(c):.2f}" for _, c in ranked], "Seq")
        if r.get("reasoning"):
            _set_text(sd, "reasoning", BIRD_NS, str(r["reasoning"])[:500])
        # A USER-CONFIRMED region (written by run_region_confirm — the ONLY
        # place per-bird taxonomy is produced, mirroring the dwc:Taxon ladder
        # of a whole-capture confirmation): the verdict + its own scientific
        # name + full ladder + verification markers. Unconfirmed regions carry
        # none of these (a suggestion is not a verification). Only non-empty
        # values are written, and they survive a --multi re-run because
        # _classify_boxes passes confirmed regions through untouched.
        for tag in ("confirmed", "dateIdentified", "identificationVerificationStatus",
                    "scientificName", "kingdom", "phylum", "class", "order",
                    "family", "genus", "specificEpithet"):
            if r.get(tag):
                _set_text(sd, tag, BIRD_NS, str(r[tag]))

    # mwg-rs:Regions mirror — the standard Metadata Working Group region/box
    # representation (Windows/GIMP/Darktable read it): Regions > RegionList >
    # Bag of Region, each Region a Resource with Area(X/Y/W/H) + Name + Type.
    # Written exactly per the MWG spec so generic XMP tools read the boxes.
    mreg = etree.SubElement(desc, f"{{{mwg}}}Regions")
    rl = etree.SubElement(mreg, f"{{{mwg}}}RegionList")
    bag = etree.SubElement(rl, f"{{{rdf}}}Bag")
    for r in regions:
        li = etree.SubElement(bag, f"{{{rdf}}}li", attrib={
            f"{{{_nsmap()['rdf']}}}parseType": "Resource"})
        area = etree.SubElement(li, f"{{{mwg}}}Area", attrib={
            f"{{{_nsmap()['rdf']}}}parseType": "Resource"})
        for sk, lk in (("x", "X"), ("y", "Y"), ("w", "W"), ("h", "H")):
            etree.SubElement(area, f"{{{mwg}}}{lk}").text = f"{float(r[sk]):.4f}"
        etree.SubElement(li, f"{{{mwg}}}Name").text = r.get("topSpecies", "")
        etree.SubElement(li, f"{{{mwg}}}Type").text = "Bird"
        etree.SubElement(li, f"{{{mwg}}}Description").text = _region_summary(r)



def _dc_keywords_owned(root):
    """True if an existing dc:subject was written by birdid (i.e. it contains
    our `Birds/` / `Non-bird/` keyword prefixes). Backward compatibility for
    sidecars created before the bird:dcOwned marker existed."""
    for el in _find(root, "//dc:subject/rdf:Bag/rdf:li"):
        t = (el.text or "").strip()
        if t.startswith("Birds/") or t.startswith("Non-bird/"):
            return True
    return False


# Canonical order of rdf:Description's children in a sidecar. write_sidecar
# merges into an existing file, and _set_list / dc:subject remove-and-reappend
# their elements - without this reorder, every re-run would drift the layout
# (species/confidence migrating to the end). Kept in sync with write_sidecar.
_XMP_DESC_ORDER = [
    ("bird", "species"), ("bird", "confidence"), ("bird", "summary"),
    ("bird", "topSpecies"), ("bird", "scientificName"),
    ("bird", "avibaseId"), ("bird", "avibaseUrl"), ("bird", "topConfidence"),
    ("bird", "confirmed"), ("bird", "status"), ("bird", "pipelineVersion"), ("bird", "region"),
    ("bird", "month"), ("bird", "datetime"), ("exif", "DateTimeOriginal"),
    ("exif", "GPSLatitude"), ("exif", "GPSLongitude"),
    ("exif", "GPSAltitude"), ("exif", "GPSAltitudeRef"),
    # v1.4.0 shot metadata: the mirrored xmp:Rating / xmp:Label (fill-if-absent)
    # and the camera/lens/exposure + photographer (managed on owned sidecars,
    # fill-if-absent on foreign ones).
    ("xmp", "Rating"), ("xmp", "Label"),
    ("tiff", "Make"), ("tiff", "Model"), ("aux", "Lens"),
    ("exif", "FNumber"), ("exif", "ExposureTime"),
    ("exif", "ISOSpeedRatings"), ("exif", "FocalLength"),
    ("dc", "Creator"),
    ("photoshop", "City"), ("photoshop", "State"), ("photoshop", "Country"),
    ("iptcCore", "CountryCode"), ("bird", "subregion"), ("bird", "hotspot"),
    ("bird", "hotspotLocId"), ("bird", "reasoning"),
    ("bird", "multiBird"), ("bird", "birdCount"), ("bird", "regions"),
    ("mwg-rs", "Regions"),
    ("bird", "dcOwned"), ("bird", "error"), ("dc", "description"), ("dc", "subject"),
]


def _canonicalize_desc(desc):
    """Reorder rdf:Description's children into _XMP_DESC_ORDER so a merged
    sidecar keeps the same layout as a freshly written one. Elements outside
    the canonical list keep their relative order at the end."""
    from lxml import etree
    nsmap = _nsmap()
    wanted = [f"{{{nsmap[ns]}}}{tag}" for ns, tag in _XMP_DESC_ORDER]
    rank = {tag: i for i, tag in enumerate(wanted)}
    children = list(desc)
    ordered = sorted((el for el in children if el.tag in rank),
                     key=lambda el: rank[el.tag])
    tail = [el for el in children if el.tag not in rank]
    for el in children:
        desc.remove(el)
    for el in ordered + tail:
        desc.append(el)


def sidecar_done(sidecar: Path) -> bool:
    """A file is 'done' iff its sidecar carries an identification: whole-image
    bird:species entries, OR (a multi-bird capture, which stores NO whole-image
    prediction) any region record that carries a classified bird (its own
    topSpecies / ranked candidates)."""
    if not sidecar.exists():
        return False
    try:
        root = _xmp_tree(sidecar)
        li = _find(root, "//bird:species/rdf:Seq/rdf:li")
        if li and li[0].text and li[0].text.strip():
            return True
        # Multi-bird captures store the identification per region (no
        # whole-image species); a region with a bird counts as identified.
        for r in _read_regions(sidecar):
            if r.get("topSpecies") or (r.get("ranked")):
                return True
    except Exception:
        pass
    return False


def sidecar_confirmed(sidecar: Path) -> str | None:
    """The user-confirmed species (bird:confirmed) if the sidecar is frozen by
    a user confirmation, else None.

    A confirmed capture is FINAL: birdid must never re-write its bird:*
    fields, whatever the run (including --force, review passes and burst
    mode). The confirmation travels with the sidecar, so photo software shows
    both the result and the fact that it was manually verified.
    """
    if not sidecar.exists():
        return None
    try:
        root = _xmp_tree(sidecar)
        # The CAPTURE-LEVEL confirmation — a direct child of a TOP-LEVEL
        # rdf:Description. ExifTool scatters a sidecar's namespaces over
        # several blocks, so the flag can live in ANY of them (here block 2,
        # the bird block — not the first). A per-region bird:confirmed (inside
        # bird:regions, a NESTED rdf:Description) is a different, per-bird
        # verdict and is not the capture's confirmed species (see _root_frozen
        # for the same scoping, and _top_descs for the block scope).
        for desc in _top_descs(root):
            for el in desc.findall(f"{{{BIRD_NS}}}confirmed"):
                if el.text and el.text.strip():
                    return el.text.strip()
    except Exception:
        pass
    return None


def _root_frozen(root) -> bool:
    """True when a parsed sidecar must never be re-written: a user
    confirmation (``bird:confirmed``) is set at the CAPTURE level, OR the
    DarwinCore mirror carries an identification verification status at all
    (``dwc:identificationVerificationStatus`` is non-empty).

    Either marker means the identification was verified by a person, so even
    ``--force`` must not clobber it. Checking "non-empty" rather than the exact
    birdid value (``DWC_CONFIRM_STATUS``) is deliberate: birdid only ever
    writes that field on ``--confirm``, so *any* value — including one written
    by other DarwinCore-aware software — signals a human verdict and protects
    the record from being rewritten.

    ``bird:confirmed`` is scoped to the TOP-LEVEL ``rdf:Description`` blocks
    (ExifTool scatters namespaces over several, so the flag may live in any of
    them, not just the first): a PER-REGION ``bird:confirmed`` (inside
    ``bird:regions``, a NESTED ``rdf:Description``, written by
    ``run_region_confirm``) is a per-bird verdict, NOT a capture-level one, and
    must never freeze the whole sidecar — otherwise ``--multi`` could not
    re-classify the still-unconfirmed regions of a partially-confirmed
    multi-bird capture.
    """
    for desc in _top_descs(root):
        for el in desc.findall(f"{{{BIRD_NS}}}confirmed"):
            if el.text and el.text.strip():
                return True
    for el in _find(root, "//dwc:Identification/dwc:identificationVerificationStatus"):
        if el.text and el.text.strip():
            return True
    return False


def sidecar_frozen(sidecar: Path) -> bool:
    """True when the sidecar must never be re-written: a user confirmation
    (``bird:confirmed``) is set, OR the DarwinCore mirror carries a non-empty
    ``dwc:identificationVerificationStatus``.

    Either way a human verified it — ``--force`` must not clobber the record.
    """
    if not sidecar.exists():
        return False
    try:
        return _root_frozen(_xmp_tree(sidecar))
    except Exception:
        return False


def _gps_degmin(value: float, hemi_pos: str, hemi_neg: str) -> str:
    """Signed decimal degrees -> exiftool's XMP GPS string.

    ExifTool's canonical XMP GPS representation embeds the hemisphere letter
    in the value as ``DD,MM.mmmmmmN`` (degrees, minutes with the N/S/E/W
    suffix) — e.g. ``52,29.26466667N`` for 52.4877. The sidecar must use this
    exact shape (not a raw negative decimal) so every XMP reader, not just
    exiftool, shows the correct hemisphere without a Ref tag."""
    sign = 1 if value >= 0 else -1
    hemi = hemi_pos if sign >= 0 else hemi_neg
    v = abs(value)
    deg = int(v)
    minutes = (v - deg) * 60
    return f"{deg},{minutes:.6f}{hemi}"


def _gps_xmp_pair(lat, lon):
    """Signed decimals -> (GPSLatitude, GPSLongitude) XMP strings, or
    (None, None) when either coordinate is missing."""
    if lat is None or lon is None:
        return None, None
    return (_gps_degmin(lat, "N", "S"), _gps_degmin(lon, "E", "W"))


def _altitude_xmp(alt):
    """Signed meters -> (GPSAltitude value, GPSAltitudeRef) XMP strings, or
    (None, None). Below sea level becomes a positive value + ref '1', the
    EXIF/XMP convention (the ref is what the reader trusts, so a negative
    number written raw would be misinterpreted)."""
    if alt is None:
        return None, None
    if alt < 0:
        return f"{-alt:.3f}", "1"
    return f"{alt:.3f}", "0"


_GEOLOC_CACHE: dict[tuple[float, float], dict] = {}
_GEOLOC_DUMMY: Path | None = None


def _geoloc_dummy() -> Path:
    """A tiny empty file exiftool can process for reverse geocoding (the
    Geolocation API is purely a function of the coordinates passed via
    ``-api geolocation=``; the input file's contents are irrelevant)."""
    global _GEOLOC_DUMMY
    if _GEOLOC_DUMMY is None or not _GEOLOC_DUMMY.exists():
        _GEOLOC_DUMMY = Path(tempfile.mkdtemp(prefix="birdid-geoloc-")) / "dummy.bin"
        _GEOLOC_DUMMY.write_bytes(b"")
    return _GEOLOC_DUMMY


def _reverse_geocode(lat, lon) -> dict:
    """Offline reverse geocoding via exiftool's bundled Geolocation database
    (city / region / subregion / country / country code / timezone).

    Returns a dict keyed like ``{City, Region, Subregion, Country,
    CountryCode, TimeZone}`` (empty when exiftool or the DB is unavailable).
    Cached per ~100 m coordinate cell — a place name never changes within it,
    so an outing full of nearby photos costs one exiftool call."""
    if lat is None or lon is None:
        return {}
    key = (round(lat, 3), round(lon, 3))
    cached = _GEOLOC_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        out = subprocess.run(
            ["exiftool", "-api", f"geolocation={lat},{lon}",
             "-geolocationCity", "-geolocationRegion", "-geolocationSubregion",
             "-geolocationCountry", "-geolocationCountryCode",
             "-geolocationTimeZone", str(_geoloc_dummy())],
            capture_output=True, text=True, timeout=30).stdout
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return {}
    result: dict = {}
    for line in out.splitlines():
        if ": " not in line:
            continue
        tag, _, val = line.partition(": ")
        tag = tag.strip()
        # 'Geolocation Country Code' -> 'CountryCode' (drop the prefix,
        # camelCase the remaining words so multi-word tags stay whole).
        words = tag.split()
        if words and words[0] == "Geolocation":
            words = words[1:]
        tag = "".join(w.capitalize() for w in words) if words else tag
        val = val.strip()
        if val and val != "-":
            result[tag] = val
    _GEOLOC_CACHE[key] = result
    return result


_HOTSPOT_KM = 25.0    # mirrors the viewer's HOTSPOT_KM (ui/birdid.js)
_HOTSPOT_CACHE: dict[Path, list[dict]] = {}


def _load_hotspots(data_dir) -> list[dict]:
    """Merge every ``<data_dir>/hotspots/*.json`` (written by
    ``birdid --download-hotspots``) into one de-duplicated record list — the
    pipeline-side mirror of the viewer's offline hotspot store."""
    if data_dir is None:
        return []
    d = Path(data_dir) / "hotspots"
    if not d.is_dir():
        return []
    cached = _HOTSPOT_CACHE.get(d)
    if cached is not None:
        return cached
    merged: dict[str, dict] = {}
    for p in sorted(d.glob("*.json")):
        try:
            rows = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for r in rows or []:
            lid = r.get("locId")
            if lid and r.get("lat") is not None and r.get("lng") is not None:
                merged.setdefault(lid, r)
    out = list(merged.values())
    _HOTSPOT_CACHE[d] = out
    return out


def _nearest_hotspot(lat, lon, data_dir):
    """Nearest eBird hotspot within ``_HOTSPOT_KM`` -> (locName, locId), or
    None. The record shape is the compact one ``download_hotspots`` writes
    (locId/locName/countryCode/subnational1Code/lat/lng)."""
    if lat is None or lon is None:
        return None
    best = None
    best_d = None
    for r in _load_hotspots(data_dir):
        try:
            d = _haversine_km(lat, lon, float(r["lat"]), float(r["lng"]))
        except (TypeError, ValueError):
            continue
        if d <= _HOTSPOT_KM and (best_d is None or d < best_d):
            best, best_d = r, d
    if best is None:
        return None
    return best.get("locName", ""), best.get("locId", "")


# The resolved-GPS sources whose coordinates are REAL per-photo positions:
# embedded and tracker are the photo's own; nearby is borrowed from a sibling
# within the nearby window (real data, just not this exact photo's). All three
# are written. folder-mean is an approximation of the surrounding photos, never.
_GPS_SOURCES = ("embedded", "tracker", "nearby")

# Every tag the GPS writer manages (drops stale, then re-writes when a real
# position is resolved). Shared by write_sidecar and upgrade_sidecars.
_GPS_MANAGED_TAGS = frozenset({
    f"{{{EXIF_NS}}}GPSLatitude", f"{{{EXIF_NS}}}GPSLongitude",
    f"{{{EXIF_NS}}}GPSAltitude", f"{{{EXIF_NS}}}GPSAltitudeRef",
    f"{{{PHOTOSHOP_NS}}}City", f"{{{PHOTOSHOP_NS}}}State",
    f"{{{PHOTOSHOP_NS}}}Country", f"{{{IPTC_CORE_NS}}}CountryCode",
    f"{{{BIRD_NS}}}subregion", f"{{{BIRD_NS}}}hotspot",
    f"{{{BIRD_NS}}}hotspotLocId",
})


def _write_gps_fields(descs, desc, lat, lon, gps_src, alt, data_dir, foreign=False):
    """Manage the sidecar's GPS / reverse-geocoded / hotspot tags.

    Works on ``descs`` (every rdf:Description block — exiftool writes scatter
    tags across blocks, so like ``exif:DateTimeOriginal`` the stale values are
    dropped from all of them) and writes into the canonical ``desc``.

    The stale drop runs ALWAYS (a re-run that no longer resolves a real
    position must not leave a stale coordinate or place name claiming the
    photo's location). The tags are then written only when ``gps_src`` is
    ``embedded``, ``tracker`` or ``nearby`` — a folder-mean average or nothing
    is never written as the photo's true position. Altitude (signed meters) lands as
    exif:GPSAltitude + exif:GPSAltitudeRef when present; the reverse-geocoded
    place names as the standard XMP-photoshop City/State/Country +
    XMP-iptcCore:CountryCode (+ bird:subregion, which has no standard home);
    and the nearest eBird hotspot as bird:hotspot + bird:hotspotLocId when the
    offline hotspot store has one within range.

    ``foreign`` (v1.4.0) selects the SIDECAR-WINS policy for a FOREIGN sidecar
    (one birdid did not create — e.g. written by IMatch): the stale drop is
    skipped and every value is written only when the sidecar does not already
    carry it (checked across ALL blocks, so no duplicate property is ever
    introduced), so a coordinate / place name another tool set is never
    overwritten. On a birdid OWNED sidecar the historical managed behavior
    stands unchanged."""
    if not foreign:
        for d in descs:
            for el in list(d):
                if el.tag in _GPS_MANAGED_TAGS:
                    d.remove(el)
    if lat is None or lon is None or gps_src not in _GPS_SOURCES:
        return

    def put(tag, ns, value):
        if foreign and any(d.find(f"{{{ns}}}{tag}") is not None for d in descs):
            return
        _set_text(desc, tag, ns, value)

    lat_s, lon_s = _gps_xmp_pair(lat, lon)
    put("GPSLatitude", EXIF_NS, lat_s)
    put("GPSLongitude", EXIF_NS, lon_s)
    alt_v, alt_ref_v = _altitude_xmp(alt)
    if alt_v is not None:
        put("GPSAltitude", EXIF_NS, alt_v)
        put("GPSAltitudeRef", EXIF_NS, alt_ref_v)
    geo = _reverse_geocode(lat, lon)
    if geo.get("City"):
        put("City", PHOTOSHOP_NS, geo["City"])
    if geo.get("Region"):
        put("State", PHOTOSHOP_NS, geo["Region"])
    if geo.get("Country"):
        put("Country", PHOTOSHOP_NS, geo["Country"])
    if geo.get("CountryCode"):
        put("CountryCode", IPTC_CORE_NS, geo["CountryCode"])
    if geo.get("Subregion"):
        put("subregion", BIRD_NS, geo["Subregion"])
    hs = _nearest_hotspot(lat, lon, data_dir)
    if hs:
        put("hotspot", BIRD_NS, hs[0])
        put("hotspotLocId", BIRD_NS, hs[1])


# Every tag the shot-metadata writer manages (v1.4.0): the camera / lens /
# exposure block + the photographer. Shared by write_sidecar and upgrade_sidecars.
_SHOT_MANAGED_TAGS = frozenset({
    f"{{{TIFF_NS}}}Make", f"{{{TIFF_NS}}}Model", f"{{{AUX_NS}}}Lens",
    f"{{{EXIF_NS}}}FNumber", f"{{{EXIF_NS}}}ExposureTime",
    # ISOSpeedRatings (not "ISO"): the STANDARD XMP-exif element name for the
    # ISO value — exiftool's `-XMP-exif:ISO` is the alias that reads/writes it.
    f"{{{EXIF_NS}}}ISOSpeedRatings", f"{{{EXIF_NS}}}FocalLength",
    f"{{{DC_NS}}}Creator",
})


def _write_rating_label(descs, desc, rating, label):
    """Mirror the image's embedded xmp:Rating (0-5) + xmp:Label into the
    sidecar, FILL-IF-ABSENT ALWAYS (owned and foreign sidecars alike): the
    sidecar is the source of truth for these — the VIEWER writes them there
    (and IMatch/Lightroom may have too), so a value already present must never
    be clobbered by a re-run. A cleared rating (xmp:Rating=0, the standard
    'unrated' state) and a cleared label are present values, so they are
    respected. Only a sidecar that does not carry the tag AT ALL is filled, and
    the absence check runs across every rdf:Description block so no duplicate
    XMP property is ever introduced."""
    if rating is not None and not any(
            d.find(f"{{{XMP_NS}}}Rating") is not None for d in descs):
        _set_text(desc, "Rating", XMP_NS, str(rating))
    if label is not None and not any(
            d.find(f"{{{XMP_NS}}}Label") is not None for d in descs):
        _set_text(desc, "Label", XMP_NS, label)


def _write_shot_fields(descs, desc, camera, photographer, foreign):
    """Mirror the camera / lens / exposure block + photographer from the image
    into the sidecar. On an OWNED sidecar (birdid created / manages it) the tags
    are MANAGED like GPS: stale values are dropped from every rdf:Description
    block and re-written from the image (the image's EXIF is the source for
    camera / exposure / photographer). On a FOREIGN sidecar (another tool's) the
    values are written FILL-IF-ABSENT so a camera / creator another tool set is
    never overwritten (the sidecar-wins policy). ``camera`` is the dict from
    ``_camera_meta``; ``photographer`` from ``_photographer_meta``."""
    if not foreign:
        for d in descs:
            for el in list(d):
                if el.tag in _SHOT_MANAGED_TAGS:
                    d.remove(el)

    def put(tag, ns, value):
        if foreign and any(d.find(f"{{{ns}}}{tag}") is not None for d in descs):
            return
        _set_text(desc, tag, ns, value)

    cam = camera or {}
    for ns, tag, key in (
            (TIFF_NS, "Make", "make"), (TIFF_NS, "Model", "model"),
            (AUX_NS, "Lens", "lens"),
            (EXIF_NS, "FNumber", "fnumber"),
            (EXIF_NS, "ExposureTime", "exposureTime"),
            (EXIF_NS, "ISOSpeedRatings", "iso"),
            (EXIF_NS, "FocalLength", "focalLength")):
        v = cam.get(key)
        if v is not None and str(v).strip() not in ("", "-"):
            put(tag, ns, v)
    if photographer:
        put("Creator", DC_NS, photographer)


def _shot_backfill_needed(descs, rating, label, camera, photographer):
    """True when the sidecar would GAIN a shot-metadata tag (the v1.4.0
    ``--upgrade-sidecars`` backfill): a rating / label / camera / photographer
    value readable off the photo that the sidecar does not carry AT ALL.
    fill-if-absent semantics — an existing value (even a cleared rating=0 or an
    empty label) is respected and never overwritten."""
    def missing(ns, tag):
        return not any(d.find(f"{{{ns}}}{tag}") is not None for d in descs)
    if rating is not None and missing(XMP_NS, "Rating"):
        return True
    if label is not None and missing(XMP_NS, "Label"):
        return True
    if photographer is not None and missing(DC_NS, "Creator"):
        return True
    for ns, tag, key in (
            (TIFF_NS, "Make", "make"), (TIFF_NS, "Model", "model"),
            (AUX_NS, "Lens", "lens"),
            (EXIF_NS, "FNumber", "fnumber"),
            (EXIF_NS, "ExposureTime", "exposureTime"),
            (EXIF_NS, "ISOSpeedRatings", "iso"),
            (EXIF_NS, "FocalLength", "focalLength")):
        if (camera or {}).get(key) is not None and missing(ns, tag):
            return True
    return False


def write_sidecar(sidecar: Path, result: dict, region: str, month: int,
                  dt: datetime, status: str, cfg, error: str = None, scientific: str = "",
                  avibase_url: str = "", avibase_id: str = "", regions: list | None = None,
                  dt_utc: str | None = None, lat: float | None = None,
                  lon: float | None = None, gps_src: str | None = None,
                  alt: float | None = None, rating: int | None = None,
                  label: str | None = None, camera: dict | None = None,
                  photographer: str | None = None):
    """Create/merge an XMP sidecar at `sidecar`. Originals are never touched.

    ``regions`` (optional) is the per-bird list of a MULTI-BIRD capture: each
    entry a normalized box + that bird's own ranked candidate list, written as
    bird:regions (+ bird:birdCount/bird:multiBird) and mirrored to the standard
    mwg-rs:Regions boxes (see ``_set_regions``). The primary bird:species /
    topSpecies fields stay the whole-image result for compatibility.

    ``dt_utc`` (optional) is the DEFINITIVE capture time from
    ``capture_datetime_utc`` (a self-describing ISO-8601 string with its offset
    or ``...Z``). When set it is written as the standard ``exif:DateTimeOriginal``
    alongside the naive local ``bird:datetime``; when None (a photo whose EXIF
    carries no timezone evidence) no ``exif:DateTimeOriginal`` is written — the
    local time alone stays authoritative.

    ``lat``/``lon``/``gps_src``/``alt`` (optional) are the capture's resolved
    location: the coordinates, their source ("embedded" | "tracker" | "nearby"
    | "folder-mean" | "none") and signed altitude in meters. When the source is a
    REAL per-photo position (embedded, tracker or nearby) the sidecar gains the
    standard exif:GPSLatitude/GPSLongitude (+ GPSAltitude/GPSAltitudeRef), the
    reverse-geocoded place names (XMP-photoshop City/State/Country +
    XMP-iptcCore:CountryCode + bird:subregion, from exiftool's offline
    Geolocation DB) and the nearest eBird hotspot (bird:hotspot /
    bird:hotspotLocId) when the offline store has one. A folder-mean
    approximation or no GPS never writes them, and a re-run that resolves to
    one drops any stale values.

    ``rating`` / ``label`` (optional, v1.4.0) are the image's embedded
    xmp:Rating (0-5) / xmp:Label, mirrored into the sidecar FILL-IF-ABSENT on
    owned AND foreign sidecars alike: the sidecar is the source of truth for
    these (the viewer writes them there), so an existing value is never
    overwritten. ``camera`` (the dict from ``_camera_meta``) and ``photographer``
    are the shot metadata mirrored from the image's EXIF — MANAGED on owned
    sidecars like GPS (stale values dropped + re-written), FILL-IF-ABSENT on
    foreign ones so another tool's camera/creator is never clobbered."""
    from lxml import etree
    preexisted = sidecar.exists()
    root = _xmp_tree(sidecar)
    ns = _nsmap()
    descs = _find(root, "//rdf:Description")
    if not descs:
        raise RuntimeError("could not locate rdf:Description in sidecar XML")
    desc = descs[0]

    # A user-confirmed sidecar is FROZEN: birdid must never overwrite its
    # bird:* fields, whatever the run. classify_capture normally filters
    # confirmed captures out before they reach this function, but this is the
    # backstop so no future code path (a review pass, --analyze-all, a burst)
    # can clobber a record the user has verified. Un-confirm to re-identify.
    # Any DarwinCore identificationVerificationStatus freezes the record too —
    # birdid only writes it on confirm, and other software's dwc data is
    # likewise treated as a human verdict.
    if _root_frozen(root):
        return

    # The user flagged this capture for MULTI-BIRD analysis (bird:multiBird).
    # The flag is a re-runnable request, not a verdict: it must SURVIVE a
    # normal (single-bird) re-run so the capture stays queued for --multi, and
    # a multi run sets it again (see _set_regions). Capture it before the
    # bird:* strip below and re-assert it when this run isn't multi.
    was_multi = bool(_find(root, "//bird:multiBird[text()='true']"))
    # The viewer flagged this capture 'this is a bird' (bird:asBird) — a
    # re-runnable REQUEST (see sidecar_as_bird), orthogonal to the regions
    # machinery. It must survive EVERY run type (single, multi, --analyze-all)
    # until the user un-flags it, so it is captured here and re-asserted below.
    was_as_bird = bool(_find(root, "//bird:asBird[text()='true']"))

    # A sidecar birdid created (or already manages) is "owned": with the
    # opt-in --dc-fields flag birdid may also maintain the human-readable
    # dc:description and dc:subject keywords there. By default (no flag) it
    # writes ONLY its bird:* fields and leaves dc:* untouched, so the standard
    # XMP fields stay clean unless explicitly asked for - and existing dc:*
    # content is never deleted, just not maintained.
    # A sidecar that pre-existed and carries no birdid marker (e.g. one written
    # by IMatch or any other tool) is FOREIGN: birdid adds ONLY its bird:*
    # fields and never touches the foreign dc:* fields, so existing keywords and
    # captions are preserved instead of being clobbered.
    owned = (not preexisted) or bool(_find(root, "//bird:dcOwned")) or _dc_keywords_owned(root)
    # The SIDECAR-WINS policy (v1.4.0): a FOREIGN sidecar (preexisting, no
    # birdid marker — e.g. written by IMatch) is authoritative for the STANDARD
    # mirrored tags: its exif/photoshop/iptcCore/xmp values are never
    # overwritten, only filled when absent. A birdid OWNED sidecar keeps the
    # historical managed behavior (birdid resolves and may refresh its own
    # mirror tags; only the xmp:Rating/Label are fill-if-absent there too).
    foreign = not owned

    # Normalise the bird namespace to a single stable prefix (`bird:`). lxml
    # keeps whatever prefix it parsed, so an old sidecar (or one a bare
    # ExifTool re-serialised) carries auto-generated ns0/ns1/... prefixes for
    # the SAME URI. Drop every existing element in the bird namespace and let
    # the _set_* calls below re-create them; with register_namespace() above
    # they serialise as `bird:` regardless of the file that was parsed. All
    # bird:* fields are always re-written below, so nothing is lost, and the
    # `owned` flag above was already read from the untouched tree.
    # A GROUP-partial prefilter is consumed by this identification: the viewer
    # pinned the group with bird:status='partial' + a dwc:Taxon ladder. The
    # ladder is ALWAYS KEPT: it is USER-CONFIRMED taxonomy (the user verified
    # "this subject is in this group"), and a user confirmation is monotonic —
    # a model run may ADD to it (the species identification below, and a later
    # --confirm that completes it) but never override or drop it. So whether
    # the rerun honored the pin (--partial-only, group-restricted search) or
    # lifted the search restriction (--analyze-all, whole-tree search), the
    # ladder survives as the identified species' class — the viewer confirms a
    # resolved species (e.g. "Cat") in its real group (Mammalia) instead of
    # defaulting it into Aves. The only way to drop a confirmed ladder is
    # --unconfirm. (Only --confirm writes the full per-species dwc mirror; the
    # partial ladder is a class-only ladder.)
    # A normal (single-bird) re-run of a capture the user flagged for
    # multi-bird must keep the flag (bird:multiBird) so it stays queued for a
    # --multi run — and must KEEP the existing per-region records too (a
    # --force re-ID must not drop the user's per-bird data while the standard
    # mwg-rs box mirror — a foreign namespace write_sidecar never strips —
    # lingers, which would orphan the boxes). A MULTI run (regions set)
    # rebuilds them via _set_regions below, so it strips to stay idempotent.
    multi_keep = {f"{{{BIRD_NS}}}regions", f"{{{BIRD_NS}}}birdCount",
                  f"{{{BIRD_NS}}}multiBird"}
    # Strip bird:* from EVERY rdf:Description block, not just the canonical
    # one: an exiftool write (the viewer's flag/box/confirm writes) scatters a
    # sidecar's tags over SEVERAL per-namespace blocks, so a capture touched by
    # both the pipeline and exiftool can carry a stray duplicate bird:*
    # (typically a second bird:multiBird) in a later block. Leaving it behind
    # makes the NEXT exiftool write fail with "Duplicate XMP property" (exit 1,
    # file not updated) — every box save / flag toggle / confirm breaks. The
    # canonical bird:* fields are re-written into `desc` below, so removing the
    # strays consolidates the record; the multi_keep pass-through applies only
    # to the canonical block's preserved multi-bird request fields, and the
    # viewer's 'this is a bird' request (bird:asBird) survives every run type
    # the same way.
    for d in descs:
        for el in list(d):
            if el.tag.startswith(f"{{{BIRD_NS}}}"):
                if d is desc and was_as_bird and el.tag == f"{{{BIRD_NS}}}asBird":
                    continue
                if d is desc and was_multi and not regions and el.tag in multi_keep:
                    continue
                d.remove(el)

    # re-assert the flags when they were NOT preserved above (an asBird request
    # is kept on any run; a multi run that produced no regions still keeps the
    # multi request queued)
    if was_as_bird and not any(
            el.tag == f"{{{BIRD_NS}}}asBird" for el in desc):
        _set_text(desc, "asBird", BIRD_NS, "true")
    if was_multi and not regions and not any(
            el.tag == f"{{{BIRD_NS}}}multiBird" for el in desc):
        _set_text(desc, "multiBird", BIRD_NS, "true")

    if owned:
        _set_text(desc, "dcOwned", BIRD_NS, "true")

    if error:
        _set_text(desc, "status", BIRD_NS, "error")
        _set_text(desc, "error", BIRD_NS, error[:500])
        _set_text(desc, "pipelineVersion", BIRD_NS, PIPELINE_VERSION)
    else:
        # The capture-level verdict + metadata are written for EVERY capture;
        # the whole-image single-bird PREDICTION fields are not (see below).
        _set_text(desc, "status", BIRD_NS, status)
        _set_text(desc, "pipelineVersion", BIRD_NS, PIPELINE_VERSION)
        _set_text(desc, "region", BIRD_NS, region)
        _set_text(desc, "month", BIRD_NS, f"{month:02d}")
        if dt:
            _set_text(desc, "datetime", BIRD_NS, dt.strftime("%Y-%m-%d %H:%M:%S"))
        # The DEFINITIVE capture time (self-describing ISO-8601 with its offset,
        # or Z when derived from GPS) as the standard exif:DateTimeOriginal —
        # any tool can normalize it to UTC, so the photos never need a re-read
        # for the correct time. Managed here: a re-run that no longer resolves a
        # definitive time drops the stale value rather than leaving a lie. On a
        # FOREIGN sidecar the time is FILL-IF-ABSENT (a value another tool wrote
        # is never overwritten, and no stale drop — the sidecar owns it).
        if not foreign:
            for d in descs:
                for el in list(d):
                    if el.tag == f"{{{EXIF_NS}}}DateTimeOriginal":
                        d.remove(el)
        if dt_utc and not foreign:
            _set_text(desc, "DateTimeOriginal", EXIF_NS, dt_utc)
        elif dt_utc and not any(
                d.find(f"{{{EXIF_NS}}}DateTimeOriginal") is not None for d in descs):
            _set_text(desc, "DateTimeOriginal", EXIF_NS, dt_utc)

        # The capture's resolved GPS position + its reverse-geocoded place names
        # and nearest eBird hotspot (managed the same way as DateTimeOriginal:
        # real per-photo positions only, stale values dropped on a re-run; on a
        # foreign sidecar fill-if-absent per the sidecar-wins policy).
        _write_gps_fields(descs, desc, lat, lon, gps_src, alt,
                          getattr(cfg, "data_dir", None), foreign=foreign)

        # The viewer-visible shot metadata (v1.4.0): the image's embedded
        # xmp:Rating / xmp:Label mirrored fill-if-absent (the sidecar is the
        # source of truth — the viewer sets these), and the camera/lens/exposure
        # + photographer mirrored from the image (managed on owned sidecars,
        # fill-if-absent on foreign ones).
        _write_rating_label(descs, desc, rating, label)
        _write_shot_fields(descs, desc, camera, photographer, foreign)

        # A MULTI-BIRD capture (a --multi run produced `regions`, OR the
        # capture is flagged multi and this is a single-bird re-run) stores NO
        # whole-image single-bird prediction: with several birds in the frame
        # the whole-image species/confidence/summary/topSpecies/reasoning/... is
        # a misleading guess that has confused viewers and downstream tools (it
        # is not any one bird in the photo). The identification lives in the
        # per-bird region records (each with its own topSpecies + ranked
        # candidates); the capture carries only the verdict + metadata. Any
        # stale whole-image prediction fields were already stripped above.
        if regions or was_multi:
            if regions:
                _set_regions(desc, regions)
            # A stale single-bird dc:description/dc:subject from an earlier
            # owned run would be wrong for a multi capture; remove it when we
            # are the maintainer (--dc-fields opt-in), never foreign dc:*.
            if owned and getattr(cfg, "dc_fields", False):
                for stale in (list(_find(root, "//dc:description"))
                              + list(_find(root, "//dc:subject"))):
                    parent = stale.getparent()
                    if parent is not None:
                        parent.remove(stale)
        else:
            species = result.get("species", "unknown")
            confidence = float(result.get("confidence", 0.0))
            alts = [a for a in result.get("alternatives", []) if a]
            ranked = [species] + [a for a in alts if a and a != species]

            # keep only plausible entries in alternatives for the sidecar.
            # alternatives carry an approximate decaying confidence (the model
            # only gives a confidence for the top pick).
            confs = [confidence] + [
                max(0.05, round(confidence - 0.1 * (i + 1), 2))
                for i in range(len(ranked) - 1)
            ]

            _set_list(desc, "species", BIRD_NS, ranked, "Seq")
            _set_list(desc, "confidence", BIRD_NS,
                      [f"{c:.2f}" for c in confs], "Seq")
            _set_text(desc, "summary", BIRD_NS, " | ".join(
                f"{s} {c*100:.0f}%" for s, c in zip(ranked, confs)))
            _set_text(desc, "topSpecies", BIRD_NS, species)
            if scientific:
                _set_text(desc, "scientificName", BIRD_NS, scientific)
            if avibase_id:
                _set_text(desc, "avibaseId", BIRD_NS, avibase_id)
            if avibase_url:
                _set_text(desc, "avibaseUrl", BIRD_NS, avibase_url)
            _set_text(desc, "topConfidence", BIRD_NS, f"{confidence:.2f}")
            reasoning = result.get("reasoning", "")
            _set_text(desc, "reasoning", BIRD_NS, reasoning[:1000])

            # The group-partial pin (bird:status='partial') is consumed by this
            # identification — status becomes 'done' — and its user-confirmed
            # dwc:Taxon ladder is kept (never overridden; see the note above).

            if owned and getattr(cfg, "dc_fields", False):
                # dc:description (human readable) and dc:subject keywords - only
                # on sidecars birdid owns AND only when --dc-fields is given
                # (opt-in), so foreign captions/keywords are preserved either way.
                note = (f"{species} ({scientific}) {confidence*100:.0f}%"
                        if scientific else f"{species} ({confidence*100:.0f}%)")
                if alts:
                    note += "; alternatives: " + ", ".join(alts[:3])
                if reasoning:
                    note += f" - {reasoning}"
                if avibase_url:
                    note += f" | Avibase: {avibase_url}"
                _set_text(desc, "description", _nsmap()["dc"], note)

                # dc:subject -> Birds/<species> keywords (convenience for photo
                # software); non-bird subjects get Non-bird/<category> so they
                # stay separate. Only on owned sidecars (see above).
                kw_prefix = "Non-bird" if status == "non-bird" else "Birds"
                for old in _find(root, "//dc:subject"):
                    old.getparent().remove(old)
                subj = etree.SubElement(desc, f"{{{_nsmap()['dc']}}}subject")
                bag = etree.SubElement(subj, f"{{{_nsmap()['rdf']}}}Bag")
                seen = set()
                for s in ranked[:5]:
                    if s not in seen:
                        seen.add(s)
                        li = etree.SubElement(bag, f"{{{_nsmap()['rdf']}}}li")
                        li.text = f"{kw_prefix}/{s}"

            # A multi-bird capture: per-bird region records (ranked candidate
            # lists + normalized boxes) + the standard mwg-rs box mirror.
            if regions:
                _set_regions(desc, regions)

    # canonical element order, regardless of whether this sidecar was merged
    # into an existing file (a re-run must not drift the layout)
    _canonicalize_desc(desc)

    # conventional XMP style: <?xpacket begin ...?> ... <?xpacket end='w'?> with
    # no XML declaration (matches ExifTool/IMatch, keeps the OS file-type
    # detection from flipping to "XML document")
    _write_xmp(sidecar, root)


def _photo_for_sidecar(sidecar: Path) -> Path | None:
    """The capture's primary photo file for a sidecar (to read Artist)."""
    if not sidecar.parent.is_dir():
        return None
    stem = sidecar.stem
    cands = [p for p in sidecar.parent.iterdir()
             if p.is_file() and p.stem == stem and p.suffix.lower() in ALL_EXTS]
    if not cands:
        return None
    for p in cands:
        if p.suffix.lower() in VIEWABLE_EXTS:
            return p
    return cands[0]


def _version_tuple(v: str) -> tuple[int, ...]:
    """'1.10.2' -> (1, 10, 2) for numeric comparison (a naive string '<'
    would mis-order e.g. 1.9.0 vs 1.10.0)."""
    out = []
    for part in str(v or "").split("."):
        try:
            out.append(int(part))
        except ValueError:
            out.append(0)
    return tuple(out)


# Skip reporting for --upgrade-sidecars. Each reason a sidecar is passed over
# maps to a short label; reasons in _SKIP_DETAIL_REASONS also get a per-file
# console line (the genuinely interesting cases), while the rest are counted
# only — "already-current" is the normal outcome and can be thousands of files.
_SKIP_LABELS = {
    "already-current": "already current",
    "not-bird": "not a birdid sidecar",
    "unreadable": "unreadable sidecar",
    "write-error": "write error",
    "nothing-to-write": "nothing to write",
}
_SKIP_DETAIL_REASONS = ("not-bird", "unreadable", "write-error", "nothing-to-write")


def _rel_display(root: Path, path: Path) -> str:
    """Path as shown in console output: relative to the scanned root."""
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


class _UpgradeReport:
    """Plain-text reporter for --upgrade-sidecars (no curses): inline progress
    lines plus a per-reason skip breakdown and per-file skip details.

    ``progress`` mirrors ``TUI.progress``'s non-curses branch so the output
    convention is identical to the main run: an in-place '\\r[label] i/N pct%'
    line on a real terminal, one newline-terminated line per update when piped.
    """

    def __init__(self):
        self.skip_reasons: dict[str, int] = {}
        self.skip_lines: list[tuple[str, str]] = []   # (path, human text)

    def progress(self, stage: str, done: int, total: int, message: str = ""):
        label = stage or "step"
        pct = f"{100.0 * done / total:3.0f}%" if total else "?"
        if sys.stdout.isatty():
            print(f"\r[{label}] {done}/{total} {pct}   ", end="", flush=True)
            if total and done >= total:
                print(flush=True)   # finish the line once the step completes
        else:
            print(f"[{label}] {done}/{total} {pct}", flush=True)

    def plain_line(self, text):
        print(text, flush=True)

    def skip(self, path: str, reason: str, text: str):
        """Record a skipped sidecar: reason count, plus a per-file line for the
        non-trivial reasons."""
        self.skip_reasons[reason] = self.skip_reasons.get(reason, 0) + 1
        if reason in _SKIP_DETAIL_REASONS:
            self.skip_lines.append((path, text))


def _bird_tax_fix(tree, hierarchy) -> dict | None:
    """The canonical bird top ranks for a CONFIRMED sidecar, or None when it is
    not a confirmed eBird-resolvable bird.

    Evidence of bird-ness: the sidecar must carry ``bird:confirmed`` (a real
    user verdict — that tag is the source of truth and is never touched here)
    AND a scientific name (dwc:Taxon > dwc:scientificName, falling back to
    bird:scientificName) that resolves in the eBird taxonomy hierarchy. When
    both hold, the species IS a bird and its DarwinCore top ranks must be
    Animalia / Chordata / Aves; that ladder is returned. Otherwise (no
    confirmation, no name, or a non-bird like a mammal/human) returns None —
    the repair never asserts a non-bird. Only inspects the dwc block and the
    bird:scientificName provenance field. ``tree`` is the whole XMP root, so a
    dwc block living in its own rdf:Description is found too."""
    if not [el for el in _find(tree, "//bird:confirmed")
            if el.text and el.text.strip()]:
        return None
    sci = ""
    tax_els = _find(tree, "//dwc:Taxon")
    if tax_els:
        el = tax_els[0].find(f"{{{DWC_NS}}}scientificName")
        if el is not None and el.text and el.text.strip():
            sci = el.text.strip()
    if not sci:
        for el in _find(tree, "//bird:scientificName"):
            if el.text and el.text.strip():
                sci = el.text.strip()
                break
    if not sci or sci.lower() not in hierarchy:
        return None
    return {"kingdom": "Animalia", "phylum": "Chordata", "class": "Aves"}


def _bird_tax_rank_el(tree, rank):
    """The first dwc Taxon's element for ``rank`` (kingdom/phylum/class), or
    None when there is no dwc block (a missing ladder is never added)."""
    tax_els = _find(tree, "//dwc:Taxon")
    if not tax_els:
        return None
    return tax_els[0].find(f"{{{DWC_NS}}}{rank}")


def upgrade_sidecars(root: Path, data_dir: Path | None = None,
                     report=None, nearby_window: timedelta | None = None,
                     repair_taxonomy: bool = False,
                     tracks_dir: Path | str | list | None = None,
                     no_track_gpx: bool = False,
                     ) -> tuple[int, int]:
    """Bring every bird sidecar under `root` up to the current PIPELINE_VERSION.

    A sidecar needs upgrading when it carries bird data AND was written by an
    older pipeline (``bird:pipelineVersion`` < the current one) OR a definitive
    capture time (``exif:DateTimeOriginal``) can actually be written OR a real
    GPS position (embedded / tracker / nearby) would actually change it. For
    each such sidecar the sibling photo's EXIF is read; the definitive capture
    time, the resolved GPS position with its altitude and reverse-geocoded
    place names / nearest eBird hotspot are (re)written, then
    ``bird:pipelineVersion`` is bumped to the current value. GPS resolution
    uses the same chain as a fresh run (one batched EXIF read + auto-detected
    track files + the time-adjacent nearby fallback), so older sidecars gain
    their coordinates in the backfill.

    FROZEN-SAFE: a user-confirmed sidecar is never rewritten by a normal run
    (``write_sidecar`` early-returns), but this EXPLICIT upgrade pass writes only
    the capture-time + GPS/location fields + pipelineVersion on it — never a
    verdict or an identification. Capture time and coordinates are fixed facts
    the confirmation did not set, and the version bump is what stops the pass
    re-processing the same files forever. A sidecar that cannot be read or has
    no sibling photo is skipped, never fatal.

    ``report`` (optional) is an object with ``progress(stage, done, total,
    message)``, ``plain_line(text)`` and ``skip(path, reason, text)`` methods
    that surfaces live progress and per-file skip details; when omitted the
    pass runs silently but still returns the ``(upgraded, skipped)`` counts.
    ``nearby_window`` (optional timedelta) enables the time-adjacent GPS
    fallback for GPS-less photos, exactly like a fresh run. Skips are tallied
    per reason — "already-current" (nothing actionable to write: version
    current and no real position/time change), "not-bird" (foreign XMP),
    "unreadable" (parse failure), "write-error" and "nothing-to-write" — and
    the non-trivial ones are reported per file.

    ``repair_taxonomy`` (opt-in, default False) additionally corrects the
    DarwinCore taxonomy of CONFIRMED birds: when a sidecar carries
    ``bird:confirmed`` and its scientific name resolves in the eBird taxonomy
    (i.e. the species IS a bird), the dwc Taxon's kingdom/phylum/class are
    forced to the canonical Animalia/Chordata/Aves. It corrects only
    present-but-wrong values and NEVER touches ``bird:confirmed`` (which stays
    the source of truth) or any other field. Deliberately off by default so a
    plain upgrade run never changes taxonomy unless asked to.

    Returns ``(upgraded, skipped)``.
    """
    current = _version_tuple(PIPELINE_VERSION)
    upgraded = 0
    skipped = 0
    # Bird-ness evidence for the opt-in taxonomy repair: the eBird hierarchy
    # (sci name -> order/family) is loaded once when repair was requested; a
    # name resolving there is a bird. Without it (no taxonomy file) the repair
    # has no evidence and simply does nothing.
    tax_path = find_taxonomy(data_dir) if repair_taxonomy else None
    hierarchy = load_taxonomy_hierarchy(tax_path) if tax_path else {}

    def _skip(sidecar: Path, reason: str, detail: str = ""):
        nonlocal skipped
        skipped += 1
        if report is not None:
            label = _SKIP_LABELS.get(reason, reason)
            text = f"{label}{f' ({detail})' if detail else ''}"
            report.skip(_rel_display(root, sidecar), reason, text)

    # First pass: parse every sidecar, classify it, and collect the bird ones
    # with their sibling photo. EXIF for ALL of them is read in one batch below
    # (not just the eligible ones) — the folder-mean / tracker / nearby GPS
    # resolution then mirrors a fresh run's, where nearby needs the GPS of
    # already-current neighbours too.
    sidecars: list[Path] = []
    photo_map: dict[Path, Path | None] = {}
    scanned = sorted(root.rglob("*.xmp"))
    for i, sidecar in enumerate(scanned, 1):
        if report is not None:
            report.progress("scan", i, len(scanned), _rel_display(root, sidecar))
        try:
            tree = _xmp_tree(sidecar)
            if tree is None:
                _skip(sidecar, "unreadable", "could not parse XMP")
                continue
            descs = _find(tree, "//rdf:Description")
            if not descs:
                _skip(sidecar, "unreadable", "no rdf:Description block")
                continue
            # Bird-ness spans the WHOLE sidecar, not the first block: ExifTool
            # (the viewer's confirm writer) scatters namespaces over several
            # rdf:Description blocks, so the bird: block can be 3rd (after
            # Iptc4xmpCore/aux) — a plain descs[0] check would wrongly reject
            # a valid birdid sidecar as "not a birdid sidecar". _bird_desc
            # finds the block that carries bird:* (falls back to descs[0] for
            # genuinely foreign XMP, so real non-bird files are still skipped).
            desc = _bird_desc(tree)
            has_bird = any(el.tag.startswith(f"{{{BIRD_NS}}}")
                           for el in desc)
            if not has_bird:
                _skip(sidecar, "not-bird", "no bird:* tags")
                continue
            sidecars.append(sidecar)
            photo_map[sidecar] = _photo_for_sidecar(sidecar)
        except Exception as e:  # noqa: BLE001 - one bad sidecar must not abort the pass
            _skip(sidecar, "unreadable", f"parse error: {e}")
    photos = [p for p in photo_map.values() if p is not None]
    on_progress = None
    if report is not None and photos:
        on_progress = lambda done, total: report.progress("exif", done, total)
    meta_map = read_exif_batch(photos, on_progress=on_progress) if photos else {}
    dir_gps = compute_dir_gps(meta_map)
    tracker_map, _tracker_notes = (
        build_tracker_registry(photos, meta_map, tracks_dir=tracks_dir)
        if photos else ({}, []))
    track_collector = _FolderTrackCollector(tracker_map)
    nearby_map = compute_nearby_gps(meta_map) if nearby_window else {}

    # Second pass: eligibility is EXIF-informed — only a sidecar that would
    # actually change is rewritten. A photo whose time has no timezone evidence
    # and whose GPS is already recorded is genuinely done (counted as
    # already-current), never a misleading "nothing to write".
    for i, sidecar in enumerate(sidecars, 1):
        if report is not None:
            report.progress("upgrade", i, len(sidecars), _rel_display(root, sidecar))
        try:
            tree = _xmp_tree(sidecar)
            if tree is None:
                _skip(sidecar, "unreadable", "could not parse XMP")
                continue
            descs = _find(tree, "//rdf:Description")
            if not descs:
                _skip(sidecar, "unreadable", "no rdf:Description block")
                continue
            # Same scattered-block handling as the scan pass: bird:pipelineVersion
            # (and the writes below) must go to the block that carries bird:*,
            # never the first block (Iptc4xmpCore/aux) of an ExifTool-rewritten
            # sidecar.
            desc = _bird_desc(tree)
            ver_el = desc.find(f"{{{BIRD_NS}}}pipelineVersion")
            ver = (ver_el.text or "").strip() if ver_el is not None else ""
            photo = photo_map[sidecar]
            meta = meta_map.get(str(photo.resolve()), {}) if photo else {}
            lat, lon, gps_src, alt = resolve_location(
                photo, meta, dir_gps, tracker_map, nearby_map,
                nearby_window) if photo else (None, None, "none", None)
            if photo is not None:
                track_collector.add(photo, meta, lat, lon, gps_src, alt)
            dt_utc = meta.get("datetime_utc")
            old_dt = desc.find(f"{{{EXIF_NS}}}DateTimeOriginal")
            old_dt_text = (old_dt.text or "") if old_dt is not None else ""
            # Would the definitive time change? (write when resolvable, drop a
            # stale value when the photo no longer provides timezone evidence —
            # only when a sibling photo was actually read: without it we have no
            # proof the time is stale, so an unbacked sidecar is left untouched.)
            time_changes = bool(dt_utc and old_dt_text != dt_utc) \
                or (photo is not None and old_dt is not None and not dt_utc)
            # Would a real GPS position change the sidecar? (compare the exact
            # value we would write against what is already there.)
            lat_s, lon_s = _gps_xmp_pair(lat, lon)
            cur_lat = desc.find(f"{{{EXIF_NS}}}GPSLatitude")
            gps_changes = (gps_src in _GPS_SOURCES and lat_s is not None
                           and (cur_lat is None or (cur_lat.text or "") != lat_s))
            # v1.4.0 shot-metadata backfill: would the sidecar gain a rating /
            # label / camera / photographer it does not carry yet? fill-if-absent
            # (an existing value, even a cleared one, is respected).
            shot_changes = _shot_backfill_needed(
                descs, meta.get("rating"), meta.get("label"),
                meta.get("camera"), meta.get("photographer"))
            # Would the opt-in DarwinCore taxonomy repair change anything? Only
            # a present-but-different kingdom/phylum/class is corrected (a
            # missing dwc ladder is left as it is, and bird:confirmed is never
            # touched).
            tax_fix = _bird_tax_fix(tree, hierarchy) if hierarchy else None
            tax_changes = False
            if tax_fix:
                tax_changes = any(
                    (lambda el: el is not None
                     and (el.text or "").strip() != want)(
                        _bird_tax_rank_el(tree, rank))
                    for rank, want in tax_fix.items())
            if not (_version_tuple(ver) < current or time_changes or gps_changes
                    or shot_changes or tax_changes):
                _skip(sidecar, "already-current")
                continue
            # Write: time, GPS/geolocation/hotspot, version.
            changed = False
            if dt_utc:
                if old_dt_text != dt_utc:
                    _set_text(desc, "DateTimeOriginal", EXIF_NS, dt_utc)
                    changed = True
            elif old_dt is not None and photo is not None:
                # The photo no longer resolves a definitive time: drop the stale
                # value instead of keeping a field that no longer matches EXIF
                # (only when a sibling photo was read — an unbacked sidecar's
                # time is left alone, there is no proof it is stale).
                desc.remove(old_dt)
                changed = True
            # GPS + reverse geocoding + hotspot backfill (frozen-safe fixed
            # facts, exactly the fields a fresh run would write).
            before = {el.tag: (el.text or "") for el in desc
                      if el.tag in _GPS_MANAGED_TAGS}
            _write_gps_fields(descs, desc, lat, lon, gps_src, alt, data_dir)
            after = {el.tag: (el.text or "") for el in desc
                     if el.tag in _GPS_MANAGED_TAGS}
            if before != after:
                changed = True
            # v1.4.0 shot-metadata backfill: the rating/label/camera/photographer
            # the sidecar does not carry yet (fill-if-absent — an existing value
            # is respected, so this is additive-only on an upgrade pass). These
            # upgrade sidecars are birdid-owned (they carry bird:* tags), so the
            # managed form is used for camera/photographer exactly like a fresh
            # run's.
            shot_tags = _SHOT_MANAGED_TAGS | {
                f"{{{XMP_NS}}}Rating", f"{{{XMP_NS}}}Label"}
            shot_before = {el.tag: (el.text or "") for el in desc
                           if el.tag in shot_tags}
            _write_rating_label(descs, desc, meta.get("rating"), meta.get("label"))
            _write_shot_fields(descs, desc, meta.get("camera"),
                               meta.get("photographer"), False)
            shot_after = {el.tag: (el.text or "") for el in desc
                          if el.tag in shot_tags}
            if shot_before != shot_after:
                changed = True
            if ver != PIPELINE_VERSION:
                _set_text(desc, "pipelineVersion", BIRD_NS, PIPELINE_VERSION)
                changed = True
            # Opt-in DarwinCore taxonomy repair: force the canonical bird top
            # ranks on present-but-wrong dwc values only. bird:confirmed and
            # every other field are untouched.
            if tax_fix:
                for rank, want in tax_fix.items():
                    el = _bird_tax_rank_el(tree, rank)
                    if el is not None and (el.text or "").strip() != want:
                        el.text = want
                        changed = True
            if changed:
                _write_xmp(sidecar, tree)
                upgraded += 1
            else:
                _skip(sidecar, "nothing-to-write",
                      "no capture time or GPS resolved from the photo")
        except Exception as e:  # noqa: BLE001 - one bad sidecar must not abort the pass
            _skip(sidecar, "write-error", f"{e}")
    # Per-folder GPX track output (track-builder parity): the backfill also
    # produces the `<folder>/<folder>.gpx` artifact when a track was assigned.
    if not no_track_gpx:
        for line in track_collector.emit(dry_run=False):
            if report is not None:
                report.plain_line(line)
    return upgraded, skipped


def read_artist(path: Path | None) -> str:
    """Photographer name from the photo's Artist / Creator metadata, or ''.

    ``dwc:recordedBy`` (the photographer) is only filled from data birdid can
    actually read off the capture — never invented. The user-confirmation flow
    writes the mirror whenever a confirmation is set, and the photographer is
    the one place a name is legitimately known (the person behind the camera).
    """
    if not path or not path.exists():
        return ""
    cmd = ["exiftool", "-json", "-Artist", "-XMP-dc:Creator", str(path)]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
        if not out.strip():
            return ""
        d = json.loads(out)[0]
        for tag in ("Artist", "Creator"):
            v = d.get(tag)
            if v and str(v).strip():
                return str(v).strip().lstrip("\ufeff© \t")
    except (subprocess.TimeoutExpired, FileNotFoundError, json.JSONDecodeError,
            IndexError, KeyError):
        pass
    return ""


def load_taxonomy_hierarchy(path: Path | None) -> dict[str, tuple[str, str]]:
    """sci-name (lowercased) -> (order, family) from either eBird taxonomy
    format. The v2023 eBird API file carries them as ORDER / FAMILY_SCI_NAME;
    the Clements v2026 integrated checklist as order / family. An unreadable or
    missing file yields an empty map (order/family are then omitted from the
    DarwinCore mirror rather than guessed). (Result cached per file+mtime; see
    _cached_loader.)"""
    return _cached_loader(path, _load_taxonomy_hierarchy_uncached)


def _load_taxonomy_hierarchy_uncached(path: Path | None) -> dict[str, tuple[str, str]]:
    """Sci-name (lowercased) -> (order, family) from either eBird taxonomy
    format. Handles both the eBird API v2023 CSV (uppercase SCIENTIFIC_NAME /
    CATEGORY / ORDER / FAMILY_SCI_NAME) and the Clements v2026 integrated
    checklist (lowercase scientific name / category / order / family), exactly
    like `_load_taxonomy_uncached` does for the common-name map."""
    hier: dict[str, tuple[str, str]] = {}
    if not path:
        return hier
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if not row:
                    continue
                if row.get("SCIENTIFIC_NAME") is not None:   # eBird API v2023
                    sci = (row.get("SCIENTIFIC_NAME") or "").strip()
                    if (row.get("CATEGORY") or "").strip() != "species":
                        continue
                    order = (row.get("ORDER") or "").strip()
                    family = (row.get("FAMILY_SCI_NAME") or "").strip()
                else:                                       # Clements v2026
                    sci = (row.get("scientific name") or "").strip()
                    if (row.get("category") or "").strip() != "species":
                        continue
                    order = (row.get("order") or "").strip()
                    family = (row.get("family") or "").strip()
                if not sci:
                    continue
                if " (" in family:      # "Paridae (Tits, Chickadees, ...)" -> "Paridae"
                    family = family.split(" (", 1)[0].strip()
                hier[sci.lower()] = (order, family)
    except OSError:
        pass
    return hier


def _set_dwc_mirror(desc, *, species, scientific="", photographer="",
                    order="", family="", verbatim="", group_ladder=None,
                    partial=False, freeze=True, bird=False):
    """Write (or, with ``species=None``, clear) the DarwinCore mirror of a
    user confirmation, as the standard ExifTool-readable nested block:

        dwc:Occurrence     -> dwc:recordedBy (photographer)
        dwc:Identification -> dwc:dateIdentified, dwc:identificationVerificationStatus
                              (= DWC_CONFIRM_STATUS), dwc:verbatimIdentification
        dwc:Taxon          -> dwc:kingdom/phylum/class/order/family/genus/
                              specificEpithet/scientificName/vernacularName

    ``dwc:identifiedBy`` is deliberately NOT written: birdid has no record of
    who assigned the taxon, so a name there would be an unfounded claim (the
    user only wants it present when that data is actually known). ``recordedBy``
    is only written when the photographer is actually readable off the photo.

    ``freeze=False`` writes the block WITHOUT the
    ``identificationVerificationStatus`` freeze marker. Used by the
    per-region confirm path when the PRIMARY region is confirmed but other
    regions remain unconfirmed: the capture-level dwc reflects the verified
    primary subject, yet the capture must stay re-runnable for ``--multi``
    (which re-classifies the unconfirmed regions). Once EVERY region is
    confirmed the capture is fully done and a normal confirmation (freeze=True,
    via ``_set_confirmed``) is written instead.

    For a species the eBird taxonomy cannot place (e.g. a BioCLIP tree-of-life
    label like "Cat"), the class is NOT assumed to be Aves: ``group_ladder``
    carries the user-confirmed group ladder (a group-partial pin, captured by
    the caller before the pin is consumed), and its kingdom/phylum/class are
    kept, so the confirmation COMPLETES the user's ladder instead of overriding
    it. (A species resolvable in eBird is a bird and is written as Aves.)

    On unconfirm the whole block is removed so the ``verified`` claim can't go
    stale; on a re-confirm the block is refreshed in place.
    """
    from lxml import etree
    rdf = _nsmap()["rdf"]
    # refresh/clear: drop any existing dwc block first. The dwc mirror can
    # live in its OWN <rdf:Description> (some XMP writers split namespaces
    # across description elements) rather than under `desc`, so clear the
    # WHOLE document - otherwise a stale dwc:identificationVerificationStatus
    # survives an un-confirm and keeps the record frozen (sidecar_frozen).
    for tag in ("Occurrence", "Identification", "Taxon"):
        for el in _find(desc, f"//dwc:{tag}"):
            el.getparent().remove(el)
    if not species:
        return

    def res(tag):
        el = etree.SubElement(desc, f"{{{DWC_NS}}}{tag}")
        el.set(f"{{{rdf}}}parseType", "Resource")
        return el

    if photographer:
        occ = res("Occurrence")
        etree.SubElement(occ, f"{{{DWC_NS}}}recordedBy").text = photographer

    ident = res("Identification")
    etree.SubElement(ident, f"{{{DWC_NS}}}dateIdentified").text = (
        datetime.today().strftime("%Y-%m-%d"))
    # A GROUP-partial pin deliberately omits the identificationVerificationStatus
    # freeze marker (it is NOT a final human verdict — birdid must still re-run
    # the capture, prefixed to the group). A full species confirmation writes it.
    # `freeze=False` (the per-region primary-confirm path, see docstring) also
    # omits it: the capture is not fully done until every region is confirmed.
    if not partial and freeze:
        etree.SubElement(ident, f"{{{DWC_NS}}}identificationVerificationStatus").text = (
            DWC_CONFIRM_STATUS)
    if verbatim:
        etree.SubElement(ident, f"{{{DWC_NS}}}verbatimIdentification").text = verbatim

    tax = res("Taxon")
    # A species resolvable in the eBird taxonomy is a bird -> Aves. Anything
    # else ("Cat" is a ToL label, not in eBird) is NEVER asserted to be a bird:
    # keep the user-confirmed group ladder (from the partial pin — a coarse
    # class-only group OR an "other" rank like the order Squamata), or write no
    # class at all. A group ladder that already carries a kingdom wins over the
    # Aves default ONLY for non-birds (Human / Homo sapiens — a complete
    # species that is deliberately not a bird); a species that resolves in the
    # eBird taxonomy is ALWAYS a bird, so `bird` forces the canonical top three
    # ranks over any stale ladder (e.g. an insect group pin left by an earlier
    # coarse pass — the confirmation's dwc mirror must not carry a wrong class).
    gl = group_ladder or {}
    if scientific and (bird or not gl.get("kingdom")):
        ladder = {"kingdom": "Animalia", "phylum": "Chordata", "class": "Aves",
                  "order": order, "family": family, "genus": ""}
    else:
        ladder = {"kingdom": gl.get("kingdom", "Animalia" if scientific else ""),
                  "phylum": gl.get("phylum", "Chordata" if scientific else ""),
                  "class": gl.get("class", "Aves" if scientific else ""),
                  "order": gl.get("order", "") or order,
                  "family": gl.get("family", "") or family,
                  "genus": gl.get("genus", "")}
    for local, val in (("kingdom", ladder["kingdom"]),
                       ("phylum", ladder["phylum"]),
                       ("class", ladder["class"]),
                       ("order", ladder["order"]),
                       ("family", ladder["family"]),
                       ("genus", ladder["genus"])):
        if val:
            etree.SubElement(tax, f"{{{DWC_NS}}}{local}").text = val
    if scientific:
        parts = scientific.split()
        if len(parts) >= 2:
            etree.SubElement(tax, f"{{{DWC_NS}}}genus").text = parts[0]
            etree.SubElement(tax, f"{{{DWC_NS}}}specificEpithet").text = parts[1]
        etree.SubElement(tax, f"{{{DWC_NS}}}scientificName").text = scientific
    if species:
        etree.SubElement(tax, f"{{{DWC_NS}}}vernacularName").text = species


def _set_confirmed(sidecar: Path, species: str | None, scientific: str = "",
                   *, photographer: str = "", order: str = "", family: str = "",
                   verbatim: str = "", ladder: dict | None = None,
                   avibase_id: str = "", avibase_url: str = "",
                   bird: bool = False):
    """Set (or, with ``species=None``, clear) the user-confirmation flag on a
    sidecar, preserving every other element (foreign fields included).

    Setting a confirmation also aligns the species fields to the confirmed pick
    so the sidecar is self-consistent: ``bird:species`` becomes a single-entry
    list, ``topSpecies``/``topConfidence``/``summary`` reflect the confirmed
    species (100% - the user has verified it) and ``status`` becomes 'done'.
    The confirmation is what freezes the record: once ``bird:confirmed`` is
    set, birdid never re-writes the sidecar (see write_sidecar /
    classify_capture). Clearing it (``species=None``) only removes the flag and
    leaves the species fields as they are.

    When the confirmed species resolves to an Avibase entry, its link is
    written (``avibase_id``/``avibase_url``), replacing the pre-confirm
    suggestion's link; when none is resolved the existing link is left in
    place — confirming must never delete the Avibase link, only update it to
    the confirmed species when there is one (matches the viewer's confirm).

    A confirmation additionally mirrors the pick as a standard DarwinCore XMP
    block (see ``_set_dwc_mirror``) so generic photo software that knows
    nothing about the ``bird`` namespace can read the verified species.
    ``photographer`` (from the photo's Artist) fills ``dwc:recordedBy`` only
    when actually known; ``dwc:identifiedBy`` is never written (birdid has no
    record of who assigned the taxon)."""
    from lxml import etree
    root = _xmp_tree(sidecar)
    desc = _bird_desc(root)
    if species is None:
        # --unconfirm removes the CAPTURE-LEVEL flag from EVERY top-level
        # rdf:Description: ExifTool scatters a sidecar's namespaces over
        # several blocks, so the flag can live in any of them — a plain
        # descs[0] clear leaves the real one behind in the later bird block
        # (the reported multi-bird unconfirm bug). The dwc mirror is cleared
        # across the whole document by _set_dwc_mirror's //dwc: sweep.
        for d in _top_descs(root):
            for el in d.findall(f"{{{BIRD_NS}}}confirmed"):
                d.remove(el)
        _set_dwc_mirror(desc, species=None)
    else:
        # Completing a group-partial (no bird:confirmed yet): the dwc:Taxon
        # block, if any, is the user-confirmed GROUP ladder — a coarse
        # class-only pin OR an "other" rank pin (order/family/genus, e.g. the
        # order Squamata for a snake). Capture it BEFORE setting
        # bird:confirmed below, so a species the eBird taxonomy can't place
        # (e.g. the BioCLIP ToL label "Cat") is confirmed in its user-confirmed
        # group instead of being forced into Aves — user-confirmed taxonomy is
        # monotonic (a model run or a later confirm may ADD to it, never
        # override it). An explicit `ladder` (a coarse group with a complete
        # species — Human / Homo sapiens) wins over the auto-capture.
        group_ladder = {}
        if ladder is not None:
            group_ladder = ladder
        elif not [el for d in _top_descs(root)
                  for el in d.findall(f"{{{BIRD_NS}}}confirmed")]:
            tax_els = desc.findall(f"{{{DWC_NS}}}Taxon")
            if tax_els:
                for rank in ("kingdom", "phylum", "class", "order", "family", "genus"):
                    for el in tax_els[0].findall(f"{{{DWC_NS}}}{rank}"):
                        if el.text and el.text.strip():
                            group_ladder[rank] = el.text.strip()
                            break
        _set_list(desc, "species", BIRD_NS, [species], "Seq")
        _set_list(desc, "confidence", BIRD_NS, ["1.00"], "Seq")
        _set_text(desc, "summary", BIRD_NS, f"{species} 100%")
        _set_text(desc, "topSpecies", BIRD_NS, species)
        _set_text(desc, "topConfidence", BIRD_NS, "1.00")
        if scientific:
            _set_text(desc, "scientificName", BIRD_NS, scientific)
        # The confirmed species's Avibase link (when it resolves to one): write
        # it in place of the pre-confirm suggestion's link. When nothing was
        # resolved (a group/rank/non-bird, or a species with no Avibase entry)
        # the existing link is left untouched — confirming never deletes it.
        if avibase_id:
            _set_text(desc, "avibaseId", BIRD_NS, avibase_id)
        if avibase_url:
            _set_text(desc, "avibaseUrl", BIRD_NS, avibase_url)
        _set_text(desc, "confirmed", BIRD_NS, species)
        _set_text(desc, "status", BIRD_NS, "done")
        _set_dwc_mirror(desc, species=species, scientific=scientific,
                        photographer=photographer, order=order, family=family,
                        verbatim=verbatim, group_ladder=group_ladder,
                        bird=bird)
    _canonicalize_desc(desc)
    _write_xmp(sidecar, root)


# --------------------------------------------------------------------------
# Manifest (resume-safe)
# --------------------------------------------------------------------------

def load_manifest(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            pass
    return {}


def save_manifest(path: Path, manifest: dict):
    path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))


def _low_confidence_review(manifest: dict) -> list[tuple[float, str, str]]:
    """Sorted (confidence, species, folder/stem) list of low-confidence
    captures from the manifest, least-confident first. Used for the review
    summary and for the in-TUI rerun offer. Tolerant of a hand-edited manifest
    (a non-numeric confidence is treated as 0.0 rather than crashing the end
    summary)."""
    rows: list[tuple[float, str, str]] = []
    for k, e in manifest.items():
        if e.get("status") != "low-confidence":
            continue
        try:
            conf = float(e.get("confidence", 0.0))
        except (TypeError, ValueError):
            conf = 0.0
        rows.append((conf, e.get("species", "?"),
                     Path(k).parent.name + "/" + Path(k).stem))
    return sorted(rows, key=lambda t: t[0])


# Coarse "not a bird" groups — mirrors NOT_BIRD_GROUPS in the viewer. A
# ``--confirm`` of one of these is a GROUP-PARTIAL pin, not a species
# confirmation: the user pinned the group (mammal / fungus / ...) but not the
# species, so the record gets bird:status='partial' + the group's dwc:Taxon
# ladder and deliberately NO freeze markers (bird:confirmed +
# identificationVerificationStatus), keeping it re-runnable for a later
# identification narrowed to that group. Keys are the compact pipeline
# categories (BioCLIP "a photo of a mammal" -> "mammal").
GROUP_LADDERS = {
    "mammal":    {"label": "Mammal",    "verbatim": "mammal",
                  "ladder": {"kingdom": "Animalia", "phylum": "Chordata", "class": "Mammalia"}},
    "reptile":   {"label": "Reptile",   "verbatim": "reptile",
                  "ladder": {"kingdom": "Animalia", "phylum": "Chordata", "class": "Reptilia"}},
    "amphibian": {"label": "Amphibian", "verbatim": "amphibian",
                  "ladder": {"kingdom": "Animalia", "phylum": "Chordata", "class": "Amphibia"}},
    "insect":    {"label": "Insect",    "verbatim": "insect",
                  "ladder": {"kingdom": "Animalia", "phylum": "Arthropoda", "class": "Insecta"}},
    "spider":    {"label": "Spider",    "verbatim": "spider",
                  "ladder": {"kingdom": "Animalia", "phylum": "Arthropoda", "class": "Arachnida"}},
    "fish":      {"label": "Fish",      "verbatim": "fish",
                  "ladder": {"kingdom": "Animalia", "phylum": "Chordata", "class": "Actinopterygii"}},
    "plant":     {"label": "Plant",     "verbatim": "plant",
                  "ladder": {"kingdom": "Plantae", "phylum": "Tracheophyta", "class": "Magnoliopsida"}},
    "fungus":    {"label": "Fungus",    "verbatim": "fungus",
                  "ladder": {"kingdom": "Fungi", "phylum": "Basidiomycota", "class": "Agaricomycetes"}},
    "human":     {"label": "Human",     "verbatim": "human",
                  "ladder": {"kingdom": "Animalia", "phylum": "Chordata", "class": "Mammalia",
                             "order": "Primates", "family": "Hominidae", "genus": "Homo",
                             "epithet": "sapiens"}},
}


def coarse_group_for(name: str):
    """The coarse-group entry a ``--confirm`` name names, if any.

    Accepts the compact pipeline category ("mammal", "fungus"), the canonical
    label ("Mammal", "Fungus"), the BioCLIP prompt phrase ("a photo of a
    mammal"), and — for Human — the scientific name ("Homo sapiens"), all
    case- and whitespace-insensitive. Returns None for a real species name. A
    coarse group name is a GROUP pin: a partial (genus+epithet-less groups)
    or a full species confirmation (Human / Homo sapiens — the ladder reaches
    genus + epithet), never a frozen 'confirmed <group>' verdict.
    """
    n = " ".join((name or "").lower().split())
    if not n:
        return None
    if n == "homo sapiens":
        return GROUP_LADDERS["human"]   # the scientific name of the Human group
    for key, g in GROUP_LADDERS.items():
        if n in (key, g["label"].lower(),
                 f"a photo of a {key}", f"a photo of {key}"):
            return g
    return None


def _set_partial(sidecar: Path, label: str, *, photographer: str = "",
                 verbatim: str = "", ladder: dict | None = None):
    """Write a GROUP-partial pin: the user pinned the group (mammal / fungus /
    ...) but not the species. bird:status='partial' + the group's dwc:Taxon
    ladder, deliberately NO freeze markers (bird:confirmed and the dwc
    identificationVerificationStatus), so a later birdid run still re-identifies
    the capture prefixed to that group. Mirrors the viewer's group-confirm
    write (birdid.js groupConfirmPayload + exiftool.rs confirm_args partial).
    """
    from lxml import etree
    root = _xmp_tree(sidecar)
    desc = _bird_desc(root)
    # A partial is not a final verdict: clear any stale bird:confirmed left by
    # an earlier full confirmation (the dwc freeze flag is dropped by
    # _set_dwc_mirror's block refresh) from EVERY top-level rdf:Description —
    # an exiftool-scattered sidecar can carry the flag in any block.
    for d in _top_descs(root):
        for el in d.findall(f"{{{BIRD_NS}}}confirmed"):
            d.remove(el)
    _set_list(desc, "species", BIRD_NS, [label], "Seq")
    _set_list(desc, "confidence", BIRD_NS, ["1.00"], "Seq")
    _set_text(desc, "summary", BIRD_NS, f"{label} 100%")
    _set_text(desc, "topSpecies", BIRD_NS, label)
    _set_text(desc, "topConfidence", BIRD_NS, "1.00")
    _set_text(desc, "status", BIRD_NS, "partial")
    _set_dwc_mirror(desc, species=label, scientific="", photographer=photographer,
                    verbatim=verbatim, group_ladder=ladder, partial=True)
    _canonicalize_desc(desc)
    _write_xmp(sidecar, root)


# --------------------------------------------------------------------------
# DarwinCore auto-import (v1.5.0)
# --------------------------------------------------------------------------
# Photos identified in other DarwinCore-aware software (IMatch, Lightroom,
# digiKam, ...) carry a standard dwc:Identification / dwc:Taxon block that
# birdid previously froze-but-ignored: the freeze respected the external human
# verdict, but birdid never recorded WHICH species it was. Auto-import reads
# that block on every normal run and records the verdict birdid-style — a full
# identification (a species name present) is imported as a user confirmation
# (bird:confirmed, 100%), a species-less group ladder as a group-partial pin.
#
# The trigger deliberately does NOT require dwc:identificationVerificationStatus
# (most tools don't write it) — the presence of the identification itself is
# the trigger. A foreign identification WINS over birdid's own auto-verdict
# (done/low-confidence): it is a human's assignment made in another tool. It
# never overrides a birdid CONFIRMATION (bird:confirmed) — the caller only
# invokes this on sidecars that are not birdid-confirmed and not birdid
# group-partials. Resolution: eBird taxonomy first, then the viewer's optional
# Catalogue of Life store (_resolve_col_species); an unresolvable species is
# skipped (left as-is, never guessed).

def import_dwc_if_foreign(sidecar: Path, taxonomy: dict,
                          taxonomy_path: Path | None,
                          data_dir: Path | None,
                          manifest: dict | None = None,
                          col_store=None,
                          dry_run: bool = False) -> str | None:
    """Auto-import a foreign DarwinCore identification on ``sidecar``.

    Returns the imported status (``'confirmed'`` or ``'partial'``), or None
    when there is nothing importable. Reads the dwc block (any
    ``rdf:Description``):

      * a SPECIES name (``dwc:Taxon/dwc:scientificName`` or
        ``dwc:Identification/dwc:verbatimIdentification``) is resolved against
        the eBird taxonomy (falling back to the viewer's Catalogue of Life
        store) and imported as a CONFIRMATION (``_set_confirmed``); a coarse
        group name ("mammal", "a photo of a mammal") routes to the group pin;
        an unresolvable species is skipped (returns None).
      * a species-less ``dwc:Taxon`` ladder (kingdom/phylum/class/...) is
        imported as a GROUP-PARTIAL pin (``_set_partial``).

    ``dry_run`` inspects without writing — the would-be status is still
    returned so a dry run can list what would be imported. On a confirmed
    import the ``manifest`` (when given) records the capture as ``confirmed``,
    exactly like ``--confirm``. """
    # Never touch a sidecar birdid itself already owns: a user confirmation
    # (bird:confirmed) or a group-partial pin (bird:status='partial'). Those
    # are birdid's own records — a dwc block on them is birdid's OWN mirror
    # (or a stale foreign one that lost to a later local verdict). Only an
    # otherwise-uncommitted sidecar (no birdid verdict) is eligible. A
    # multi-bird capture is also exempt: its verdicts live per-region, not in
    # a whole-image dwc block, so a whole-image import could never match it.
    if (sidecar_confirmed(sidecar) or sidecar_status(sidecar) == "partial"
            or sidecar_multi(sidecar)):
        return None
    root = _xmp_tree(sidecar)
    verbatim = ""
    for el in _find(root, "//dwc:Identification/dwc:verbatimIdentification"):
        if el.text and el.text.strip():
            verbatim = el.text.strip()
            break
    sci = ""
    tax_els = _find(root, "//dwc:Taxon")
    ladder: dict[str, str] = {}
    if tax_els:
        el = tax_els[0].find(f"{{{DWC_NS}}}scientificName")
        if el is not None and el.text and el.text.strip():
            sci = el.text.strip()
        for rank in ("kingdom", "phylum", "class", "order", "family", "genus"):
            for el in tax_els[0].findall(f"{{{DWC_NS}}}{rank}"):
                if el.text and el.text.strip():
                    ladder[rank] = el.text.strip()
                    break
    if not (sci or verbatim or ladder):
        return None

    hier = load_taxonomy_hierarchy(taxonomy_path)
    avibase_sci, _avibase_common = load_avibase(data_dir) if data_dir else ({}, {})
    photographer = read_artist(_photo_for_sidecar(sidecar))

    # ---- a species name is a FULL identification -> import as confirmed ----
    if sci or verbatim:
        name = (sci or verbatim).strip()
        group = coarse_group_for(name)
        if group:
            # A coarse group: a complete-species group (Human / Homo sapiens)
            # is a full confirmation in its user-confirmed ladder; a species-
            # less group ("mammal") is a group-partial pin.
            gl = group["ladder"]
            if gl.get("genus") and gl.get("epithet"):
                scientific = f"{gl['genus']} {gl['epithet']}".strip()
                common = group["label"]
                ladder = {**ladder, **gl}
                if dry_run:
                    return "confirmed"
                _set_confirmed(sidecar, common, scientific,
                               photographer=photographer, verbatim=verbatim,
                               ladder=ladder, bird=False)
                if manifest is not None:
                    manifest.setdefault(str(sidecar), {})["confirmed"] = common
                return "confirmed"
            # species-less group -> partial pin
            if dry_run:
                return "partial"
            _set_partial(sidecar, group["label"], photographer=photographer,
                         verbatim=verbatim, ladder=gl)
            return "partial"

        common, scientific = normalize_species(name, taxonomy)
        col = None
        if not scientific:
            col = _resolve_col_species(col_store, name)
            if col:
                scientific = col[0]
                common = common if common and common.lower() != name.lower() else name
                ladder = {**ladder, **col[1]}
        if not scientific:
            return None    # unresolvable — leave the sidecar untouched

        order, family = hier.get(scientific.lower(), ("", ""))
        bird = bool(scientific.lower() in hier)
        if dry_run:
            return "confirmed"
        avibase_id = avibase_sci.get(scientific, "") if avibase_sci else ""
        avibase_url = f"{AVIBASE_URL}{avibase_id}" if avibase_id else ""
        _set_confirmed(sidecar, common or name, scientific,
                       photographer=photographer, order=order, family=family,
                       verbatim=verbatim, ladder=ladder or None,
                       avibase_id=avibase_id, avibase_url=avibase_url,
                       bird=bird)
        if manifest is not None:
            manifest.setdefault(str(sidecar), {})["confirmed"] = common or name
        return "confirmed"

    # ---- species-less dwc:Taxon ladder -> import as a group-partial pin ----
    if dry_run:
        return "partial"
    label = ladder.get("class") or ladder.get("phylum") or ladder.get("kingdom") \
        or ladder.get("order") or ladder.get("family") or "unknown group"
    _set_partial(sidecar, label, photographer=photographer, verbatim=verbatim,
                 ladder=ladder)
    return "partial"


def run_confirm(root: Path, photo: str | None, species: str | None,
                unconfirm: bool, manifest_path: Path, taxonomy: dict,
                taxonomy_path: Path | None = None,
                data_dir: Path | None = None,
                ) -> tuple[int, int, list[str]]:
    """Set or clear the user-confirmation flag (bird:confirmed) on sidecars.

    With ``photo`` (a capture base name) given, only that capture's sidecar is
    touched; otherwise every ``*.xmp`` sidecar under ``root`` is considered.
    ``--confirm`` normalises the species against the eBird taxonomy, writes
    ``bird:confirmed=<species>`` and aligns the species fields to the confirmed
    pick (single-entry list at 100%). ``--unconfirm`` removes the flag, leaving
    the species fields as they are. A confirmed sidecar is frozen - later
    birdid runs (incl. --force) never re-write it.

    When ``data_dir`` is given (the CLI passes it), the confirmed species's
    Avibase link is resolved from the bundled Clements v2026 checklist and
    written in place of the pre-confirm suggestion's link; a species with no
    Avibase entry keeps whatever link the sidecar already has — confirming
    never deletes the Avibase link, only updates it (matches the viewer).

    Each confirmation also writes a DarwinCore XMP mirror block (see
    ``_set_dwc_mirror``): ``dwc:recordedBy`` comes from the photo's Artist tag,
    ``dwc:identificationVerificationStatus`` is DWC_CONFIRM_STATUS, and the
    Taxon hierarchy (order/family) comes from the eBird taxonomy file when
    available (``taxonomy_path``, either format). ``dwc:identifiedBy`` is never
    written.

    Returns (touched, skipped, notes): ``touched`` sidecars modified, plus
    existing sidecars left alone (an unconfirm on a sidecar without the flag,
    or a confirm on one already carrying the same confirmation).
    """
    avibase_sci, avibase_common = load_avibase(data_dir) if data_dir else ({}, {})
    # `photo` is a capture base name matched against the sidecar's stem — but
    # captures are case-preserving (5M4_0217.xmp beside 5M4_0217.JPG), so match
    # case-insensitively: the viewer delegates region confirm/unconfirm with the
    # exact on-disk stem, but a CLI caller may type either case.
    sidecars = sorted(p for p in root.rglob("*.xmp") if p.is_file()
                      and (not photo or p.stem.lower() == photo.lower()))
    if not sidecars:
        raise ValueError(f"no sidecar(s) found under {root}"
                         + (f" for capture '{photo}'" if photo else ""))

    species_norm, scientific = "", ""
    if not unconfirm:
        species_norm, scientific = normalize_species(species or "", taxonomy)
        if species_norm == "unknown":
            raise ValueError(
                f"confirm: empty species - use e.g. --confirm 'Great Tit'")

    hier = load_taxonomy_hierarchy(taxonomy_path) if not unconfirm else {}
    verbatim = (species or "").strip() or species_norm
    # A --confirm of a coarse group name ("mammal", "fungus", "a photo of a
    # mammal", ...) is a GROUP-PARTIAL pin, not a species confirmation: the
    # user pinned the group but not the species. Route it to _set_partial
    # (bird:status='partial' + the group's dwc ladder, no freeze markers) so a
    # later run still identifies the capture prefixed to that group — the same
    # write the viewer's "Not a bird" group buttons make (CLI parity).
    group = coarse_group_for(species) if not unconfirm else None
    # A coarse group whose ladder reaches a complete species (genus + epithet —
    # only Human / Homo sapiens today) is a FULL confirmation, not a partial:
    # the whole taxonomic tree is pinned, so there is nothing finer to re-run.
    group_full = bool(group and group["ladder"].get("genus")
                      and group["ladder"].get("epithet"))
    group_scientific = (f"{group['ladder']['genus']} {group['ladder']['epithet']}".strip()
                        if group_full else "")

    touched = skipped = 0
    notes: list[str] = []
    if group is None and not unconfirm and scientific == "" and \
            species_norm.lower() not in {k.lower() for k in taxonomy}:
        # The model's label is a real name that simply has no English/common
        # name match in the bird taxonomy (e.g. a bioclip-2 "Cat" label vs. the
        # taxonomy's "Domestic Cat") - that is not a spelling error, so the
        # note says what actually happened instead of "check spelling". (A
        # coarse group name has no vernacular name by design, so it is skipped.)
        notes.append(
            f"  note: '{species_norm}' has no vernacular name associated to it "
            f"(the confirmation is stored as given)")
    manifest = load_manifest(manifest_path)
    for sidecar in sidecars:
        rel = f"{sidecar.parent.name}/{sidecar.stem}"
        cur = sidecar_confirmed(sidecar)
        if unconfirm:
            # --unconfirm must lift EITHER freeze marker: bird:confirmed or any
            # non-empty dwc identificationVerificationStatus (sidecar_frozen
            # covers both). _set_confirmed(sidecar, None) clears the dwc mirror
            # and removes bird:confirmed, so a dwc-only freeze is lifted too.
            # A MULTI-BIRD capture is frozen once EVERY per-region record is
            # confirmed (_regions_all_confirmed) — a state that can hold with NO
            # capture-level flag at all — so the whole-capture un-confirm must
            # ALSO drop every per-region verification: otherwise the region
            # markers survive, the capture still reads as fully done and --multi
            # keeps skipping it (the reported multi-bird un-confirm bug). The
            # region RECORDS (boxes + suggestions) are kept; only the per-bird
            # verdicts are cleared, so a later --multi re-identifies them.
            regions = _read_regions(sidecar)
            regions_confirmed = any(r.get("confirmed") for r in regions)
            if not cur and not sidecar_frozen(sidecar) and not regions_confirmed:
                skipped += 1
                continue
            _set_confirmed(sidecar, None)
            if regions_confirmed:
                for r in regions:
                    _clear_region_confirmation(r)
                _write_regions(sidecar, regions)
            m = manifest.get(str(sidecar))
            if m and "confirmed" in m:
                del m["confirmed"]
            notes.append(f"  {rel}: user-confirmed flag cleared"
                         + (" (every region un-confirmed too)"
                            if regions_confirmed else ""))
        elif group is not None:
            photographer = read_artist(_photo_for_sidecar(sidecar))
            if group_full:
                # Human / Homo sapiens — the group IS a complete species (the
                # ladder reaches genus + epithet), so it is a FULL confirmation,
                # not a partial: the whole taxonomic tree is pinned and the
                # record is frozen, exactly like confirming a real species.
                # bird=False: Homo sapiens is deliberately not a bird, so the
                # group ladder (Mammalia) must win over the Aves default.
                _set_confirmed(sidecar, group["label"], group_scientific,
                               photographer=photographer,
                               verbatim=group["verbatim"], ladder=group["ladder"],
                               bird=False)
                m = manifest.setdefault(str(sidecar), {})
                m["confirmed"] = group["label"]
                notes.append(f"  {rel}: confirmed as '{group['label']}' "
                             f"({group_scientific})"
                             + (f" (was '{cur}')" if cur else ""))
            else:
                # Coarse group -> partial pin (see GROUP_LADDERS). The sidecar's
                # current bird:confirmed is irrelevant: a partial is not a
                # verdict, so any stale confirmation is replaced by the pin.
                _set_partial(sidecar, group["label"], photographer=photographer,
                             verbatim=group["verbatim"], ladder=group["ladder"])
                m = manifest.setdefault(str(sidecar), {})
                if "confirmed" in m:
                    del m["confirmed"]   # a partial is not a confirmation
                notes.append(f"  {rel}: pinned as group '{group['label']}' (partial)")
        else:
            if cur == species_norm:
                skipped += 1
                continue
            order, family = hier.get(scientific.lower(), ("", ""))
            photographer = read_artist(_photo_for_sidecar(sidecar))
            avibase_url = avibase_url_for(avibase_sci, avibase_common,
                                          scientific, species_norm)
            avibase_id = avibase_url[len(AVIBASE_URL):] if avibase_url else ""
            # A scientific name only resolves here for species in the eBird
            # taxonomy — and every one of those is a bird, so its dwc mirror
            # must carry the canonical top ranks even if a stale coarse pin
            # (e.g. an insect group ladder) is sitting in the sidecar.
            bird = bool(scientific and scientific.lower() in hier)
            _set_confirmed(sidecar, species_norm, scientific,
                           photographer=photographer, order=order, family=family,
                           verbatim=verbatim,
                           avibase_id=avibase_id, avibase_url=avibase_url,
                           bird=bird)
            m = manifest.setdefault(str(sidecar), {})
            m["confirmed"] = species_norm
            notes.append(f"  {rel}: confirmed as '{species_norm}'"
                         + (f" (was '{cur}')" if cur else ""))
        touched += 1
    save_manifest(manifest_path, manifest)
    return touched, skipped, notes


# --------------------------------------------------------------------------
# Per-region confirmation (multi-bird captures)
# --------------------------------------------------------------------------
# A multi-bird capture's bird:regions records can be confirmed ONE AT A TIME
# (--confirm --region N): confirming a region writes ITS OWN DarwinCore-
# mirroring taxonomy + verification markers (the per-bird counterpart of the
# whole-capture dwc block), so the taxonomy of every bird is readable from the
# sidecar. The capture-level dwc block tracks the PRIMARY region (see
# _region_primary_index: area weighted by box centering): it is written from
# that region's confirmed species once the primary is
# confirmed, and removed when the primary is unconfirmed. The capture is
# FROZEN only once EVERY region is confirmed (see _set_capture_verified).

# The per-region tags of a confirmation (mirroring dwc:Taxon + dwc:
# Identification): written into the region's bird:* struct on confirm, read
# back by _read_regions, preserved by _set_regions.
_REGION_CONFIRM_FIELDS = (
    "confirmed", "dateIdentified", "identificationVerificationStatus",
    "scientificName", "kingdom", "phylum", "class", "order", "family",
    "genus", "specificEpithet",
)


def _region_primary_score(r: dict) -> float:
    """Prominence of a region as the likely PRIMARY subject: its area (w×h)
    weighted by how centered the box is. A bird near the frame center is more
    likely the subject than an equally-sized one parked at the edge (e.g. a
    small swallow perched center while a larger bird passes at the edge — the
    swallow is still the subject). Weight runs 1.5 (dead center) down to 0.5
    (a corner), so size still dominates: a genuinely much larger box wins
    regardless of position."""
    w = float(r.get("w", 0.0))
    h = float(r.get("h", 0.0))
    area = w * h
    cx = float(r.get("x", 0.0)) + w / 2.0
    cy = float(r.get("y", 0.0)) + h / 2.0
    # Normalized distance of the box center from the image center (0.5, 0.5):
    # 0 at dead center, 1 at a corner (max dist = sqrt(0.5^2 + 0.5^2)).
    dn = (((cx - 0.5) ** 2 + (cy - 0.5) ** 2) ** 0.5) / 0.7071067811865476
    return area * (1.5 - min(dn, 1.0))


def _region_primary_index(regions: list[dict]) -> int:
    """Index of the PRIMARY region: the box most likely to be the main subject
    — its area weighted by how centered it is (see `_region_primary_score`), so
    a smaller centered bird outranks a larger one at the frame edge. Ties go to
    the earliest."""
    best_i = 0
    best_score = -1.0
    for i, r in enumerate(regions):
        score = _region_primary_score(r)
        if score > best_score:
            best_score = score
            best_i = i
    return best_i


def _regions_all_confirmed(sidecar: Path) -> bool:
    """True when a multi-bird capture's stored regions ALL carry a per-bird
    confirmation — i.e. the capture is fully done (every bird verified). Used
    by the --multi queue so a fully-confirmed capture is skipped (it is frozen
    even before the viewer/host sets a capture-level marker)."""
    regs = _read_regions(sidecar)
    return bool(regs) and all(r.get("confirmed") for r in regs)


def _clear_region_confirmation(region: dict) -> dict:
    """Drop the per-bird confirmation markers from a region record (unconfirm):
    the verdict, its verification markers and its taxonomy ladder. The box and
    the classified candidate suggestion stay."""
    for tag in _REGION_CONFIRM_FIELDS:
        region.pop(tag, None)
    return region


def _set_capture_verified(sidecar: Path, species: str | None, scientific="",
                          order="", family="", verbatim="", freeze=True):
    """Set (or, with ``species=None``, clear) the CAPTURE-LEVEL verified
    markers WITHOUT touching the whole-image bird:* suggestion fields: the
    DarwinCore mirror block (see ``_set_dwc_mirror``) and, on the FULL
    confirmation, ``bird:confirmed`` (direct child of the top Description).
    ``freeze=False`` (per-region confirm of the PRIMARY while other regions
    remain unconfirmed) writes ONLY the dwc block — with NO
    ``identificationVerificationStatus`` and NO top-level ``bird:confirmed`` —
    so the capture is NOT frozen and ``--multi`` can still re-classify the
    unconfirmed regions. Once EVERY region is confirmed the capture is fully
    verified: ``freeze=True`` writes the top-level ``bird:confirmed`` + the
    full dwc with verification status, and ``--multi`` skips it."""
    from lxml import etree
    root = _xmp_tree(sidecar)
    desc = _bird_desc(root)
    if species is None:
        # Clear the CAPTURE-LEVEL flag from EVERY top-level rdf:Description
        # (an exiftool-scattered sidecar can carry it in any block), then the
        # dwc mirror across the whole document.
        for d in _top_descs(root):
            for el in d.findall(f"{{{BIRD_NS}}}confirmed"):
                d.remove(el)
        _set_dwc_mirror(desc, species=None)
    else:
        # The capture-level bird:confirmed freeze marker is written ONLY on the
        # full (all-regions-confirmed) freeze. A partially-confirmed capture
        # must stay re-runnable for --multi, so freeze=False writes just the
        # dwc mirror (which reflects the verified primary subject).
        if freeze:
            _set_text(desc, "confirmed", BIRD_NS, species)
        _set_dwc_mirror(desc, species=species, scientific=scientific,
                        order=order, family=family, verbatim=verbatim,
                        freeze=freeze)
    _canonicalize_desc(desc)
    _write_xmp(sidecar, root)


def _write_regions(sidecar: Path, regions: list[dict]):
    """Persist a region list back into a sidecar's bird:regions (+ the mwg-rs
    box mirror) in place, preserving every other element. Used by
    run_region_confirm to update one region (its confirmed markers + ladder)."""
    from lxml import etree
    root = _xmp_tree(sidecar)
    desc = _bird_desc(root)
    _set_regions(desc, regions)
    _canonicalize_desc(desc)
    _write_xmp(sidecar, root)


def run_region_confirm(root: Path, photo: str | None, species: str | None,
                       unconfirm: bool, region: int | None,
                       manifest_path: Path, taxonomy: dict,
                       taxonomy_path: Path | None = None,
                       ) -> tuple[int, int, list[str]]:
    """Confirm (or un-confirm) ONE region of a multi-bird capture — the
    per-bird counterpart of ``--confirm``. ``region`` is the 0-based index
    into the capture's ``bird:regions`` list.

    Confirming writes that region's OWN DarwinCore-mirroring taxonomy
    (``bird:confirmed`` + scientificName + kingdom/phylum/class/order/family/
    genus/specificEpithet + dateIdentified + identificationVerificationStatus)
    — the per-bird data the whole-capture dwc block holds for the primary, so
    a multi-bird capture carries EVERY bird's verification, not just the
    primary's. The capture-level dwc block is written/refreshed when the
    confirmed region IS the PRIMARY (see _region_primary_index), from its
    confirmed species,
    and removed when the primary is unconfirmed. Once EVERY region is confirmed
    the capture is fully done: a capture-level confirmation (bird:confirmed +
    full dwc) freezes it, so ``--multi`` skips it.

    Returns (touched, skipped, notes)."""
    if region is None or region < 0:
        raise ValueError("--region must be a 0-based region index")
    # `photo` is a capture base name matched against the sidecar's stem — but
    # captures are case-preserving (5M4_0217.xmp beside 5M4_0217.JPG), so match
    # case-insensitively: the viewer delegates region confirm/unconfirm with the
    # exact on-disk stem, but a CLI caller may type either case.
    sidecars = sorted(p for p in root.rglob("*.xmp") if p.is_file()
                      and (not photo or p.stem.lower() == photo.lower()))
    if not sidecars:
        raise ValueError(f"no sidecar(s) found under {root}"
                         + (f" for capture '{photo}'" if photo else ""))

    species_norm, scientific = "", ""
    if not unconfirm:
        species_norm, scientific = normalize_species(species or "", taxonomy)
        if species_norm == "unknown":
            raise ValueError(
                f"region confirm: empty species - use e.g. --confirm 'Great Tit' --region 0")

    hier = load_taxonomy_hierarchy(taxonomy_path) if not unconfirm else {}
    touched = skipped = 0
    notes: list[str] = []
    manifest = load_manifest(manifest_path)
    for sidecar in sidecars:
        rel = f"{sidecar.parent.name}/{sidecar.stem}"
        regions = _read_regions(sidecar)
        if not regions:
            notes.append(f"  {rel}: no region records (run --multi first); skipped")
            skipped += 1
            continue
        if region >= len(regions):
            raise ValueError(
                f"{rel}: region index {region} out of range "
                f"({len(regions)} region(s) stored)")
        primary_i = _region_primary_index(regions)
        target = regions[region]

        if unconfirm:
            if not target.get("confirmed"):
                skipped += 1
                continue
            was_all_done = all(r.get("confirmed") for r in regions)
            _clear_region_confirmation(target)
            _write_regions(sidecar, regions)
            if region == primary_i:
                # The primary's verdict drove the capture dwc: lift it entirely.
                _set_capture_verified(sidecar, None)
                m = manifest.get(str(sidecar))
                if m and "confirmed" in m:
                    del m["confirmed"]
                notes.append(f"  {rel}: region {region} (primary) un-confirmed")
            else:
                if was_all_done:
                    # No longer fully done: lift the capture-level freeze, but
                    # keep the dwc reflecting the still-confirmed primary (no
                    # freeze flag, so --multi can re-classify this region).
                    primary = regions[primary_i]
                    _set_capture_verified(sidecar, None)
                    _set_capture_verified(
                        sidecar, primary["confirmed"], primary.get("scientificName", ""),
                        order=primary.get("order", ""), family=primary.get("family", ""),
                        verbatim=primary["confirmed"], freeze=False)
                    m = manifest.get(str(sidecar))
                    if m and "confirmed" in m:
                        del m["confirmed"]
                notes.append(f"  {rel}: region {region} un-confirmed")
        else:
            if target.get("confirmed") == species_norm:
                skipped += 1
                continue
            order, family = hier.get(scientific.lower(), ("", ""))
            parts = scientific.split()
            genus, epithet = parts[0], (parts[1] if len(parts) > 1 else "")
            # The per-bird verdict + its own taxonomy ladder + verification
            # markers (mirrors the dwc:Taxon/dwc:Identification of a confirm).
            target["confirmed"] = species_norm
            target["dateIdentified"] = datetime.today().strftime("%Y-%m-%d")
            target["identificationVerificationStatus"] = DWC_CONFIRM_STATUS
            target["scientificName"] = scientific
            target["kingdom"] = "Animalia"
            target["phylum"] = "Chordata"
            target["class"] = "Aves"
            target["order"] = order
            target["family"] = family
            target["genus"] = genus
            target["specificEpithet"] = epithet
            is_primary = (region == primary_i)
            _write_regions(sidecar, regions)
            if all(r.get("confirmed") for r in regions):
                # Every region confirmed -> the capture is fully done: freeze it
                # from the primary's verdict (capture-level bird:confirmed +
                # full dwc with verification status).
                primary = regions[primary_i]
                _set_capture_verified(
                    sidecar, primary["confirmed"], primary.get("scientificName", ""),
                    order=primary.get("order", ""), family=primary.get("family", ""),
                    verbatim=primary["confirmed"], freeze=True)
                m = manifest.setdefault(str(sidecar), {})
                m["confirmed"] = primary["confirmed"]
                notes.append(
                    f"  {rel}: region {region} confirmed as '{species_norm}' "
                    f"(ALL regions confirmed — capture frozen as "
                    f"'{primary['confirmed']}')")
            else:
                if is_primary:
                    # Primary subject confirmed -> the capture dwc mirrors it
                    # (no freeze flag yet: other regions remain to classify).
                    _set_capture_verified(
                        sidecar, species_norm, scientific, order=order,
                        family=family, verbatim=species_norm, freeze=False)
                    notes.append(
                        f"  {rel}: region {region} (primary) confirmed as "
                        f"'{species_norm}'")
                else:
                    notes.append(
                        f"  {rel}: region {region} confirmed as '{species_norm}'")
        touched += 1
    save_manifest(manifest_path, manifest)
    return touched, skipped, notes


# --------------------------------------------------------------------------
# Scan & grouping (RAW+JPEG pairs -> ONE capture -> ONE sidecar)
# --------------------------------------------------------------------------

class Capture:
    """One photographic capture = one or more files sharing a base name.

    A capture writes a SINGLE sidecar named ``<base>.xmp`` (never
    ``<base>.jpg.xmp`` or ``<base>.cr2.xmp``), regardless of how many files
    (JPG + RAW) it contains.
    """

    def __init__(self, base: str, directory: Path):
        self.base = base            # original-case base name, e.g. "IMG_0001"
        self.directory = directory  # folder the capture lives in
        self.files: list[Path] = []

    def sidecar(self) -> Path:
        """The one sidecar for this capture: <folder>/<base>.xmp.

        Resolves to the ACTUAL existing sidecar case-insensitively: the
        pipeline writes the ORIGINAL-case <base>.xmp (matching the photo
        stem), but the viewer's flag write used to create a LOWERCASED one —
        returning the exact-case path blindly then missed it and silently
        created a SECOND sidecar. The exact-case path is returned when it
        exists; otherwise an existing case-variant is found so reads and
        writes hit the same file. Falls back to the exact-case path (the
        canonical write target) when no sidecar exists yet.
        """
        exact = self.directory / (self.base + ".xmp")
        if exact.exists():
            return exact
        try:
            for p in self.directory.iterdir():
                if (p.is_file()
                        and p.name.lower().endswith(".xmp")
                        and p.name[:-len(".xmp")].lower() == self.base.lower()):
                    return p
        except OSError:
            pass
        return exact

    def primary(self) -> Path:
        """Best file to classify: a viewable one, else the first."""
        for f in self.files:
            if f.suffix.lower() in VIEWABLE_EXTS:
                return f
        return self.files[0]

    def viewable(self) -> bool:
        return any(f.suffix.lower() in VIEWABLE_EXTS for f in self.files)


def _count_image_files(root: Path) -> int:
    """Quick pre-pass counting files that will be grouped (for the scan bar)."""
    n = 0
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in ALL_EXTS:
            n += 1
    return n


def scan_folder(root: Path, manifest: dict, on_progress=None) -> list[Capture]:
    """Group files by (relative folder, lowercased base name).

    on_progress(done, total) is called once per grouped file (when given) so a
    run can show a 'walking folder tree' step bar - a quick count pass supplies
    the total before the grouping walk reports.
    """
    total = _count_image_files(root) if on_progress else 0
    done = 0
    captures: dict[tuple[str, str], Capture] = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() in ALL_EXTS:
            rel_dir = str(p.parent.relative_to(root))
            key = (rel_dir, p.stem.lower())
            if key not in captures:
                captures[key] = Capture(p.stem, p.parent)
            captures[key].files.append(p)
            if on_progress:
                done += 1
                on_progress(done, total)

    result = []
    for cap in captures.values():
        cap.files.sort(key=lambda f: (f.suffix.lower() not in VIEWABLE_EXTS, str(f)))
        result.append(cap)
    return result


def sidecar_status(sidecar: Path):
    """Return 'done' / 'low-confidence' / 'partial' / 'non-bird' / 'no-data' /
    'error' / None by parsing the sidecar. 'low-confidence' is kept distinct
    from 'done' so a re-run can revisit (or skip) uncertain captures (see
    --include-low-confidence); 'no-data' marks a capture whose region had no
    eBird data (best guess blank). 'partial' marks a GROUP-partial confirmation
    (the viewer pinned the subject's group — mammal / insect / ... — but not
    the species): birdid must RE-RUN that capture, prefixed to the group via
    the dwc:Taxon ladder, instead of treating it as done."""
    if not sidecar.exists():
        return None
    try:
        root = _xmp_tree(sidecar)
        st = _find(root, "//bird:status")
        status = st[0].text.strip() if st and st[0].text else None
        if status == "error":
            return "error"
        if status == "partial":
            return "partial"
        if status == "non-bird":
            return "non-bird"
        if status == "low-confidence":
            return "low-confidence"
        if status == "no-data":
            return "no-data"
        if sidecar_done(sidecar):
            return "done"
        # A MULTI-bird capture that a single-bird run already stamped with
        # bird:status='done' (but that has no whole-image species and no regions
        # yet) must not re-process on every normal run — it is queued for
        # --multi instead (see the --multi branch in main()).
        if status == "done" and sidecar_multi(sidecar):
            return "done"
    except Exception:
        pass
    return None


def sidecar_multi(sidecar: Path) -> bool:
    """True when the capture is flagged 'contains multiple birds'
    (bird:multiBird=true). This is a RE-RUNNABLE REQUEST set from the viewer
    (or --multi): it marks the capture for multi-bird analysis without freezing
    it, so a --multi run can keep reprocessing it until the user un-flags it.
    It never makes a capture pending on a normal run - the queueing decision is
    made in main() under --multi only."""
    if not sidecar.exists():
        return False
    try:
        root = _xmp_tree(sidecar)
        st = _find(root, "//bird:multiBird")
        return bool(st and st[0].text and st[0].text.strip().lower() == "true")
    except Exception:
        return False


def sidecar_as_bird(sidecar: Path) -> bool:
    """True when the capture is flagged 'this is a bird' (bird:asBird=true).

    A RE-RUNNABLE REQUEST set from the viewer, mirroring ``bird:multiBird``: the
    user asserts a photo the coarse pre-filter excluded as 'non-bird' really IS
    a bird, so the next run must queue it and classify it through the BIRD
    ladder (``classify(..., force_bird=True)``) instead of skipping it. It
    never freezes the record: once the run identifies a bird, the sidecar reads
    'done' and the flag stops mattering (it only re-asserts the bird branch if
    the capture is ever re-queued); it survives every re-run (see
    ``write_sidecar``) until the user un-flags it."""
    if not sidecar.exists():
        return False
    try:
        root = _xmp_tree(sidecar)
        st = _find(root, "//bird:asBird")
        return bool(st and st[0].text and st[0].text.strip().lower() == "true")
    except Exception:
        return False


def _read_regions(sidecar: Path) -> list[dict]:
    """Read the per-bird region records back from a sidecar (bird:regions).

    Returns the stored boxes in order, each ``{x, y, w, h, manual, topSpecies,
    status, ranked: [(species, conf), ...], reasoning}`` plus — for a
    USER-CONFIRMED region — ``confirmed`` (the per-bird verdict), its own
    DarwinCore-mirroring taxonomy ladder (scientificName/kingdom/phylum/class/
    order/family/genus/specificEpithet) and verification markers
    (dateIdentified/identificationVerificationStatus), so a round-trip never
    drops a bird's candidates or verification. ``manual`` is true for a
    USER-DRAWN/EDITED box (written by the viewer's manual box editor). Used by
    the --multi path: when a capture carries manual or confirmed boxes, the run
    classifies EXACTLY those boxes (confirmed ones untouched) and skips the
    detector (the user is defining the regions, so the model must not
    re-propose them)."""
    if not sidecar.exists():
        return []
    try:
        root = _xmp_tree(sidecar)

        out: list[dict] = []
        # Two shapes are tolerated: the pipeline writes each region as
        # rdf:li > rdf:Description > bird:*; exiftool (the viewer's manual box
        # write) writes rdf:li parseType="Resource" with bird:* directly on the
        # li. Descendant search reads either.
        for li in _find(root, "//bird:regions/rdf:Seq/rdf:li"):
            def _f(tag: str) -> str:
                el = li.find(f".//{{{BIRD_NS}}}{tag}")
                return el.text.strip() if el is not None and el.text else ""

            def _num(tag: str) -> float:
                try:
                    return float(_f(tag))
                except ValueError:
                    return 0.0

            def _list(tag: str) -> list[str]:
                rdf = _nsmap()["rdf"]
                els = li.findall(
                    f".//{{{BIRD_NS}}}{tag}/{{{rdf}}}Seq/{{{rdf}}}li")
                return [e.text.strip() for e in els if e.text and e.text.strip()]

            x, y, w, h = _num("x"), _num("y"), _num("w"), _num("h")
            if w <= 0 or h <= 0:
                continue
            # The per-region ranked candidate list (species + confidence
            # arrays), rebuilt into the same shape _classify_boxes produces so
            # a pass-through (confirmed) region round-trips losslessly.
            sp_list = _list("species")
            conf_list = _list("confidence")
            ranked = []
            for i, sp in enumerate(sp_list):
                try:
                    c = float(conf_list[i]) if i < len(conf_list) else 0.0
                except (TypeError, ValueError):
                    c = 0.0
                ranked.append((sp, c))
            out.append({
                "x": x, "y": y, "w": w, "h": h,
                "manual": _f("manual").strip().lower() == "true",
                "topSpecies": _f("topSpecies"),
                "topConfidence": _num("topConfidence"),
                "status": _f("status") or "done",
                "ranked": ranked,
                "reasoning": _f("reasoning"),
                # Per-bird DarwinCore-mirroring taxonomy ladder + verification
                # markers — present ONLY on a user-confirmed region (see
                # run_region_confirm / _set_regions), read back losslessly.
                "confirmed": _f("confirmed"),
                "dateIdentified": _f("dateIdentified"),
                "identificationVerificationStatus": _f("identificationVerificationStatus"),
                "scientificName": _f("scientificName"),
                "kingdom": _f("kingdom"), "phylum": _f("phylum"),
                "class": _f("class"), "order": _f("order"),
                "family": _f("family"), "genus": _f("genus"),
                "specificEpithet": _f("specificEpithet"),
            })
        return out
    except Exception:
        return []


def sidecar_prefilter(sidecar: Path):
    """The prefilter of a group-partial sidecar: the dwc:Taxon ladder the
    viewer wrote when the user pinned the group — a coarse group (class, with
    phylum/kingdom above it) or an "other" rank (genus/family/order/class,
    e.g. a snake pinned as the order Squamata). Returns the full ladder
    ``{'genus':..., 'family':..., 'order':..., 'class':..., 'phylum':...,
    'kingdom':...}`` (missing ranks as empty strings) so the classifier can
    fall back deepest-first against the ToL label set — e.g. a 'Reptilia'
    class pin is absent from the ToL labels (reptiles are split across the
    squamate orders there), so it must widen to phylum Chordata.
    Returns None when the sidecar has no usable ladder (a full species
    confirm, a fresh sidecar, or a foreign file)."""
    if not sidecar.exists():
        return None
    try:
        root = _xmp_tree(sidecar)
        vals = {}
        for rank in ("genus", "family", "order", "class", "phylum", "kingdom"):
            el = _find(root, f"//dwc:Taxon/dwc:{rank}")
            vals[rank] = el[0].text.strip() if el and el[0].text else ""
        if not any(vals.values()):
            return None
        return vals
    except Exception:
        return None


def classify_capture(cap: Capture, force: bool = False) -> str:
    """done / confirmed / low-confidence / partial / non-bird / no-data / error
    / pending
    - a capture is done iff its single sidecar is done. A capture whose sidecar
    is frozen — a user confirmation (``bird:confirmed``) OR any non-empty
    ``dwc:identificationVerificationStatus`` — is 'confirmed' and is NEVER
    re-processed, not even under ``force``: the user's verification is final
    and birdid must not clobber it. Un-confirm (--unconfirm) to re-identify.
    - 'partial' is a GROUP-partial confirmation: the viewer pinned the group
    but not the species, so the capture is re-run prefixed to that group (via
    its dwc:Taxon ladder), and the group pin is honored even under ``force``
    — it is a deliberate restriction, not a verdict to override.
    'no-data' captures are re-analysed on re-run (the region may have been
    downloaded since). With ``force=True`` every OTHER capture is 'pending': an
    existing sidecar is re-identified in place (only its bird-ID fields are
    overwritten, nothing is deleted)."""
    if sidecar_frozen(cap.sidecar()):
        return "confirmed"
    st = sidecar_status(cap.sidecar())
    if st == "partial":
        return "partial"
    # The viewer flagged this capture as a bird (bird:asBird=true) — a
    # RE-RUNNABLE REQUEST, not a verdict. It lifts the coarse pre-filter's
    # 'non-bird' verdict (the photo the user says is a bird was skipped by the
    # detector), so the next run queues it and classify() forces the bird
    # ladder. It never re-opens a capture that was already identified: an
    # asBird capture that reads 'done' is just a bird, and the flag only
    # matters while the coarse stage would otherwise exclude it.
    if sidecar_as_bird(cap.sidecar()) and st == "non-bird":
        return "pending"
    if force:
        return "pending"
    return st or "pending"


def _group_bursts(pending: list, meta_map: dict, gap: float):
    """Group captures into bursts by EXIF capture time - NEVER mtime.

    The Canon 5D Mark IV (~7 fps) and R5 (12-20 fps) fire burst frames tens-to-
    hundreds of ms apart, so within the SAME folder any run of consecutive
    captures whose EXIF DateTimeOriginal/CreateDate are <= `gap` seconds apart
    forms one burst; a shot that came later than that starts a new one. The
    time comes from `meta_map['datetime']` (the real shutter time read from
    EXIF) - not the file mtime or the 'pulled from the camera card' timestamp
    a properties GUI shows - so grouping is by when the shutter actually fired.
    Captures with no EXIF time (or whose group never reaches two members) stay
    singletons and take the normal per-capture path.

    Returns (groups, member_of): groups is a list of time-ordered
    [Capture, ...] each of length >= 2; member_of maps
    str(cap.primary().resolve()) -> index into groups.
    """
    by_dir: dict[Path, list] = {}
    for cap in pending:
        meta = meta_map.get(str(cap.primary().resolve()), {})
        dt = meta.get("datetime")
        if dt is None:                       # no EXIF create time -> never burst
            continue
        by_dir.setdefault(cap.directory, []).append((cap, dt))

    groups: list = []
    member_of: dict[str, int] = {}
    for caps in by_dir.values():
        caps.sort(key=lambda t: t[1])        # real capture time order
        cur: list = []
        for cap, dt in caps:
            if cur and (dt - cur[-1][1]).total_seconds() > gap:
                _seal_burst(cur, groups, member_of)
                cur = []
            cur.append((cap, dt))
        _seal_burst(cur, groups, member_of)
    return groups, member_of


def _seal_burst(cur: list, groups: list, member_of: dict):
    """Close a time-run: keep it as a burst only when it has >= 2 frames."""
    if len(cur) >= 2:
        idx = len(groups)
        group = [c for c, _d in cur]
        groups.append(group)
        for c in group:
            member_of[str(c.primary().resolve())] = idx


def _sidecar_best(sidecar: Path) -> tuple[str, float] | None:
    """Existing sidecar's (top species, top confidence), or None if the sidecar
    is missing or has no topConfidence element. A no-data sidecar reads back as
    ('unknown', 0.0); the keep-best guard additionally requires a 'done' /
    'low-confidence' status, so such records are not protected."""
    if not sidecar.exists():
        return None
    try:
        root = _xmp_tree(sidecar)
        conf = _find(root, "//bird:topConfidence")
        if not conf or not conf[0].text:
            return None
        c = float(conf[0].text)
        sp = _find(root, "//bird:topSpecies")
        name = sp[0].text.strip() if sp and sp[0].text else "?"
        return name, c
    except (TypeError, ValueError):
        return None

# --------------------------------------------------------------------------
# TUI (curses) + worker orchestration
# --------------------------------------------------------------------------

class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.phase = "starting"      # scanning | ready | running | done | error
        self.stage = ""
        self.message = ""
        self.current = ""
        self.last = ""
        self.scanned = 0
        self.pending = 0
        self.done = 0
        self.error = 0
        self.total = 0
        self.processed = 0
        self.start = time.time()
        self.elapsed = 0.0
        self.eta = ""
        self.stage_start = time.time()   # reset whenever `message` changes
        self.stage_elapsed = 0.0
        self.stage_done = 0              # per-step bar (e.g. EXIF / cache / status)
        self.stage_total = 0             # 0 = no step bar -> the classify bar is shown


class TUI:
    def __init__(self, enabled: bool):
        self.enabled = enabled and sys.stdout.isatty()
        self.state = State()
        self.stop_flag = threading.Event()
        self._win = None
        self._io_lock = threading.Lock()   # guards the curses screen

    def start(self):
        if not self.enabled:
            return
        import curses
        self._curses = curses
        self._win = curses.initscr()
        curses.noecho()
        curses.cbreak()
        self._win.keypad(True)
        try:
            curses.curs_set(0)
        except Exception:
            pass

    def stop(self):
        if self._win is not None:
            self._curses.nocbreak()
            self._win.keypad(False)
            self._curses.echo()
            self._curses.endwin()
            self._win = None

    def refresh(self):
        st = self.state
        with st.lock:
            st.elapsed = time.time() - st.start
            st.stage_elapsed = time.time() - st.stage_start
            if st.processed and st.total:
                per = st.elapsed / st.processed
                left = per * (st.total - st.processed)
                st.eta = f"ETA {int(left//60):02d}:{int(left%60):02d}"
            if not self.enabled:
                return
        import curses
        with self._io_lock:
            win = self._win
            if win is None:
                return
            win.erase()
            h, w = win.getmaxyx()
            line = 0
            def put(text, attr=0):
                nonlocal line
                if line < h - 1:
                    win.addnstr(line, 0, text[:max(0, w - 1)], w - 1, attr)
                    line += 1
            put("Bird Photo ID  (q: quit)", curses.A_BOLD)
            put("")
            put(f"phase: {st.phase:<9} stage: {st.stage:<12} message: {st.message}")
            if st.message:
                mm, ss = divmod(int(st.stage_elapsed), 60)
                put(f"  working on this step for {mm:02d}:{ss:02d} - not stuck")
            put("")
            put(f"scanned {st.scanned}   pending {st.pending}   done {st.done}   error {st.error}")
            put(f"progress: {st.processed}/{st.total}    elapsed {int(st.elapsed//60):02d}:{int(st.elapsed%60):02d}   {st.eta}")
            if st.stage_total:
                # a per-step bar (EXIF / cache build / status scan / ...) takes
                # over the bar line while it is running
                frac = min(1.0, st.stage_done / st.stage_total)
                width = max(10, w - 20)
                filled = int(width * frac)
                put(f"[{'#' * filled}{'.' * (width - filled)}] {frac*100:4.0f}%")
            elif st.total:
                frac = min(1.0, st.processed / st.total)
                width = max(10, w - 20)
                filled = int(width * frac)
                put(f"[{'#' * filled}{'.' * (width - filled)}] {frac*100:4.0f}%")
            put("")
            put(f"current: {st.current}")
            put(f"last   : {st.last[: max(0, w - 10)]}")
            put("")
            put(stage_hint(st.stage))
            win.refresh()

    def set(self, **kw):
        st = self.state
        with st.lock:
            if "stage" in kw and kw["stage"] != st.stage:
                st.stage_done = 0
                st.stage_total = 0
            if "message" in kw and kw["message"] != st.message:
                st.stage_start = time.time()
            for k, v in kw.items():
                setattr(st, k, v)

    def progress(self, stage: str, done: int, total: int, message: str = ""):
        """Per-step progress: fullscreen bar in TUI mode, an inline
        '\\r[label] done/total pct%' line on a terminal (closed with a newline
        when the step finishes). On a piped stdout — the viewer streams output
        line-by-line — each update is a newline-terminated line instead, so
        progress arrives live rather than only when the step completes."""
        if self.enabled:
            self.set(stage=stage, stage_done=done, stage_total=total,
                     message=message or "")
            return
        label = stage or "step"
        pct = f"{100.0 * done / total:3.0f}%" if total else "?"
        if sys.stdout.isatty():
            print(f"\r[{label}] {done}/{total} {pct}   ", end="", flush=True)
            if total and done >= total:
                print(flush=True)   # finish the line once the step is complete
        else:
            print(f"[{label}] {done}/{total} {pct}", flush=True)

    def run_loop(self):
        if not self.enabled:
            return
        import curses
        while not self.stop_flag.is_set():
            with self._io_lock:
                win = self._win
                if win is None:
                    # a prompt owns the screen right now - wait for it to finish
                    time.sleep(0.05)
                    continue
                win.timeout(150)
                key = win.getch()
            if key in (ord("q"), ord("Q")):
                self.stop_flag.set()
                break
            self.refresh()
        # NB: do NOT call self.stop() here - main() tears down curses in its
        # finally block (which also joins this thread first).

    def plain_line(self, text):
        if not self.enabled:
            print(text, flush=True)

    def prompt(self, text: str, default: str = "") -> str:
        """Ask the user a one-shot question during a run and return the trimmed
        answer ('' = accept the default).

        Non-TUI: plain print + input(). TUI: briefly suspends the fullscreen
        screen, asks on the terminal, then restores it. The caller validates the
        answer and re-prompts as needed; EOF/interrupt returns the default.
        """
        if not self.enabled:
            print(text, flush=True)
            try:
                return input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                return default
        import curses
        with self._io_lock:
            if self._win is not None:
                curses.nocbreak()
                self._win.keypad(False)
                curses.echo()
                curses.endwin()
                self._win = None
        try:
            print(text, flush=True)
            try:
                ans = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                ans = default
            return ans
        finally:
            with self._io_lock:
                self._win = curses.initscr()
                curses.noecho()
                curses.cbreak()
                self._win.keypad(True)
                try:
                    curses.curs_set(0)
                except Exception:
                    pass
            self.refresh()


def stage_hint(stage: str) -> str:
    hints = {
        "scan": "walking folder tree (grouping captures)",
        "status": "checking existing sidecars",
        "cache": "building species-embedding cache (one-time per species)",
        "exif": "reading EXIF (GPS + timestamp, batched)",
        "region": "resolving GPS / folder date -> region + month",
        "candidates": "building candidate shortlist (eBird + checklist)",
        "classify": "classifying photo (local model backend)",
        "parse": "normalising species name",
        "sidecar": "writing XMP sidecar",
        "": "",
    }
    return hints.get(stage, "")


def fmt_result(result: dict, scientific: str = "", avibase_url: str = "") -> str:
    if not result:
        return "no result"
    if result.get("status") == "non-bird":
        return f"{result.get('species', '?')} (non-bird - skipped)"
    if result.get("status") == "no-data":
        return "no region data (flagged no-data)"
    c = float(result.get("confidence", 0.0))
    name = result.get("species", "?")
    base = f"{name} ({scientific}) {c*100:.0f}%" if scientific else f"{name} ({c*100:.0f}%)"
    if avibase_url:
        base += f" | avibase: {avibase_url}"
    return base


def ask_region_override(tui, count: int, default: str,
                        valid: list[str]) -> str | None:
    """Ask (TUI) once for a region to use for `count` GPS-less photos.

    Returns an upper-cased region code, or None to keep the default. Non-TUI
    (batch/--no-tui) never prompts - --region stays the only mechanism there.
    """
    if not tui.enabled:
        return None
    while True:
        ans = tui.prompt(
            f"{count} photo(s) have no GPS location. Which country/region "
            f"were they taken in? (enter a code, or blank for the default "
            f"'{default}'; available: {', '.join(valid)})")
        if not ans:
            return None
        ans = ans.upper()
        if ans in valid:
            return ans
        tui.plain_line(f"  unknown region code '{ans}' - choose from: "
                       f"{', '.join(valid)}")


def ask_region_prompt_stdin(count: int, default: str,
                            valid: list[str]) -> str | None:
    """GUI protocol (non-TUI): ask once for the region of `count` GPS-less
    photos by printing a machine-readable question and waiting for ONE answer
    line on stdin.

    Emits ``birdid-ask-region: <json>`` (fields: count, default, valid) on
    stdout, flushed, then blocks on stdin. Returns an upper-cased valid region
    code, or None for a blank line (keep the default) / EOF / an invalid code
    (an error line is printed and the default is kept rather than looping).
    The viewer shows the question as a pause-and-ask dialog and writes the
    answer back on stdin — the GUI pendant of ``ask_region_override``.
    """
    payload = {"count": count, "default": default, "valid": valid}
    print(f"birdid-ask-region: {json.dumps(payload)}", flush=True)
    try:
        line = sys.stdin.readline()
    except (KeyboardInterrupt, EOFError):
        return None
    if not line:
        return None
    ans = line.strip().upper()
    if not ans:
        return None
    if ans in valid:
        return ans
    print(f"birdid: unknown region code '{ans}' - choose from: "
          f"{', '.join(valid)} (using default '{default}')", flush=True)
    return None


def ask_no_data_choice(tui, region: str) -> str:
    """Decide how to handle photos in a region with no downloaded eBird data.

    'tol' = analyze WITHOUT the regional prefilter (whole tree of life) - the
    user explicitly opts in after a cost/accuracy disclaimer. 'flag' = skip and
    write status 'no-data' (best guess blank, surfaces in the review list).
    Non-TUI always returns 'flag': the expensive no-prefilter path is never run
    silently.
    """
    if not tui.enabled:
        return "flag"
    tui.plain_line(f"  note: no eBird data for region '{region}' "
                   f"(ladder is empty - no downloaded table)")
    while True:
        ans = tui.prompt(
            f"No eBird data for region '{region}'.\n"
            f"  1) analyze WITHOUT the regional prefilter (whole tree of life)\n"
            f"     what 'significantly longer' means: one extra model load of "
            f"~2-4 min up front, then EVERY photo is species-ID'd over the full "
            f"tree (no regional shortlist) - slower per photo AND lower "
            f"accuracy / more lookalikes than a regional ladder. (The "
            f"all-taxonomy pool of ~18,600 species would be slower still: a "
            f"one-time ~10-14 h embedding precompute - not used.)\n"
            f"  2) skip + flag as 'no-data' (recommended default - surfaces in "
            f"the review list, best guess left blank)\n"
            f"  To avoid this, download the region once and rerun:\n"
            f"     birdid --download {region}\n"
            f"  (this flag only appears when the region has no table AND no\n"
            f"  wider pool (EUROPE/SEA) covers it; a precise per-region\n"
            f"  table needs a free eBird API key: birdid --api <key>)\n"
            f"  [1/2/Enter=2]: ")
        if ans in ("1", "2", "y", "n", ""):
            break
        tui.plain_line("  enter 1 (analyze) or 2 (flag).")
    return "tol" if ans in ("1", "y") else "flag"

# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------

def _merge_multi_from(src: Path, dst: Path) -> bool:
    """Copy the multi-bird request fields — ``bird:multiBird`` /
    ``bird:birdCount`` / ``bird:regions`` — from ``src`` into ``dst`` (only
    the ones ``dst`` lacks) and rewrite ``dst``.

    The flag-only sidecar exiftool writes scatters its fields over SEVERAL
    ``rdf:Description`` blocks (one per namespace), so the source fields are
    located by a tree-wide ``//bird:*`` search rather than a single
    description. ``dst`` is the pipeline-written (single-description) sidecar.

    True when anything was merged. Used by ``_consolidate_duplicate_sidecars``
    to heal a duplicate-sidecar capture: the empty flag-only sidecar carries
    the multi-bird request the identified sidecar is missing."""
    from lxml import etree
    import copy
    src_root = _xmp_tree(src)
    dst_root = _xmp_tree(dst)
    dst_descs = _find(dst_root, "//rdf:Description")
    if not dst_descs:
        return False
    # The destination bird description: the one carrying bird:* fields (the
    # pipeline writes them all into a single rdf:Description), else the first.
    dst_desc = next(
        (d for d in dst_descs
         if any(c.tag == f"{{{BIRD_NS}}}{t}"
                for t in ("multiBird", "birdCount", "regions", "species",
                          "status")
                for c in d)),
        dst_descs[0])
    changed = False
    for tag in ("multiBird", "birdCount", "regions"):
        els = _find(src_root, f"//bird:{tag}")
        if not els:
            continue
        el = els[0]
        has_content = bool((el.text or "").strip()) or len(el) > 0
        if not has_content:
            continue
        if dst_desc.find(f"{{{BIRD_NS}}}{tag}") is not None:
            continue   # dst already carries it — keep dst's
        dst_desc.append(copy.deepcopy(el))
        changed = True
    if changed:
        _write_xmp(dst, dst_root)
    return changed


def _consolidate_duplicate_sidecars(root: Path) -> int:
    """Heal duplicate ``<base>.xmp`` sidecars that differ only in CASE.

    The viewer's multi-flag write used to create a LOWERCASE ``<base>.xmp``
    (e.g. ``5m4_0333.xmp``) next to the pipeline's ORIGINAL-case one
    (``5M4_0333.xmp``, matching the photo stem) — so a capture flagged from
    the GUI ended up with TWO sidecars: the empty flag-only one (which the
    viewer reads, showing 'done' with empty entries) and the identified one.
    Consolidate each such pair to ONE sidecar: keep the sidecar carrying the
    identification (species / status / regions), merge the multi-bird request
    across from any other, and delete the stray duplicate(s).

    Returns the number of sidecars removed. Idempotent: a run with no
    duplicates removes nothing."""
    from collections import defaultdict
    by_stem: dict[tuple[Path, str], list[Path]] = defaultdict(list)
    for p in root.rglob("*.xmp"):
        if p.is_file():
            by_stem[(p.parent, p.stem.lower())].append(p)

    def _richness(sc: Path):
        try:
            regions = _read_regions(sc)
        except Exception:
            regions = []
        return (
            int(bool(sidecar_done(sc))),     # carries an identification
            int(bool(sidecar_status(sc))),   # carries a status verdict
            int(bool(regions)),              # carries per-bird regions
            sc.stat().st_size,               # larger = richer
        )

    removed = 0
    for (_dir, _stem), sidecars in by_stem.items():
        if len(sidecars) < 2:
            continue
        keep = max(sidecars, key=_richness)
        for other in sidecars:
            if other == keep:
                continue
            try:
                _merge_multi_from(other, keep)
                other.unlink()
                removed += 1
            except OSError:
                pass
    return removed


def main():
    ap = argparse.ArgumentParser(
        description="Offline bird-photo identification (BioCLIP 2, single XMP sidecar per capture).")
    ap.add_argument("--version", action="version", version=_pipeline_version_string(),
                    help="show the pipeline version (release + git commit) and exit")
    ap.add_argument("folder", nargs="?", default=None, help="folder (recursive) of photos to scan")
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR,
                    help="dir containing eBird data (regions/, regions_generated/, "
                         "taxonomy). Default: <repo>/ebird; override with "
                         "BIRDID_DATA_DIR")
    ap.add_argument("--cache-dir", default=str(_default_cache_dir()),
                    help="central per-user BioCLIP 2 species-embedding cache "
                         "(embeddings.npy + index.json). Kept out of the photo "
                         "folders and the eBird data dir so no derived files "
                         "land in your photo software's tree. "
                         f"Default: {_default_cache_dir()}")
    ap.add_argument("--region", default=DEFAULT_REGION,
                    help="default region when no GPS can be resolved; DE/SG/TH "
                         "have no country seed and fall back to their EUROPE/SEA "
                         "pool. In TUI mode a GPS-less run asks once for the "
                         "region instead of silently using this default")
    ap.add_argument("--region-prompt", action="store_true",
                    help="non-TUI GUI protocol: when photos have no GPS and "
                         "--region was not given, print a machine-readable "
                         "'birdid-ask-region:' question on stdout and wait for "
                         "one answer line on stdin (the viewer shows this as a "
                         "pause-and-ask dialog). A blank answer keeps the "
                         "--region default")
    ap.add_argument("--no-tracker", action="store_true",
                    help="do not auto-use a GPS track file (.gpx/.LOG/.TES) "
                         "found in the photo folders as the GPS source for "
                         "photos without a GPS tag")
    ap.add_argument("--tracks-dir", action="append", default=None,
                    metavar="DIR",
                    help="additional dedicated GPS-track folder (repeatable): "
                         "every .gpx/.LOG/.TES in it is a candidate for the "
                         "run's photo folders, matched per folder by time span "
                         "like a tracker found in the photo tree / scan root. "
                         "Use when the day's tracks live outside the photos "
                         "(default: none)")
    ap.add_argument("--no-track-gpx", action="store_true",
                    help="do not write the per-folder GPX track file "
                         "(`<folder>/<folder>.gpx`, from the GPS track matched "
                         "to that folder - the 'where you moved' line plus a "
                         "waypoint per geotagged photo). Written by default "
                         "alongside the sidecars, like the standalone "
                         "track-builder's output")
    ap.add_argument("--gps-window-minutes", type=int, default=NEARBY_WINDOW_MINUTES,
                    help="+/-N minutes a photo with no GPS (and no track match) "
                         "may borrow the position of a sibling photo that HAS "
                         "embedded GPS and was taken within that window; 0 "
                         "disables this time-adjacent fallback "
                         f"(default {NEARBY_WINDOW_MINUTES})")
    ap.add_argument("--no-checklist", action="store_true",
                    help="ignore optional eBird *_observations.csv exports "
                         "(both in photo folders and the centralized checklists dir)")
    ap.add_argument("--checklists-dir", default=DEFAULT_CHECKLISTS_DIR,
                    help="centralized eBird checklist exports (one file per "
                         "checklist, e.g. S123456789_observations.csv); "
                         "entries are keyed by Observation Date and boost the "
                         "candidate list for matching folders. Default: "
                         "~/.config/birdid/checklists (or $BIRDID_CHECKLISTS_DIR)")
    ap.add_argument("--manifest", default=None, help="manifest path (default <folder>/birdid_manifest.json)")
    ap.add_argument("--report", default=None, help="additionally write a flat CSV aggregate of the current run to this path (per-folder reports are always written as <folder>/birdid_report.csv)")
    ap.add_argument("--max", type=int, default=0, help="stop after this many captures (0 = all)")
    ap.add_argument("--min-confidence", type=float, default=0.5,
                    help="below this top score a capture is flagged "
                         "'low-confidence' (default 0.5): a sidecar is still "
                         "written with the best guess, but the photo is listed "
                         "for review and skipped on re-runs unless "
                         "--include-low-confidence is given. Lower this (e.g. "
                         "0.35) to accept more marginal shots as 'done'.")
    ap.add_argument("--include-low-confidence", action="store_true",
                    help="re-process captures whose sidecar is flagged "
                         "'low-confidence' (top score below --min-confidence). "
                         "By default such photos are left untouched and only "
                         "listed for review; this flag puts them back in the "
                         "processing queue.")
    ap.add_argument("--partial-only", action="store_true",
                    help="re-identify ONLY captures whose sidecar is a "
                         "group-partial confirmation (bird:status='partial': "
                         "the viewer pinned the subject's group - mammal / "
                         "insect / ... - but not the species). Each is "
                         "identified prefixed to its pinned group; every other "
                         "capture (done, confirmed, pending, non-bird, ...) is "
                         "skipped, so a run costs only the photos you want "
                         "further clarity on. Already re-identified partials "
                         "stop being partial (the pin is consumed), so "
                         "re-running is naturally idempotent. No --force "
                         "needed: partials are re-processed on their own.")
    ap.add_argument("--multi", action="store_true",
                    help="multi-bird analysis (OPT-IN). A FILTER, like "
                         "--partial-only: process ONLY captures flagged "
                         "'contains multiple birds' "
                         "(bird:multiBird=true, set from the viewer), and "
                         "nothing else — the folder's other pending work "
                         "(group-partials, no-data, ...) is NOT re-processed "
                         "by a multi run. Each "
                         "flagged photo's boxes are cropped and classified "
                         "with the same regional ladder as the whole image, "
                         "and the sidecar gets per-region candidate lists "
                         "(bird:regions) plus the standard mwg-rs:Regions "
                         "bounding boxes. Region SOURCE: user-drawn/confirmed "
                         "boxes are ALWAYS the authoritative set (identified "
                         "as-is); a photo with no user boxes is auto-scanned "
                         "for bird regions - which REQUIRES the dedicated ONNX "
                         "detector ('birdid --download-detector'), the only "
                         "automated box source. Without it, flagged photos "
                         "that have no manual boxes are skipped (the flag is "
                         "kept). '--no-detector-model' re-enables the weaker "
                         "zero-shot BioCLIP scan as an explicit opt-in. The "
                         "whole-image bird:* fields are still written for "
                         "compatibility. The flag is kept until you un-flag "
                         "it in the viewer, so re-running --multi "
                         "re-identifies; frozen (confirmed) captures are "
                         "never touched.")
    ap.add_argument("--no-detector-model", action="store_true",
                    help="OPT-IN: use the built-in zero-shot BioCLIP crop "
                         "detector for automated multi-bird region scanning "
                         "instead of requiring the dedicated ONNX detector "
                         "(--download-detector). It is weak on small / "
                         "heavily-overlapping birds, so it is OFF by default: "
                         "without it, --multi only identifies user-drawn "
                         "boxes. Force it to get the old automatic scan back.")
    ap.add_argument("--no-detector-crop", action="store_true",
                    help="OPT-OUT: classify single-bird photos from the FULL "
                         "frame instead of the detector's best bird-box crop. "
                         "The detector crop is ON by default when the ONNX "
                         "detector is available: it measurably improves "
                         "close-up ID accuracy (the 30MP frame squeezed to "
                         "224x224 makes a close-up look like a different "
                         "bird), at a small per-photo cost (one detector "
                         "pass + one crop encode). With --no-detector-crop "
                         "(or when no detector is installed) the full frame "
                         "is used, exactly as before.")
    ap.add_argument("--multi-min-confidence", type=float, default=0.55,
                    help="region 'is a bird' score threshold: a proposed "
                         "crop is only kept as a bird region when the "
                         "built-in detector scores it at least this high "
                         "against 'a photo of a bird' (default 0.55). Lower "
                         "it to catch more/smaller birds at the cost of more "
                         "false positives.")
    ap.add_argument("--force", action="store_true",
                    help="force a fresh identification run for a folder that "
                         "already has sidecars: every capture is re-processed "
                         "and ONLY the bird-ID fields in the existing XMP are "
                         "overwritten (bird:* always; dc:subject/dc:description "
                         "on sidecars birdid itself created only when "
                         "--dc-fields is also given). dc:subject and "
                         "dc:description written by other software are never "
                         "touched. Everything else in the sidecar - e.g. "
                         "metadata your photo software has written - is "
                         "preserved, and no file is deleted, so a forced "
                         "re-run is safe on a folder managed by your photo "
                         "software. Also overrides the keep-best guard (the "
                         "new result is written even if it scores lower).")
    ap.add_argument("--expand-threshold", type=float, default=0.35,
                    help="below this top score, re-score against the wider "
                         "regional pool (neighbouring countries) - 0 disables "
                         "the expansion (default 0.35)")
    ap.add_argument("--burst", action="store_true",
                    help="burst-aware identification (OPT-IN): a rapid series "
                         "of shots of the same bird is combined into one "
                         "stronger ID. Captures in the same folder whose EXIF "
                         "capture time (DateTimeOriginal/CreateDate - never the "
                         "file mtime or the 'pulled from the card' timestamp) "
                         "falls within --burst-gap are grouped, then only frames "
                         "the BioCLIP embedding similarity confirms as the SAME "
                         "bird (cosine >= --burst-sim) are merged by logit-"
                         "averaging (geometric mean over the shared candidate "
                         "ladder, so N looks accumulate evidence) and the shared "
                         "result is written to EVERY frame's sidecar. Frames "
                         "that fail the similarity gate keep their own single-"
                         "frame ID. Without this flag behaviour is exactly the "
                         "per-capture mode.")
    ap.add_argument("--burst-gap", type=float, default=3.0,
                    help="max EXIF capture-time gap (seconds) between frames of "
                         "one burst (default 3.0). Tuned for the Canon 5D Mark "
                         "IV (~7 fps) and Canon R5 (12-20 fps): burst frames are "
                         "tens-to-hundreds of ms apart, so a few seconds "
                         "captures a full burst while a new shot 30 s later "
                         "starts a new one. Requires --burst.")
    ap.add_argument("--burst-sim", type=float, default=0.8,
                    help="minimum cosine similarity between a frame's BioCLIP "
                         "embedding and the burst's earliest frame for it to "
                         "count as the SAME bird and join the merged result "
                         "(default 0.8). Lower = merges more; higher = only "
                         "near-identical frames merge. Requires --burst.")
    ap.add_argument("--month-grace", type=int, default=1,
                    help="±N months around the photo's month a species still "
                         "counts as a candidate - birds rarely carry a "
                         "calendar (default 1; 0 disables the grace window)")
    ap.add_argument("--analyze-all", action="store_true",
                    help="disable the bird pre-filter: also fully analyse "
                         "non-bird subjects (landscapes, people, macro - via "
                         "the whole tree of life) instead of recording them as "
                         "'non-bird' and skipping them. Previously skipped "
                         "non-bird photos are re-analysed on rerun.")
    ap.add_argument("--dc-fields", action="store_true",
                    help="also write the standard XMP fields dc:description "
                         "(human-readable caption) and dc:subject keywords "
                         "(Birds/<species>, Non-bird/<category>) - OPT-IN, and "
                         "only on sidecars birdid itself created (marked with "
                         "bird:dcOwned). By default birdid writes ONLY its "
                         "bird:* fields and never touches dc:* - existing "
                         "captions/keywords are preserved, never deleted; they "
                         "simply aren't maintained by birdid without this "
                         "flag. Foreign sidecars (pre-existing, no birdid "
                         "marker) never get dc:* written, with or without "
                         "this flag.")
    ap.add_argument("--dry-run", action="store_true", help="scan + plan only, no model calls")
    ap.add_argument("--no-tui", action="store_true", help="plain log output, no fullscreen UI")
    ap.add_argument("--list-candidates", action="store_true",
                    help="print candidate counts per region/month and exit")
    ap.add_argument("--upgrade-sidecars", action="store_true",
                    help="bring every bird XMP sidecar under the folder up to "
                         "the current pipeline version: (re)writes the definitive "
                         "capture time exif:DateTimeOriginal from the photo's "
                         "EXIF and bumps bird:pipelineVersion. Safe on "
                         "user-confirmed sidecars - only the capture time + "
                         "version are touched, never a verdict. Combine with "
                         "--repair-taxonomy to also correct wrong dwc bird ranks.")
    ap.add_argument("--repair-taxonomy", action="store_true",
                    help="with --upgrade-sidecars only (OPT-IN, off by default): "
                         "also correct the DarwinCore top ranks of CONFIRMED "
                         "birds - when a sidecar's confirmed species resolves in "
                         "the eBird taxonomy, its dwc:kingdom/phylum/class are "
                         "forced to Animalia/Chordata/Aves. Strictly DarwinCore: "
                         "bird:confirmed is never touched and stays the source "
                         "of truth. Deliberately opt-in so a plain upgrade run "
                         "never changes taxonomy unless asked to.")

    # --- DarwinCore auto-import (v1.5.0) ---
    # ON by default on every normal (scan/classify) run: a sidecar carrying a
    # DarwinCore identification written by another photo tool (IMatch,
    # Lightroom, digiKam, ...) is a human verdict made there, so it is
    # imported birdid-style - a species name (dwc:Taxon/dwc:scientificName or
    # dwc:Identification/dwc:verbatimIdentification) as a confirmation at 100%,
    # a species-less dwc:Taxon ladder as a group-partial pin. It WINS over
    # birdid's own auto-verdict (done/low-confidence), but never touches a
    # birdid confirmation (bird:confirmed) or group-partial (bird:status=
    # partial). Names are resolved against the eBird taxonomy first, then the
    # viewer's OPTIONAL Catalogue-of-Life store; an unresolvable name is
    # skipped (sidecar left as-is). Both flags are deliberate escape hatches.
    ap.add_argument("--no-dwc-import", action="store_true",
                    help="OPT-OUT: do not auto-import foreign DarwinCore "
                         "identifications on this run (auto-import is ON by "
                         "default).")
    ap.add_argument("--dwc-taxonomy", default=None, metavar="PATH",
                    help="override the auto-discovered viewer Catalogue of "
                         "Life taxonomy store used to resolve dwc-imported "
                         "species names the bundled eBird taxonomy does not "
                         "know (default: the viewer's per-user "
                         "tree-of-life.sqlite, or $BIRDID_DWC_TAXONOMY)")

    # --- user-confirmation commands (needs a photo folder) ---
    ap.add_argument("--confirm", metavar="SPECIES", default=None,
                    help="mark the matching sidecar(s) as user-confirmed with "
                         "this species (writes bird:confirmed=<species> and "
                         "aligns bird:species/topSpecies/confidence/summary to "
                         "the confirmed pick, status -> done; also mirrors the "
                         "verdict as a standard DarwinCore XMP block - "
                         "dwc:recordedBy from the photo's Artist, "
                         "dwc:identificationVerificationStatus='verified by "
                         "Person', dwc:Taxon hierarchy). A confirmed "
                         "capture is FROZEN: birdid never re-writes its "
                         "sidecar, not even with --force - the confirmation is "
                         "the user's final say. Use --photo to confirm one "
                         "capture instead of the whole folder. Lift it later "
                         "with --unconfirm.")
    ap.add_argument("--unconfirm", action="store_true",
                    help="remove bird:confirmed (and its DarwinCore mirror, "
                         "including the 'verified by Person' status) from the "
                         "matching sidecar(s), un-freezing them so a later run "
                         "can re-identify. The species fields are left as they "
                         "are. Use --photo to target one capture.")
    ap.add_argument("--photo", metavar="BASE", default=None,
                    help="with --confirm/--unconfirm: apply to the single "
                         "capture whose base name matches (e.g. IMG_1234) "
                         "instead of every .xmp sidecar in the folder.")
    ap.add_argument("--bird-region", metavar="N", default=None,
                    help="with --confirm/--unconfirm: target a SINGLE REGION "
                         "of a multi-bird capture by its 0-based index into "
                         "bird:regions (the per-bird counterpart of --confirm). "
                         "Confirming a region writes ITS OWN DarwinCore-"
                         "mirroring taxonomy (scientific name + "
                         "kingdom/phylum/class/order/family/genus/"
                         "specificEpithet + dateIdentified) into that region "
                         "record; the capture-level dwc block tracks the "
                         "PRIMARY region (see _region_primary_index: area "
                         "weighted by box centering) - it is written from "
                         "that region's confirmed species and removed when the "
                         "primary is unconfirmed. The capture is FROZEN once "
                         "every region is confirmed (--multi then skips it; "
                         "until then --multi re-classifies only the "
                         "unconfirmed regions).")

    # --- data management commands (no photo folder needed) ---
    ap.add_argument("-d", "--download", nargs="+", metavar="SPEC",
                    help="write real eBird region tables to the gitignored "
                         "regions_generated/ tree (preferred over the curated "
                         "seeds; never committed). The smallest division is "
                         "always written: <CONTINENT>/<SUBCONTINENT>/<COUNTRY>.csv "
                         "(or <COUNTRY>/<SUB>.csv with --subnational). SPEC is "
                         "a country code (e.g. SG/DE), or 'country CODE'; a "
                         "whole continent/subcontinent downloads every member "
                         "country, creating subregion folders as needed "
                         "(e.g. region AS, region AS-SOUTHEAST, region SEA, "
                         "region EUROPE; see --list region). Bare 'region' "
                         "resolves to the default country's SUBcontinent "
                         "(DE -> EU-WEST); 'region continent' to its continent "
                         "(DE -> EUROPE); 'region subcontinent CODE' / "
                         "'region continent CODE' for a specific country. A "
                         "pooled <REGION>.csv is kept alongside. INCREMENTAL: "
                         "parts already downloaded are skipped, only the "
                         "missing data is fetched. 'taxonomy' (keyless) fetches "
                         "the eBird/Clements taxonomy. Region tables need an "
                         "API key (--api); without one only the curated seeds "
                         "(EUROPE/SEA) apply.")
    ap.add_argument("-u", "--update", nargs="+", metavar="SPEC",
                    help="like --download but refreshes only the tables whose "
                         "eBird data is newer than what is stored - each "
                         "generated CSV records a '# data_date:' (the newest "
                         "observation date sampled: the date of the eBird data "
                         "itself, NOT the download date) that --update compares "
                         "against the newest data the API serves (default "
                         "target: the current year, so 2025-sampled tables get "
                         "2026 data; months not yet complete in the target "
                         "year fall back to the previous year so no month is "
                         "left empty). Missing tables are fetched too. Pass "
                         "--year to pin the target year.")
    ap.add_argument("--list", nargs="*", metavar="KIND",
                    help="list countries/regions available for download "
                         "(optional filter: country | region; or 'downloadable' "
                         "to show every eBird country via the API key, "
                         "'downloadable subnational1 <CODE>' for a country's "
                         "subregions)")
    ap.add_argument("--api", nargs="?", const="__show__", metavar="KEY",
                    help="store your eBird API key (--api <key>); bare --api shows status")
    ap.add_argument("--ebird-locales", action="store_true",
                    help="list the eBird common-name locales (code<TAB>English "
                         "name) the viewer can download for bilingual display "
                         "(e.g. de, fr_CA, pt_BR, zh_HK, ...)")
    ap.add_argument("--ebird-names", metavar="LOCALE",
                    help="download one locale's common names from the eBird "
                         "taxonomy API into <data_dir>/names/<LOCALE>.json "
                         "(scientific -> name, species rows; needs network once; "
                         "the taxonomy endpoint works without a key). The viewer "
                         "reads these files to localize the bird-name display "
                         "(primary + secondary language, Merlin-style).")
    ap.add_argument("--initialize", action="store_true",
                    help="one-time setup: download the eBird taxonomy + BioCLIP 2/"
                         "TreeOfLife backends so everything works offline")
    ap.add_argument("--download-backends", action="store_true",
                    help="predownload the BioCLIP 2 + TreeOfLife backends AND "
                         "the int8 ONNX image encoder so a later run works "
                         "fully offline (same backend part as --initialize)")
    ap.add_argument("--onnx-encoder", action="store_true",
                    help="OPT-IN: use the int8 ONNX CPU image encoder "
                         "('birdid --download-backends' + 'pip install "
                         "onnxruntime') instead of the pybioclip/torch "
                         "default. Decoupled from onnxruntime's presence: "
                         "installing onnxruntime for the ONNX multi-bird "
                         "detector does NOT flip the encoder - torch stays "
                         "the default unless you pass this flag or set "
                         "$BIRDID_ONNX_IMAGE_ENCODER. Measured ~2x faster "
                         "end-to-end at a small accuracy cost (see "
                         "docs/encoder-fastpath-validation.md)")
    ap.add_argument("--no-onnx-encoder", action="store_true",
                    help="force the pybioclip CPU (torch) image encoder even "
                         "when --onnx-encoder / $BIRDID_ONNX_IMAGE_ENCODER "
                         "opted in - use to rule out int8 quantization drift "
                         "when comparing results")
    ap.add_argument("--download-detector", action="store_true",
                    help="download the OPTIONAL dedicated ONNX multi-bird "
                         "detector (RT-DETR R18VD, COCO 'bird' class only, "
                         "~21 MB, Apache-2.0) into the model cache and ALSO "
                         "auto-install the onnxruntime it needs (pip install "
                         "onnxruntime into the same interpreter, skipped when "
                         "already importable). A SEPARATE download from "
                         "--initialize, so BioCLIP-only users get no surprise "
                         "model. Needs network once. Without it, --multi uses "
                         "the built-in zero-shot BioCLIP detector.")
    ap.add_argument("--device", choices=["auto", "npu", "cpu"], default="auto",
                    help="compute device for the BioCLIP 2 image encoder: "
                         "'auto' (default) uses the AMD NPU when the hardware "
                         "is present AND the VitisAI EP (Ryzen AI Software) is "
                         "installed, else the CPU; 'npu'/'cpu' force a device "
                         "(npu falls back to cpu if the EP is missing). On the "
                         "CPU the int8 ONNX image encoder is used ONLY when "
                         "opted in (run 'birdid --download-backends' + 'pip "
                         "install onnxruntime', then pass --onnx-encoder or "
                         "set $BIRDID_ONNX_IMAGE_ENCODER); otherwise "
                         "pybioclip/torch is the default. Override the encoder "
                         "path with $BIRDID_ONNX_IMAGE_ENCODER")
    ap.add_argument("--api-delay", type=float, default=1.5,
                    help="seconds between eBird API calls (rate-limit guard, default 1.5)")
    ap.add_argument("--sample-dates", type=int, default=2,
                    help="sample dates per month for --download (default 2)")
    ap.add_argument("--year", type=int, default=None,
                    help="historic-data year to sample: default 2025 for "
                         "--download (a complete year), the current year for "
                         "--update (the newest data eBird serves)")
    ap.add_argument("--subnational", action="store_true",
                    help="with --download country <CODE>: also fetch that "
                         "country's subnational1 regions and write them as "
                         "<COUNTRY>/<SUB>.csv (smallest division) instead of a "
                         "single country table")
    ap.add_argument("--cache", nargs="+", metavar="SUB [REGION...]",
                    help="manage the species-embedding cache (no photo folder, "
                         "no API key needed). 'build [REGION...]' precomputes "
                         "embeddings for a region's candidate species so a "
                         "later run encodes nothing on the fly (default: all "
                         "loaded regions). 'clean [REGION...]' gets rid of "
                         "data: with regions it removes those regions' species "
                         "from the cache and keeps everything else; with no "
                         "region it drops the stale species no loaded table "
                         "can use (default: all loaded regions) - no model "
                         "needed. 'update [REGION...]' syncs the cache with "
                         "the current eBird tables: drop species no longer in "
                         "any table and encode newly-needed ones (incremental). "
                         "REGION codes come from the eBird tables, e.g. DE, "
                         "EU-WEST, AS-SOUTHEAST, EUROPE")
    ap.add_argument("--status", action="store_true",
                    help="print a machine-readable JSON snapshot of the "
                         "install + data state (API key, region tables, cache, "
                         "downloaded models) - the viewer's management panel "
                         "and feature gating read this. Local-only, no network, "
                         "no model load.")
    ap.add_argument("--download-hotspots", nargs="+", metavar="CODE",
                    help="fetch the eBird hotspot reference list for each "
                         "region into <data_dir>/hotspots/<CODE>.json - a "
                         "compact offline store the viewer's day report reads "
                         "for precise place names (nearest hotspot instead of "
                         "just the country). Codes are eBird region codes "
                         "(SG, DE, ... or a subnational1 like US-CA); one file "
                         "per code, rate-limited, needs an API key (--api).")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)

    # --- data management commands (no photo folder needed) ---
    mgmt = (args.initialize or args.download_backends or args.download_detector
            or args.api is not None or args.list is not None or args.download
            or args.update or args.cache is not None or args.status
            or args.download_hotspots is not None
            or args.ebird_locales or args.ebird_names is not None)
    if mgmt:
        try:
            if args.download_hotspots is not None:
                from ebird_data import download_hotspots, get_api_key
                download_hotspots(data_dir, args.download_hotspots,
                                  key=get_api_key())
            elif args.download_detector:
                run_download_detector()
            elif args.initialize or args.download_backends:
                from ebird_data import initialize
                initialize(data_dir, data_dir / "regions")
                run_download_encoder()
                Path(args.checklists_dir).mkdir(parents=True, exist_ok=True)
                print(f"birdid: central checklists dir: {args.checklists_dir} "
                      "(drop eBird exports like S123456789_observations.csv there)")
            elif args.ebird_locales:
                from ebird_data import list_locales
                for code, name in list_locales().items():
                    print(f"{code}\t{name}")
            elif args.ebird_names is not None:
                from ebird_data import list_locales, download_locale_names
                # The locale code keeps its case (eBird codes are mixed-case:
                # en_UK, pt_BR, zh_HK …) so the cached file name matches the
                # code the viewer's pickers send back.
                locale = args.ebird_names.strip()
                if locale not in list_locales():
                    raise SystemExit(
                        f"birdid: unknown eBird locale '{locale}'.\n"
                        "        Run 'birdid --ebird-locales' for the codes "
                        "this pipeline can download.")
                n = download_locale_names(data_dir, locale)
                print(f"birdid: cached {n} {locale} common names -> "
                      f"{data_dir / 'names' / (locale + '.json')}")
            elif args.api is not None:
                from ebird_data import handle_api
                handle_api(args.api)
            elif args.list is not None:
                from ebird_data import list_regions
                list_regions(data_dir, args.list)
            elif args.cache is not None:
                run_cache(data_dir, Path(args.cache_dir), args.cache)
            elif args.status:
                run_status(data_dir, Path(args.cache_dir),
                           Path(args.checklists_dir))
            elif args.update:
                from ebird_data import set_api_delay, update
                set_api_delay(args.api_delay)
                update(data_dir, args.update, year=args.year,
                       sample_dates=args.sample_dates,
                       subnational=args.subnational)
            elif args.download:
                from ebird_data import set_api_delay, download
                set_api_delay(args.api_delay)
                download(data_dir, args.download, year=args.year,
                         sample_dates=args.sample_dates,
                         subnational=args.subnational)
        except (ValueError, RuntimeError, OSError, KeyError) as e:
            if _is_write_error(e):
                sys.exit(f"birdid: ERROR: {e}\n"
                         f"Writing was rejected - the destination is "
                         f"read-only or unwritable. {_write_rejection_hint()}")
            sys.exit(f"birdid: ERROR: {e}")
        return

    if not args.folder and not args.list_candidates:
        ap.error("the following arguments are required: folder  "
                 "(or use a management command: --download/--update/--list/"
                 "--api/--initialize/--cache/--status/--list-candidates)")

    root = None
    if args.folder:
        root = Path(args.folder).expanduser().resolve()
        if not root.is_dir():
            sys.exit(f"folder not found: {root}")
        # Heal duplicate <base>.xmp sidecars that differ only in case (the old
        # viewer's flag write created a lowercase one next to the pipeline's
        # original-case one). Runs before EVERY photo-touching command so
        # confirm / region-confirm / multi all operate on a single sidecar.
        if not args.dry_run:
            try:
                removed = _consolidate_duplicate_sidecars(root)
                if removed:
                    print(f"birdid: consolidated {removed} duplicate sidecar(s) "
                          "(mixed-case <base>.xmp)")
            except Exception as e:
                print(f"  note: sidecar consolidation skipped: {e}")

    # --- sidecar upgrade to the current pipeline version (no model run) ---
    if args.upgrade_sidecars:
        if args.dry_run:
            print("birdid: --upgrade-sidecars with --dry-run: no sidecars changed")
            return
        report = _UpgradeReport()
        report.plain_line(f"birdid: upgrading bird sidecars under {root} to "
                          f"pipeline {PIPELINE_VERSION}")
        if args.repair_taxonomy:
            report.plain_line("birdid:   --repair-taxonomy ON: correcting the "
                              "DarwinCore top ranks of confirmed birds")
        nearby_window = timedelta(minutes=args.gps_window_minutes) \
            if args.gps_window_minutes > 0 else None
        upgraded, skipped = upgrade_sidecars(root, Path(args.data_dir),
                                             report=report,
                                             nearby_window=nearby_window,
                                             repair_taxonomy=args.repair_taxonomy,
                                             tracks_dir=args.tracks_dir,
                                             no_track_gpx=args.no_track_gpx)
        line = (f"birdid: upgraded {upgraded} sidecar(s) to pipeline "
                f"{PIPELINE_VERSION}")
        if skipped:
            breakdown = ", ".join(
                f"{n} {_SKIP_LABELS.get(r, r)}"
                for r, n in sorted(report.skip_reasons.items()))
            line += f" ({skipped} skipped: {breakdown})"
        report.plain_line(line)
        for path, text in report.skip_lines:
            report.plain_line(f"birdid:   skipped {path}: {text}")
        return

    # --- user confirmation (set/clear bird:confirmed) - no model run ---
    if args.confirm is not None or args.unconfirm:
        try:
            taxonomy_path = find_taxonomy(data_dir)
            taxonomy = load_taxonomy(taxonomy_path)
            manifest_path = Path(args.manifest) if args.manifest \
                else root / "birdid_manifest.json"
            if args.bird_region is not None:
                # Per-region confirmation: target ONE bird of a multi-bird
                # capture (its own taxonomy ladder + verification markers; the
                # capture dwc tracks the primary region). See run_region_confirm.
                try:
                    region_idx = int(args.bird_region)
                except (TypeError, ValueError):
                    raise ValueError(
                        f"--bird-region must be a 0-based region index, got "
                        f"{args.bird_region!r}")
                if region_idx < 0:
                    raise ValueError("--bird-region must be a 0-based region index")
                touched, skipped, notes = run_region_confirm(
                    root, args.photo, args.confirm, args.unconfirm, region_idx,
                    manifest_path, taxonomy, taxonomy_path)
                for line in notes:
                    print(line)
                if args.unconfirm:
                    print(f"birdid: un-confirmed region {region_idx} on "
                          f"{touched} sidecar(s)"
                          + (f", {skipped} already had no region confirmation"
                             if skipped else ""))
                else:
                    print(f"birdid: confirmed region {region_idx} as "
                          f"'{args.confirm}' on {touched} sidecar(s)"
                          + (f", {skipped} already carried that region "
                             f"confirmation" if skipped else ""))
            else:
                touched, skipped, notes = run_confirm(
                    root, args.photo, args.confirm, args.unconfirm,
                    manifest_path, taxonomy, taxonomy_path, data_dir)
                for line in notes:
                    print(line)
                if args.unconfirm:
                    print(f"birdid: un-confirmed {touched} sidecar(s)"
                          + (f", {skipped} already had no flag" if skipped else ""))
                else:
                    print(f"birdid: confirmed {touched} sidecar(s) as "
                          f"'{args.confirm}'"
                          + (f", {skipped} already carried that confirmation"
                             if skipped else ""))
        except (ValueError, OSError, RuntimeError) as e:
            if _is_write_error(e):
                sys.exit(f"birdid: ERROR: {e}\n"
                         f"Writing was rejected - the photo folder is "
                         f"read-only or unwritable. {_write_rejection_hint()}")
            sys.exit(f"birdid: ERROR: {e}")
        return

    data_dir = Path(args.data_dir)
    regions_dir = data_dir / "regions"
    taxonomy_path = find_taxonomy(data_dir)

    db = SpeciesDB(regions_dir, data_dir / "regions_generated")
    db.load()
    taxonomy = load_taxonomy(taxonomy_path)
    tax_src = taxonomy_path.name if taxonomy_path else "none"
    print(f"eBird tables: {', '.join(db.regions())}   taxonomy: "
          f"{tax_src} ({len(taxonomy)} names)")
    gen = [r for r in db.regions() if db.source(r) == "generated"]
    if gen:
        print(f"generated (API-derived) tables in use: {', '.join(gen)} "
              "(gitignored - preferred over the curated seeds)")

    # Optional viewer Catalogue-of-Life store for dwc auto-import resolution
    # (v1.5.0). None when the viewer never installed it (or it was moved);
    # auto-import then simply skips names the bundled eBird taxonomy can't
    # resolve. Read-only — the pipeline never writes to the store.
    col_store = _dwc_taxonomy_store(args.dwc_taxonomy)
    if col_store:
        print(f"dwc taxonomy store: {col_store.name} (viewer Catalogue of "
              f"Life - resolves dwc-imported species outside eBird)")

    avibase_sci, avibase_common = load_avibase(data_dir)
    if avibase_sci:
        print(f"Avibase: {len(avibase_sci)} species ids loaded "
              f"({AVIBASE_URL}<id>)")

    if args.list_candidates:
        for reg in db.regions():
            for m in range(1, 13):
                n = len(db.candidates(reg, m))
                print(f"{reg} {datetime(2020, m, 1):%b}: {n} candidates")
        return

    manifest_path = Path(args.manifest) if args.manifest else root / "birdid_manifest.json"
    manifest = load_manifest(manifest_path)

    # --- write probe: fail fast on a read-only destination ---------------
    # The pipeline writes <base>.xmp sidecars + a manifest INTO the photo
    # folder. On a read-only mount (external drive mounted ro, no write
    # permission) every write fails with EROFS/EACCES - but only AFTER the
    # model has warmed and the photos have been classified, which used to end
    # in a bare 'FATAL: [Errno 13] Permission denied' that explained nothing.
    # Probe the folder now (before the TUI and any model work) so a read-only
    # drive is reported clearly and nothing expensive is wasted. --dry-run
    # writes nothing, so it skips the probe. The probe file is removed again;
    # if the unlink somehow fails it is a 20-byte dotfile, harmless.
    if not args.dry_run:
        probe = root / ".birdid-write-test"
        try:
            # A stale probe file (left by a run killed between create+unlink)
            # must not be misread as 'cannot write' via EEXIST - clear it first.
            if probe.exists():
                probe.unlink()
            with open(probe, "xb") as f:
                f.write(b"birdid write probe")
        except OSError as e:
            sys.exit(
                f"birdid: ERROR: cannot write into the photo folder {root}:\n"
                f"  {e}\n"
                f"The pipeline must write <base>.xmp sidecars and a manifest "
                f"there. {_write_rejection_hint()}")
        else:
            try:
                probe.unlink()
            except OSError:
                pass

    tui = TUI(enabled=not args.no_tui)
    tui.start()
    tui_thread = threading.Thread(target=tui.run_loop, daemon=True)
    tui_thread.start()
    summary_lines: list[str] = []
    fatal = False
    lc_new = 0
    nd_n = 0
    lc_skipped = []
    kept_n = 0
    kept_lines: list[str] = []
    lc_review: list[tuple[float, str, str]] = []
    # write-state for the end summary: whether the manifest was ever saved, and
    # the first write rejection seen (a read-only drive must not end with
    # 'N errors -> manifest <path>' as if the manifest was written).
    manifest_saved = False
    manifest_err = ""
    write_blocked = False
    write_blocked_err = ""
    sidecars_written = 0
    try:
        # --- Phase 1: scan & classify ---
        tui.set(phase="scanning", stage="scan", message="walking folder tree")
        captures = scan_folder(root, manifest,
                               on_progress=lambda done, total: tui.progress(
                                   "scan", done, total))
        tui.set(scanned=len(captures))

        pending = []
        done_n = 0
        nb_n = 0
        as_bird_n = 0
        error_n = 0
        confirmed_n = 0
        partial_n = 0
        partial_only_skipped_n = 0
        multi_skipped_n = 0
        dwc_confirmed_n = 0
        dwc_partial_n = 0
        for i, cap in enumerate(captures, 1):
            tui.progress("status", i, len(captures),
                         "checking existing sidecars")
            # --- DarwinCore auto-import (v1.5.0) --------------------------
            # A sidecar written by another DarwinCore-aware tool (IMatch,
            # Lightroom, digiKam, ...) carries a human verdict made THERE.
            # Import it before classify_capture so the freshly-imported
            # sidecar reads 'confirmed' (a full species) or 'partial' (a
            # species-less ladder) and is never re-identified. Auto-import is
            # automatic (no flag) and ON by default; --no-dwc-import opts out.
            # import_dwc_if_foreign is idempotent: it skips sidecars birdid
            # already owns (bird:confirmed / bird:status=partial), so an
            # imported capture is exempt on every later run, and it writes
            # nothing under --dry-run (the would-be status is still counted so
            # the dry-run plan shows it).
            if not args.no_dwc_import:
                sc = cap.sidecar()
                if sc.exists() and not sidecar_confirmed(sc) \
                        and sidecar_status(sc) != "partial":
                    try:
                        dwc_st = import_dwc_if_foreign(
                            sc, taxonomy, taxonomy_path, data_dir, manifest,
                            col_store=col_store, dry_run=args.dry_run)
                        if dwc_st == "confirmed":
                            dwc_confirmed_n += 1
                        elif dwc_st == "partial":
                            dwc_partial_n += 1
                    except Exception as e:   # noqa: BLE001 - never break a run
                        tui.plain_line(f"  note: dwc import skipped for "
                                       f"{sc.name}: {e}")
            status = classify_capture(cap, args.force)
            # A capture the viewer flagged 'contains multiple birds' is a
            # re-runnable request: under --multi it is queued for multi-bird
            # analysis when it still has work, even if its whole-image sidecar
            # is already done. The flag never makes a capture pending on a
            # normal run (single-bird behaviour is unchanged), and a
            # frozen/confirmed capture stays exempt — with ONE exception: a
            # multi-bird capture whose regions are ALL user-confirmed is fully
            # done (every bird verified), so it is skipped even though no
            # capture-level confirmation was ever written (e.g. the viewer
            # confirmed the regions directly); a capture with only SOME regions
            # confirmed is still queued, and the --multi loop re-classifies
            # exactly the unconfirmed regions (see _classify_boxes).
            is_multi = sidecar_multi(cap.sidecar())
            multi_needs_work = (is_multi and status != "confirmed"
                                and not (is_multi
                                         and _regions_all_confirmed(cap.sidecar())))
            if getattr(args, "multi", False) and multi_needs_work:
                status = "pending"
            if getattr(args, "multi", False) and not args.partial_only:
                # --multi is a FILTER, not an adder — parallel to
                # --partial-only: a --multi run queues ONLY the captures
                # flagged 'contains multiple birds' that still have work, and
                # NEVER re-sweeps the folder's normal pending backlog
                # (group-partials, no-data, as-bird requests, ...). Without
                # this, a --multi run silently reprocessed every group-partial
                # capture too — a real folder queued 91 partials on top of 5
                # multi captures, which reads as '--multi processed things it
                # should not'. The counters below stay folder-wide so the
                # report remains honest.
                if multi_needs_work:
                    pending.append(cap)
                if status == "partial":
                    partial_n += 1
                elif status == "confirmed":
                    confirmed_n += 1
                elif status == "done":
                    done_n += 1
                elif status == "non-bird":
                    nb_n += 1
                elif status in ("low-confidence", "no-data", "pending"):
                    pass  # out of scope (or just queued) — nothing to report
                else:
                    error_n += 1
                continue
            if status == "partial":
                # group-partial confirmation: the viewer pinned the subject's
                # group but not the species, so birdid must re-identify it —
                # prefixed to that group via the sidecar's dwc:Taxon ladder.
                # Always queued: it is the exact target set of --partial-only,
                # and on a normal run a partial is just pending work.
                pending.append(cap)
                partial_n += 1
            elif status == "pending":
                if args.partial_only:
                    partial_only_skipped_n += 1
                else:
                    # A viewer 'this is a bird' request (bird:asBird) re-queues
                    # a capture the coarse pre-filter once excluded as
                    # 'non-bird' — the run classifies it through the bird
                    # ladder (see classify(..., force_bird=True)).
                    if sidecar_as_bird(cap.sidecar()):
                        as_bird_n += 1
                    pending.append(cap)
            elif status == "confirmed":
                # user-confirmed: frozen - never re-processed, even under
                # --force. Un-confirm (birdid --unconfirm) to re-identify.
                confirmed_n += 1
            elif status == "done":
                done_n += 1
            elif status == "non-bird":
                if args.analyze_all and not args.partial_only:
                    # --analyze-all: re-analyse photos the pre-filter skipped
                    pending.append(cap)
                else:
                    nb_n += 1
                    if args.partial_only:
                        partial_only_skipped_n += 1
            elif status == "low-confidence":
                if args.include_low_confidence:
                    # review pass: re-analyse the flagged captures
                    if args.partial_only:
                        partial_only_skipped_n += 1
                    else:
                        pending.append(cap)
                else:
                    lc_skipped.append(cap)
            elif status == "no-data":
                # flagged for review last run because the region had no eBird
                # data. Re-analyse by default: a re-run after --download picks
                # them up, and the per-region prompt lets the user choose
                # whole-tree-of-life vs flag again.
                if args.partial_only:
                    partial_only_skipped_n += 1
                else:
                    pending.append(cap)
            else:
                error_n += 1

        tui.set(phase="ready", pending=len(pending), done=done_n, error=error_n, total=len(pending),
                message=f"{len(pending)} to process")

        if args.dry_run:
            summary_lines.append(
                f"scan: {len(captures)} captures | {done_n} done | "
                f"{confirmed_n} confirmed | {nb_n} non-bird | "
                f"{partial_n} partial | {error_n} error | {len(pending)} pending")
            if args.partial_only:
                summary_lines.append(
                    "partial-only: only group-partial captures queued "
                    f"({partial_only_skipped_n} skipped - not a group-partial); "
                    "each identified prefixed to its pinned group.")
            if getattr(args, "multi", False) and not args.partial_only:
                summary_lines.append(
                    "multi-only: only captures flagged 'contains multiple "
                    "birds' are queued; every other capture is skipped "
                    "(group-partials need --partial-only, not --multi).")
            if args.force:
                summary_lines.append(
                    "forced run: all captures would be re-identified in place "
                    "(sidecars kept, only bird-ID fields overwritten; "
                    "user-confirmed captures are exempt; group-partials stay "
                    "prefiltered to their pinned group).")
            if as_bird_n:
                summary_lines.append(
                    f"as-bird: {as_bird_n} capture(s) flagged 'this is a bird' "
                    "(bird:asBird) queued - each identified through the bird "
                    "ladder, bypassing the coarse non-bird gate.")
            if dwc_confirmed_n or dwc_partial_n:
                summary_lines.append(
                    f"dwc auto-import: {dwc_confirmed_n} confirmed, "
                    f"{dwc_partial_n} partial (foreign DarwinCore "
                    f"identifications recorded - not shown as pending).")
            for cap in pending[:20]:
                summary_lines.append(f"  [pending] {cap.primary()} -> {cap.sidecar()}")
            if len(pending) > 20:
                summary_lines.append(f"  ... and {len(pending) - 20} more")
            summary_lines.append("dry-run: nothing processed.")
        elif not pending:
            summary_lines.append(
                f"scan: {len(captures)} captures | {done_n} done | "
                f"{confirmed_n} confirmed | {nb_n} non-bird | "
                f"{partial_n} partial | {error_n} error | 0 pending - nothing to do.")
            if args.partial_only and partial_only_skipped_n:
                summary_lines.append(
                    "partial-only: no group-partial captures to re-identify "
                    f"({partial_only_skipped_n} skipped - not a group-partial).")
            if dwc_confirmed_n or dwc_partial_n:
                summary_lines.append(
                    f"dwc auto-import: {dwc_confirmed_n} confirmed, "
                    f"{dwc_partial_n} partial (foreign DarwinCore "
                    f"identifications recorded).")
                if not args.dry_run:
                    # The dwc imports wrote confirmed/partial entries into the
                    # in-memory manifest; with nothing pending the processing
                    # loop (which normally saves it) never runs, so persist
                    # the imports here or they'd be lost on the next run.
                    try:
                        save_manifest(manifest_path, manifest)
                        manifest_saved = True
                    except OSError as e:
                        if not write_blocked:
                            write_blocked = True
                            write_blocked_err = str(e)

        # --- Phase 1.5: one batched EXIF read for ALL photos, then GPS means ---
        # Runs on EVERY real run (not --dry-run) that has captures — even when
        # 0 are pending — so a fully-processed folder still gets its per-folder
        # GPX track file (<folder>/<folder>.gpx) from a matched .gpx/.LOG/.TES
        # (folder tree or --tracks-dir), exactly like the standalone
        # track-builder. This phase used to sit inside the `if not summary_lines:`
        # gate below, so a run with nothing to identify skipped it entirely and
        # never produced the track file. --dry-run keeps the fast plan: no EXIF
        # read, no track phase (and no model load - the 0-pending path never
        # warms the classifier).
        meta_map: dict = {}
        dir_gps: dict = {}
        nearby_map: dict = {}
        tracker_map: dict = {}
        track_collector = None
        nearby_window = timedelta(minutes=args.gps_window_minutes) \
            if args.gps_window_minutes > 0 else None
        if captures and not args.dry_run:
            tui.set(stage="exif", message=f"reading EXIF for {len(captures)} captures")
            all_files = [f for cap in captures for f in cap.files]
            meta_map = read_exif_batch(
                all_files,
                on_progress=lambda done, total: tui.progress(
                    "exif", done, total, f"reading EXIF for {len(captures)} captures"))
            dir_gps = compute_dir_gps(meta_map)
            nearby_map = compute_nearby_gps(meta_map) if nearby_window else {}

            # --- Phase 1.55: GPS track-file fallback (auto-detect) ---
            # A .gpx/.LOG/.TES tracker in the photo folders geotags photos that
            # have no GPS tag (region then resolves from coordinates instead of
            # prompting / defaulting). Tracks also come from --tracks-dir (a
            # dedicated GPS folder outside the photo tree); each folder gets the
            # track whose time span best matches its photo window. Built from
            # ALL scanned captures (not just pending) so a folder with nothing
            # queued still gets its track; the notes ARE the run-log/report
            # visibility of the assignment.
            if not args.no_tracker:
                tracker_map, tracker_notes = build_tracker_registry(
                    captures, meta_map, tracks_dir=args.tracks_dir)
                for note in tracker_notes:
                    tui.plain_line(note)
            # Per-folder GPX output (track-builder parity): collects each
            # capture's resolved position per folder, emitted after the loop.
            # Populated for EVERY capture up front so the emitted GPX reflects
            # the whole folder (a waypoint per geotagged photo) even when the
            # identification loop below only touches the pending ones; the
            # loop's add() is a dedupe no-op for already-seen photos.
            track_collector = _FolderTrackCollector(tracker_map)
            for cap in captures:
                primary = cap.primary()
                track_collector.add(
                    primary, meta_map.get(str(primary.resolve()), {}),
                    None, None, None, None)

        if not summary_lines:

            # --- Phase 1.6: no-GPS region override (one question per run) ---
            # Photos with no usable GPS resolve to --region (default DE). In TUI
            # mode, ask once for the country/region they were taken in instead
            # of silently assuming the default. --no-tui keeps --region as the
            # non-interactive form.
            region_override: str | None = None
            if pending and not args.dry_run:
                no_gps = sum(
                    1 for cap in pending
                    if resolve_location(
                        cap.primary(),
                        meta_map.get(str(cap.primary().resolve()), {}),
                        dir_gps, tracker_map, nearby_map, nearby_window)[2]
                    == "none")
                if no_gps:
                    valid = sorted(set(db.regions()) | set(REGION_BBOXES)
                                   | set(REGION_POOLS))
                    if tui.enabled:
                        region_override = ask_region_override(tui, no_gps,
                                                              args.region, valid)
                    elif getattr(args, "region_prompt", False):
                        # GUI protocol: pause and ask instead of silently using
                        # the default (the viewer reads the question on stdout,
                        # shows its country dialog, writes the answer on stdin).
                        region_override = ask_region_prompt_stdin(
                            no_gps, args.region, valid)
                    if region_override:
                        tui.plain_line(f"using region override '{region_override}' "
                                       f"for GPS-less photos.")

            # --- Phase 2: classifier backend ---
            # Explicit, timed model load BEFORE the loop - the BioCLIP 2 build
            # can take ~2-4 min on first run, and doing it inside the first
            # classify() used to leave the TUI stuck on "classifying <name>"
            # (looking crashed). warm() reports progress + elapsed instead.
            tui.set(stage="classify",
                    message="loading BioCLIP 2 model (first load ~2-4 min, "
                            "subsequent runs fast)...")
            classifier = make_classifier(args)
            def on_progress(stage, msg):
                tui.set(stage=stage, message=msg)
                if not tui.enabled:      # plain log output: echo the step too
                    print(f"  [{stage}] {msg}", flush=True)
            def on_progress_bar(stage, done, total, msg=""):
                tui.progress(stage, done, total, msg)
            classifier.progress = on_progress
            classifier.progress_bar = on_progress_bar
            tui.plain_line(getattr(classifier, "device_note",
                                   "device: cpu"))
            classifier.warm()
            tui.plain_line(f"classifier: {classifier.describe()}")

            # Multi-bird region proposal (only touched when a capture is
            # flagged / --multi). The built-in zero-shot BioCLIP crop detector
            # needs no download; the dedicated ONNX detector (birdid
            # --download-detector) slots in behind the same Detector interface
            # in make_detector when downloaded + onnxruntime is present.
            detector = make_detector(args, classifier)
            # The single-bird path uses the same detector to crop-and-classify
            # the bird box (classify(..., detector_crop=True)) - it measurably
            # beats full-frame on close-ups. None (no ONNX model, no opt-in)
            # simply means full-frame classification, unchanged behaviour.
            classifier.detector = detector
            if detector is not None:
                note = getattr(detector, "note", "")
                if getattr(args, "multi", False) or "ONNX" in note:
                    tui.plain_line(f"detector: {detector.describe()} "
                                   f"- {note} (single-bird close-up crop + "
                                   f"multi-bird regions)")
            elif getattr(args, "multi", False):
                tui.plain_line("multi-bird: no automated detector available - "
                               "only user-drawn boxes will be identified (run "
                               "'birdid --download-detector' for automated "
                               "bird-box detection)")

            report_rows = []
            stop = tui.stop_flag
            checklist_cache: dict[str, list[tuple[str, str]]] = {}
            # per-region decision for photos whose region has no eBird data
            # ('tol' = whole-tree-of-life, 'flag' = skip + status 'no-data')
            no_data_choice_cache: dict[str, str] = {}
            central = (CentralChecklists(Path(args.checklists_dir), taxonomy)
                       if not args.no_checklist else CentralChecklists(None, taxonomy))
            tui.plain_line(central.report())

            def capture_checklist(cap: Capture) -> list[tuple[str, str]]:
                if args.no_checklist:
                    return []
                cl_path = find_checklist(cap.directory, root)
                if cl_path is None:
                    return []
                key = str(cl_path)
                if key not in checklist_cache:
                    checklist_cache[key] = [
                        (normalize_species(s, taxonomy)[0], "checklist")
                        for s in load_checklist(cl_path) if s.strip()]
                return checklist_cache[key]

            # --- Phase 2.5: burst grouping (opt-in --burst) ---
            # Group pending captures into bursts by EXIF capture time (never
            # mtime / folder name). Classification is LAZY: when the loop below
            # reaches the first member of a group it classifies the WHOLE burst
            # once (classify_burst) and reuses the shared result for every
            # member, so the per-capture write path stays exactly as-is and the
            # default (no --burst) is untouched.
            burst_groups: list = []
            burst_member_of: dict = {}
            if args.burst:
                burst_groups, burst_member_of = _group_bursts(
                    pending, meta_map, args.burst_gap)
                if burst_groups:
                    n_burst = sum(len(g) for g in burst_groups)
                    tui.plain_line(
                        f"burst mode: {len(burst_groups)} burst(s) over "
                        f"{n_burst} captures (EXIF gap <= {args.burst_gap:g}s, "
                        f"same-bird cosine >= {args.burst_sim:.2f})")
            burst_results: dict = {}      # str(primary.resolve()) -> shared result
            burst_done: set = set()       # group indices already classified

            # Persist the manifest, remembering whether/why it failed so the
            # end summary can say so honestly (a read-only drive must not end
            # with '-> manifest <path>' as if the file was written).
            def _save_manifest():
                nonlocal manifest_saved, manifest_err
                try:
                    save_manifest(manifest_path, manifest)
                    manifest_saved = True
                    manifest_err = ""
                except OSError as e:
                    manifest_err = str(e)
                    raise

            # --- Phase 3: process ---
            tui.set(phase="running")
            stop_early = False            # set when no result can be saved
            stop_early_note = ""
            for i, cap in enumerate(pending, 1):
                if stop.is_set() or (args.max and i > args.max):
                    break
                cap_files = cap.files
                primary = cap.primary()
                sidecar = cap.sidecar()
                rel = primary.relative_to(root)
                tui.set(current=str(rel), processed=i - 1)
                last = ""
                try:
                    # location: embedded GPS -> tracker -> nearby -> folder-mean
                    # -> --region
                    tui.set(stage="region", message="resolving region/month")
                    meta = meta_map.get(str(primary.resolve()), {})
                    lat, lon, gps_src, alt = resolve_location(
                        primary, meta, dir_gps, tracker_map, nearby_map,
                        nearby_window)
                    track_collector.add(primary, meta, lat, lon, gps_src, alt)
                    if region_override is not None and gps_src == "none":
                        # user supplied a region for the GPS-less photos this run
                        region = region_override
                        region_src = "prompt"
                    else:
                        region = region_for(lat, lon, args.region)
                        region_src = "gps" if gps_src != "none" else "default"
                    dt = meta.get("datetime") or folder_date(primary)
                    month = dt.month if dt else datetime.now().month
                    date_src = "exif" if meta.get("datetime") else ("folder" if dt else "today")

                    tui.set(stage="candidates", message=f"{region} month {month:02d}")
                    checklist = capture_checklist(cap)
                    # central checklists: species for this capture's (year, month)
                    central_list: list[tuple[str, str]] = []
                    if dt:
                        central_list = central.species_for(dt.year, dt.month)
                    # region-table species (for the "region too narrow" flag).
                    # Only meaningful when the base region has its own table:
                    # if it fell back to a wider pool (no country table) the
                    # pool IS the prior, so there is nothing to warn about.
                    central_outside: list[str] = []
                    if db.source(region):
                        region_names = {s.lower() for s, _ in
                                        db.candidates(region, month, args.month_grace)}
                        central_outside = sorted(
                            {c[0] for c in central_list
                             if c[0].lower() not in region_names})
                    central_added = sorted({c[0] for c in central_list})
                    # Staged ladder: strict (region, month) first, then the
                    # ±month grace, then each wider region tier again without
                    # then with the grace - so a confident photo is scored
                    # against a small list and only low-confidence shots widen
                    # the pool (see _build_ladder).
                    ladder = _build_ladder(db, region, month, args.month_grace,
                                           checklist, central_list)

                    if central_outside:
                        tui.plain_line(
                            f"  note: {len(central_outside)} central-checklist "
                            f"species outside {region} table: "
                            f"{', '.join(central_outside)} - region prior may be too narrow")

                    # --- group-partial re-run: the viewer pinned the subject's
                    # group (bird:status='partial' + a dwc:Taxon ladder) but not
                    # the species, so birdid must identify within ONLY that
                    # group. This bypasses the regional eBird ladder and the
                    # no-data prompt entirely in favour of a class-restricted
                    # tree-of-life search (the group IS the prefilter).
                    prefilter = sidecar_prefilter(sidecar)
                    if prefilter:
                        # The deepest pinned rank names the group in the TUI.
                        group_label = (prefilter.get("genus") or
                                       prefilter.get("family") or
                                       prefilter.get("order") or
                                       prefilter.get("class") or
                                       prefilter.get("phylum") or
                                       prefilter.get("kingdom") or "?")
                        if getattr(args, "analyze_all", False) and not args.partial_only:
                            # --analyze-all: the user asked for a fresh,
                            # UNRESTRICTED search, so the group pin is not used
                            # as a search restriction — the species is scored
                            # against the whole tree of life (the complement of
                            # --partial-only). This changes only the SEARCH:
                            # the pin is still consumed (status -> done) and
                            # its user-confirmed ladder is still kept by
                            # write_sidecar — confirmed taxonomy is never
                            # overridden by a model run.
                            tui.set(stage="classify",
                                    message=f"classifying {primary.name} "
                                            f"(--analyze-all, whole tree)")
                            result = classifier.classify_no_prefilter(
                                primary, taxonomy, region)
                        else:
                            tui.set(stage="classify",
                                    message=f"classifying {primary.name} "
                                            f"(group '{group_label}')")
                            result = classifier.classify_partial_prefilter(
                                primary, taxonomy, prefilter)
                    elif sum(len(st) for _, st in ladder) == 0:
                        if region not in no_data_choice_cache:
                            no_data_choice_cache[region] = ask_no_data_choice(tui, region)
                        if no_data_choice_cache[region] == "tol":
                            tui.set(stage="classify",
                                    message=f"classifying {primary.name} "
                                            f"(no prefilter)")
                            result = classifier.classify_no_prefilter(
                                primary, taxonomy, region)
                        else:
                            result = {
                                "species": "unknown",
                                "scientific": "",
                                "confidence": 0.0,
                                "alternatives": [],
                                "status": "no-data",
                                "reasoning": (f"no eBird region data for "
                                              f"'{region}' - flagged for "
                                              f"review; download it with "
                                              f"'birdid --download {region}' "
                                              f"(needs an API key) or rerun in "
                                              f"TUI mode to analyze without "
                                              f"the prefilter"),
                            }
                    else:
                        tui.set(stage="classify", message=f"classifying {primary.name}")
                        key = str(primary.resolve())
                        if key in burst_member_of:
                            # this capture belongs to a burst: classify the WHOLE
                            # burst once (the first member reached triggers it)
                            # and reuse the shared result for every member. A
                            # member that failed the same-bird gate is absent
                            # from burst_results and falls back to its own ID.
                            bix = burst_member_of[key]
                            if bix not in burst_done:
                                burst_done.add(bix)
                                tui.set(stage="classify",
                                        message=f"burst {len(burst_groups[bix])} "
                                                f"frames: {primary.name}")
                                burst_results.update(classifier.classify_burst(
                                    burst_groups[bix], ladder, taxonomy, region,
                                    month, sim=args.burst_sim))
                            if key in burst_results:
                                result = burst_results[key]
                            else:
                                # A burst member that failed the same-bird gate
                                # falls back to its own single-frame ID — honor
                                # a viewer 'this is a bird' flag (bird:asBird)
                                # there too.
                                result = classifier.classify(primary, ladder,
                                                             taxonomy, region,
                                                             month, dt,
                                                             force_bird=sidecar_as_bird(sidecar))
                        else:
                            # A viewer 'this is a bird' request (bird:asBird)
                            # forces the bird ladder instead of the coarse
                            # non-bird gate (see classify()).
                            result = classifier.classify(primary, ladder, taxonomy,
                                                         region, month, dt,
                                                         force_bird=sidecar_as_bird(sidecar))

                    tui.set(stage="parse", message="normalising species")
                    if not isinstance(result, dict) or not result.get("species"):
                        raise RuntimeError(f"bad classifier output: {result!r}")
                    species, scientific = normalize_species(str(result["species"]), taxonomy)
                    result["species"] = species
                    if not scientific and result.get("scientific"):
                        scientific = result["scientific"]
                    if scientific:
                        result["scientific"] = scientific
                    avibase_url = avibase_url_for(avibase_sci, avibase_common,
                                                  scientific, species)
                    avibase_id = avibase_url[len(AVIBASE_URL):] if avibase_url else ""
                    confidence = float(result.get("confidence", 0.0))
                    status = result.get("status") or (
                        "done" if confidence >= args.min_confidence else "low-confidence")
                    if (species not in ("unknown", "") and scientific == ""
                            and taxonomy and status != "non-bird"):
                        # A common name with no English-name match in the bird
                        # taxonomy (bioclip-2 common label, no scientific name) -
                        # not a spelling error, so say what actually happened.
                        tui.plain_line(
                            f"  note: '{species}' has no vernacular name associated to it")
                    # keep-best guard: a re-analysis (review pass, --analyze-all,
                    # a no-data retry) must never REGRESS a recorded result. The
                    # candidate ladder can change between runs (e.g. a region
                    # table gets downloaded, changing the softmax denominator),
                    # so the same photo can score differently - if the photo
                    # already holds a higher confidence, keep that record and
                    # skip the write instead of downgrading the sidecar.
                    # --force explicitly overrides this: a forced re-ID always
                    # writes the new result, whatever it scores. A MULTI-BIRD
                    # re-analysis also always writes: the whole-image score is
                    # often lower on a crowded frame (which is WHY the user
                    # flagged it), and the per-region records are the point of
                    # the run - skipping the write would drop them.
                    is_multi = (getattr(args, "multi", False)
                                and sidecar_multi(sidecar))
                    regions = None
                    if is_multi:
                        # A stored box list is the authoritative region set:
                        # the viewer keeps model detections non-manual when the
                        # user only ADDS a box, so manual + model boxes can
                        # coexist, and a confirmed region must never be
                        # re-derived. WITHOUT --force, ANY stored list is
                        # existing birdid info and is reused — the detector
                        # only scans a capture with NO stored regions (see
                        # _multi_region_source). Each box's manual flag is
                        # carried through, and a CONFIRMED region is passed
                        # through untouched (see _classify_boxes), so only the
                        # unconfirmed regions get re-classified. This holds
                        # with OR without the ONNX detector: stored boxes are
                        # the user's own selection.
                        stored_boxes = _read_regions(sidecar)
                        src = _multi_region_source(
                            args.force, stored_boxes, detector is not None)
                        if src == "stored":
                            tui.set(
                                stage="detect",
                                message=(f"classifying {len(stored_boxes)} "
                                         f"box(es): {primary.name}"))
                            regions = _classify_boxes(
                                classifier, primary, stored_boxes, ladder,
                                taxonomy, region, month, dt, args)
                            if regions:
                                tui.plain_line(
                                    f"  {cap.base}: {len(regions)} box(es) -> "
                                    + ", ".join(
                                        f"{r['topSpecies']} {r['topConfidence']*100:.0f}%"
                                        for r in regions))
                        elif src == "detect":
                            # A fresh detection: the sidecar has NO stored
                            # regions at all (no existing birdid info), or
                            # --force re-runs the detector over an old
                            # model-only box list. Manual/confirmed boxes never
                            # reach here (see _multi_region_source).
                            tui.set(stage="detect",
                                    message=f"multi-bird scan: {primary.name}")
                            regions = _detect_and_classify(
                                detector, classifier, primary, ladder, taxonomy,
                                region, month, dt, args)
                            if regions:
                                tui.plain_line(
                                    f"  {cap.base}: {len(regions)} bird regions -> "
                                    + ", ".join(f"{r['topSpecies']} {r['topConfidence']*100:.0f}%"
                                                for r in regions))
                            else:
                                tui.plain_line(
                                    f"  {cap.base}: no bird region passed the "
                                    f"detector threshold (flag kept; adjust "
                                    f"--multi-min-confidence or check the photo)")
                        else:
                            # No automated detector AND no stored regions:
                            # there is nothing to identify, and the ONNX model
                            # is the only automated box source, so this capture
                            # is SKIPPED. The flag is kept, so it is picked up
                            # automatically once the user draws boxes or the
                            # detector is installed.
                            multi_skipped_n += 1
                            tui.plain_line(
                                f"  {cap.base}: flagged multi but has no stored "
                                f"boxes and no ONNX detector - skipped (draw "
                                f"boxes in the viewer, or run 'birdid "
                                f"--download-detector' for automated "
                                f"detection)")
                            continue
                    old_status = sidecar_status(sidecar)
                    old_best = _sidecar_best(sidecar)
                    if (not args.force and not is_multi
                            and old_status in ("done", "low-confidence")
                            and old_best is not None
                            and old_best[1] > confidence + 1e-9):
                        kept_n += 1
                        kept_lines.append(
                            f"  {cap.base}: kept '{old_best[0]}' "
                            f"{old_best[1]*100:.0f}% over new '{species}' "
                            f"{confidence*100:.0f}%")
                        last = (f"kept existing {old_best[0]} "
                                f"({old_best[1]*100:.0f}%) > new {species} "
                                f"({confidence*100:.0f}%)")
                    else:
                        tui.set(stage="sidecar", message=f"writing {sidecar.name}")
                        write_sidecar(sidecar, result, region, month, dt, status, args,
                                      scientific=scientific, avibase_url=avibase_url,
                                      avibase_id=avibase_id, regions=regions,
                                      dt_utc=meta.get("datetime_utc"),
                                      lat=lat, lon=lon, gps_src=gps_src, alt=alt,
                                      rating=meta.get("rating"), label=meta.get("label"),
                                      camera=meta.get("camera"),
                                      photographer=meta.get("photographer"))
                        sidecars_written += 1
                        manifest[str(sidecar)] = {
                            "files": [str(f) for f in cap_files],
                            "sidecar": str(sidecar), "region": region, "month": month,
                            "gps": gps_src, "region_source": region_src, "date_source": date_src,
                            "species": species, "scientific": scientific, "confidence": confidence,
                            "avibase_id": avibase_id, "avibase_url": avibase_url,
                            "status": status, "classifier": classifier.describe(),
                            "pipelineVersion": PIPELINE_VERSION,
                            "ts": datetime.now().isoformat(timespec="seconds"),
                            "alternatives": result.get("alternatives", []),
                            "reasoning": result.get("reasoning", ""),
                            "datetime": dt.strftime("%Y-%m-%d %H:%M") if dt else "",
                            "central_added": "; ".join(central_added),
                            "central_outside": "; ".join(central_outside),
                        }
                        _save_manifest()   # resumable: save after every capture

                        report_rows.append({
                            "capture": cap.base, "file": str(primary), "viewable": primary.name,
                            "region": region, "month": f"{month:02d}", "species": species,
                            "scientific_name": scientific, "confidence": f"{confidence:.2f}",
                            "status": status, "gps": gps_src, "region_source": region_src,
                            "date_source": date_src,
                            "alternatives": "; ".join(result.get("alternatives", [])),
                            "reasoning": result.get("reasoning", ""),
                            "avibase_url": avibase_url,
                            "datetime": dt.strftime("%Y-%m-%d %H:%M") if dt else "",
                            "central_added": "; ".join(central_added),
                            "central_outside": "; ".join(central_outside),
                        })
                        last = fmt_result(result, scientific, avibase_url)
                        if status == "non-bird":
                            nb_n += 1
                        elif status == "low-confidence":
                            lc_new += 1
                        elif status == "no-data":
                            nd_n += 1
                        else:
                            done_n += 1
                except Exception as e:  # noqa: BLE001
                    status = "error"
                    error_n += 1
                    last = f"ERROR: {e}"
                    if _is_write_error(e):
                        # The destination rejected the write (read-only mount,
                        # no write permission, disk full). This will fail for
                        # every capture, so do NOT retry writing an 'error'
                        # sidecar + manifest here (it would fail identically -
                        # the old code produced the confusing 'ERROR (write
                        # failed too)' cascade). Remember the cause for the end
                        # summary, and stop the loop on a whole-filesystem
                        # refusal (EROFS) or a full disk (ENOSPC): no result
                        # can be saved for any remaining capture.
                        if not write_blocked:
                            write_blocked = True
                            write_blocked_err = str(e)
                        if isinstance(e, OSError) and e.errno in (
                                errno.EROFS, errno.ENOSPC):
                            stop_early = True
                            stop_early_note = (
                                f"{len(pending) - i} capture(s) left "
                                f"unprocessed - the photo folder cannot be "
                                f"written to (read-only or full), so no "
                                f"result could be saved for them")
                    else:
                        # A genuine per-capture error (model, bad file, ...):
                        # try to record it in the sidecar + manifest so the
                        # run stays resumable.
                        try:
                            write_sidecar(sidecar, {}, region if "region" in dir() else args.region,
                                          month if "month" in dir() else 1, None, "error", args, error=str(e))
                            manifest[str(sidecar)] = {"files": [str(f) for f in cap_files],
                                                      "sidecar": str(sidecar),
                                                      "status": "error", "error": str(e),
                                                      "pipelineVersion": PIPELINE_VERSION,
                                                      "ts": datetime.now().isoformat(timespec="seconds"),
                                                      "alternatives": [], "reasoning": str(e)[:500],
                                                      "datetime": "",
                                                      "central_added": "", "central_outside": ""}
                            _save_manifest()
                            report_rows.append({"capture": cap.base, "file": str(primary), "viewable": primary.name,
                                                "region": "", "month": "", "species": "", "scientific_name": "",
                                                "confidence": "", "status": "error", "gps": "", "date_source": "",
                                                "alternatives": "", "reasoning": str(e)[:500], "avibase_url": "",
                                                "datetime": "",
                                                "central_added": "", "central_outside": ""})
                        except Exception as e2:  # noqa: BLE001
                            # Keep the ORIGINAL error visible: a recording
                            # failure (e2) must not hide why the capture failed
                            # (e) - that was the old confusing behaviour.
                            last = f"ERROR (could not record): {e2}  [cause: {e}]"
                            if _is_write_error(e2) and not write_blocked:
                                write_blocked = True
                                write_blocked_err = str(e2)
                            tui.plain_line(f"  {last}")

                tui.set(processed=i, done=done_n + lc_new, error=error_n, pending=len(pending) - i,
                        current="", stage="", message="", last=last)
                tui.plain_line(f"[{i}/{len(pending)}] {rel}: {last}")
                if stop_early:
                    summary_lines.append(f"note: {stop_early_note}")
                    break

            # --- Phase 3.5: per-folder GPX track output (track-builder parity) ---
            # Each folder with an assigned GPS track gets `<folder>/<folder>.gpx`
            # (movement line clipped to the folder's photo window + photo
            # waypoints) — the same artifact track-builder produces, so the user
            # can see where they moved. --no-track-gpx turns it off; --dry-run
            # reports instead of writing.
            if not args.no_track_gpx and track_collector is not None:
                for line in track_collector.emit(dry_run=args.dry_run):
                    tui.plain_line(line)

            # --- report ---
            # Per-folder full-snapshot reports + a parent index (feature 1).
            # A read-only / full destination must NOT abort the run and hide
            # the summary behind a bare FATAL: catch the write failure, say so
            # clearly, and still print the run's verdict.
            report_error = ""
            try:
                written = write_folder_reports(root, manifest, report_rows)
                # --report <path> still writes a flat aggregate of this run.
                if args.report and report_rows:
                    flat = Path(args.report)
                    flat.parent.mkdir(parents=True, exist_ok=True)
                    _write_csv(flat, report_rows)
                    written.append(str(flat))
            except OSError as e:
                report_error = str(e)
                if not write_blocked:
                    write_blocked = True
                    write_blocked_err = str(e)
                written = []
            tui.set(phase="done", message="finished")
            if args.force:
                summary_lines.append(
                    "\nforced re-run: captures with existing sidecars were "
                    "re-identified; only the bird-ID fields were overwritten "
                    "(all other XMP content - e.g. metadata from your photo "
                    "software - preserved). User-confirmed captures were "
                    "exempt (un-confirm with 'birdid --unconfirm' to re-ID).")
            # The manifest line must be honest: '-> manifest <path>' only when
            # the file was actually saved. A read-only drive gets '(NOT saved)'.
            if manifest_err:
                summary_lines.append(
                    f"\ndone: {done_n} tagged, {lc_new} low-confidence, "
                    f"{confirmed_n} confirmed, {nd_n} no-data, "
                    f"{nb_n} non-bird, "
                    f"{error_n} errors -> manifest {manifest_path} "
                    f"(NOT saved: {manifest_err})")
            else:
                summary_lines.append(
                    f"\ndone: {done_n} tagged, {lc_new} low-confidence, "
                    f"{confirmed_n} confirmed, {nd_n} no-data, "
                    f"{nb_n} non-bird, "
                    f"{error_n} errors -> manifest {manifest_path}")
            if dwc_confirmed_n or dwc_partial_n:
                summary_lines.append(
                    f"dwc auto-import: {dwc_confirmed_n} foreign DarwinCore "
                    f"identification(s) recorded as confirmed, "
                    f"{dwc_partial_n} as group-partial (written by other "
                    f"photo software; birdid's own verdicts untouched).")
            if args.partial_only:
                summary_lines.append(
                    "partial-only run: only group-partial captures were "
                    "re-identified, each prefixed to its pinned group "
                    f"({partial_only_skipped_n} other capture(s) skipped). "
                    "A re-identified partial's pin is consumed (status becomes "
                    "done / low-confidence), so the next --partial-only run "
                    "naturally has less to do.")
            if multi_skipped_n:
                summary_lines.append(
                    f"{multi_skipped_n} flagged-multi capture(s) skipped: no "
                    "manual boxes and no ONNX detector (draw boxes in the "
                    "viewer, or run 'birdid --download-detector' for automated "
                    "detection).")
            if write_blocked:
                if sidecars_written == 0 and not manifest_saved and not written:
                    saved_what = ("Nothing could be saved - the photo folder "
                                  "is not writable. ")
                else:
                    saved_what = ("Some files could not be saved; the "
                                  "manifest/reports above may be missing or "
                                  "incomplete. ")
                summary_lines.append(
                    f"\nWRITE-BLOCKED: the photo folder could not be written to "
                    f"({write_blocked_err}). {saved_what}"
                    + _write_rejection_hint())
            if report_error:
                summary_lines.append(
                    f"reports not written: {report_error} "
                    f"(birdid_report.csv / birdid_index.csv)")
            if args.burst and burst_groups:
                summary_lines.append(
                    f"burst mode: {len(burst_groups)} burst(s) grouped by EXIF "
                    f"time (gap <= {args.burst_gap:g}s, same-bird cosine >= "
                    f"{args.burst_sim:.2f}); {len(burst_results)} frames "
                    f"combined into shared results")
            for p in written:
                summary_lines.append(f"wrote: {p}")
            if central and central.loaded and not args.no_checklist:
                summary_lines.append(central.report())

        else:
            # early exit (dry-run / nothing to do) - summary_lines already filled.
            # Per-folder GPX track output (track-builder parity): a fully-
            # processed folder (0 pending) still gets its <folder>/<folder>.gpx
            # from the matched track (folder tree or --tracks-dir) even though
            # nothing was queued for identification - Phase 1.5 above built the
            # registry + collector for every real run, this just writes the
            # files (the pending path emits its own at Phase 3.5). --dry-run
            # never reaches here with a collector (Phase 1.5 is skipped).
            if not args.dry_run and track_collector is not None \
                    and not args.no_track_gpx:
                for line in track_collector.emit(dry_run=False):
                    tui.plain_line(line)
            # Still refresh the per-folder reports + parent index from the
            # manifest, so running a parent after its subfolders were processed
            # in separate runs still yields the hierarchical index.
            if not args.dry_run:
                try:
                    written = write_folder_reports(root, manifest, [])
                    for p in written:
                        summary_lines.append(f"wrote: {p}")
                except OSError as e:
                    if not write_blocked:
                        write_blocked = True
                        write_blocked_err = str(e)
                    summary_lines.append(
                        f"reports not written: {e} "
                        f"(birdid_report.csv / birdid_index.csv)")
            tui.set(phase="done", message="nothing to process")

        # --- in-TUI offer for the low-confidence review pass ---
        # The TUI is still alive here (teardown is in `finally`). tui.prompt()
        # suspends the fullscreen, asks on the terminal and restores it - the
        # same mechanism the region / no-data questions use mid-run. A 'yes'
        # re-execs a fresh process with --include-low-confidence, so the review
        # pass runs with its own full TUI; a 'no' falls through to teardown and
        # the normal summary. Interrupt/error paths bypass this entirely.
        if (tui.enabled and not args.dry_run
                and not args.include_low_confidence):
            lc_offer = _low_confidence_review(manifest)
            if lc_offer:
                listing = "\n".join(
                    f"  {conf*100:4.0f}%  {name}  ({sp})"
                    for conf, sp, name in lc_offer)
                ans = tui.prompt(
                    f"{len(lc_offer)} low-confidence photo(s) (top score < "
                    f"{args.min_confidence:.2f}):\n{listing}\n"
                    f"Re-analyse them now in a TUI review pass? "
                    f"(yes = review now, no = leave them flagged) [y/N] ").lower()
                if ans in ("y", "yes"):
                    # hand off cleanly: tear the TUI down, then re-exec a fresh
                    # process so the review pass starts with its own fullscreen.
                    tui.stop_flag.set()
                    if tui_thread and tui_thread.is_alive():
                        tui_thread.join(timeout=1)
                    tui.stop()
                    argv = [a for a in sys.argv if a not in ("--no-tui", "--force")]
                    if "--include-low-confidence" not in argv:
                        argv.append("--include-low-confidence")
                    print("re-running as a TUI review pass: "
                          "--include-low-confidence\n", flush=True)
                    os.execv(sys.executable,
                             [sys.executable, os.path.abspath(__file__)] + argv[1:])
    except KeyboardInterrupt:
        tui.set(phase="interrupted", message="interrupted - manifest is resume-safe")
        summary_lines = ["\ninterrupted. rerun the same command to resume."]
    except Exception as e:  # noqa: BLE001
        tui.set(phase="error", message=str(e))
        # APPEND (not replace): a genuine FATAL (model load, exiftool batch,
        # ...) must not hide an already-printed scan/status summary. This used
        # to wipe summary_lines, so a read-only drive ended as a bare
        # 'FATAL: [Errno 13] Permission denied' with no explanation.
        if _is_write_error(e):
            if not write_blocked:
                write_blocked = True
                write_blocked_err = str(e)
            summary_lines.append(
                f"\nFATAL: could not write results - {e}")
            if not manifest_saved:
                summary_lines.append(
                    f"WRITE-BLOCKED: the photo folder could not be written to "
                    f"({write_blocked_err}). Nothing could be saved. "
                    f"{_write_rejection_hint()}")
        else:
            summary_lines.append(f"\nFATAL: {e}")
        fatal = True
    finally:
        tui.stop_flag.set()
        if tui_thread and tui_thread.is_alive():
            tui_thread.join(timeout=1)
        tui.stop()

    # low-confidence review list - built here so it appears both after a real
    # processing run and on the early-exit path (a re-run with nothing pending).
    # It covers this run's and earlier runs' flagged captures, least-confident
    # first, straight from the manifest. (The in-TUI review offer already asked
    # about these; this is just the summary.)
    lc_review = _low_confidence_review(manifest)
    if lc_skipped:
        summary_lines.append(
            f"skipped {len(lc_skipped)} low-confidence capture(s) already "
            f"flagged (use --include-low-confidence to revisit)")
    if kept_lines:
        summary_lines.append(
            f"\nkept existing higher-confidence result for {kept_n} capture(s) "
            f"(re-analysis scored lower - sidecar left unchanged):")
        summary_lines.extend(kept_lines)
    if lc_review:
        summary_lines.append(
            f"\nlow-confidence photos for review (top score < "
            f"{args.min_confidence:.2f}, best guess kept in sidecar):")
        for conf, sp, name in lc_review:
            summary_lines.append(f"  {conf*100:4.0f}%  {name}  ({sp})")

    # no-data review list: captures whose region had no downloaded eBird data
    # (status 'no-data', best guess blank). They re-run automatically once the
    # region is downloaded; the list is so they surface for review meanwhile.
    nd_review = sorted(
        (Path(k).parent.name + "/" + Path(k).stem
         for k, e in manifest.items() if e.get("status") == "no-data"))
    if nd_review:
        summary_lines.append(
            f"\nno-data photos for review ({len(nd_review)}; region not "
            f"downloaded - best guess left blank. Download it with "
            f"'birdid --download <region>' (needs an API key) and rerun, or "
            f"rerun in TUI mode to analyze them without the prefilter):")
        for name in nd_review:
            summary_lines.append(f"  {name}")

    for line in summary_lines:
        print(line, file=sys.stderr if fatal else sys.stdout)

    if fatal:
        sys.exit(1)


if __name__ == "__main__":
    main()
