#!/usr/bin/env python3
"""Capture-time tests: the definitive (UTC-normalizable) capture time.

The pipeline writes the capture time twice:
  * bird:datetime   - the naive LOCAL wall-clock time (display / local-day
                      grouping, what the camera showed);
  * exif:DateTimeOriginal - a self-describing ISO-8601 value with its UTC
                      offset (or 'Z' when derived from GPS), the standard tag
                      any XMP tool can normalize to UTC.

These tests pin capture_datetime_utc (offset / GPS / naive fallback), the
write_sidecar exif write (present with a definitive time, absent without), the
exiftool round-trip (the viewer reads XMP-exif:DateTimeOriginal back), and the
--upgrade-sidecars pass (older sidecars gain the field + version; user-confirmed
sidecars keep their verdicts untouched).
"""
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta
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


def write_tiny_jpeg(path: Path) -> Path:
    """A real (tiny) JPEG so exiftool can write EXIF tags onto it."""
    path.write_bytes(bytes.fromhex(
        "ffd8ffe000104a46494600010100000100010000ffdb004300080606070605080707"
        "070909080a0c140d0c0b0b0c1912130f141d1a1f1e1d1a1c1c20242e2720222c231c"
        "1c2837292c30313434341f27393d38323c2e333432ffc0000b080001000101011100"
        "ffc4001f0000010501010101010100000000000000000102030405060708090a0bff"
        "c400b5100002010303020403050504040000017d0102030004110512213141061351"
        "6107227114328191a1082342b1c11552d1f02433627282090a161718191a25262728"
        "292a3435363738393a434445464748494a535455565758595a636465666768696a73"
        "7475767778797a838485868788898a92939495969798999aa2a3a4a5a6a7a8a9aab"
        "2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae1e2e3e4e5e6e7"
        "e8e9eaf1f2f3f4f5f6f7f8f9faffc4001f0100030101010101010101010000000000"
        "000102030405060708090a0bffc400b5110002010204040304070504040001027700"
        "0102031104052131061241510761711322328108144291a1b1c109233352f0156272"
        "d10a162434e125f11718191a262728292a35363738393a434445464748494a535455"
        "565758595a636465666768696a737475767778797a82838485868788898a92939495"
        "969798999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3"
        "d4d5d6d7d8d9dae2e3e4e5e6e7e8e9eaf2f3f4f5f6f7f8f9faffda000c0301000210"
        "03110000000000000000000000ffd9"))
    return path


def viewer_read_exif(sidecar: Path) -> dict:
    """The viewer's future read surface for the exif:DateTimeOriginal tag."""
    out = subprocess.run(
        ["exiftool", "-config", "-", "-G1", "-j", "-struct",
         "-XMP-bird:all", "-XMP-dwc:all", "-XMP-exif:DateTimeOriginal",
         str(sidecar)],
        input=(_HERE.parent / "docs" / "birdid.config").read_text(),
        capture_output=True, text=True,
    )
    assert out.returncode in (0, 2), f"read failed: {out.stderr}"
    return json.loads(out.stdout)[0]


def run():
    print("\n== capture_datetime_utc: offset / GPS / naive fallback ==")
    dt = datetime(2026, 11, 21, 15, 29, 41)
    check("offset +01:00 keeps local + offset (self-describing)",
          birdid.capture_datetime_utc(dt, "+01:00", None) == "2026-11-21T15:29:41+01:00",
          repr(birdid.capture_datetime_utc(dt, "+01:00", None)))
    check("offset -05:00 keeps the sign",
          birdid.capture_datetime_utc(dt, "-05:00", None) == "2026-11-21T15:29:41-05:00",
          repr(birdid.capture_datetime_utc(dt, "-05:00", None)))
    check("offset +0100 (no colon) also parses",
          birdid.capture_datetime_utc(dt, "+0100", None) == "2026-11-21T15:29:41+01:00",
          repr(birdid.capture_datetime_utc(dt, "+0100", None)))
    check("UTC offset +00:00 renders as +00:00",
          birdid.capture_datetime_utc(dt, "+00:00", None) == "2026-11-21T15:29:41+00:00",
          repr(birdid.capture_datetime_utc(dt, "+00:00", None)))
    check("GPS fallback -> Z (absolute UTC)",
          birdid.capture_datetime_utc(dt, None, "2026:11:21 14:29:41Z") == "2026-11-21T14:29:41Z",
          repr(birdid.capture_datetime_utc(dt, None, "2026:11:21 14:29:41Z")))
    check("offset wins over GPS when both present",
          birdid.capture_datetime_utc(dt, "+02:00", "2026:11:21 13:29:41Z") == "2026-11-21T15:29:41+02:00",
          repr(birdid.capture_datetime_utc(dt, "+02:00", "2026:11:21 13:29:41Z")))
    check("no tz evidence -> None (caller keeps naive bird:datetime)",
          birdid.capture_datetime_utc(dt, None, None) is None)
    check("empty offset string -> None",
          birdid.capture_datetime_utc(dt, "", None) is None)
    check("garbage offset -> None",
          birdid.capture_datetime_utc(dt, "banana", None) is None)
    check("no local datetime -> None",
          birdid.capture_datetime_utc(None, "+01:00", None) is None)
    check("_parse_exif_offset handles -05:30",
          birdid._parse_exif_offset("-05:30") == timedelta(hours=-5, minutes=-30),
          repr(birdid._parse_exif_offset("-05:30")))

    print("\n== write_sidecar: exif:DateTimeOriginal written only when definitive ==")
    class Cfg:
        dc_fields = False
    with tempfile.TemporaryDirectory(prefix="birdid-captime-") as tmp:
        tmp = Path(tmp)
        s_utc = tmp / "A_utc.xmp"
        birdid.write_sidecar(s_utc, {"species": "Coal Tit"}, "DE", 11,
                             datetime(2026, 11, 21, 15, 29, 41), "done", Cfg(),
                             dt_utc="2026-11-21T15:29:41+01:00")
        check("definitive time writes exif:DateTimeOriginal",
              birdid._find(birdid._xmp_tree(s_utc), "//exif:DateTimeOriginal/text()")
              == ["2026-11-21T15:29:41+01:00"])
        s_naive = tmp / "A_naive.xmp"
        birdid.write_sidecar(s_naive, {"species": "Coal Tit"}, "DE", 11,
                             datetime(2026, 11, 21, 15, 29, 41), "done", Cfg(),
                             dt_utc=None)
        check("naive-only photo writes NO exif:DateTimeOriginal",
              birdid._find(birdid._xmp_tree(s_naive), "//exif:DateTimeOriginal") == [])
        check("naive sidecar still has local bird:datetime",
              birdid._find(birdid._xmp_tree(s_naive), "//bird:datetime/text()")
              == ["2026-11-21 15:29:41"])
        # A re-run with a definitive time REPLACES a stale value.
        s_rerun = tmp / "A_rerun.xmp"
        birdid.write_sidecar(s_rerun, {"species": "Coal Tit"}, "DE", 11,
                             datetime(2026, 11, 21, 15, 29, 41), "done", Cfg(),
                             dt_utc="2026-11-21T15:29:41+01:00")
        birdid.write_sidecar(s_rerun, {"species": "Coal Tit"}, "DE", 11,
                             datetime(2026, 11, 21, 15, 29, 41), "done", Cfg(),
                             dt_utc=None)
        check("re-run without a definitive time drops the stale exif field",
              birdid._find(birdid._xmp_tree(s_rerun), "//exif:DateTimeOriginal") == [])

        if shutil.which("exiftool") is None:
            print("SKIP exiftool round-trip: exiftool not on PATH")
        else:
            print("\n== exiftool round-trip: the viewer reads exif:DateTimeOriginal ==")
            raw = viewer_read_exif(s_utc)
            check("viewer-style read returns XMP-exif:DateTimeOriginal",
                  raw.get("XMP-exif:DateTimeOriginal") == "2026:11:21 15:29:41+01:00",
                  str(raw.get("XMP-exif:DateTimeOriginal")))
            raw2 = viewer_read_exif(s_naive)
            check("naive sidecar has no XMP-exif:DateTimeOriginal",
                  raw2.get("XMP-exif:DateTimeOriginal") is None)

        print("\n== upgrade_sidecars: older sidecars gain time + version ==")
        # A sidecar "written by an older pipeline" (bird:pipelineVersion 1.0.3):
        # a real photo with EXIF (DateTimeOriginal + OffsetTimeOriginal) sits
        # next to it so the pass can re-read the definitive time.
        photo = tmp / "B1.jpg"
        write_tiny_jpeg(photo)
        subprocess.run(
            ["exiftool", "-q", "-DateTimeOriginal=2026:11:21 15:29:41",
             "-OffsetTimeOriginal=+01:00", str(photo)],
            check=True, capture_output=True)
        old = tmp / "B1.xmp"
        birdid.write_sidecar(old, {"species": "Coal Tit"}, "DE", 11,
                             datetime(2026, 11, 21, 15, 29, 41), "done", Cfg(),
                             dt_utc=None)
        # Re-label it as an older-pipeline sidecar (write_sidecar stamps current).
        from lxml import etree
        tree = birdid._xmp_tree(old)
        desc = birdid._find(tree, "//rdf:Description")[0]
        birdid._set_text(desc, "pipelineVersion", birdid.BIRD_NS, "1.0.3")
        birdid._write_xmp(old, tree)
        up, sk = birdid.upgrade_sidecars(tmp)
        check("the old sidecar was upgraded",
              up == 1, f"upgraded={up} skipped={sk}")
        tree = birdid._xmp_tree(old)
        check("upgrade wrote exif:DateTimeOriginal from the photo EXIF",
              birdid._find(tree, "//exif:DateTimeOriginal/text()")
              == ["2026-11-21T15:29:41+01:00"])
        check("upgrade bumped bird:pipelineVersion to current",
              birdid._find(tree, "//bird:pipelineVersion/text()")
              == [birdid.PIPELINE_VERSION])
        check("upgrade left the identification untouched",
              birdid._find(tree, "//bird:species/rdf:Seq/rdf:li/text()")
              == ["Coal Tit"])
        # Idempotent: a second run upgrades nothing.
        up2, sk2 = birdid.upgrade_sidecars(tmp)
        check("second upgrade run is a no-op", up2 == 0, f"upgraded={up2}")

        # FROZEN (user-confirmed) sidecar: time + version are added, verdicts stay.
        frozen_photo = tmp / "C1.jpg"
        write_tiny_jpeg(frozen_photo)
        subprocess.run(
            ["exiftool", "-q", "-DateTimeOriginal=2026:11:20 08:00:00",
             "-OffsetTimeOriginal=+01:00", str(frozen_photo)],
            check=True, capture_output=True)
        frozen = tmp / "C1.xmp"
        birdid.write_sidecar(frozen, {"species": "Great Tit"}, "DE", 11,
                             datetime(2026, 11, 20, 8, 0, 0), "done", Cfg(),
                             dt_utc=None)
        tree = birdid._xmp_tree(frozen)
        desc = birdid._find(tree, "//rdf:Description")[0]
        birdid._set_text(desc, "confirmed", birdid.BIRD_NS, "Great Tit")
        birdid._set_text(desc, "pipelineVersion", birdid.BIRD_NS, "1.0.3")
        birdid._write_xmp(frozen, tree)
        check("fixture sidecar is frozen", birdid.sidecar_frozen(frozen) is True)
        up3, _ = birdid.upgrade_sidecars(tmp)
        check("frozen sidecar was upgraded too",
              up3 >= 1, f"upgraded={up3}")
        tree = birdid._xmp_tree(frozen)
        check("frozen sidecar gained exif:DateTimeOriginal",
              birdid._find(tree, "//exif:DateTimeOriginal/text()")
              == ["2026-11-20T08:00:00+01:00"])
        check("frozen sidecar version bumped",
              birdid._find(tree, "//bird:pipelineVersion/text()")
              == [birdid.PIPELINE_VERSION])
        check("frozen sidecar KEPT its confirmation",
              birdid._find(tree, "//bird:confirmed/text()") == ["Great Tit"])
        check("frozen sidecar KEPT its identification",
              birdid._find(tree, "//bird:species/rdf:Seq/rdf:li/text()")
              == ["Great Tit"])
        check("frozen sidecar is still frozen after the upgrade",
              birdid.sidecar_frozen(frozen) is True)

    print("\n============================================")
    if FAILURES:
        print(f"RESULT: {len(FAILURES)} FAILED: {', '.join(FAILURES)}")
        return 1
    print("RESULT: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(run())
