#!/usr/bin/env python3
"""GPS-sidecar tests (pipeline v1.1.1): resolved coordinates + altitude +
reverse-geocoded place names + nearest eBird hotspot in the XMP sidecar.

Covers: the coordinate/altitude formatting helpers, the track parsers' new
elevation capture, the interpolated + discontinuity-guarded tracker lookup, the
write_sidecar GPS/geolocation/hotspot writes (and their stale-drop on a
folder-mean/none re-run), the exiftool round-trip, and the --upgrade-sidecars
backfill (embedded, tracker and frozen cases).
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
        "000102030405060708090a0bffc400b5110002010203040304070504040001027700"
        "0102031104052131061241510761711322328108144291a1b1c109233352f0156272"
        "d10a162434e125f11718191a262728292a35363738393a434445464748494a535455"
        "565758595a636465666768696a737475767778797a82838485868788898a92939495"
        "969798999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3"
        "d4d5d6d7d8d9dae2e3e4e5e6e7e8e9eaf2f3f4f5f6f7f8f9faffda000c0301000210"
        "03110000000000000000000000ffd9"))
    return path


class Cfg:
    dc_fields = False
    data_dir = None


def viewer_read(sidecar: Path) -> dict:
    """The viewer's read surface (config registers the bird namespace)."""
    out = subprocess.run(
        ["exiftool", "-config", "-", "-G1", "-j", "-struct",
         "-XMP-bird:all", "-XMP-dwc:all", "-XMP-exif:DateTimeOriginal",
         "-XMP-exif:GPSLatitude", "-XMP-exif:GPSLongitude",
         "-XMP-exif:GPSAltitude", "-XMP-exif:GPSAltitudeRef",
         "-XMP-xmp:Rating", "-XMP-xmp:Label",
         "-XMP-tiff:Make", "-XMP-tiff:Model", "-XMP-aux:Lens",
         "-XMP-exif:FNumber", "-XMP-exif:ExposureTime", "-XMP-exif:ISO",
         "-XMP-exif:FocalLength", "-XMP-dc:Creator",
         "-XMP-photoshop:all", "-XMP-iptcCore:all", str(sidecar)],
        input=(_HERE.parent / "docs" / "birdid.config").read_text(),
        capture_output=True, text=True,
    )
    assert out.returncode in (0, 2), f"read failed: {out.stderr}"
    return json.loads(out.stdout)[0]


def fixture_hotspots(tmp: Path) -> Path:
    """A small offline eBird hotspot store with one hotspot near Berlin."""
    hdir = tmp / "data"
    (hdir / "hotspots").mkdir(parents=True)
    (hdir / "hotspots" / "DE.json").write_text(json.dumps([
        {"locId": "L000001", "locName": "Tiergarten, Berlin", "countryCode": "DE",
         "subnational1Code": "DE-BE", "lat": 52.5145, "lng": 13.3501},
        {"locId": "L000002", "locName": "Far Away, California", "countryCode": "US",
         "subnational1Code": "US-CA", "lat": 33.0, "lng": -117.0},
    ]))
    return hdir


class StubReport:
    """Records what a real _UpgradeReport would emit (progress + per-reason
    skip breakdown + per-file skip details)."""

    def __init__(self):
        self.progress_calls = []        # (stage, done, total)
        self.plain_lines = []
        self.skip_reasons = {}
        self.skip_lines = []            # (path, text)

    def progress(self, stage, done, total, message=""):
        self.progress_calls.append((stage, done, total))

    def plain_line(self, text):
        self.plain_lines.append(text)

    def skip(self, path, reason, text):
        self.skip_reasons[reason] = self.skip_reasons.get(reason, 0) + 1
        if reason in birdid._SKIP_DETAIL_REASONS:
            self.skip_lines.append((path, text))


def run():
    print("\n== GPS XMP formatting helpers ==")
    check("_gps_xmp_pair north/east",
          birdid._gps_xmp_pair(52.4877, 13.4052) == ("52,29.262000N", "13,24.312000E"),
          repr(birdid._gps_xmp_pair(52.4877, 13.4052)))
    check("_gps_xmp_pair south/west (negatives)",
          birdid._gps_xmp_pair(-33.8688, -151.2093) == ("33,52.128000S", "151,12.558000W"),
          repr(birdid._gps_xmp_pair(-33.8688, -151.2093)))
    check("_gps_xmp_pair None-safe",
          birdid._gps_xmp_pair(None, 13.4) == (None, None))
    check("_altitude_xmp above sea level",
          birdid._altitude_xmp(120.5) == ("120.500", "0"))
    check("_altitude_xmp below sea level (negative -> abs + ref 1)",
          birdid._altitude_xmp(-5.5) == ("5.500", "1"))
    check("_altitude_xmp None",
          birdid._altitude_xmp(None) == (None, None))
    d_ber_pot = birdid._haversine_km(52.52, 13.405, 52.40, 13.07)
    check("haversine Berlin->Potsdam ~26 km",
          24 < d_ber_pot < 28, f"{d_ber_pot:.1f} km")

    print("\n== tracker lookup: interpolation + discontinuity guard ==")
    # Continuous walking track (8:00 -> 8:05, ~300 m, alt 100 -> 120).
    trk = [(datetime(2026, 1, 5, 8, 0, 0), 52.0, 13.0, 100.0),
           (datetime(2026, 1, 5, 8, 5, 0), 52.003, 13.0, 120.0)]
    info = birdid._TrackerInfo(Path("/x"), Path("/x.gpx"), "gpx", trk)
    info.offset = 0.0
    lat, lon, alt = info.lookup(datetime(2026, 1, 5, 8, 2, 30))
    check("interpolates the midpoint position",
          abs(lat - 52.0015) < 1e-6 and abs(lon - 13.0) < 1e-6, f"{lat},{lon}")
    check("interpolates the midpoint altitude",
          abs(alt - 110.0) < 1e-6, f"{alt}")
    check("after last point (within tol) uses last point",
          info.lookup(datetime(2026, 1, 5, 8, 6, 0))[:2] == (52.003, 13.0))
    check("before first point (within tol) uses first point",
          info.lookup(datetime(2026, 1, 5, 7, 58, 0))[:2] == (52.0, 13.0))
    check("far after track end (outside tol) is None",
          info.lookup(datetime(2026, 1, 5, 9, 0, 0)) is None)
    # A spatial jump between bracketing points must never be crossed.
    jump = [(datetime(2026, 1, 5, 8, 0, 0), 52.0, 13.0, 100.0),
            (datetime(2026, 1, 5, 8, 10, 0), 52.02, 13.02, 100.0),
            (datetime(2026, 1, 5, 8, 35, 0), 52.49, 13.29, 50.0),
            (datetime(2026, 1, 5, 8, 40, 0), 52.50, 13.30, 50.0)]
    ji = birdid._TrackerInfo(Path("/y"), Path("/y.gpx"), "gpx", jump)
    ji.offset = 0.0
    pre = ji.lookup(datetime(2026, 1, 5, 8, 12, 0))
    post = ji.lookup(datetime(2026, 1, 5, 8, 33, 0))
    check("photo before the jump geotags the pre-jump segment",
          pre is not None and abs(pre[0] - 52.02) < 1e-6 and pre[2] == 100.0,
          repr(pre))
    check("photo after the jump geotags the post-jump segment",
          post is not None and abs(post[0] - 52.49) < 1e-6 and post[2] == 50.0,
          repr(post))
    check("deep inside the gap (outside tol on both sides) is None",
          ji.lookup(datetime(2026, 1, 5, 8, 22, 0)) is None)
    # A small sub-threshold gap still interpolates (no false jump).
    small = [(datetime(2026, 1, 5, 8, 0, 0), 52.0, 13.0, 100.0),
             (datetime(2026, 1, 5, 8, 1, 0), 52.01, 13.0, 102.0)]
    si = birdid._TrackerInfo(Path("/z"), Path("/z.gpx"), "gpx", small)
    si.offset = 0.0
    lat, lon, alt = si.lookup(datetime(2026, 1, 5, 8, 0, 30))
    check("sub-threshold gap interpolates (no jump)",
          abs(lat - 52.005) < 1e-6 and abs(alt - 101.0) < 1e-6, f"{lat},{alt}")

    print("\n== nearby GPS: time-adjacent sibling fallback ==")
    # compute_nearby_gps keeps only real embedded-GPS photos with a datetime.
    nm = birdid.compute_nearby_gps({
        "/a/1.jpg": {"lat": 52.0, "lon": 13.0, "datetime": datetime(2026, 1, 5, 8, 0, 0)},
        "/a/2.jpg": {"lat": 52.1, "lon": 13.1, "datetime": datetime(2026, 1, 5, 8, 10, 0)},
        "/a/3.jpg": {"lat": None, "lon": None, "datetime": datetime(2026, 1, 5, 8, 5, 0)},
        "/a/4.jpg": {"lat": 52.2, "lon": 13.2, "datetime": None},   # no time -> dropped
        "/b/5.jpg": {"lat": 51.0, "lon": 12.0, "datetime": datetime(2026, 1, 5, 9, 0, 0)},
    })
    fa, fb = Path("/a"), Path("/b")
    check("nearby keeps only embedded-GPS photos with a datetime",
          sorted(str(k) for k in nm) == ["/a", "/b"]
          and len(nm[fa]) == 2 and len(nm[fb]) == 1, f"{nm}")
    check("nearby list is time-ordered",
          nm[fa] == [(datetime(2026, 1, 5, 8, 0, 0), 52.0, 13.0),
                     (datetime(2026, 1, 5, 8, 10, 0), 52.1, 13.1)],
          f"{nm[fa]}")
    w = timedelta(minutes=10)
    # interpolated between the two bracketing siblings (midpoint at 8:05).
    got = birdid._nearby_lookup(nm, fa, datetime(2026, 1, 5, 8, 5, 0), w)
    check("nearby interpolates between the bracketing siblings",
          got is not None and abs(got[0] - 52.05) < 1e-9
          and abs(got[1] - 13.05) < 1e-9, repr(got))
    # one side in range (8:02) -> weighted interpolation still lands between.
    got = birdid._nearby_lookup(nm, fa, datetime(2026, 1, 5, 8, 2, 0), w)
    check("nearby uses the in-range bracket(s) (weighted)",
          got is not None and 52.0 < got[0] < 52.05, repr(got))
    # outside the window on both sides -> None.
    check("nearby out-of-window on both sides -> None",
          birdid._nearby_lookup(nm, fa, datetime(2026, 1, 5, 8, 30, 0), w) is None)
    # window disabled (None) -> never borrows.
    check("nearby disabled (None window) -> None",
          birdid._nearby_lookup(nm, fa, datetime(2026, 1, 5, 8, 5, 0), None) is None)
    # resolve_location: embedded > tracker > nearby > folder-mean.
    nb = {fa: nm[fa]}
    m_none = {"lat": None, "lon": None, "datetime": datetime(2026, 1, 5, 8, 5, 0)}
    lat, lon, src, alt = birdid.resolve_location(fa / "p.jpg", m_none, {}, {},
                                                 nb, w)
    check("resolve_location returns the nearby source + coords",
          src == "nearby" and abs(lat - 52.05) < 1e-9 and alt is None,
          f"{src} {lat} {lon} alt={alt}")
    m_emb = dict(m_none); m_emb["lat"] = 1.0; m_emb["lon"] = 2.0
    _, _, src, _ = birdid.resolve_location(fa / "p.jpg", m_emb, {}, {}, nb, w)
    check("embedded GPS still beats nearby", src == "embedded", src)
    trk_nb = [(datetime(2026, 1, 5, 8, 0, 0), 48.0, 11.0, 500.0),
              (datetime(2026, 1, 5, 8, 10, 0), 48.0, 11.0, 500.0)]
    ti_nb = birdid._TrackerInfo(fa, fa / "t.gpx", "gpx", trk_nb); ti_nb.offset = 0.0
    _, _, src, _ = birdid.resolve_location(
        fa / "p.jpg", m_none, {}, {str(fa): ti_nb}, nb, w)
    check("tracker beats nearby", src == "tracker", src)
    _, _, src, _ = birdid.resolve_location(
        fa / "p.jpg", m_none, {fa: (1.5, 103.5)}, {}, nb, w)
    check("nearby beats folder-mean", src == "nearby", src)
    _, _, src, _ = birdid.resolve_location(
        fa / "p.jpg", m_none, {fa: (1.5, 103.5)}, {})
    check("folder-mean still resolves without nearby", src == "folder-mean", src)

    print("\n== track parsers capture elevation ==")
    gpx = """<?xml version="1.0"?>
<gpx version="1.1"><trk><trkseg>
<trkpt lat="52.0" lon="13.0"><ele>45.5</ele><time>2026-01-05T08:00:00Z</time></trkpt>
<trkpt lat="52.01" lon="13.01"><time>2026-01-05T08:05:00Z</time></trkpt>
</trkseg></trk></gpx>"""
    with tempfile.TemporaryDirectory(prefix="birdid-gps-") as tmpd:
        tmp = Path(tmpd)
        gp = tmp / "t.gpx"; gp.write_text(gpx)
        pts = birdid.parse_gpx_track(gp)
        check("GPX <ele> captured (first point)",
              pts[0][3] == 45.5, repr(pts[0]))
        check("GPX point without <ele> -> None altitude",
              pts[1][3] is None, repr(pts[1]))
        # TES: 16-byte record with a signed altitude field.
        import struct
        def pack(y, mo, d, h, mi, s, la, lo, al):
            dt = (s & 0x3F) | ((mi & 0x3F) << 6) | ((h & 0x1F) << 12) \
                | ((d & 0x1F) << 17) | ((mo & 0x0F) << 22) | (((y - 2000) & 0x3F) << 26)
            return struct.pack("<HIiih", 0x03, dt, int(la * 1e7), int(lo * 1e7), int(al))
        tp = tmp / "t.tes"
        tp.write_bytes(pack(2026, 1, 5, 8, 0, 0, 52.0, 13.0, 120))
        tes = birdid.parse_tes_track(tp)
        check("TES altitude kept",
              tes[0][3] == 120, repr(tes[0]))
        lg = tmp / "t.log"
        lg.write_text("$GPGGA,080000.00,5200.0000,N,01300.0000,E,1,08,0.9,545.4,M,46.9,M,,*47\n"
                      "$GPRMC,080000.00,A,5200.0000,N,01300.0000,E,0.0,0.0,050126,,,A*XX\n"
                      "$GNRMC,080100.00,A,5201.0000,N,01301.0000,E,0.0,0.0,050126,,,A*XX\n")
        log = birdid.parse_log_track(lg)
        check("LOG altitude captured from paired GGA",
              log[0][3] == 545.4, repr(log[0]))
        check("LOG point without a paired GGA -> None altitude",
              log[1][3] is None, repr(log[1]))

    print("\n== read_exif altitude ==")
    with tempfile.TemporaryDirectory(prefix="birdid-gps-") as tmpd:
        tmp = Path(tmpd)
        photo = tmp / "G.jpg"; write_tiny_jpeg(photo)
        subprocess.run(["exiftool", "-q",
                        "-GPSLatitude=52.4877", "-GPSLongitude=13.4052",
                        "-GPSAltitude=35.5", "-GPSAltitudeRef=0", str(photo)],
                       check=True, capture_output=True)
        meta = birdid.read_exif(photo)
        check("embedded altitude read as signed meters",
              meta["alt"] == 35.5, repr(meta["alt"]))
        check("embedded lat/lon read",
              meta["lat"] == 52.4877 and meta["lon"] == 13.4052,
              f"{meta['lat']},{meta['lon']}")

    print("\n== write_sidecar: GPS + geolocation + hotspot (embedded) ==")
    with tempfile.TemporaryDirectory(prefix="birdid-gps-") as tmpd:
        tmp = Path(tmpd)
        hdir = fixture_hotspots(tmp)
        Cfg.data_dir = str(hdir)
        s = tmp / "A.xmp"
        birdid.write_sidecar(s, {"species": "Coal Tit"}, "DE", 11,
                             datetime(2026, 11, 21, 15, 29, 41), "done", Cfg(),
                             dt_utc="2026-11-21T15:29:41+01:00",
                             lat=52.4877, lon=13.4052, gps_src="embedded", alt=35.0)
        tree = birdid._xmp_tree(s)
        check("GPSLatitude written",
              birdid._find(tree, "//exif:GPSLatitude/text()") == ["52,29.262000N"])
        check("GPSLongitude written",
              birdid._find(tree, "//exif:GPSLongitude/text()") == ["13,24.312000E"])
        check("GPSAltitude + ref written",
              birdid._find(tree, "//exif:GPSAltitude/text()") == ["35.000"]
              and birdid._find(tree, "//exif:GPSAltitudeRef/text()") == ["0"])
        check("reverse-geocoded City/State/Country written",
              birdid._find(tree, "//photoshop:City/text()") == ["Kreuzberg"]
              and birdid._find(tree, "//photoshop:Country/text()") == ["Germany"])
        check("CountryCode written",
              birdid._find(tree, "//iptcCore:CountryCode/text()") == ["DE"])
        check("nearest eBird hotspot written",
              birdid._find(tree, "//bird:hotspot/text()") == ["Tiergarten, Berlin"]
              and birdid._find(tree, "//bird:hotspotLocId/text()") == ["L000001"])

        if shutil.which("exiftool") is None:
            print("SKIP exiftool round-trip: exiftool not on PATH")
        else:
            print("\n== exiftool round-trip ==")
            raw = viewer_read(s)
            check("viewer-style read returns XMP-exif:GPSLatitude",
                  raw.get("XMP-exif:GPSLatitude") == '52 deg 29\' 15.72" N',
                  str(raw.get("XMP-exif:GPSLatitude")))
            check("viewer-style read returns GPSAltitude",
                  raw.get("XMP-exif:GPSAltitude") == "35.000 m",
                  str(raw.get("XMP-exif:GPSAltitude")))
            check("viewer-style read returns City/CountryCode",
                  raw.get("XMP-photoshop:City") == "Kreuzberg"
                  and raw.get("XMP-iptcCore:CountryCode") == "DE",
                  f"{raw.get('XMP-photoshop:City')} / {raw.get('XMP-iptcCore:CountryCode')}")
            check("viewer-style read returns the eBird hotspot",
                  raw.get("XMP-bird:Hotspot") == "Tiergarten, Berlin"
                  and raw.get("XMP-bird:HotspotLocId") == "L000001",
                  f"{raw.get('XMP-bird:Hotspot')} / {raw.get('XMP-bird:HotspotLocId')}")

        print("\n== write_sidecar: folder-mean / none never write, stale dropped ==")
        s2 = tmp / "B.xmp"
        birdid.write_sidecar(s2, {"species": "Coal Tit"}, "DE", 11,
                             datetime(2026, 11, 21, 15, 29, 41), "done", Cfg(),
                             dt_utc="2026-11-21T15:29:41+01:00",
                             lat=52.1, lon=13.1, gps_src="folder-mean")
        tree = birdid._xmp_tree(s2)
        check("folder-mean writes NO GPS tags",
              birdid._find(tree, "//exif:GPSLatitude") == []
              and birdid._find(tree, "//photoshop:City") == []
              and birdid._find(tree, "//bird:hotspot") == [])
        # A re-run that resolves to folder-mean drops the earlier real GPS.
        birdid.write_sidecar(s, {"species": "Coal Tit"}, "DE", 11,
                             datetime(2026, 11, 21, 15, 29, 41), "done", Cfg(),
                             dt_utc="2026-11-21T15:29:41+01:00",
                             lat=52.1, lon=13.1, gps_src="folder-mean")
        tree = birdid._xmp_tree(s)
        check("re-run with folder-mean drops stale GPS + place names",
              birdid._find(tree, "//exif:GPSLatitude") == []
              and birdid._find(tree, "//photoshop:City") == []
              and birdid._find(tree, "//bird:hotspot") == [])
        # nearby is a REAL per-photo position: GPS + place names + hotspot are
        # written, altitude stays unknown (a borrowed position has no elevation).
        s3 = tmp / "C.xmp"
        birdid.write_sidecar(s3, {"species": "Coal Tit"}, "DE", 11,
                             datetime(2026, 11, 21, 15, 29, 41), "done", Cfg(),
                             dt_utc="2026-11-21T15:29:41+01:00",
                             lat=52.4877, lon=13.4052, gps_src="nearby", alt=None)
        tree = birdid._xmp_tree(s3)
        check("nearby writes GPS + place names (real per-photo position)",
              birdid._find(tree, "//exif:GPSLatitude/text()") == ["52,29.262000N"]
              and birdid._find(tree, "//photoshop:City/text()") == ["Kreuzberg"]
              and birdid._find(tree, "//bird:hotspot/text()") == ["Tiergarten, Berlin"])
        check("nearby writes NO altitude (borrowed position has no elevation)",
              birdid._find(tree, "//exif:GPSAltitude") == [])

    print("\n== upgrade_sidecars: GPS backfill ==")
    with tempfile.TemporaryDirectory(prefix="birdid-upg-") as tmpd:
        tmp = Path(tmpd)
        hdir = fixture_hotspots(tmp)
        # Embedded-GPS photo + old (v1.0.3) sidecar.
        photo = tmp / "E1.jpg"; write_tiny_jpeg(photo)
        subprocess.run(["exiftool", "-q",
                        "-DateTimeOriginal=2026:11:21 15:29:41",
                        "-OffsetTimeOriginal=+01:00",
                        "-GPSLatitude=52.4877", "-GPSLongitude=13.4052",
                        "-GPSAltitude=35.5", str(photo)],
                       check=True, capture_output=True)
        old = tmp / "E1.xmp"
        birdid.write_sidecar(old, {"species": "Coal Tit"}, "DE", 11,
                             datetime(2026, 11, 21, 15, 29, 41), "done", Cfg(),
                             dt_utc=None)
        from lxml import etree  # noqa: E402
        tree = birdid._xmp_tree(old)
        desc = birdid._find(tree, "//rdf:Description")[0]
        birdid._set_text(desc, "pipelineVersion", birdid.BIRD_NS, "1.0.3")
        birdid._write_xmp(old, tree)
        up, sk = birdid.upgrade_sidecars(tmp, hdir)
        check("old sidecar was upgraded",
              up == 1, f"upgraded={up} skipped={sk}")
        tree = birdid._xmp_tree(old)
        check("backfill wrote GPS + altitude",
              birdid._find(tree, "//exif:GPSLatitude/text()") == ["52,29.262000N"]
              and birdid._find(tree, "//exif:GPSAltitude/text()") == ["35.500"])
        check("backfill wrote geolocation + hotspot",
              birdid._find(tree, "//photoshop:City/text()") == ["Kreuzberg"]
              and birdid._find(tree, "//bird:hotspot/text()") == ["Tiergarten, Berlin"])
        check("backfill wrote the definitive time + bumped version",
              birdid._find(tree, "//exif:DateTimeOriginal/text()")
              == ["2026-11-21T15:29:41+01:00"]
              and birdid._find(tree, "//bird:pipelineVersion/text()")
              == [birdid.PIPELINE_VERSION])
        check("backfill left the identification untouched",
              birdid._find(tree, "//bird:species/rdf:Seq/rdf:li/text()")
              == ["Coal Tit"])
        up2, sk2 = birdid.upgrade_sidecars(tmp, hdir)
        check("second upgrade run is a no-op",
              up2 == 0, f"upgraded={up2}")

        # Tracker backfill: no-GPS photos + a GPX in the folder.
        tdir = tmp / "tracked"; tdir.mkdir()
        (tdir / "track.gpx").write_text('''<?xml version="1.0"?>
<gpx version="1.1"><trk><trkseg>
<trkpt lat="52.000" lon="13.000"><ele>100</ele><time>2026-11-21T08:00:00Z</time></trkpt>
<trkpt lat="52.003" lon="13.000"><ele>120</ele><time>2026-11-21T08:05:00Z</time></trkpt>
</trkseg></trk></gpx>''')
        for ts, name in [("08:01:15", "T1"), ("08:03:45", "T2")]:
            p = tdir / f"{name}.jpg"; write_tiny_jpeg(p)
            subprocess.run(["exiftool", "-q",
                            f"-DateTimeOriginal=2026:11:21 {ts}", str(p)],
                           check=True, capture_output=True)
            s = tdir / f"{name}.xmp"
            birdid.write_sidecar(s, {"species": "Blue Tit"}, "DE", 11,
                                 datetime(2026, 11, 21, 8, 2, 30), "done", Cfg(),
                                 dt_utc=None)
            tree = birdid._xmp_tree(s)
            desc = birdid._find(tree, "//rdf:Description")[0]
            birdid._set_text(desc, "pipelineVersion", birdid.BIRD_NS, "1.0.3")
            birdid._write_xmp(s, tree)
        up3, _ = birdid.upgrade_sidecars(tmp, hdir)
        check("tracker-GPS sidecars were upgraded",
              up3 >= 2, f"upgraded={up3}")
        t1 = birdid._xmp_tree(tdir / "T1.xmp")
        lat_t = birdid._find(t1, "//exif:GPSLatitude/text()")
        alt_t = birdid._find(t1, "//exif:GPSAltitude/text()")
        check("tracker backfill interpolated a position + altitude",
              bool(lat_t) and bool(alt_t), f"lat={lat_t} alt={alt_t}")

        # Frozen (user-confirmed) sidecar: GPS added, verdicts untouched.
        fphoto = tmp / "F1.jpg"; write_tiny_jpeg(fphoto)
        subprocess.run(["exiftool", "-q",
                        "-DateTimeOriginal=2026:11:20 08:00:00",
                        "-OffsetTimeOriginal=+01:00",
                        "-GPSLatitude=48.1351", "-GPSLongitude=11.5820",
                        "-GPSAltitude=519.0", str(fphoto)],
                       check=True, capture_output=True)
        frozen = tmp / "F1.xmp"
        birdid.write_sidecar(frozen, {"species": "Great Tit"}, "DE", 11,
                             datetime(2026, 11, 20, 8, 0, 0), "done", Cfg(),
                             dt_utc=None)
        tree = birdid._xmp_tree(frozen)
        desc = birdid._find(tree, "//rdf:Description")[0]
        birdid._set_text(desc, "confirmed", birdid.BIRD_NS, "Great Tit")
        birdid._set_text(desc, "pipelineVersion", birdid.BIRD_NS, "1.0.3")
        birdid._write_xmp(frozen, tree)
        check("fixture sidecar is frozen",
              birdid.sidecar_frozen(frozen) is True)
        up4, _ = birdid.upgrade_sidecars(tmp, hdir)
        check("frozen sidecar was upgraded too",
              up4 >= 1, f"upgraded={up4}")
        tree = birdid._xmp_tree(frozen)
        check("frozen sidecar gained GPS",
              birdid._find(tree, "//exif:GPSLatitude/text()") == ["48,8.106000N"])
        check("frozen sidecar kept its confirmation + identification",
              birdid._find(tree, "//bird:confirmed/text()") == ["Great Tit"]
              and birdid._find(tree, "//bird:species/rdf:Seq/rdf:li/text()")
              == ["Great Tit"])
        check("frozen sidecar is still frozen after the upgrade",
              birdid.sidecar_frozen(frozen) is True)

    print("\n== upgrade_sidecars: nearby backfill + DJI already-current ==")
    with tempfile.TemporaryDirectory(prefix="birdid-upgnb-") as tmpd:
        tmp = Path(tmpd)
        hdir = fixture_hotspots(tmp)
        # Neighbour with embedded GPS at 08:00 (already current).
        nb = tmp / "NB.jpg"; write_tiny_jpeg(nb)
        subprocess.run(["exiftool", "-q",
                        "-DateTimeOriginal=2026:11:21 08:00:00",
                        "-OffsetTimeOriginal=+01:00",
                        "-GPSLatitude=52.4877", "-GPSLongitude=13.4052",
                        "-GPSAltitude=35.5", str(nb)],
                       check=True, capture_output=True)
        birdid.write_sidecar(tmp / "NB.xmp", {"species": "Coal Tit"}, "DE", 11,
                             datetime(2026, 11, 21, 8, 0, 0), "done", Cfg(),
                             dt_utc="2026-11-21T08:00:00+01:00",
                             lat=52.4877, lon=13.4052, gps_src="embedded", alt=35.5)
        # Target photo WITHOUT GPS at 08:03 -> should borrow the neighbour's GPS.
        tg = tmp / "TG.jpg"; write_tiny_jpeg(tg)
        subprocess.run(["exiftool", "-q",
                        "-DateTimeOriginal=2026:11:21 08:03:00",
                        "-OffsetTimeOriginal=+01:00", str(tg)],
                       check=True, capture_output=True)
        tgs = tmp / "TG.xmp"
        birdid.write_sidecar(tgs, {"species": "Blue Tit"}, "DE", 11,
                             datetime(2026, 11, 21, 8, 3, 0), "done", Cfg(),
                             dt_utc=None)   # current version, no GPS written
        # DJI-style: GPS recorded, NO timezone offset (no tz evidence), current.
        dj = tmp / "DJI_0001.jpg"; write_tiny_jpeg(dj)
        subprocess.run(["exiftool", "-q",
                        "-DateTimeOriginal=2026:11:21 20:30:42",
                        "-GPSLatitude=53.5", "-GPSLongitude=12.434",
                        "-GPSAltitude=71.9", str(dj)],
                       check=True, capture_output=True)
        djs = tmp / "DJI_0001.xmp"
        birdid.write_sidecar(djs, {"species": "Blackbird"}, "DE", 11,
                             datetime(2026, 11, 21, 20, 30, 42), "done", Cfg(),
                             dt_utc=None, lat=53.5, lon=12.434,
                             gps_src="embedded", alt=71.9)
        # Genuinely empty: current sidecar, photo has NO time AND NO GPS.
        em = tmp / "EMPTY.jpg"; write_tiny_jpeg(em)
        birdid.write_sidecar(tmp / "EMPTY.xmp", {"species": "Great Tit"}, "DE",
                             11, datetime(2026, 11, 21, 8, 3, 0), "done", Cfg(),
                             dt_utc=None)
        rep = StubReport()
        up, sk = birdid.upgrade_sidecars(tmp, hdir, report=rep,
                                         nearby_window=timedelta(minutes=10))
        check("nearby backfill upgraded the GPS-less target (neighbour GPS)",
              up >= 1, f"upgraded={up}")
        t = birdid._xmp_tree(tgs)
        check("nearby backfill wrote GPS + place names onto the target",
              birdid._find(t, "//exif:GPSLatitude/text()") == ["52,29.262000N"]
              and birdid._find(t, "//photoshop:City/text()") == ["Kreuzberg"])
        check("nearby backfill wrote NO altitude",
              birdid._find(t, "//exif:GPSAltitude") == [])
        check("DJI-style + empty sidecars report already-current, not a scary line",
              rep.skip_reasons.get("nothing-to-write", 0) == 0
              and rep.skip_reasons.get("already-current", 0) >= 2,
              str(rep.skip_reasons))
        check("no misleading per-file nothing-to-write lines",
              all("nothing" not in tx for _, tx in rep.skip_lines),
              str(rep.skip_lines))
        t = birdid._xmp_tree(djs)
        check("DJI sidecar was not rewritten (GPS already recorded, no tz)",
              birdid._find(t, "//exif:GPSLatitude/text()") == ["53,30.000000N"]
              and birdid._find(t, "//bird:pipelineVersion/text()")
              == [birdid.PIPELINE_VERSION]
              and birdid._find(t, "//exif:DateTimeOriginal") == [])
        up2, _ = birdid.upgrade_sidecars(tmp, hdir, nearby_window=timedelta(minutes=10))
        check("second nearby upgrade run is a no-op",
              up2 == 0, f"upgraded={up2}")

    print("\n== upgrade_sidecars: skip reporting + progress ==")
    with tempfile.TemporaryDirectory(prefix="birdid-upgrep-") as tmpd:
        tmp = Path(tmpd)
        # eligible to upgrade: photo (with EXIF date) + old sidecar
        ph = tmp / "A.jpg"; write_tiny_jpeg(ph)
        subprocess.run(["exiftool", "-q", "-DateTimeOriginal=2026:11:21 15:29:41",
                        str(ph)], check=True, capture_output=True)
        s = tmp / "A.xmp"
        birdid.write_sidecar(s, {"species": "Coal Tit"}, "DE", 11,
                             datetime(2026, 11, 21, 15, 29, 41), "done", Cfg(),
                             dt_utc=None)
        tree = birdid._xmp_tree(s)
        desc = birdid._find(tree, "//rdf:Description")[0]
        birdid._set_text(desc, "pipelineVersion", birdid.BIRD_NS, "1.0.3")
        birdid._write_xmp(s, tree)
        # already current: fresh 1.1.1 sidecar with a capture time
        cur = tmp / "B.xmp"
        birdid.write_sidecar(cur, {"species": "Blue Tit"}, "DE", 11,
                             datetime(2026, 11, 21, 8, 0, 0), "done", Cfg(),
                             dt_utc="2026-11-21T08:00:00+01:00")
        # foreign XMP: rdf:Description but no bird:* tags
        (tmp / "C.xmp").write_text(
            '<?xml version="1.0"?><x:xmpmeta xmlns:x="adobe:ns:meta/">'
            '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            '<rdf:Description rdf:about=""><xmp:Rating '
            'xmlns:xmp="http://ns.adobe.com/xap/1.0/">5</xmp:Rating>'
            '</rdf:Description></rdf:RDF></x:xmpmeta>')
        # unreadable: invalid XML
        (tmp / "D.xmp").write_text("this is not xml at all <<<")
        # empty-but-current: current-version bird sidecar with no capture time
        # and no sibling photo -> nothing actionable to write, genuinely done
        # (this is the honest outcome: an "already current", not a scary error).
        nop = tmp / "E.xmp"
        birdid.write_sidecar(nop, {"species": "Great Tit"}, "DE", 11,
                             datetime(2026, 11, 20, 8, 0, 0), "done", Cfg(),
                             dt_utc=None)
        # write-error: eligible sidecar whose file is read-only
        ro = tmp / "F.xmp"
        birdid.write_sidecar(ro, {"species": "Marsh Tit"}, "DE", 11,
                             datetime(2026, 11, 20, 8, 0, 0), "done", Cfg(),
                             dt_utc=None)
        tree = birdid._xmp_tree(ro)
        desc = birdid._find(tree, "//rdf:Description")[0]
        birdid._set_text(desc, "pipelineVersion", birdid.BIRD_NS, "1.0.3")
        birdid._write_xmp(ro, tree)
        ro.chmod(0o444)   # un-writable -> _write_xmp fails (PermissionError)

        rep = StubReport()
        up, sk = birdid.upgrade_sidecars(tmp, None, report=rep)
        ro.chmod(0o644)   # restore so the temp dir can be cleaned up
        check("one sidecar upgraded", up == 1, f"upgraded={up}")
        check("five sidecars skipped across the reason branches",
              sk == 5, f"skipped={sk}")
        # E.xmp (empty current sidecar) is honestly "already current" now — the
        # misleading "nothing to write" label no longer fires for files that
        # simply have nothing actionable to write.
        check("skip reasons all present with the right counts",
              rep.skip_reasons == {"already-current": 2, "not-bird": 1,
                                   "unreadable": 1, "write-error": 1},
              str(rep.skip_reasons))
        paths = [p for p, _ in rep.skip_lines]
        check("every non-trivial skip got a per-file line",
              set(paths) == {"C.xmp", "D.xmp", "F.xmp"},
              str(rep.skip_lines))
        check("already-current is counted only, never a per-file line",
              "B.xmp" not in paths and "E.xmp" not in paths
              and all("already" not in t for _, t in rep.skip_lines),
              str(rep.skip_lines))
        check("nothing-to-write never fires as a misleading label",
              all("nothing" not in t for _, t in rep.skip_lines),
              str(rep.skip_lines))
        texts = dict(rep.skip_lines)
        check("unreadable reason names the parse failure",
              texts.get("D.xmp") == "unreadable sidecar (could not parse XMP)",
              str(texts.get("D.xmp")))
        check("not-bird reason names the missing bird namespace",
              texts.get("C.xmp") == "not a birdid sidecar (no bird:* tags)",
              str(texts.get("C.xmp")))
        check("write-error reason carries the exception",
              (texts.get("F.xmp") or "").startswith("write error ("),
              str(texts.get("F.xmp")))
        stages = {s for s, _, _ in rep.progress_calls}
        check("progress fired across scan/exif/upgrade phases",
              {"scan", "exif", "upgrade"} <= stages, str(stages))

    print("\n== upgrade_sidecars: ExifTool-scattered sidecar still recognized ==")
    with tempfile.TemporaryDirectory(prefix="birdid-upscat-") as tmpd:
        tmp = Path(tmpd)
        # The viewer writes bird:confirmed via ExifTool, which REWRITES the
        # sidecar by scattering namespaces over several rdf:Description blocks
        # (Iptc4xmpCore, aux, THEN bird, ...). A plain descs[0] bird-ness check
        # would reject such a valid sidecar as "not a birdid sidecar"; it must
        # be recognized from ANY block and still upgraded.
        sc = tmp / "S.xmp"
        sc.write_text(
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            "<x:xmpmeta xmlns:x='adobe:ns:meta/' x:xmptk='Image::ExifTool 13.68'>\n"
            "<rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'>\n"
            " <rdf:Description rdf:about=''\n"
            "  xmlns:Iptc4xmpCore='http://iptc.org/std/Iptc4xmpCore/1.0/xmlns/'>\n"
            "  <Iptc4xmpCore:CountryCode>DE</Iptc4xmpCore:CountryCode>\n"
            " </rdf:Description>\n"
            " <rdf:Description rdf:about=''\n"
            "  xmlns:aux='http://ns.adobe.com/exif/1.0/aux/'>\n"
            "  <aux:Lens>EF50mm f/1.8 STM</aux:Lens>\n"
            " </rdf:Description>\n"
            " <rdf:Description rdf:about=''\n"
            f"  xmlns:bird='{birdid.BIRD_NS}'>\n"
            "  <bird:species>\n"
            "   <rdf:Seq><rdf:li>Coal Tit</rdf:li></rdf:Seq>\n"
            "  </bird:species>\n"
            "  <bird:status>done</bird:status>\n"
            "  <bird:pipelineVersion>1.5.1</bird:pipelineVersion>\n"
            " </rdf:Description>\n"
            " <rdf:Description rdf:about=''\n"
            "  xmlns:exif='http://ns.adobe.com/exif/1.0/'>\n"
            "  <exif:DateTimeOriginal>2026-11-21T15:29:41+01:00</exif:DateTimeOriginal>\n"
            " </rdf:Description>\n"
            "</rdf:RDF></x:xmpmeta>\n")
        # Bird-ness is detectable from ANY block (here the 3rd).
        t = birdid._xmp_tree(sc)
        check("scattered sidecar: _bird_desc finds the bird block",
              birdid._bird_desc(t) is not None
              and birdid._find(t, "//bird:pipelineVersion/text()") == ["1.5.1"],
              str(birdid._find(t, "//bird:pipelineVersion/text()")))
        up, sk = birdid.upgrade_sidecars(tmp, None)
        check("scattered sidecar IS upgraded (not skipped as not-bird)",
              up == 1 and sk == 0, f"upgraded={up} skipped={sk}")
        t = birdid._xmp_tree(sc)
        check("scattered sidecar now carries the current pipeline version",
              birdid._find(t, "//bird:pipelineVersion/text()")
              == [birdid.PIPELINE_VERSION],
              str(birdid._find(t, "//bird:pipelineVersion/text()")))
        # A second run is a no-op (the rewrite landed in the real bird block,
        # so the version is read back correctly).
        up2, _ = birdid.upgrade_sidecars(tmp, None)
        check("scattered sidecar: second upgrade run is a no-op",
              up2 == 0, f"upgraded={up2}")

    print("\n== upgrade_sidecars: --repair-taxonomy (opt-in dwc fix) ==")
    with tempfile.TemporaryDirectory(prefix="birdid-upgtax-") as tmpd:
        tmp = Path(tmpd)
        # A data dir carrying the Clements v2026 checklist (what find_taxonomy
        # picks up), so the repair has bird-ness evidence for "Corvus corax".
        tdir = tmp / "taxdata"; tdir.mkdir()
        (tdir / birdid.TAXONOMY_2026).write_text(
            "category,English name,scientific name,order,family\n"
            "species,Common Raven,Corvus corax,Passeriformes,Corvidae\n",
            encoding="utf-8")
        from lxml import etree  # noqa: E402
        rdf = birdid._nsmap()["rdf"]

        def _write_raven(sidecar, *, confirmed="Common Raven",
                         scientific="Corvus corax", wrong=True, cls=None):
            """A confirmed bird sidecar (current version, no sibling photo) whose
            dwc Taxon carries either the wrong (insect) ladder or the right one."""
            birdid.write_sidecar(sidecar, {"species": confirmed or "Common Raven",
                                           "confidence": 1.0, "alternatives": [],
                                           "reasoning": "whole"},
                                 "DE", 11, datetime(2026, 11, 21, 8, 0, 0),
                                 "done", Cfg())
            tree = birdid._xmp_tree(sidecar)
            desc = birdid._find(tree, "//rdf:Description")[0]
            if confirmed:
                birdid._set_text(desc, "confirmed", birdid.BIRD_NS, confirmed)
            birdid._set_text(desc, "scientificName", birdid.BIRD_NS, scientific)
            birdid._set_text(desc, "pipelineVersion", birdid.BIRD_NS,
                             birdid.PIPELINE_VERSION)
            tax = etree.SubElement(desc, f"{{{birdid.DWC_NS}}}Taxon")
            tax.set(f"{{{rdf}}}parseType", "Resource")
            use_cls = cls if cls is not None else ("Insecta" if wrong else "Aves")
            ranks = [("kingdom", "Animalia"),
                     ("phylum", "Arthropoda" if wrong else "Chordata"),
                     ("class", use_cls),
                     ("order", "Passeriformes"), ("family", "Corvidae"),
                     ("genus", "Corvus")]
            for rank, val in ranks:
                etree.SubElement(tax, f"{{{birdid.DWC_NS}}}{rank}").text = val
            etree.SubElement(tax, f"{{{birdid.DWC_NS}}}scientificName").text = \
                scientific
            birdid._write_xmp(sidecar, tree)

        bad = tmp / "R1.xmp"
        _write_raven(bad, wrong=True)
        up0, _ = birdid.upgrade_sidecars(tmp, tdir)
        check("without the opt-in a wrong-ladder confirmed bird is a no-op",
              up0 == 0, f"upgraded={up0}")
        t = birdid._xmp_tree(bad)
        check("wrong ladder untouched when repair is not requested",
              birdid._find(t, "//dwc:Taxon/dwc:class/text()") == ["Insecta"],
              str(birdid._find(t, "//dwc:Taxon/dwc:class/text()")))
        up, sk = birdid.upgrade_sidecars(tmp, tdir, repair_taxonomy=True)
        check("with the opt-in the wrong-ladder raven is upgraded",
              up == 1, f"upgraded={up} skipped={sk}")
        t = birdid._xmp_tree(bad)
        check("repair forces kingdom/phylum/class to the canonical bird ladder",
              birdid._find(t, "//dwc:Taxon/dwc:kingdom/text()") == ["Animalia"]
              and birdid._find(t, "//dwc:Taxon/dwc:phylum/text()") == ["Chordata"]
              and birdid._find(t, "//dwc:Taxon/dwc:class/text()") == ["Aves"],
              f"class={birdid._find(t, '//dwc:Taxon/dwc:class/text()')}")
        check("repair keeps order/family/genus + scientificName",
              birdid._find(t, "//dwc:Taxon/dwc:order/text()") == ["Passeriformes"]
              and birdid._find(t, "//dwc:Taxon/dwc:family/text()") == ["Corvidae"]
              and birdid._find(t, "//dwc:Taxon/dwc:genus/text()") == ["Corvus"]
              and birdid._find(t, "//dwc:Taxon/dwc:scientificName/text()")
              == ["Corvus corax"])
        check("repair never touches bird:confirmed (the source of truth)",
              birdid._find(t, "//bird:confirmed/text()") == ["Common Raven"])
        up2, _ = birdid.upgrade_sidecars(tmp, tdir, repair_taxonomy=True)
        check("second repair run is a no-op (already current)",
              up2 == 0, f"upgraded={up2}")

        # bird:confirmed is the evidence: without it (a stale suggestion /
        # partial) the wrong ladder is left alone even with a resolvable name.
        unconf = tmp / "R2.xmp"
        _write_raven(unconf, confirmed="", scientific="Corvus corax", wrong=True)
        up3, _ = birdid.upgrade_sidecars(tmp, tdir, repair_taxonomy=True)
        check("a non-confirmed sidecar is not taxonomy-repaired",
              up3 == 0, f"upgraded={up3}")
        t = birdid._xmp_tree(unconf)
        check("non-confirmed wrong ladder left as-is",
              birdid._find(t, "//dwc:Taxon/dwc:class/text()") == ["Insecta"])

        # A confirmed NON-bird (Human) is never forced into Aves.
        hum = tmp / "R3.xmp"
        _write_raven(hum, confirmed="Human", scientific="Homo sapiens",
                     wrong=False, cls="Mammalia")
        up4, _ = birdid.upgrade_sidecars(tmp, tdir, repair_taxonomy=True)
        check("a confirmed non-bird is not taxonomy-repaired (not in eBird)",
              up4 == 0, f"upgraded={up4}")
        t = birdid._xmp_tree(hum)
        check("Human keeps its Mammalia ladder",
              birdid._find(t, "//dwc:Taxon/dwc:kingdom/text()") == ["Animalia"]
              and birdid._find(t, "//dwc:Taxon/dwc:class/text()") == ["Mammalia"])

    print("\n============================================")
    if FAILURES:
        print(f"RESULT: {len(FAILURES)} FAILED: {', '.join(FAILURES)}")
        return 1
    print("RESULT: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(run())
