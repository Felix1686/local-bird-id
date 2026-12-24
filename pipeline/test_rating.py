#!/usr/bin/env python3
"""Rating/Label + shot-metadata sidecar tests (pipeline v1.4.0).

Covers the v1.4.0 mirror of the viewer-visible shot metadata into the XMP
sidecar:

  * the image's embedded xmp:Rating / xmp:Label, mirrored FILL-IF-ABSENT on
    owned AND foreign sidecars alike (the sidecar is the source of truth — the
    viewer writes these, so an existing value, even a cleared one, is never
    overwritten by a re-run);
  * the camera / lens / exposure block + the photographer, MANAGED on owned
    sidecars (stale values dropped + re-written from the image) and
    FILL-IF-ABSENT on foreign ones (another tool's camera/creator is never
    clobbered);
  * the foreign sidecar-wins policy for the OTHER standard mirror tags too:
    exif:DateTimeOriginal / GPS / place names are preserved on a foreign
    sidecar and only filled when absent;
  * the --upgrade-sidecars backfill (old owned sidecar gains the shot
    metadata its photo carries; values already present are respected).
"""
import json
import shutil
import subprocess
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


class Cfg:
    dc_fields = False
    data_dir = None


def write_tiny_jpeg(path: Path) -> Path:
    """A real (tiny) JPEG so exiftool can write EXIF/XMP tags onto it."""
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


def embed_shot_tags(photo: Path, rating: int = 4, label: str = "Red",
                    make: str = "Canon", model: str = "EOS R5",
                    lens: str = "RF100-500", iso: int = 400,
                    artist: str = "Jane Doe"):
    """Write the full v1.4.0 shot-metadata surface onto a JPEG (EXIF camera +
    EXIF/XMP Artist + embedded xmp:Rating/Label), like a real camera/photo
    toolchain would."""
    subprocess.run(
        ["exiftool", "-q",
         f"-Make={make}", f"-Model={model}", f"-LensModel={lens}",
         "-FNumber=8", "-ExposureTime=1/500", f"-ISO={iso}",
         "-FocalLength=500", f"-Artist={artist}",
         f"-XMP-xmp:Rating={rating}", f"-XMP-xmp:Label={label}",
         str(photo)],
        check=True, capture_output=True)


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


def run():
    if shutil.which("exiftool") is None:
        print("SKIP test_rating.py: exiftool not on PATH")
        return 0

    with tempfile.TemporaryDirectory(prefix="birdid-rating-") as tmpd:
        tmp = Path(tmpd)

        print("\n== read_exif_batch: the shot metadata comes off the photo ==")
        photo = tmp / "P.jpg"; write_tiny_jpeg(photo)
        embed_shot_tags(photo)
        meta = birdid.read_exif_batch([photo])[str(photo.resolve())]
        check("embedded rating read (0-5)",
              meta["rating"] == 4, repr(meta.get("rating")))
        check("embedded label read",
              meta["label"] == "Red", repr(meta.get("label")))
        cam = meta.get("camera") or {}
        check("camera make/model/lens read",
              cam.get("make") == "Canon" and cam.get("model") == "EOS R5"
              and cam.get("lens") == "RF100-500", repr(cam))
        check("camera exposure block read (numbers)",
              cam.get("fnumber") == 8.0 and cam.get("exposureTime") == 0.002
              and cam.get("iso") == 400.0 and cam.get("focalLength") == 500.0,
              repr(cam))
        check("photographer read (Artist)",
              meta["photographer"] == "Jane Doe", repr(meta.get("photographer")))
        bare = tmp / "BARE.jpg"; write_tiny_jpeg(bare)
        bmeta = birdid.read_exif_batch([bare])[str(bare.resolve())]
        check("bare photo -> rating/label/camera/photographer all None",
              bmeta["rating"] is None and bmeta["label"] is None
              and not (bmeta.get("camera") or {})
              and bmeta["photographer"] is None,
              repr({k: bmeta.get(k) for k in
                    ("rating", "label", "camera", "photographer")}))

        print("\n== write_sidecar (owned, fresh): shot metadata mirrored ==")
        s = tmp / "A.xmp"
        birdid.write_sidecar(s, {"species": "Coal Tit"}, "DE", 11,
                             datetime(2026, 11, 21, 15, 29, 41), "done", Cfg(),
                             rating=meta["rating"], label=meta["label"],
                             camera=meta["camera"],
                             photographer=meta["photographer"])
        tree = birdid._xmp_tree(s)
        check("xmp:Rating + xmp:Label written",
              birdid._find(tree, "//xmp:Rating/text()") == ["4"]
              and birdid._find(tree, "//xmp:Label/text()") == ["Red"])
        check("tiff Make/Model + aux Lens written",
              birdid._find(tree, "//tiff:Make/text()") == ["Canon"]
              and birdid._find(tree, "//tiff:Model/text()") == ["EOS R5"]
              and birdid._find(tree, "//aux:Lens/text()") == ["RF100-500"])
        check("exif exposure block + photographer written",
              birdid._find(tree, "//exif:FNumber/text()") == ["8.0"]
              and birdid._find(tree, "//exif:ExposureTime/text()") == ["0.002"]
              and birdid._find(tree, "//exif:ISOSpeedRatings/text()") == ["400.0"]
              and birdid._find(tree, "//exif:FocalLength/text()") == ["500.0"]
              and birdid._find(tree, "//dc:Creator/text()") == ["Jane Doe"])

        print("\n== owned re-run: rating/label fill-if-absent, camera managed ==")
        # A re-run reading a DIFFERENT rating/label must not clobber the sidecar
        # values (the sidecar is the source of truth for rating/label).
        birdid.write_sidecar(s, {"species": "Coal Tit"}, "DE", 11,
                             datetime(2026, 11, 21, 15, 29, 41), "done", Cfg(),
                             rating=5, label="Green",
                             camera=meta["camera"],
                             photographer=meta["photographer"])
        tree = birdid._xmp_tree(s)
        check("existing rating/label preserved on a re-run",
              birdid._find(tree, "//xmp:Rating/text()") == ["4"]
              and birdid._find(tree, "//xmp:Label/text()") == ["Red"],
              str(birdid._find(tree, "//xmp:Rating/text()")))
        # A cleared rating (xmp:Rating=0) is a PRESENT value, respected too.
        birdid.write_sidecar(s, {"species": "Coal Tit"}, "DE", 11,
                             datetime(2026, 11, 21, 15, 29, 41), "done", Cfg(),
                             rating=0, label="",
                             camera=meta["camera"],
                             photographer=meta["photographer"])
        tree = birdid._xmp_tree(s)
        check("a cleared (0) rating is respected, not overwritten",
              birdid._find(tree, "//xmp:Rating/text()") == ["4"])
        # The camera block is MANAGED on an owned sidecar: a re-run reflecting
        # the true EXIF updates the values and drops stale ones.
        new_cam = {"make": "Nikon", "model": "Z9", "lens": "Nikkor 600",
                   "fnumber": 4.0, "exposureTime": 0.004, "iso": 800.0,
                   "focalLength": 600.0}
        birdid.write_sidecar(s, {"species": "Coal Tit"}, "DE", 11,
                             datetime(2026, 11, 21, 15, 29, 41), "done", Cfg(),
                             rating=5, label="Green",
                             camera=new_cam, photographer="Someone Else")
        tree = birdid._xmp_tree(s)
        check("owned camera re-run updates make/model/lens",
              birdid._find(tree, "//tiff:Make/text()") == ["Nikon"]
              and birdid._find(tree, "//tiff:Model/text()") == ["Z9"]
              and birdid._find(tree, "//aux:Lens/text()") == ["Nikkor 600"],
              str(birdid._find(tree, "//tiff:Make/text()")))
        check("owned camera re-run refreshes ISO/exposure",
              birdid._find(tree, "//exif:ISOSpeedRatings/text()") == ["800.0"]
              and birdid._find(tree, "//exif:FNumber/text()") == ["4.0"],
              str(birdid._find(tree, "//exif:ISOSpeedRatings/text()")))
        check("owned photographer re-run updates the creator",
              birdid._find(tree, "//dc:Creator/text()") == ["Someone Else"])
        check("no duplicate shot properties after the owned re-runs",
              len(birdid._find(tree, "//tiff:Make")) == 1
              and len(birdid._find(tree, "//xmp:Rating")) == 1
              and len(birdid._find(tree, "//dc:Creator")) == 1,
              f"Make={len(birdid._find(tree, '//tiff:Make'))} "
              f"Rating={len(birdid._find(tree, '//xmp:Rating'))}")

        print("\n== foreign sidecar: fill-if-absent everywhere, sidecar wins ==")
        f = tmp / "F.xmp"
        f.write_text(
            '<?xml version="1.0"?>'
            '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
            '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            '<rdf:Description rdf:about="" '
            ' xmlns:xmp="http://ns.adobe.com/xap/1.0/"'
            ' xmlns:tiff="http://ns.adobe.com/tiff/1.0/"'
            ' xmlns:aux="http://ns.adobe.com/exif/1.0/aux/"'
            ' xmlns:exif="http://ns.adobe.com/exif/1.0/"'
            ' xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/">'
            '<xmp:Rating>2</xmp:Rating>'
            '<xmp:Label>Yellow</xmp:Label>'
            '<tiff:Make>Fujifilm</tiff:Make>'
            '<tiff:Model>X-T5</tiff:Model>'
            '<aux:Lens>XF16-80</aux:Lens>'
            '<exif:ISOSpeedRatings>200</exif:ISOSpeedRatings>'
            '<exif:DateTimeOriginal>2026-01-01T10:00:00+01:00</exif:DateTimeOriginal>'
            '<exif:GPSLatitude>52,31.000000N</exif:GPSLatitude>'
            '<exif:GPSLongitude>13,24.000000E</exif:GPSLongitude>'
            '<photoshop:City>Leipzig</photoshop:City>'
            '</rdf:Description></rdf:RDF></x:xmpmeta>')
        birdid.write_sidecar(
            f, {"species": "Coal Tit"}, "DE", 11,
            datetime(2026, 11, 21, 15, 29, 41), "done", Cfg(),
            dt_utc="2026-11-21T15:29:41+01:00",
            lat=52.4877, lon=13.4052, gps_src="embedded", alt=35.0,
            rating=5, label="Red",
            camera=meta["camera"], photographer="Jane Doe")
        tree = birdid._xmp_tree(f)
        check("foreign rating/label preserved, not clobbered",
              birdid._find(tree, "//xmp:Rating/text()") == ["2"]
              and birdid._find(tree, "//xmp:Label/text()") == ["Yellow"],
              str(birdid._find(tree, "//xmp:Rating/text()")))
        check("foreign camera preserved, not clobbered",
              birdid._find(tree, "//tiff:Make/text()") == ["Fujifilm"]
              and birdid._find(tree, "//tiff:Model/text()") == ["X-T5"]
              and birdid._find(tree, "//aux:Lens/text()") == ["XF16-80"]
              and birdid._find(tree, "//exif:ISOSpeedRatings/text()") == ["200"],
              str(birdid._find(tree, "//tiff:Make/text()")))
        check("foreign time/GPS/place preserved, not clobbered",
              birdid._find(tree, "//exif:DateTimeOriginal/text()")
              == ["2026-01-01T10:00:00+01:00"]
              and birdid._find(tree, "//exif:GPSLatitude/text()")
              == ["52,31.000000N"]
              and birdid._find(tree, "//photoshop:City/text()") == ["Leipzig"])
        check("foreign sidecar FILLS the missing exposure + photographer",
              birdid._find(tree, "//exif:FNumber/text()") == ["8.0"]
              and birdid._find(tree, "//exif:ExposureTime/text()") == ["0.002"]
              and birdid._find(tree, "//exif:FocalLength/text()") == ["500.0"]
              and birdid._find(tree, "//dc:Creator/text()") == ["Jane Doe"],
              str(birdid._find(tree, "//dc:Creator/text()")))
        check("foreign fill is additive-only (no duplicate properties)",
              len(birdid._find(tree, "//xmp:Rating")) == 1
              and len(birdid._find(tree, "//tiff:Make")) == 1
              and len(birdid._find(tree, "//exif:DateTimeOriginal")) == 1
              and len(birdid._find(tree, "//dc:Creator")) == 1)
        check("foreign sidecar keeps no birdid ownership marker",
              birdid._find(tree, "//bird:dcOwned") == [])

        if shutil.which("exiftool") is None:
            print("SKIP exiftool round-trip: exiftool not on PATH")
        else:
            print("\n== exiftool round-trip (viewer-style read) ==")
            raw = viewer_read(s)
            check("round-trip: Rating + Label",
                  raw.get("XMP-xmp:Rating") == 4
                  and raw.get("XMP-xmp:Label") == "Red",
                  f"{raw.get('XMP-xmp:Rating')} / {raw.get('XMP-xmp:Label')}")
            check("round-trip: Make/Model/Lens",
                  raw.get("XMP-tiff:Make") == "Nikon"
                  and raw.get("XMP-tiff:Model") == "Z9"
                  and raw.get("XMP-aux:Lens") == "Nikkor 600",
                  f"{raw.get('XMP-tiff:Make')} / {raw.get('XMP-aux:Lens')}")
            check("round-trip: ISO/exposure/FNumber/FocalLength",
                  raw.get("XMP-exif:ISO") == 800
                  and raw.get("XMP-exif:FNumber") == 4.0
                  and raw.get("XMP-exif:FocalLength") == "600.0 mm",
                  f"{raw.get('XMP-exif:ISO')} / {raw.get('XMP-exif:FNumber')}")
            check("round-trip: Creator (photographer)",
                  raw.get("XMP-dc:Creator") in ("Someone Else", ["Someone Else"]),
                  repr(raw.get("XMP-dc:Creator")))

        print("\n== upgrade_sidecars: v1.4.0 shot-metadata backfill ==")
        old = tmp / "U.jpg"
        write_tiny_jpeg(old)
        embed_shot_tags(old, rating=3, label="Blue", make="Sony",
                        model="A1", lens="FE 200-600", iso=3200)
        us = tmp / "U.xmp"
        birdid.write_sidecar(us, {"species": "Coal Tit"}, "DE", 11,
                             datetime(2026, 11, 21, 15, 29, 41), "done", Cfg())
        tree = birdid._xmp_tree(us)
        desc = birdid._find(tree, "//rdf:Description")[0]
        birdid._set_text(desc, "pipelineVersion", birdid.BIRD_NS, "1.3.0")
        birdid._write_xmp(us, tree)
        up, sk = birdid.upgrade_sidecars(tmp, None)
        check("old sidecar was upgraded",
              up >= 1, f"upgraded={up} skipped={sk}")
        tree = birdid._xmp_tree(us)
        check("backfill mirrored rating/label from the photo",
              birdid._find(tree, "//xmp:Rating/text()") == ["3"]
              and birdid._find(tree, "//xmp:Label/text()") == ["Blue"],
              str(birdid._find(tree, "//xmp:Rating/text()")))
        check("backfill mirrored camera + photographer",
              birdid._find(tree, "//tiff:Make/text()") == ["Sony"]
              and birdid._find(tree, "//tiff:Model/text()") == ["A1"]
              and birdid._find(tree, "//aux:Lens/text()") == ["FE 200-600"]
              and birdid._find(tree, "//exif:ISOSpeedRatings/text()") == ["3200.0"]
              and birdid._find(tree, "//dc:Creator/text()") == ["Jane Doe"],
              str(birdid._find(tree, "//tiff:Make/text()")))
        check("backfill left the identification untouched",
              birdid._find(tree, "//bird:species/rdf:Seq/rdf:li/text()")
              == ["Coal Tit"])
        up2, _ = birdid.upgrade_sidecars(tmp, None)
        check("second upgrade run is a no-op",
              up2 == 0, f"upgraded={up2}")

        print("\n== upgrade_sidecars: rating/label respected, camera managed ==")
        kept = tmp / "K.jpg"
        write_tiny_jpeg(kept)
        embed_shot_tags(kept, rating=4, label="Red")
        ks = tmp / "K.xmp"
        birdid.write_sidecar(ks, {"species": "Coal Tit"}, "DE", 11,
                             datetime(2026, 11, 21, 15, 29, 41), "done", Cfg(),
                             rating=1, label="Grey",
                             camera={"make": "Old"}, photographer="Old Tog")
        tree = birdid._xmp_tree(ks)
        desc = birdid._find(tree, "//rdf:Description")[0]
        birdid._set_text(desc, "pipelineVersion", birdid.BIRD_NS, "1.3.0")
        birdid._write_xmp(ks, tree)
        up3, _ = birdid.upgrade_sidecars(tmp, None)
        check("sidecar is upgraded (version bump)",
              up3 >= 1, f"upgraded={up3}")
        tree = birdid._xmp_tree(ks)
        check("its own rating/label survived (fill-if-absent on upgrade)",
              birdid._find(tree, "//xmp:Rating/text()") == ["1"]
              and birdid._find(tree, "//xmp:Label/text()") == ["Grey"],
              str(birdid._find(tree, "//xmp:Rating/text()")))
        check("owned camera/photographer refreshed from the photo (managed)",
              birdid._find(tree, "//tiff:Make/text()") == ["Canon"]
              and birdid._find(tree, "//dc:Creator/text()") == ["Jane Doe"],
              str(birdid._find(tree, "//tiff:Make/text()")))

    print("\n============================================")
    if FAILURES:
        print(f"RESULT: {len(FAILURES)} FAILED: {', '.join(FAILURES)}")
        return 1
    print("RESULT: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(run())
