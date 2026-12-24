#!/usr/bin/env python3
"""DarwinCore auto-import tests (pipeline v1.5.0).

Covers the automatic import of a FOREIGN DarwinCore identification into a
birdid sidecar on every normal run:

  * a full species identification (dwc:Taxon/dwc:scientificName or
    dwc:Identification/dwc:verbatimIdentification) is resolved against the
    eBird taxonomy (falling back to the viewer's optional Catalogue-of-Life
    store) and imported as a CONFIRMATION — bird:confirmed + top species at
    100% + status 'done' + the standard dwc mirror, exactly like --confirm;
  * a species-less dwc:Taxon ladder (kingdom/phylum/class/...) is imported as
    a GROUP-PARTIAL pin (bird:status='partial'), re-runnable prefixed to the
    group;
  * a coarse group name ("mammal", "a photo of a mammal") routes to the group
    pin; the Human group (a complete species) imports as a full confirmation;
  * an unresolvable species is SKIPPED (sidecar left untouched, never a
    guess);
  * a foreign dwc identification WINS over birdid's own auto-verdict
    (done/low-confidence), but never touches a birdid CONFIRMATION
    (bird:confirmed), a birdid group-partial (bird:status=partial) or a
    multi-bird capture;
  * the trigger deliberately does NOT require
    dwc:identificationVerificationStatus (most tools don't write it) — the
    presence of the identification itself is the trigger;
  * the viewer Catalogue-of-Life store is resolved read-only and only when the
    eBird taxonomy has no answer; --dry-run inspects without writing.

Runs standalone (no pytest):  python3 test_dwc_import.py
"""
import sqlite3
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


def _make_taxonomy(tmp: Path):
    """A tiny Clements-v2026-format eBird taxonomy fixture (two birds), like
    find_taxonomy would pick up, plus the order/family hierarchy."""
    tax_path = tmp / "taxonomy.csv"
    tax_path.write_text(
        "category,English name,scientific name,order,family\n"
        "species,Great Tit,Parus major,Passeriformes,Paridae\n"
        "species,Common Raven,Corvus corax,Passeriformes,Corvidae\n",
        encoding="utf-8")
    return tax_path, birdid.load_taxonomy(tax_path)


def _make_col_store(tmp: Path):
    """A tiny replica of the viewer's Catalogue-of-Life schema, so the CoL
    fallback is tested without depending on the real (331 MB) viewer store."""
    db = tmp / "tree-of-life.sqlite"
    con = sqlite3.connect(str(db))
    con.executescript(
        "CREATE TABLE lineage (id INTEGER PRIMARY KEY, kingdom TEXT, phylum "
        "TEXT, class TEXT, \"order\" TEXT, family TEXT, genus TEXT);\n"
        "CREATE TABLE taxon (name TEXT PRIMARY KEY, lineage_id INTEGER NOT "
        "NULL);\n"
        "CREATE TABLE vernacular (name TEXT PRIMARY KEY, scientific TEXT NOT "
        "NULL, lineage_id INTEGER NOT NULL);\n")
    con.execute("INSERT INTO lineage VALUES (1,'Animalia','Chordata',"
                "'Mammalia','Carnivora','Felidae','Felis')")
    con.execute("INSERT INTO taxon VALUES ('felis catus', 1)")
    con.execute("INSERT INTO vernacular VALUES ('cat','Felis catus',1)")
    con.commit()
    con.close()
    return db


def _foreign_sidecar(path: Path, *, sci="", verbatim="", ladder=(),
                     status=""):
    """A minimal FOREIGN sidecar (no bird: namespace) carrying a DarwinCore
    block the way another XMP tool (IMatch / Lightroom / digiKam) would."""
    from lxml import etree  # noqa: E402
    root = birdid._xmp_tree(path)
    desc = birdid._find(root, "//rdf:Description")[0]
    rdf = birdid._nsmap()["rdf"]
    if verbatim or status:
        ident = etree.SubElement(desc, f"{{{birdid.DWC_NS}}}Identification")
        ident.set(f"{{{rdf}}}parseType", "Resource")
        if verbatim:
            etree.SubElement(ident, f"{{{birdid.DWC_NS}}}verbatimIdentification"
                             ).text = verbatim
        if status:
            etree.SubElement(
                ident, f"{{{birdid.DWC_NS}}}identificationVerificationStatus"
            ).text = status
    if sci or ladder:
        tax = etree.SubElement(desc, f"{{{birdid.DWC_NS}}}Taxon")
        tax.set(f"{{{rdf}}}parseType", "Resource")
        for rank, val in ladder:
            etree.SubElement(tax, f"{{{birdid.DWC_NS}}}{rank}").text = val
        if sci:
            etree.SubElement(tax, f"{{{birdid.DWC_NS}}}scientificName").text = sci
    birdid._write_xmp(path, root)
    return path


def run():
    with tempfile.TemporaryDirectory(prefix="birdid-dwc-") as tmpd:
        tmp = Path(tmpd)
        tax_path, taxonomy = _make_taxonomy(tmp)
        col_db = _make_col_store(tmp)

        print("\n== store discovery ==")
        st = birdid._dwc_taxonomy_store(str(col_db))
        check("explicit --dwc-taxonomy store is honoured",
              st == col_db, str(st))
        st2 = birdid._dwc_taxonomy_store(str(tmp / "missing.sqlite"))
        check("a missing store yields None (fallback disabled)",
              st2 is None, str(st2))

        print("\n== full species -> imported as CONFIRMED (scientificName) ==")
        sc = _foreign_sidecar(tmp / "A.xmp", sci="Parus major",
                              ladder=[("kingdom", "Animalia"),
                                      ("phylum", "Chordata"),
                                      ("class", "Aves"),
                                      ("order", "Passeriformes"),
                                      ("family", "Paridae"),
                                      ("genus", "Parus")],
                              status="verified by Person")
        st = birdid.import_dwc_if_foreign(sc, taxonomy, tax_path, tmp,
                                          col_store=col_db)
        check("scientific name imported as 'confirmed'",
              st == "confirmed", repr(st))
        check("bird:confirmed set to the eBird common name",
              birdid.sidecar_confirmed(sc) == "Great Tit",
              repr(birdid.sidecar_confirmed(sc)))
        check("status reads done after a confirmed import",
              birdid.sidecar_status(sc) == "done",
              repr(birdid.sidecar_status(sc)))
        t = birdid._xmp_tree(sc)
        check("bird:topSpecies = the confirmed common name",
              birdid._find(t, "//bird:topSpecies/text()") == ["Great Tit"],
              str(birdid._find(t, "//bird:topSpecies/text()")))
        check("dwc mirror keeps the canonical ladder (genus/species)",
              birdid._find(t, "//dwc:Taxon/dwc:scientificName/text()")
              == ["Parus major"]
              and birdid._find(t, "//dwc:Taxon/dwc:class/text()") == ["Aves"],
              str(birdid._find(t, "//dwc:Taxon/dwc:scientificName/text()")))
        check("dwc identificationVerificationStatus is written on confirm",
              birdid._find(
                  t, "//dwc:Identification/"
                     "dwc:identificationVerificationStatus/text()")
              == [birdid.DWC_CONFIRM_STATUS],
              str(birdid._find(
                  t, "//dwc:Identification/"
                     "dwc:identificationVerificationStatus/text()")))
        check("a now-confirmed sidecar is NOT re-imported (idempotent)",
              birdid.import_dwc_if_foreign(sc, taxonomy, tax_path, tmp,
                                           col_store=col_db) is None)

        print("\n== full species via verbatimIdentification (no status tag) ==")
        sc2 = _foreign_sidecar(tmp / "B.xmp", verbatim="Great Tit")
        st = birdid.import_dwc_if_foreign(sc2, taxonomy, tax_path, tmp,
                                          col_store=col_db)
        check("verbatim-only species imported (no verificationStatus needed)",
              st == "confirmed" and birdid.sidecar_confirmed(sc2) == "Great Tit",
              repr(st))
        t2 = birdid._xmp_tree(sc2)
        check("verbatim carried through into the dwc mirror",
              birdid._find(
                  t2, "//dwc:Identification/dwc:verbatimIdentification/text()")
              == ["Great Tit"],
              str(birdid._find(
                  t2, "//dwc:Identification/dwc:verbatimIdentification/text()")))

        print("\n== species-less dwc ladder -> imported as GROUP-PARTIAL ==")
        sc3 = _foreign_sidecar(tmp / "C.xmp",
                               ladder=[("kingdom", "Animalia"),
                                       ("phylum", "Chordata"),
                                       ("class", "Mammalia")])
        st = birdid.import_dwc_if_foreign(sc3, taxonomy, tax_path, tmp,
                                          col_store=col_db)
        check("species-less ladder imported as 'partial'",
              st == "partial", repr(st))
        check("bird:status = partial (re-runnable, not frozen)",
              birdid.sidecar_status(sc3) == "partial",
              repr(birdid.sidecar_status(sc3)))
        check("partial has NO bird:confirmed (not a final verdict)",
              birdid.sidecar_confirmed(sc3) is None,
              repr(birdid.sidecar_confirmed(sc3)))
        check("partial carries NO identificationVerificationStatus",
              birdid._find(birdid._xmp_tree(sc3),
                           "//dwc:Identification/dwc:identificationVerificationStatus/"
                           "text()") == [],
              "")

        print("\n== coarse group name -> group pin ==")
        sc4 = _foreign_sidecar(tmp / "D.xmp", verbatim="a photo of a mammal")
        st = birdid.import_dwc_if_foreign(sc4, taxonomy, tax_path, tmp,
                                          col_store=col_db)
        check("coarse group name imported as 'partial'",
              st == "partial", repr(st))
        check("group pin labels the pinned group",
              birdid._find(birdid._xmp_tree(sc4), "//bird:topSpecies/text()")
              == ["Mammal"],
              str(birdid._find(birdid._xmp_tree(sc4),
                               "//bird:topSpecies/text()")))

        print("\n== Human (complete group) -> full confirmation ==")
        sc5 = _foreign_sidecar(tmp / "E.xmp", verbatim="Homo sapiens")
        st = birdid.import_dwc_if_foreign(sc5, taxonomy, tax_path, tmp,
                                          col_store=col_db)
        check("Human group imported as 'confirmed' (complete ladder)",
              st == "confirmed" and birdid.sidecar_confirmed(sc5) == "Human",
              repr(st))
        t5 = birdid._xmp_tree(sc5)
        check("Human ladder reaches genus+epithet",
              "Homo" in birdid._find(t5, "//dwc:Taxon/dwc:genus/text()")
              and birdid._find(t5, "//dwc:Taxon/dwc:specificEpithet/text()")
              == ["sapiens"],
              str(birdid._find(t5, "//dwc:Taxon/dwc:specificEpithet/text()")))

        print("\n== CoL fallback: name outside the eBird taxonomy ==")
        sc6 = _foreign_sidecar(tmp / "F.xmp", verbatim="cat")
        st = birdid.import_dwc_if_foreign(sc6, taxonomy, tax_path, tmp,
                                          col_store=col_db)
        check("CoL-resolved name imported as 'confirmed'",
              st == "confirmed", repr(st))
        check("CoL scientific name recorded (Felis catus)",
              birdid._find(birdid._xmp_tree(sc6),
                           "//dwc:Taxon/dwc:scientificName/text()")
              == ["Felis catus"],
              str(birdid._find(birdid._xmp_tree(sc6),
                               "//dwc:Taxon/dwc:scientificName/text()")))
        check("CoL ladder used (class Mammalia, not assumed Aves)",
              birdid._find(birdid._xmp_tree(sc6),
                           "//dwc:Taxon/dwc:class/text()") == ["Mammalia"],
              str(birdid._find(birdid._xmp_tree(sc6),
                               "//dwc:Taxon/dwc:class/text()")))
        # Without the CoL store the same name must be skipped, not guessed.
        sc6b = _foreign_sidecar(tmp / "Fb.xmp", verbatim="cat")
        st = birdid.import_dwc_if_foreign(sc6b, taxonomy, tax_path, tmp,
                                          col_store=None)
        check("without a CoL store an unknown name is skipped",
              st is None, repr(st))
        check("skipped sidecar is left untouched",
              birdid.sidecar_confirmed(sc6b) is None
              and birdid.sidecar_status(sc6b) is None,
              "")

        print("\n== unresolvable species -> skipped, never guessed ==")
        sc7 = _foreign_sidecar(tmp / "G.xmp", sci="Totally Fakeus birdus")
        st = birdid.import_dwc_if_foreign(sc7, taxonomy, tax_path, tmp,
                                          col_store=col_db)
        check("unresolvable species skipped (None)",
              st is None, repr(st))
        check("no bird:confirmed written for the skip",
              birdid.sidecar_confirmed(sc7) is None,
              repr(birdid.sidecar_confirmed(sc7)))

        print("\n== foreign dwc wins over birdid's own auto-verdict ==")
        sc8 = tmp / "H.xmp"
        birdid.write_sidecar(sc8,
                             {"species": "Coal Tit", "confidence": 0.62,
                              "alternatives": [], "reasoning": "whole"},
                             "DE", 11, datetime(2026, 11, 21, 8, 0, 0),
                             "done", Cfg())
        # Another tool re-identified the photo AFTER birdid's model guess.
        _foreign_sidecar(sc8, sci="Corvus corax",
                         ladder=[("kingdom", "Animalia"),
                                 ("phylum", "Chordata"),
                                 ("class", "Aves"),
                                 ("genus", "Corvus")])
        st = birdid.import_dwc_if_foreign(sc8, taxonomy, tax_path, tmp,
                                          col_store=col_db)
        check("foreign identification wins over the auto-verdict",
              st == "confirmed"
              and birdid.sidecar_confirmed(sc8) == "Common Raven",
              f"st={st!r} confirmed="
              f"{birdid.sidecar_confirmed(sc8)!r}")
        check("winning sidecar reads done with the foreign species",
              birdid.sidecar_status(sc8) == "done"
              and birdid._find(birdid._xmp_tree(sc8),
                               "//bird:topSpecies/text()") == ["Common Raven"],
              "")

        print("\n== birdid's own records are never touched ==")
        sc9 = tmp / "I.xmp"
        birdid.write_sidecar(sc9,
                             {"species": "Great Tit", "confidence": 1.0,
                              "alternatives": [], "reasoning": "whole"},
                             "DE", 11, datetime(2026, 11, 21, 8, 0, 0),
                             "done", Cfg())
        tree = birdid._xmp_tree(sc9)
        desc = birdid._find(tree, "//rdf:Description")[0]
        birdid._set_text(desc, "confirmed", birdid.BIRD_NS, "Great Tit")
        birdid._write_xmp(sc9, tree)
        before = sc9.read_bytes()
        st = birdid.import_dwc_if_foreign(sc9, taxonomy, tax_path, tmp,
                                          col_store=col_db)
        check("a birdid CONFIRMATION is never re-imported",
              st is None, repr(st))
        check("its sidecar bytes are unchanged",
              sc9.read_bytes() == before, "")

        sc10 = tmp / "J.xmp"
        birdid.write_sidecar(sc10,
                             {"species": "Mammal", "confidence": 1.0,
                              "alternatives": [], "reasoning": "whole"},
                             "DE", 11, datetime(2026, 11, 21, 8, 0, 0),
                             "partial", Cfg())
        before10 = sc10.read_bytes()
        st = birdid.import_dwc_if_foreign(sc10, taxonomy, tax_path, tmp,
                                          col_store=col_db)
        check("a birdid group-partial is never re-imported",
              st is None, repr(st))
        check("its sidecar bytes are unchanged",
              sc10.read_bytes() == before10, "")

        print("\n== multi-bird capture is exempt ==")
        sc11 = tmp / "K.xmp"
        birdid.write_sidecar(sc11,
                             {"species": "Great Tit", "confidence": 0.5,
                              "alternatives": [], "reasoning": "whole"},
                             "DE", 11, datetime(2026, 11, 21, 8, 0, 0),
                             "done", Cfg())
        tree11 = birdid._xmp_tree(sc11)
        desc11 = birdid._find(tree11, "//rdf:Description")[0]
        birdid._set_text(desc11, "multiBird", birdid.BIRD_NS, "true")
        birdid._write_xmp(sc11, tree11)
        _foreign_sidecar(sc11, sci="Parus major")
        st = birdid.import_dwc_if_foreign(sc11, taxonomy, tax_path, tmp,
                                          col_store=col_db)
        check("a multi-bird capture is never whole-image imported",
              st is None, repr(st))

        print("\n== dry-run inspects without writing ==")
        sc12 = _foreign_sidecar(tmp / "L.xmp", verbatim="Great Tit")
        before12 = sc12.read_bytes()
        st = birdid.import_dwc_if_foreign(sc12, taxonomy, tax_path, tmp,
                                          col_store=col_db, dry_run=True)
        check("dry-run reports the would-be 'confirmed'",
              st == "confirmed", repr(st))
        check("dry-run leaves the sidecar bytes untouched",
              sc12.read_bytes() == before12, "")
        # And a real (non-dry) run then commits it.
        st2 = birdid.import_dwc_if_foreign(sc12, taxonomy, tax_path, tmp,
                                           col_store=col_db)
        check("the real run commits the same import",
              st2 == "confirmed"
              and birdid.sidecar_confirmed(sc12) == "Great Tit", repr(st2))

        print("\n== manifest is recorded like --confirm ==")
        sc13 = _foreign_sidecar(tmp / "M.xmp", verbatim="Common Raven")
        manifest = {}
        birdid.import_dwc_if_foreign(sc13, taxonomy, tax_path, tmp,
                                     manifest=manifest, col_store=col_db)
        check("imported capture recorded in the manifest as confirmed",
              manifest.get(str(sc13), {}).get("confirmed") == "Common Raven",
              repr(manifest.get(str(sc13))))

    print("\n============================================")
    if FAILURES:
        print(f"RESULT: {len(FAILURES)} FAILED: {', '.join(FAILURES)}")
        return 1
    print("RESULT: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(run())
