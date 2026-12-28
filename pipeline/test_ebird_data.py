#!/usr/bin/env python3
"""Regression tests for the offline-safe, pure parts of ebird_data.py.

No network is touched: every tested function works off the bundled reference
data (ebird/continents.csv, ebird/countries.csv) or pure math (sampling dates,
month masks). Anything that calls the eBird API (http_get_json, historic_obs,
sample_months) is deliberately NOT tested here.

Pins the contracts --download and --update rely on:
  * country/continent/subcontinent resolution (region/continent levels)
  * resolve_spec token forms (1, 2 and 3 values)
  * sampling-date math + the in-progress-year fallback
  * the 12-char month mask and the region-table header shape
"""
import io
import json
import sys
import tempfile
import struct
from datetime import date, datetime, timedelta
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import ebird_data  # noqa: E402  (sys.path must be set first)
import birdid  # noqa: E402  (POOLS etc. live on the birdid side too)

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS: {name}")
    else:
        FAILURES.append(name)
        print(f"  FAIL: {name} {detail}")


def run():
    _HERE_DATA = _HERE.parent / "ebird"
    have_ref = (_HERE_DATA / "continents.csv").is_file()
    if not have_ref:
        print("SKIP test_ebird_data.py: bundled ebird/continents.csv not present")
        return 0

    countries = ebird_data.load_countries(_HERE_DATA)
    check("load_countries covers 2-letter ISO codes",
          len(countries) > 100 and "DE" in countries and "SG" in countries
          and "US" in countries, f"n={len(countries)}")
    check("country names parsed",
          countries["DE"] == "Germany" and countries["SG"] == "Singapore")

    print("\n== E0: --region-prompt GUI protocol ==")

    def run_prompt(answer: str):
        """Feed `answer` on stdin, capture stdout, return (result, stdout)."""
        old_in, old_out = sys.stdin, sys.stdout
        try:
            sys.stdin = io.StringIO(answer + "\n")
            out = io.StringIO()
            sys.stdout = out
            result = birdid.ask_region_prompt_stdin(3, "DE", ["DE", "SG", "TH"])
            return result, out.getvalue()
        finally:
            sys.stdin, sys.stdout = old_in, old_out

    result, out = run_prompt("SG")
    check("ask emits a birdid-ask-region: JSON line",
          out.startswith("birdid-ask-region: "), out[:80])
    import json as _json
    try:
        payload = _json.loads(out.split("birdid-ask-region: ", 1)[1].splitlines()[0])
        check("ask JSON carries count/default/valid",
              payload.get("count") == 3 and payload.get("default") == "DE"
              and payload.get("valid") == ["DE", "SG", "TH"], str(payload))
    except Exception as e:  # noqa: BLE001
        check("ask JSON carries count/default/valid", False, str(e))
    check("valid answer -> region override", result == "SG", repr(result))
    result, _ = run_prompt("")
    check("blank answer -> keep default (None)", result is None, repr(result))
    result, out = run_prompt("xx")
    check("invalid answer -> None, keeps default",
          result is None and "unknown region code 'XX'" in out
          and "using default 'DE'" in out, repr(out[-120:]))

    print("\n== E1: country -> continent/subcontinent resolution ==")
    c2c = ebird_data.country_continent_map()
    c2s = ebird_data.country_subcontinent_map()
    check("DE -> EUROPE (continent)",
          c2c.get("DE") == "EUROPE", f"got {c2c.get('DE')}")
    check("DE -> EU-WEST (subcontinent)",
          c2s.get("DE") == "EU-WEST", f"got {c2s.get('DE')}")
    check("every mapped subcontinent has a continent",
          all(ebird_data.subcontinent_continent_map().get(s)
              for s in set(c2s.values())), str(set(c2s.values())))
    code, label = ebird_data._region_level_for("DE", "SUBCONTINENT", countries)
    check("region level DE subcontinent resolves to EU-WEST",
          code == "EU-WEST" and label == ebird_data.SUB_NAMES["EU-WEST"],
          f"{code} {label}")
    code, label = ebird_data._region_level_for("DE", "CONTINENT", countries)
    check("region level DE continent resolves to EUROPE",
          code == "EUROPE", f"{code} {label}")
    try:
        ebird_data._region_level_for("XX", "CONTINENT", countries)
        check("unknown country raises ValueError", False, "no exception")
    except ValueError:
        check("unknown country raises ValueError", True)

    print("\n== E2: resolve_spec token forms ==")
    # 1 value
    kind, code, label = ebird_data.resolve_spec(["SG"], countries)
    check("bare code SG -> country",
          kind == "country" and code == "SG" and label == "Singapore",
          f"{kind} {code} {label}")
    kind, code, label = ebird_data.resolve_spec(["SEA"], countries)
    check("pool code SEA -> region",
          kind == "region" and code == "SEA", f"{kind} {code}")
    kind, code, label = ebird_data.resolve_spec(["AS-SOUTHEAST"], countries)
    check("subcontinent alias AS-SOUTHEAST -> SEA pool",
          kind == "region" and code == "SEA", f"{kind} {code}")
    kind, code, label = ebird_data.resolve_spec(["TAXONOMY"], countries)
    check("TAXONOMY -> taxonomy",
          kind == "taxonomy" and code == "", f"{kind} {code}")
    kind, code, label = ebird_data.resolve_spec(["COUNTRY"], countries)
    check("bare COUNTRY -> default region DE",
          kind == "country" and code == ebird_data.DEFAULT_REGION
          and label == ebird_data.COUNTRIES[code]["name"], f"{kind} {code}")
    kind, code, label = ebird_data.resolve_spec(["REGION"], countries)
    check("bare REGION -> default country's subcontinent pool",
          kind == "region" and code == "EU-WEST", f"{kind} {code}")
    # 2 values
    kind, code, label = ebird_data.resolve_spec(["country", "DE"], countries)
    check("country DE", kind == "country" and code == "DE"
          and label == ebird_data.COUNTRIES["DE"]["name"])
    kind, code, label = ebird_data.resolve_spec(["region", "continent"], countries)
    check("region continent (default country's continent)",
          kind == "region" and code == "EUROPE", f"{kind} {code}")
    kind, code, label = ebird_data.resolve_spec(["region", "SEA"], countries)
    check("region SEA", kind == "region" and code == "SEA")
    # 3 values
    kind, code, label = ebird_data.resolve_spec(["region", "subcontinent", "US"], countries)
    check("region subcontinent US -> its subcontinent pool",
          kind == "region" and code == c2s.get("US"), f"{kind} {code}")
    kind, code, label = ebird_data.resolve_spec(["region", "continent", "SG"], countries)
    check("region continent SG -> its continent pool",
          kind == "region" and code == c2c.get("SG"), f"{kind} {code}")
    # errors
    for bad in (["ZZZZ"], ["frobnicate", "SG"], ["region", "nonsense"],
                ["country", "DE", "extra"]):
        try:
            ebird_data.resolve_spec(bad, countries)
            check(f"resolve_spec({bad}) raises", False, "no exception")
        except ValueError:
            check(f"resolve_spec({bad}) raises", True)

    print("\n== E3: sampling-date math ==")
    # formula: d = round((i+1)*(last+1)/(n+1)), clamped to the month's last day
    days = ebird_data.sample_dates_for_month(2026, 11, 2)
    check("2 dates in November spread through the month",
          days == [(2026, 11, 10), (2026, 11, 21)], f"{days}")
    feb = ebird_data.sample_dates_for_month(2026, 2, 2)
    check("February 2026 respects 28 days", feb[-1][2] <= 28, f"{feb}")
    leap = ebird_data.sample_dates_for_month(2024, 2, 2)
    check("February 2024 (leap) respects 29 days", leap[-1][2] <= 29, f"{leap}")
    n = ebird_data.sample_dates_for_month(2026, 1, 1)
    check("single date in January", n == [(2026, 1, 16)], f"{n}")

    print("\n== E4: in-progress-year fallback (sampling_year_for_month) ==")
    # On 2026-11-20: Jan-Oct 2026 are complete -> use 2026; Nov-Dec not yet ->
    # fall back to 2025. Mirrors the documented example.
    today = date(2026, 11, 20)
    for m, want in [(1, 2026), (10, 2026), (11, 2025), (12, 2025)]:
        got = ebird_data.sampling_year_for_month(2026, m, today)
        check(f"month {m} on {today} samples {want}",
              got == want, f"got {got}")
    check("a fully-past year uses the target year everywhere",
          all(ebird_data.sampling_year_for_month(2025, m, date(2026, 1, 2)) == 2025
              for m in range(1, 13)))

    print("\n== E5: month mask + region-table header shape ==")
    check("_mask empty = 12 zeros",
          ebird_data._mask(set()) == "000000000000")
    check("_mask all = 12 ones",
          ebird_data._mask(set(range(1, 13))) == "111111111111")
    check("_mask sparse (Jan, Dec)",
          ebird_data._mask({1, 12}) == "100000000001")
    check("_mask ignores out-of-range",
          ebird_data._mask({0, 13, 5}) == "000010000000")
    # write_region_csv writes a parseable CSV with the data_date + mask headers.
    with tempfile.TemporaryDirectory(prefix="birdid-ebird-") as tmp:
        out = Path(tmp) / "DE.csv"
        ebird_data.write_region_csv(out, "DE", {"Coal Tit": {1, 12}},
                                    "Germany", 2026, 2, members=["DE"],
                                    data_date="2026-11-20")
        text = out.read_text()
        check("region CSV has the data_date header",
              "# data_date: 2026-11-20" in text, text.splitlines()[0] if text else "")
        check("region CSV has a species row with a 12-char mask",
              "DE,Coal Tit,seasonal,100000000001" in text,
              "\n".join(text.splitlines()[-3:]))
        check("region CSV has a resident status for 12-month species",
              "# month_mask: 12 chars" in text, "header missing month_mask")
        # load_countries caches per data_dir (idempotent second call).
        again = ebird_data.load_countries(_HERE_DATA)
        check("load_countries is cached per data_dir",
              again is countries)

    print("\n== E?: progress streaming (piped vs terminal) ==")
    # _sample_with_progress must emit one NEWLINE-terminated line per sample
    # when stdout is a pipe (the viewer's line-by-line reader would otherwise
    # hold \r-only progress invisible until the region finishes), and keep the
    # in-place \r counter on a real terminal.
    from io import StringIO
    from contextlib import redirect_stdout

    def fake_sample_months(region_code, key, year, sample_dates, progress, today=None):
        for done in range(1, 5):            # 4 samples, 0..100%
            progress(region_code, done, 4, date(year, 1, done))
        return {"s": 1}, date(year, 1, 1)

    orig_sample_months = ebird_data.sample_months
    ebird_data.sample_months = fake_sample_months
    try:
        piped = StringIO()                  # .isatty() -> False, like a viewer pipe
        with redirect_stdout(piped):
            ebird_data._sample_with_progress("DE", "k", 2026, 1)
        v = piped.getvalue()
        check("piped stdout: 4 newline-terminated lines (no \\r, no blank)",
              v.count("\n") == 4 and v.count("\r") == 0 and v.endswith("\n"),
              repr(v))
        check("piped stdout: progress lines show count + percent",
              "DE:   4/4 (100%)" in v and "DE:   1/4 ( 25%)" in v, repr(v))

        class TTYLike(StringIO):
            def isatty(self):
                return True
        term = TTYLike()
        with redirect_stdout(term):
            ebird_data._sample_with_progress("DE", "k", 2026, 1)
        tv = term.getvalue()
        check("tty stdout: in-place \\r counter (4 \\r, single trailing \\n)",
              tv.count("\r") == 4 and tv.count("\n") == 1, repr(tv))
    finally:
        ebird_data.sample_months = orig_sample_months

    # TUI.progress() (cache builds, embeddings, ...) must split the same way:
    # newline-terminated on a pipe, in-place \r on a terminal.
    tui = birdid.TUI(False)
    pbuf = StringIO()
    with redirect_stdout(pbuf):
        tui.progress("cache", 1, 4)
        tui.progress("cache", 4, 4)
    pv = pbuf.getvalue()
    check("TUI.progress piped: newline-terminated lines, no \\r",
          pv.count("\n") == 2 and "\r" not in pv, repr(pv))
    class TTYLike2(StringIO):
        def isatty(self):
            return True
    tv2 = TTYLike2()
    with redirect_stdout(tv2):
        tui.progress("cache", 1, 4)
        tui.progress("cache", 4, 4)
    check("TUI.progress tty: in-place \\r, newline only at completion",
          tv2.getvalue().count("\r") == 2 and tv2.getvalue().count("\n") == 1,
          repr(tv2.getvalue()))

    # The launcher must stream the pipeline unbuffered, or every print sits in
    # python's ~8 KB pipe buffer and the viewer sees nothing until a run ends.
    launcher = (_HERE / "birdid").read_text(encoding="utf-8")
    py_inv = launcher.find('"$PY" "$PIPELINE"')
    check("launcher exports PYTHONUNBUFFERED before running the pipeline",
          py_inv > 0 and "PYTHONUNBUFFERED" in launcher[:py_inv],
          "PYTHONUNBUFFERED not exported before the python invocation")

    print("\n== E6: continent-pool fallback for countries with no table ==")
    # A fresh install ships only the curated EUROPE + SEA seeds. A country with
    # no table of its own must fall back to its continent pool (DE -> EUROPE,
    # SG -> SEA) instead of being flagged no-data; a country with no pool
    # ancestor (e.g. BR) stays no-data. Once the country table IS downloaded,
    # the tighter tree chain (DE -> EU-WEST -> EUROPE) must be preserved.
    import shutil
    with tempfile.TemporaryDirectory(prefix="birdid-pool-") as tmp:
        d = Path(tmp)
        regs = d / "regions"; regs.mkdir()
        (d / "regions_generated").mkdir()
        for seed in ("EUROPE.csv", "SEA.csv"):
            shutil.copy(_HERE_DATA / "regions" / seed, regs / seed)
        fresh = birdid.SpeciesDB(regs, d / "regions_generated")
        fresh.load()
        check("fresh install loads only the curated pools",
              sorted(fresh.regions()) == ["EUROPE", "SEA"], str(fresh.regions()))
        check("DE falls back to the EUROPE pool",
              fresh.tier_codes("DE") == ["DE", "EUROPE"],
              str(fresh.tier_codes("DE")))
        check("SG falls back to the SEA pool",
              fresh.tier_codes("SG") == ["SG", "SEA"],
              str(fresh.tier_codes("SG")))
        check("BR (no pool ancestor) stays no-data",
              fresh.tier_codes("BR") == ["BR"], str(fresh.tier_codes("BR")))
        ladder = birdid._build_ladder(fresh, "DE", 5, 0, [], [])
        check("DE ladder is non-empty via the pool (not no-data)",
              sum(len(st) for _, st in ladder) > 0
              and [lbl for lbl, _ in ladder] == ["DE", "EUROPE"],
              str([(l, len(s)) for l, s in ladder]))
        ladder_br = birdid._build_ladder(fresh, "BR", 5, 0, [], [])
        check("BR ladder stays empty (still no-data)",
              sum(len(st) for _, st in ladder_br) == 0)

    # Full install: the downloaded tree (EU-WEST/DE.csv under EUROPE) keeps
    # the tighter chain; the pool chain must not displace existing ancestors.
    full = birdid.SpeciesDB(_HERE_DATA / "regions", _HERE_DATA / "regions_generated")
    full.load()
    check("full install keeps DE -> EU-WEST -> EUROPE",
          full.tier_codes("DE") == ["DE", "EU-WEST", "EUROPE"],
          str(full.tier_codes("DE")))
    check("full install keeps SG -> AS-SOUTHEAST -> AS",
          full.tier_codes("SG") == ["SG", "AS-SOUTHEAST", "AS"],
          str(full.tier_codes("SG")))
    # _wider_pool_chain: subcontinent, then continent (deduped).
    check("wider pool chain DE = subcontinent then continent",
          birdid._wider_pool_chain("DE") == ["EU-WEST", "EUROPE"],
          str(birdid._wider_pool_chain("DE")))

    print("\n== E7: installed_tables() excludes derived dir-union scaffolds ==")
    # 'installed tables' = what the panel shows and 'update all' refreshes.
    # Downloading DE writes only <CONT>/<SUB>/DE.csv; the EU-WEST / EUROPE
    # dirs are pure tree scaffolding and must NOT be reported as installed
    # (the old --status listed them, so 'update all' queued --update EU-WEST /
    # --update EUROPE and re-downloaded a whole subcontinent/continent).
    def write_table(path: Path, region: str, mask: str = "111111111111"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f"region,species,status,month_mask\n"
            f"{region},Test Sparrow,resident,{mask}\n", encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="birdid-inst-") as tmp:
        d = Path(tmp)
        regs = d / "regions"; regs.mkdir()
        gen = d / "regions_generated"; gen.mkdir()
        for seed in ("EUROPE.csv", "SEA.csv"):
            shutil.copy(_HERE_DATA / "regions" / seed, regs / seed)
        db = birdid.SpeciesDB(regs, gen); db.load()
        check("fresh install installed = curated seeds only",
              db.installed_tables() == ["EUROPE", "SEA"],
              str(db.installed_tables()))

        # download DE: one file, but the loader derives EU-WEST + EUROPE dirs
        write_table(gen / "EUROPE" / "EU-WEST" / "DE.csv", "DE")
        db2 = birdid.SpeciesDB(regs, gen); db2.load()
        check("DE.csv creates EU-WEST/EUROPE as queryable dir-unions",
              "EU-WEST" in db2.regions() and "EUROPE" in db2.regions(),
              str(db2.regions()))
        check("but installed_tables() = DE + curated seeds only (no scaffolds)",
              db2.installed_tables() == ["DE", "EUROPE", "SEA"],
              str(db2.installed_tables()))
        check("EU-WEST scaffold is NOT an installed table",
              "EU-WEST" not in db2.installed_tables())

        # a country split into subnational tables (CLI --subnational) still
        # counts as installed: <CONT>/<SUB>/<COUNTRY>/<SUB>.csv
        (gen / "EUROPE" / "EU-WEST" / "DE.csv").unlink()
        write_table(gen / "EUROPE" / "EU-WEST" / "DE" / "DE-BE.csv", "DE-BE")
        db3 = birdid.SpeciesDB(regs, gen); db3.load()
        check("subnational country dir counts as installed",
              "DE" in db3.installed_tables(), str(db3.installed_tables()))
        check("subnational country dir does not leak scaffolds",
              sorted(x for x in db3.installed_tables()
                     if x not in ("EUROPE", "SEA")) == ["DE", "DE-BE"],
              str(db3.installed_tables()))

        # an explicitly downloaded pool (pooled <SUB>.csv) IS installed
        write_table(gen / "EUROPE" / "EU-WEST" / "EU-WEST.csv", "EU-WEST")
        db4 = birdid.SpeciesDB(regs, gen); db4.load()
        check("explicit pooled subcontinent table counts as installed",
              "EU-WEST" in db4.installed_tables(),
              str(db4.installed_tables()))

        # AS collision: the Asia continent scaffold must NOT be reported as
        # installed even though 'AS' is also a country (American Samoa).
        write_table(gen / "AS" / "AS-SOUTHEAST" / "TH.csv", "TH")
        db5 = birdid.SpeciesDB(regs, gen); db5.load()
        inst5 = db5.installed_tables()
        check("Asia continent scaffold AS is NOT installed",
              "AS" not in inst5, str(inst5))
        check("Asia subcontinent scaffold AS-SOUTHEAST is NOT installed",
              "AS-SOUTHEAST" not in inst5, str(inst5))
        check("the TH country table IS installed",
              "TH" in inst5, str(inst5))

    print("\n== E8: --update passes the freshness target to country downloads ==")
    # Regression: --update re-sampled EVERY country on every call because
    # _run_download never supplied target_date to _download_country, so the
    # skip-if-current branch in _sample_or_skip never ran ("update all"
    # re-downloaded what it had just updated 30 minutes earlier). The target
    # must be computed and handed to country downloads (pools compute their
    # own internally; countries receive it from _run_download).
    calls = {}

    def _capture_country(generated_dir, code, label, year, sample_dates, key,
                         subnational, today=None, update=False, target_date=""):
        calls["args"] = dict(code=code, update=update, target_date=target_date)

    old_country = ebird_data._download_country
    ebird_data._download_country = _capture_country
    try:
        ebird_data._run_download(_HERE_DATA, ["DE"], None, 2, "KEY", False,
                                 update=True)
        got = calls.get("args") or {}
        check("--update country resolves to the country path",
              got.get("code") == "DE", str(got))
        check("--update country gets a non-empty freshness target",
              bool(got.get("target_date")),
              f"target_date={got.get('target_date')!r} (was '' -> always refreshed)")
        calls.clear()
        ebird_data._run_download(_HERE_DATA, ["DE"], None, 2, "KEY", False,
                                 update=False)
        got = calls.get("args") or {}
        check("--download (non-update) sends no target -> full sampling",
              got.get("target_date") == "",
              f"target_date={got.get('target_date')!r}")
    finally:
        ebird_data._download_country = old_country

    print("\n== E9: hotspots ride along with the country bird-data download ==")
    # The day report's offline geocoder reads <data_dir>/hotspots/*.json; a
    # country's bird-data download must also fetch its hotspot reference so the
    # place store exists wherever bird data does (previously only the separate
    # --download-hotspots flag did this, so e.g. TH had no TH.json).
    tmp = Path(tempfile.mkdtemp(prefix="birdid-hs-"))
    fake = [
        {"locId": "L1", "locName": "Kaeng Krachan National Park",
         "countryCode": "TH", "subnational1Code": "TH-", "lat": 12.80,
         "lng": 99.44, "numSpeciesAllTime": 999},   # extra fields dropped
        {"locId": "L2", "locName": "Unnamed", "countryCode": "TH",
         "subnational1Code": "TH-", "lat": None, "lng": 99.5},  # no GPS -> dropped
    ]
    calls = {"n": 0}

    def _fake_get(url, headers=None, retries=3):
        calls["n"] += 1
        return fake

    old_get = ebird_data.http_get_json
    ebird_data.http_get_json = _fake_get
    try:
        ebird_data.download_hotspots(tmp, ["TH"], key="KEY")
        p = tmp / "hotspots" / "TH.json"
        check("download_hotspots writes <data>/hotspots/TH.json",
              p.is_file(), str(p))
        rows = json.loads(p.read_text())
        check("hotspot records keep only the geocoder fields (no-GPS dropped)",
              rows == [{"locId": "L1", "locName": "Kaeng Krachan National Park",
                        "countryCode": "TH", "subnational1Code": "TH-",
                        "lat": 12.80, "lng": 99.44}],
              str(rows))
        n_before = calls["n"]
        ebird_data.download_hotspots(tmp, ["TH"], key="KEY", skip_existing=True)
        check("skip_existing leaves an existing hotspot file alone",
              calls["n"] == n_before and p.is_file(),
              f"http calls {calls['n']} (was {n_before})")
    finally:
        ebird_data.http_get_json = old_get

    # _run_download's country path fetches the country's hotspots (skipping an
    # existing file); pool downloads are left alone (no API burn).
    hs_calls = {}

    def _capture_hs(data_dir, codes, key=None, skip_existing=False):
        hs_calls["args"] = dict(codes=codes, key=key, skip_existing=skip_existing)

    old_country = ebird_data._download_country
    old_pool = ebird_data._download_pool
    old_hs = ebird_data.download_hotspots
    ebird_data._download_country = lambda *a, **k: None
    ebird_data._download_pool = lambda *a, **k: None
    ebird_data.download_hotspots = _capture_hs
    try:
        ebird_data._run_download(_HERE_DATA, ["TH"], None, 2, "KEY", False,
                                 update=False)
        got = hs_calls.get("args") or {}
        check("--download country TH also fetches TH hotspots",
              got.get("codes") == ["TH"] and got.get("skip_existing") is True,
              str(got))
        hs_calls.clear()
        ebird_data._run_download(_HERE_DATA, ["DE"], None, 2, "KEY", False,
                                 update=True)
        got2 = hs_calls.get("args") or {}
        check("--update country DE also ensures DE hotspots",
              got2.get("codes") == ["DE"] and got2.get("skip_existing") is True,
              str(got2))
        hs_calls.clear()
        ebird_data._run_download(_HERE_DATA, ["region"], None, 2, "KEY", False,
                                 update=False)
        check("pool downloads do not expand into per-country hotspots",
              "args" not in hs_calls, str(hs_calls.get("args")))
    finally:
        ebird_data._download_country = old_country
        ebird_data._download_pool = old_pool
        ebird_data.download_hotspots = old_hs

    print("\n== F0: GPS track file fallback (.gpx / .LOG / .TES) ==")

    def _pack_tes_dt(t):
        return (((t.year - 2000) << 26) | (t.month << 22) | (t.day << 17)
                | (t.hour << 12) | (t.minute << 6) | t.second)

    def _mk_tes(path, points):              # points = [(datetime, lat, lon)]
        data = b""
        for i, (t, la, lo) in enumerate(points):
            flags = 0x03 if i == 0 else 0x00   # first record = segment-start
            data += struct.pack("<HIiih", flags, _pack_tes_dt(t),
                                int(round(la * 1e7)), int(round(lo * 1e7)), 15)
        path.write_bytes(data)

    def _mk_cap(folder, base):
        c = birdid.Capture(base, folder)
        f = folder / (base + ".jpg")
        c.files = [f]
        return c, f

    base_day = datetime(2026, 5, 1)
    tpts = [(base_day + timedelta(hours=10, seconds=i * 5),
             1.3 + i * 1e-6, 103.81 + i * 1e-6)
            for i in range(100)]           # 10:00:00 .. 10:08:15, ~5s apart

    # --- TES decode: the full date is bit-packed into each record ---
    f0 = Path(tempfile.mkdtemp(prefix="birdid_f0_"))
    _mk_tes(f0 / "05_48_04.TES", tpts)
    raw = birdid.parse_tes_track(f0 / "05_48_04.TES")
    check("parse_tes_track decodes the bit-packed date from the file",
          raw is not None and len(raw) == 100
          and raw[0][0] == datetime(2026, 5, 1, 10, 0, 0)
          and raw[-1][0] == datetime(2026, 5, 1, 10, 8, 15)
          and abs(raw[0][1] - 1.3) < 1e-9 and abs(raw[0][2] - 103.81) < 1e-9,
          f"{raw and (len(raw), raw[0][0] if raw else None)}")
    check("first record (segment-start flag) is a real point, not skipped",
          raw is not None and len(raw) == 100
          and raw[0][0] == datetime(2026, 5, 1, 10, 0, 0))

    # --- TES: dated by the file -> used as GPS source in its folder ---
    caps, meta = [], {}
    for i in range(3):
        c, ph = _mk_cap(f0, f"IMG_{i:04d}")
        caps.append(c)
        meta[str(ph.resolve())] = {"lat": None, "lon": None,
                                   "datetime": base_day + timedelta(hours=10,
                                                                   minutes=i * 10)}
    reg, notes = birdid.build_tracker_registry(caps, meta)
    info = reg.get(str(f0.resolve()))
    check("TES used when its file date matches the photos",
          info is not None and info.kind == "tes", f"{notes}")
    lat, lon, src, alt = birdid.resolve_location(
        caps[0].primary(), meta[str(caps[0].primary().resolve())], {}, reg)
    check("resolve_location returns tracker source + coords",
          src == "tracker" and abs(lat - 1.3) < 1e-4 and abs(lon - 103.81) < 1e-4,
          f"{src} {lat} {lon}")
    _, _, src2, _ = birdid.resolve_location(
        caps[2].primary(), meta[str(caps[2].primary().resolve())], {}, reg)
    check("photo outside the track window stays GPS-less",
          src2 == "none", src2)
    # priority order: embedded > tracker > nearby > folder-mean (real
    # per-photo positions beat the folder average)
    m = {"lat": 1.25, "lon": 103.9, "datetime": base_day + timedelta(hours=10)}
    lat, lon, src, alt = birdid.resolve_location(caps[0].primary(), m, {}, reg)
    check("embedded GPS still wins over the tracker",
          src == "embedded" and lat == 1.25 and lon == 103.9)
    lat, lon, src, alt = birdid.resolve_location(
        caps[0].primary(), meta[str(caps[0].primary().resolve())],
        {f0.resolve(): (1.5, 103.5)}, reg)
    check("tracker now beats folder-mean (per-photo beats the average)",
          src == "tracker" and abs(lat - 1.3) < 1e-4
          and abs(lon - 103.81) < 1e-4, f"{src} {lat} {lon}")

    # --- TES: the date comes from the file, so a tracker from a different
    #         day is NOT re-dated to match the photos (no inference) ---
    f1 = Path(tempfile.mkdtemp(prefix="birdid_f0_"))
    _mk_tes(f1 / "05_48_04.TES",
            [(datetime(2026, 5, 1, 9, 0, 0) + timedelta(seconds=i * 5),
              1.3 + i * 1e-6, 103.81 + i * 1e-6) for i in range(100)])
    caps1, meta1 = [], {}
    for i in range(2):                     # photos the NEXT day, same clock times
        c, ph = _mk_cap(f1, f"IMG_{i:04d}")
        caps1.append(c)
        meta1[str(ph.resolve())] = {"lat": None, "lon": None,
                                    "datetime": datetime(2026, 5, 2, 9, 0, 0)
                                    + timedelta(seconds=i * 5)}
    reg1, notes1 = birdid.build_tracker_registry(caps1, meta1)
    check("TES dated differently from the photos is not used (no inference)",
          reg1.get(str(f1.resolve())) is None
          and any("not used" in n for n in notes1), f"{notes1}")

    # --- LOG (Canon GP-E2 NMEA): full dates + UTC->local offset ---
    f2 = Path(tempfile.mkdtemp(prefix="birdid_f0_"))
    log_lines = ["@CanonGPS/ver1.0/wgs-84/Canon EOS 5D Mark IV/0078\r\n"]
    for i in range(10):                    # 07:24:49 UTC .. +30s steps, 2019-09-29
        t = 7 * 3600 + 24 * 60 + 49 + i * 30
        hh, mm, ss = t // 3600, (t % 3600) // 60, t % 60
        log_lines.append(
            f"$GPRMC,{hh:02d}{mm:02d}{ss:02d}.000,A,4736.8319,N,1209.3906,E,"
            f",,290919,,,A*66\r\n")
    (f2 / "19092900.LOG").write_text("".join(log_lines), encoding="utf-8")
    log_pts = birdid.parse_log_track(f2 / "19092900.LOG")
    check("parse_log_track reads $GPRMC date + time + position",
          log_pts is not None and len(log_pts) == 10
          and log_pts[0][0] == datetime(2019, 9, 29, 7, 24, 49)
          and abs(log_pts[0][1] - 47.613865) < 1e-5
          and abs(log_pts[0][2] - 12.156510) < 1e-5,
          f"{log_pts and log_pts[0]}")
    caps2, meta2 = [], {}
    for i in range(3):                     # camera clock = tracker + 2h (local)
        c, ph = _mk_cap(f2, f"IMG_{i:04d}")
        caps2.append(c)
        meta2[str(ph.resolve())] = {"lat": None, "lon": None,
                                    "datetime": datetime(2019, 9, 29, 9, 25, 0)
                                    + timedelta(minutes=i * 30)}
    reg2, notes2 = birdid.build_tracker_registry(caps2, meta2)
    info2 = reg2.get(str(f2.resolve()))
    check("LOG tracker found and auto-aligned to the camera clock",
          info2 is not None and info2.kind == "log"
          and -7800 < info2.offset < -6000, f"{notes2} offset={getattr(info2, 'offset', None)}")
    lat, lon, src, alt = birdid.resolve_location(
        caps2[0].primary(), meta2[str(caps2[0].primary().resolve())], {}, reg2)
    check("LOG geotags a local-time photo via the UTC offset",
          src == "tracker" and abs(lat - 47.6139) < 1e-3
          and abs(lon - 12.1565) < 1e-3, f"{src} {lat} {lon}")

    # --- GPX parse + precedence over .TES in the same folder ---
    f3 = Path(tempfile.mkdtemp(prefix="birdid_f0_"))
    gpx = f3 / "track.gpx"
    gpx.write_text(
        '<?xml version="1.0"?>'
        '<gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1">'
        '<trk><trkseg>'
        '<trkpt lat="1.30" lon="103.81">'
        '<time>2026-05-01T10:00:00Z</time></trkpt>'
        '<trkpt lat="1.31" lon="103.82">'
        '<time>2026-05-01T10:05:00Z</time></trkpt>'
        '</trkseg></trk></gpx>')
    gpx_pts = birdid.parse_gpx_track(gpx)
    check("parse_gpx_track reads trkpt time + position",
          gpx_pts is not None and len(gpx_pts) == 2
          and gpx_pts[0][0] == datetime(2026, 5, 1, 10, 0), f"{gpx_pts}")
    _mk_tes(f3 / "05_48_04.TES", tpts)     # both formats in one folder
    caps3, meta3 = [], {}
    for i in range(2):
        c, ph = _mk_cap(f3, f"IMG_{i:04d}")
        caps3.append(c)
        meta3[str(ph.resolve())] = {"lat": None, "lon": None,
                                    "datetime": base_day + timedelta(hours=10,
                                                                   minutes=i * 5)}
    reg3, _ = birdid.build_tracker_registry(caps3, meta3)
    check(".gpx is preferred over .TES in the same folder",
          reg3[str(f3.resolve())].kind == "gpx",
          reg3[str(f3.resolve())].kind)

    # --- track-builder integration: --tracks-dir + time-span assignment ---
    def _mk_gpx(path, points, name="trk"):
        """points = [(datetime, lat, lon)] -> a tiny one-segment GPX file."""
        trkpts = "".join(
            f'<trkpt lat="{la}" lon="{lo}"><time>{t.isoformat()}Z</time></trkpt>'
            for t, la, lo in points)
        path.write_text(
            '<?xml version="1.0"?>'
            '<gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1">'
            f'<trk><name>{name}</name><trkseg>{trkpts}</trkseg></trk></gpx>',
            encoding="utf-8")

    # A) a dedicated --tracks-dir serves photo folders that have no track of
    #    their own (the day's tracks live outside the photo tree).
    pdirA = Path(tempfile.mkdtemp(prefix="birdid_ta_"))
    tdirA = Path(tempfile.mkdtemp(prefix="birdid_tdir_"))
    _mk_gpx(tdirA / "day.gpx",
            [(base_day + timedelta(hours=9, minutes=50) + timedelta(minutes=i * 2),
              1.4, 103.9) for i in range(6)], name="day")   # 09:50..10:00
    capsA, metaA = [], {}
    for i in range(3):
        c, ph = _mk_cap(pdirA, f"IMG_{i:04d}")
        capsA.append(c)
        metaA[str(ph.resolve())] = {"lat": None, "lon": None,
                                    "datetime": base_day + timedelta(hours=10,
                                                                    minutes=i * 5)}
    regA, notesA = birdid.build_tracker_registry(capsA, metaA, tracks_dir=tdirA)
    infoA = regA.get(str(pdirA.resolve()))
    check("--tracks-dir serves a GPS-less photo folder (no local track)",
          infoA is not None and infoA.kind == "gpx"
          and infoA.path.name == "day.gpx", f"{notesA}")
    lat, lon, src, _ = birdid.resolve_location(
        capsA[0].primary(), metaA[str(capsA[0].primary().resolve())], {}, regA)
    check("tracks-dir track geotags the photo",
          src == "tracker" and abs(lat - 1.4) < 1e-4 and abs(lon - 103.9) < 1e-4,
          f"{src} {lat} {lon}")

    # B) time-span matching: two tracks in --tracks-dir, two subfolders shot on
    #    different days -> each folder gets the track whose window matches it.
    rootB = Path(tempfile.mkdtemp(prefix="birdid_tb_"))
    fa = rootB / "shoot-morning"
    fb = rootB / "shoot-afternoon"
    fa.mkdir()
    fb.mkdir()
    tdirB = rootB / "gps"                      # --tracks-dir, outside the tree
    tdirB.mkdir()
    day2 = base_day + timedelta(days=1)
    _mk_gpx(tdirB / "0501.gpx",
            [(base_day + timedelta(hours=9, minutes=50) + timedelta(minutes=i),
              1.30, 103.80) for i in range(61)], name="0501")   # day 1 09:50..10:50
    _mk_gpx(tdirB / "0502.gpx",
            [(day2 + timedelta(hours=9, minutes=50) + timedelta(minutes=i),
              2.30, 104.80) for i in range(61)], name="0502")   # day 2 09:50..10:50
    capsB, metaB = [], {}
    for folder, day, coord in ((fa, base_day, (1.30, 103.80)),
                               (fb, day2, (2.30, 104.80))):
        for i in range(3):
            c, ph = _mk_cap(folder, f"IMG_{i:04d}")
            capsB.append(c)
            metaB[str(ph.resolve())] = {"lat": None, "lon": None,
                                        "datetime": day + timedelta(hours=10,
                                                                    minutes=i * 10)}
    regB, notesB = birdid.build_tracker_registry(capsB, metaB, tracks_dir=tdirB)
    infoB1 = regB.get(str(fa.resolve()))
    infoB2 = regB.get(str(fb.resolve()))
    check("time-span: morning folder gets the day-1 track",
          infoB1 is not None and infoB1.path.name == "0501.gpx", f"{notesB}")
    check("time-span: afternoon folder gets the day-2 track",
          infoB2 is not None and infoB2.path.name == "0502.gpx", f"{notesB}")

    # C) a folder's own STALE track (no time overlap) loses to the scan-root
    #    track that actually matches the photos (time-span beats proximity).
    rootC = Path(tempfile.mkdtemp(prefix="birdid_tc_"))
    fchild = rootC / "shoot"
    fchild.mkdir()
    stale_day = base_day - timedelta(days=3)
    _mk_gpx(fchild / "stale.gpx",
            [(stale_day + timedelta(hours=9) + timedelta(minutes=i), 9.0, 9.0)
             for i in range(5)], name="stale")              # folder's own, wrong day
    _mk_gpx(rootC / "today.gpx",
            [(base_day + timedelta(hours=9, minutes=50) + timedelta(minutes=i * 2),
              1.4, 103.9) for i in range(6)], name="today")  # scan root, right day
    capsC, metaC = [], {}
    for i in range(3):
        c, ph = _mk_cap(fchild, f"IMG_{i:04d}")
        capsC.append(c)
        metaC[str(ph.resolve())] = {"lat": None, "lon": None,
                                    "datetime": base_day + timedelta(hours=10,
                                                                    minutes=i * 10)}
    regC, notesC = birdid.build_tracker_registry(capsC, metaC)
    infoC = regC.get(str(fchild.resolve()))
    check("a folder's stale track loses to the scan-root track that time-matches",
          infoC is not None and infoC.path.name == "today.gpx", f"{notesC}")
    lat, lon, src, _ = birdid.resolve_location(
        capsC[0].primary(), metaC[str(capsC[0].primary().resolve())], {}, regC)
    check("time-matched root track geotags the folder",
          src == "tracker" and abs(lat - 1.4) < 1e-4 and abs(lon - 103.9) < 1e-4,
          f"{src} {lat} {lon}")

    # --- source-priority merge: .gpx primary + .LOG/.TES hole-fill ---
    # track-builder's apply_merge ported into the registry: a folder with
    # several track files gets ONE merged line — the .gpx points are the
    # primary, and .LOG/.TES points only fill holes farther than
    # max(median .gpx cadence * 5, 2) seconds from any primary point.
    import statistics as _st
    md = datetime(2026, 5, 1)
    g1 = (md + timedelta(seconds=0), 1.30, 103.81, None)
    g2 = (md + timedelta(seconds=30), 1.31, 103.82, None)
    l_close = (md + timedelta(seconds=45), 1.305, 103.815, 12.0)  # 15s from g2
    l_gap = (md + timedelta(seconds=300), 1.40, 103.90, 12.0)     # 270s from g2
    merged, n_primary, n_fill, n_skip = birdid._merge_tracker_points(
        [("gpx", [g1, g2]), ("log", [l_close, l_gap])])
    check("merge: .gpx primary kept, near .log point skipped, hole filled",
          n_primary == 2 and n_fill == 1 and n_skip == 1
          and [p[0] for p in merged]
          == [md, md + timedelta(seconds=30), md + timedelta(seconds=300)]
          and merged[-1][3] == 12.0,   # altitude carried from the .log filler
          f"{n_primary}/{n_fill}/{n_skip} -> {[p[0] for p in merged]}")
    only_log = birdid._merge_tracker_points([("log", [l_gap])])
    check("merge: no .gpx primary -> every .log point kept (deduped)",
          len(only_log[0]) == 1 and only_log[0][0][0] == l_gap[0],
          f"{len(only_log[0])}")

    def _rmc(t, lat, lon):
        nla = f"{int(lat):02d}{(lat - int(lat)) * 60:07.4f}"
        nlo = f"{int(lon):03d}{(lon - int(lon)) * 60:07.4f}"
        return (f"$GPRMC,{t:%H%M%S}.000,A,{nla},N,{nlo},E,0.0,0.0,"
                f"{t.day:02d}{t.month:02d}{t.year % 100:02d},,,A*00\r\n")
    pm = Path(tempfile.mkdtemp(prefix="birdid_merge_"))
    day10 = datetime(2026, 5, 1, 10, 0, 0)     # everything on one clock
    (pm / "track.gpx").write_text(
        '<?xml version="1.0"?><gpx version="1.1" '
        'xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>'
        f'<trkpt lat="1.30" lon="103.81"><time>2026-05-01T10:00:00Z</time></trkpt>'
        f'<trkpt lat="1.31" lon="103.82"><time>2026-05-01T10:00:30Z</time></trkpt>'
        '</trkseg></trk></gpx>', encoding="utf-8")
    (pm / "gap.LOG").write_text(
        "".join([_rmc(day10 + timedelta(seconds=45), 1.305, 103.815),
                 _rmc(day10 + timedelta(seconds=300), 1.40, 103.90)]),
        encoding="utf-8")
    capsM, metaM = [], {}
    for i, dt_off in enumerate((5, 40, 300)):     # 10:00:05, 10:00:40, 10:05:00
        c, ph = _mk_cap(pm, f"IMG_{i:04d}")
        capsM.append(c)
        metaM[str(ph.resolve())] = {"lat": None, "lon": None,
                                    "datetime": day10 + timedelta(seconds=dt_off)}
    regM, notesM = birdid.build_tracker_registry(capsM, metaM)
    infoM = regM.get(str(pm.resolve()))
    check("merge: registry uses the .gpx + .LOG merged line",
          infoM is not None and infoM.kind == "merged"
          and len(infoM.points) == 3 and infoM.path.name == "track.gpx"
          and "gap.LOG" in infoM.sources, f"{notesM}")
    check("merge: a GPS-less photo in the .log-filled hole geotags",
          birdid.resolve_location(capsM[2].primary(),
                                  metaM[str(capsM[2].primary().resolve())],
                                  {}, regM)[2] == "tracker"
          and abs(birdid.resolve_location(
              capsM[2].primary(), metaM[str(capsM[2].primary().resolve())],
              {}, regM)[0] - 1.40) < 1e-4, f"{notesM}")

    # --- per-folder GPX output (track-builder parity) ---
    import xml.etree.ElementTree as ET
    NS = "{http://www.topografix.com/GPX/1/1}"
    # D) a folder with embedded-GPS photos + a matching track emits
    #    <folder>/<folder>.gpx track-builder-style: the movement line is the
    #    track clipped to the GPS-photo window (UTC), and the waypoints are the
    #    embedded-GPS photos burst-deduped, each at its GPSDateTime (no camera
    #    clock shift).
    pdirD = Path(tempfile.mkdtemp(prefix="birdid_td_"))
    _mk_gpx(pdirD / "day.gpx",
            [(base_day + timedelta(hours=9, minutes=50) + timedelta(minutes=i * 2),
              1.40 + i * 1e-5, 103.90 + i * 1e-5) for i in range(6)], name="day")
    # GPS photo times (UTC): 09:50:00, 09:50:10 (burst -> collapse to one),
    # then 09:52, 09:54, 09:56 - five shots, four surviving waypoints.
    shot_times = [base_day + timedelta(hours=9, minutes=50, seconds=s)
                  for s in (0, 10)]
    shot_times += [base_day + timedelta(hours=9, minutes=m) for m in (52, 54, 56)]
    capsD, metaD = [], {}
    for i, t in enumerate(shot_times):
        c, ph = _mk_cap(pdirD, f"IMG_{i:04d}")
        capsD.append(c)
        metaD[str(ph.resolve())] = {"lat": 1.40 + i * 1e-5,
                                    "lon": 103.90 + i * 1e-5,
                                    "alt": 12.5 + i,
                                    "datetime": t, "utc_dt": t, "utc_offset": None}
    regD, _ = birdid.build_tracker_registry(capsD, metaD)
    infoD = regD.get(str(pdirD.resolve()))
    check("gpx: registry assigned the folder a track", infoD is not None)
    colD = birdid._FolderTrackCollector(regD)
    for c in capsD:
        ph = c.primary()
        meta = metaD[str(ph.resolve())]
        lat, lon, src, alt = birdid.resolve_location(ph, meta, {}, regD)
        colD.add(ph, meta, lat, lon, src, alt)
    out_name = birdid._gpx_output_name(pdirD)
    gpx_path = pdirD / out_name
    linesD = colD.emit()
    check("gpx: emits <folder>/<folder>.gpx",
          gpx_path.is_file() and any("wrote" in ln for ln in linesD), f"{linesD}")
    rootD = ET.parse(gpx_path).getroot()
    trkpts = rootD.findall(f".//{NS}trkpt")
    wpts = rootD.findall(f".//{NS}wpt")
    check("gpx: line = track clipped to the GPS-photo window (4 pts)",
          len(trkpts) == 4, f"{len(trkpts)}")
    check("gpx: waypoints = burst-deduped embedded-GPS photos (5 -> 4)",
          len(wpts) == 4, f"{len(wpts)}")
    wpt_times = sorted(datetime.fromisoformat(p.findtext(f"{NS}time").rstrip("Z"))
                       for p in wpts)
    check("gpx: waypoint times = GPSDateTime (UTC), no clock shift",
          wpt_times[0] == base_day + timedelta(hours=9, minutes=50)
          and wpt_times[-1] == base_day + timedelta(hours=9, minutes=56),
          f"{wpt_times}")
    check("gpx: burst collapse keeps the earlier shot",
          wpts[0].findtext(f"{NS}name") == "IMG_0000",
          wpts[0].findtext(f"{NS}name"))

    # E) the emitted <dir>/<dir>.gpx is NOT picked up as an input candidate on
    #    the next run (self-named output skip, like track-builder) — otherwise
    #    the output would be read back and re-emitted forever.
    regE, notesE = birdid.build_tracker_registry(capsD, metaD)
    infoE = regE.get(str(pdirD.resolve()))
    check("gpx: emitted <dir>/<dir>.gpx is skipped as an input track",
          infoE is not None and infoE.path.name == "day.gpx",
          f"{infoE and infoE.path.name} | {notesE}")

    # F) the collector reports in dry-run without writing; with no tracker
    #    assigned there is nothing to emit.
    before_mtime = gpx_path.stat().st_mtime_ns
    linesD = colD.emit(dry_run=True)
    check("gpx: dry-run reports 'would write' without touching the file",
          any("would write" in ln for ln in linesD)
          and gpx_path.stat().st_mtime_ns == before_mtime, f"{linesD}")
    linesN = birdid._FolderTrackCollector({}).emit()
    check("gpx: no tracker assigned -> no GPX lines",
          linesN == [], f"{linesN}")

    # G) regression (1.8.3/1.8.4): a run with NOTHING pending still emits the
    #    per-folder GPX from --tracks-dir (the 0-pending gating fix), and the
    #    collector's pre-populate-then-re-add dedupe keeps the data unique. A
    #    folder with NO embedded GPS falls back to track-builder's whole-local-
    #    day window: no photo waypoints, full-day movement line.
    pdirG = Path(tempfile.mkdtemp(prefix="birdid_tg_"))
    tdirG = Path(tempfile.mkdtemp(prefix="birdid_tdirG_"))
    _mk_gpx(tdirG / "day.gpx",
            [(base_day + timedelta(hours=9, minutes=50) + timedelta(minutes=i * 2),
              1.4, 103.9) for i in range(6)], name="day")   # 09:50..10:00 UTC
    capsG, metaG = [], {}
    for i in range(3):
        c, ph = _mk_cap(pdirG, f"IMG_{i:04d}")
        capsG.append(c)
        metaG[str(ph.resolve())] = {"lat": None, "lon": None,
                                    "datetime": base_day + timedelta(hours=10,
                                                                    minutes=i * 5),
                                    "utc_offset": timedelta(hours=2)}
    regG, notesG = birdid.build_tracker_registry(capsG, metaG, tracks_dir=tdirG)
    infoG = regG.get(str(pdirG.resolve()))
    check("regression: tracks-dir serves a 0-pending GPS-less folder",
          infoG is not None and infoG.path.name == "day.gpx", f"{notesG}")
    colG = birdid._FolderTrackCollector(regG)
    # pre-population for EVERY capture (hoisted Phase 1.5)...
    for c in capsG:
        ph = c.primary()
        colG.add(ph, metaG[str(ph.resolve())], None, None, None, None)
    # ...then the identification loop re-adds them (pending subset) - dedupe.
    for c in capsG:
        ph = c.primary()
        colG.add(ph, metaG[str(ph.resolve())], None, None, None, None)
    linesG = colG.emit()
    outG = pdirG / birdid._gpx_output_name(pdirG)
    check("regression: 0-pending run writes the per-folder gpx",
          outG.is_file() and any("wrote" in ln for ln in linesG), f"{linesG}")
    rootG = ET.parse(outG).getroot()
    trkptsG = rootG.findall(f".//{NS}trkpt")
    wptsG = rootG.findall(f".//{NS}wpt")
    check("tracker-only: no GPS -> whole-local-day line, no waypoints",
          len(trkptsG) == 6 and len(wptsG) == 0,
          f"{len(trkptsG)} trkpt, {len(wptsG)} wpt")
    # The whole-local-day window uses the photos' local date (2026-05-01) and
    # their UTC offset (+02:00): local 2026-05-01 00:00..24:00 == UTC
    # 2026-04-30 22:00 .. 2026-05-01 22:00, which covers the 09:50..10:00 track.
    line_times = [datetime.fromisoformat(p.findtext(f"{NS}time").rstrip("Z"))
                  for p in trkptsG]
    check("tracker-only: line spans the whole local day window",
          min(line_times) >= datetime(2026, 4, 30, 22, 0)
          and max(line_times) <= datetime(2026, 5, 1, 22, 0),
          f"{min(line_times)}..{max(line_times)}")

    # --- bird-name locale cache (`--ebird-names`) ---
    # The pure builder: species-category rows -> {scientific: name}, written
    # under <data_dir>/names/<locale>.json. Subspecies/forms are dropped; the
    # scientific key is lowercased exactly like taxonomy.json's keys.
    ndir = Path(tempfile.mkdtemp(prefix="birdid_names_"))
    rows = [
        {"sciName": "Hirundo rustica", "comName": "Rauchschwalbe",
         "category": "species"},
        {"sciName": "Hirundo rustica gutturalis", "comName": "Ostasiatische Rauchschwalbe",
         "category": "subspecies"},
        {"sciName": "Acrocephalus", "comName": "Rohrsänger",
         "category": "genus"},
        {"sciName": "", "comName": "Kein Name", "category": "species"},
        {"sciName": "Turdus merula", "comName": "", "category": "species"},
    ]
    p = ebird_data._build_locale_names_file(ndir, "de", rows)
    check("locale names file path = <data_dir>/names/<locale>.json",
          p == ndir / "names" / "de.json", str(p))
    names = json.loads(p.read_text(encoding="utf-8"))
    check("locale names cache drops non-species categories",
          set(names) == {"hirundo rustica"}, f"{sorted(names)}")
    check("locale names cache lowercases the scientific key",
          "hirundo rustica" in names and "Hirundo rustica" not in names)
    check("locale names cache keeps the exact common name",
          names["hirundo rustica"] == "Rauchschwalbe")
    empty = [{"sciName": "X y", "comName": "ignored", "category": "subspecies"}]
    try:
        ebird_data._build_locale_names_file(ndir, "fr", empty)
        check("locale with no species names raises", False)
    except RuntimeError:
        check("locale with no species names raises", True)
    check("available locales is the static eBird list",
          ebird_data.list_locales()["de_CH"] == "German (Switzerland)"
          and "en_UK" in ebird_data.list_locales()
          and len(ebird_data.list_locales()) >= 118)

    print("\n============================================")
    if FAILURES:
        print(f"RESULT: {len(FAILURES)} FAILED: {', '.join(FAILURES)}")
        return 1
    print("RESULT: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(run())
