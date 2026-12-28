# Bird Photo ID pipeline (offline)

`birdid.py` scans a folder of photos, resolves where/when each photo was taken
(embedded GPS → folder-average GPS → a GPS track file in the folder → `--region`;
EXIF date → folder name like
`260128-Botanic_Garden`), builds a species candidate list from the offline eBird
tables (optionally boosted by an eBird checklist export in the photo folder),
and classifies each bird with **BioCLIP 2** (pybioclip, CPU). It writes
XMP sidecars that work with any photo-management program, plus a resumable
manifest. **Originals are never
modified** - only one `<base>.xmp` sidecar per capture, the manifest, and the
report are written. Every result records both the **common name** and the
**scientific name** (from the official eBird taxonomy).

## One-command launcher (recommended)

`birdid` is a shell wrapper (installed as `~/.local/bin/birdid`) that does
everything for you:

```bash
birdid /path/to/photos            # BioCLIP 2 on CPU, fully offline
birdid /path/to/photos --max 10   # extra birdid.py args pass straight through
birdid /path/to/photos --dry-run  # plan only, no model work
birdid /path/to/photos --month-grace 0   # strict month, no ±1-month grace
birdid /path/to/photos --analyze-all  # also analyse non-bird subjects (no pre-filter)
birdid /path/to/photos --force    # re-ID every capture in place (keeps sidecars)
birdid /path/to/photos --dc-fields  # also write dc:description + dc:subject keywords
                                    # (opt-in; default writes only the bird:* fields)
birdid /path/to/photos --burst    # combine a rapid series of shots of the same
                                  # bird into one stronger ID (opt-in; the
                                  # per-capture mode stays the default)
birdid --list-candidates          # inspect the region/month tables
birdid --doctor                   # launcher self-diagnostics (run this whenever a
                                  # run ends in a confusing bash syntax error)
birdid --version                  # show the pipeline version (release + git commit)
birdid --list                     # what's available to download
birdid --list downloadable        # every eBird country (offline reference)
birdid --api [<key>]              # store / show the eBird API key
birdid --download <code>          # write real eBird tables to regions_generated/ (needs --api)
birdid --download country SG --subnational  # SG/<SUB>.csv per subnational1 region
birdid --download region AS-SOUTHEAST      # all 11 country files into AS/AS-SOUTHEAST/
birdid --download taxonomy        # fetch the keyless eBird/Clements taxonomy
birdid --initialize               # one-time: taxonomy + BioCLIP 2 backends
birdid --cache build <region>     # precompute the species-embedding cache (no API key)
birdid --cache clean <region>     # remove that region's data from the cache
birdid --cache update             # sync the cache with the current eBird tables
```

- The only backend is **BioCLIP 2** (CPU, runs in the project venv) - no server
  is ever needed.
- **Fully offline by default**: for folder runs and for `--cache` (which only
  touches already-downloaded data) the launcher sets `HF_HUB_OFFLINE=1` /
  `TRANSFORMERS_OFFLINE=1`, so the pipeline never touches the network. Run
  `birdid --initialize` once (the management commands run online) to cache the
  BioCLIP 2 weights, the TreeOfLife-200M datafile, the Aves filter and the eBird
  taxonomy under `~/.cache/huggingface`.
- Env override: `BIRDID_PY` (python to use; defaults to the project venv).

## Data management

`birdid --download` / `--list` / `--api` / `--initialize` / `--cache` need **no photo
folder**; they manage the eBird data used as the classifier's prior.

- `--list [country|region]` prints the registry: every country and pool, whether
  each table exists locally and from which source (`curated` = committed no-key
  seed, `generated` = API-derived gitignored table), and the API-key status.
  `--list downloadable` shows every eBird country from the bundled ISO
  reference (offline, no key); with the API key,
  `--list downloadable subnational1 <CODE>` (or `subnational2`) lists a
  country's subregions - any listed code works with
  `--download country <CODE>`.
- `--api <key>` stores your eBird API key in
  `~/.config/birdid/ebird_api_key` (chmod 600); bare `--api` shows the status.
- `--download <code>` writes real-eBird tables to the **gitignored**
  `ebird/regions_generated/` **folder tree**. It always writes the **smallest
  division**: a country lands in
  `regions_generated/<CONTINENT>/<SUBCONTINENT>/<COUNTRY>.csv` (e.g.
  `AS/AS-SOUTHEAST/SG.csv`), a subcontinent fills its own folder with every
  member country, and a continent creates the subcontinent folders for every
  member country on demand. `--subnational` replaces a country table with a
  `COUNTRY/<SUB>.csv` per subnational1 region (opt-in - fetching subregions for
  every country would be thousands of API calls). A pooled `<REGION>.csv`
  union table is kept alongside each download. For each month it samples dates
  (`--sample-dates 2` by default, `--year 2025`) and unions the species
  actually reported that month. Generated tables are **API-derived and never
  committed** (eBird API data may not be redistributed); the pipeline prefers
  them over the curated seeds while present, and every directory in the tree
  also acts as a queryable union region (so `AS-SOUTHEAST`/`AS` work without a
  pooled file). No key = no generated table; only the curated seeds apply.
- `--download taxonomy` (and any no-key `--download`) fetches the **keyless**
  eBird/Clements taxonomy: it tries the Clements v2026 integrated checklist
  (Cornell) first, then the eBird API v2023 taxonomy (neither needs a key). If
  the machine is fully offline it prints the download link + the filename to
  save + where to put it, so a no-experience user can still complete the
  install manually.
- `--initialize` downloads the eBird taxonomy (no key) and the BioCLIP 2 +
  TreeOfLife backends once, so everything afterwards works offline.
- `--cache build [REGION...]` precomputes the species-embedding cache for the
  given region(s) - the union over all months of the region's candidate species
  **plus every wider pool** (subcontinent, then continent, each ±1-month
  grace-widened) and the coarse labels - so a later run over that region encodes
  nothing on the fly. With no region it covers **all loaded regions** (the
  common "build the whole cache before a trip" case). `--cache clean [REGION...]`
  **removes** the given region(s)' species from the cache and **keeps everything
  else** - for when you stop photographing a region (e.g. `--cache clean SG`
  frees Singapore's data, leaving the rest intact). With no region, `clean`
  instead drops the **stale** species no loaded table can use any more (e.g.
  after an eBird table refresh). `--cache update [REGION...]` **syncs** the
  cache with the current eBird tables: it drops stale species AND encodes the
  species the region(s) now need that aren't cached yet (incremental - only the
  delta) - the "is my cache still current?" command. `clean` needs **no model**
  and runs instantly; `build`/`update` load the shared BioCLIP 2 backbone and
  show a per-species progress bar. Region codes come from the eBird tables
  (`birdid --list`): countries (`DE`, `SG`), subcontinents (`EU-WEST`,
  `AS-SOUTHEAST`) or continents (`EUROPE`, `AS`). Coarse labels are never
  removed.

## Prerequisites (one time)

First-time setup on a fresh machine — full, distro-specific, beginner-friendly
instructions (Ubuntu / Fedora / Arch) are in the top-level `README.md`
(Installation). The short version:

```bash
python3 -m venv pipeline/.venv
pipeline/.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pipeline/.venv/bin/pip install pybioclip lxml requests
pipeline/birdid --initialize
```

Needs `exiftool` and python3 with `PIL`, `lxml`, `requests` (see the top-level
README for the per-distro package names, e.g. `perl-image-exiftool` on Arch,
`libimage-exiftool-perl` on Ubuntu/Debian, `perl-Image-ExifTool` on Fedora).

The pipeline also runs on **macOS** (`brew install exiftool`) and **Windows**
(WSL, Git Bash, or `python birdid.py ...` directly with `windows-curses` /
`--no-tui` for the TUI) — see the top-level README, "Running on macOS or
Windows".

## Usage (direct)

```bash
# Plan only (no model work, no sidecars):
python3 birdid.py /path/to/photos --dry-run

# Process everything (shows a live TUI; q = quit, resume-safe):
python3 birdid.py /path/to/photos

# Force a fresh identification of an already-tagged folder (sidecars are kept,
# only the bird-ID fields are overwritten - safe on a folder managed by your
# photo software):
python3 birdid.py /path/to/photos --force

# Plain output, first 10 photos:
python3 birdid.py /path/to/photos --max 10 --no-tui

# Force a region for photos without GPS, and see the per-region tables:
python3 birdid.py /path/to/photos --region DE
python3 birdid.py --list-candidates

# Pause-and-ask for a country when photos have no GPS (GUI protocol — the
# viewer shows a dialog; blank answer keeps the --region default):
python3 birdid.py /path/to/photos --region-prompt

# Ignore GPS track files (.gpx/.LOG/.TES) in the photo folders (auto-detect
# is on by default — this opts out):
python3 birdid.py /path/to/photos --no-tracker
```

Defaults are fine: data in the repo's `ebird/` folder, region `DE`.

## Folder structure

The pipeline scans the given folder **recursively**; files that belong to one
photo share a base name in the same folder (a RAW+JPG pair = one capture, one
sidecar). Date-prefixed folder names (`YYMMDD-Place`, `YYMM-Event`) are used to
guess dates for photos without EXIF. Per-folder reports, parent indexes,
sidecars and the manifest are all written *next to* the photos; originals are
never touched. See **Photo folder structure** in the top-level `README.md` for
the layout and a worked example.

## GPS tracker fallback (.gpx / .LOG / .TES)

A dedicated GPS tracker may sit in the photo folder. When a photo has no GPS
tag, birdid uses the tracker as the GPS source, matching the photo's capture
time to the nearest track point — so the region resolves from real coordinates
instead of the `--region` default (and the pause-and-ask prompt below never
fires for it):

- **Auto-detect**: birdid looks for a `.gpx`, `.LOG` or `.TES` file in the
  photo folder (and up to 3 ancestor levels, for a trip-root layout).
  `--no-tracker` disables this.
- **`--tracks-dir DIR`** (repeatable): a dedicated GPS-track folder outside the
  photo tree — every `.gpx`/`.LOG`/`.TES` in it is a candidate for the whole
  run, for when the day's tracks live in their own folder (e.g. `~/gps-tracks`).
- **Time-span matching**: each folder gets the track whose time span best
  matches its photo window (most overlap wins) — a folder's own stale track
  never blocks the correct day's track in the scan root or `--tracks-dir`.
  Ties break by proximity (nearer source) then format (`.gpx` > `.LOG` >
  `.TES`). The run log / dry-run shows the assignment per folder (track name,
  source, and time match).
- **Per-folder GPX output** (track-builder parity): every folder that got an
  assigned track also gets `<folder>/<folder>.gpx` — the track's points clipped
  to that folder's photo window (the "where you moved" line) plus a waypoint
  per geotagged photo, in the track's clock (usually UTC). Written by default
  alongside the sidecars; `--no-track-gpx` disables it. The emitted
  `<dir>/<dir>.gpx` is never read back as an input track on a later run.
- **Formats** — all three carry a full date+time in every point:
  - `.gpx` — standard GPX XML `<trkpt>` points with `<time>`.
  - `.LOG` — Canon GP-E2 NMEA `$GPRMC` sentences (UTC time + date + position).
  - `.TES` — Holux 16-byte binary records (`flags u16 | dt u32 | lat i32/1e7 |
    lon i32/1e7 | alt i16`), where `dt` is a bit-packed 32-bit timestamp
    (sec 6b, min 6b, hour 5b, day 5b, month 4b, year 6b + 2000) — so the
    recording date is stored in the file itself, no inference needed.
- **Clock alignment**: trackers usually log UTC while camera clocks are local,
  so a constant time offset is auto-aligned from the photos themselves
  (15-min steps over ±14 h, tie → 0, refined by the mean residual); a photo
  then matches the nearest track point within 10 min.
- **Source column**: a tracker-resolved photo records `gps: tracker` in the
  report/manifest — the viewer treats it like any other GPS source.

## Pause-and-ask region (`--region-prompt`)

When a run has photos with **no** GPS and no `--region` was given, birdid by
default silently uses the `--region` default (`DE`). `--region-prompt`
switches this to a machine-readable GUI protocol: birdid prints a
`birdid-ask-region:` JSON question on stdout (count of GPS-less photos, the
default code, the valid codes) and waits for one answer line on stdin. The
birdid viewer shows this as a pause-and-ask dialog; a blank answer keeps the
default.

## Behaviour (per the project plan)

- **Scan → manifest → worklist → process**: the manifest
  (`<folder>/birdid_manifest.json`) is updated after every capture, so a rerun
  skips anything already tagged and never redoes model work.
- **Idempotency**: a capture is *done* iff its single sidecar
  (`<base>.xmp`) has `bird:species` with >=1 entry; *error* iff
  `bird:status=error`.
- **ONE sidecar per capture**: a RAW+JPEG pair (same base name) is processed
  once (on the viewable file) and produces a single `<base>.xmp` - never
  `<base>.jpg.xmp` / `<base>.cr2.xmp`.
- **RAW-only files**: the embedded JPEG preview is extracted with exiftool for
  the model (temporary, never written over the RAW).
- **Location fallbacks**: embedded GPS -> mean GPS of the surrounding folder
  (a day's photos are usually one area) -> a GPS track file (.gpx / .LOG /
  .TES) found in the photo folders -> `--region`. The fallback source is
  recorded in the report (`gps` column: embedded / folder-mean / tracker /
  none).
- **Date fallbacks**: EXIF date -> folder names `YYMMDD-Location` /
  `YYMM-Event` (`date_source` column: exif / folder / today).
- **Optional eBird checklist**: a `*_observations.csv` export in a photo folder
  adds that day's observed species to the candidate list (highest priority).
  Use `--no-checklist` to ignore. Works fully offline - it is just a CSV.
- **Centralized checklist exports** (feature 2): drop your exported eBird
  checklists (one file per checklist, e.g. `S123456789_observations.csv`) into
  the central folder (`~/.config/birdid/checklists/`, or `--checklists-dir` /
  `$BIRDID_CHECKLISTS_DIR`; created by `--initialize`). Each row's
  `Observation Date` (e.g. `Jan 28, 2026`) keys the species by (year, month),
  so a capture whose folder name resolves to that month gets those species
  added to its candidate list - a helper when the export may miss some birds or
  include birds that weren't photographed. A persistent `index.json` (mtime +
  size per file) means reruns only re-read new/changed checklist files. Species
  from the central checklists that are **not** in the GPS region's table are
  flagged in the console and recorded in the report (`central_added` /
  `central_outside` columns) - a signal that the region prior may be too narrow
  and should be expanded (or a wider pool downloaded). `--no-checklist` disables
  both local and central checklists.
- **Staged candidate ladder**: birds don't respect borders (or calendars). The
  base region is **always** scored with the month window already widened by
  `--month-grace` (strict month ∪ ±grace): a species photographed at a season
  boundary - e.g. an Asian Openbill in early January, whose `month_mask`
  starts in February - only appears once the window is widened, so stopping on
  a strict-only softmax can mis-ID a confident-looking wrong species. The
  `--expand-threshold` (default 0.35) therefore gates only widening to the
  **wider region pools** (each likewise grace-widened), **repeating until
  certain** - for a `SG` photo that is `SG ±1mo` → `AS-SOUTHEAST ±1mo` →
  `AS ±1mo` (for `DE`, which has no country seed: `EUROPE ±1mo` directly). The
  reasoning field records which stage won, and the image is encoded only once -
  every stage is a cached-embedding softmax, so walking the ladder is nearly
  free. `--expand-threshold 0` disables widening. Regions without a table fall
  back to their `REGION_POOLS` pool as tier 1 directly.
  **Region guard**: a winner that came from a WIDER tier (a species **not on
  the base region's list** - e.g. Olive-headed Lorikeet at 70% for a Thailand
  photo) is never emitted as a confident primary: the primary stays the base
  region's top scorer, the out-of-region species is kept as an alternative,
  the reasoning says why, and the capture is flagged `low-confidence` for
  review. A species that also occurs in the base region (e.g. a central /
  checklist bird) is unaffected. Whole-tree-of-life results (`--analyze-all`
  non-bird subjects, and the no-data-region fallback) are not region-verified
  and are likewise always flagged `low-confidence`, never `done`.
- **Reusable species-embedding cache + one shared model**: the old code rebuilt
  BioCLIP's per-species text encodings (80 ImageNet templates, ~2.7 s/species)
  and re-loaded the model on every photo and pool expansion - the reason a
  369-photo folder could stall for 26 min on its first photo. Now the whole run
  shares a single compiled backbone, and each species' embedding is computed
  once ever and cached centrally under `~/.cache/birdid/embeddings/` (override
  with `--cache-dir`; kept out of the photo folders and the repo so no derived
  files land in your photo software's tree; keyed by model: `embeddings.npy` +
  `index.json`). Per photo the cost is one image encode + a cached softmax,
  independent of candidate-list size. The first time a region's species are
  seen the one-time per-species encode runs with visible progress; later runs
  (any folder) reuse the cache. The cache is **region-agnostic** (it holds
  every species ever encoded, keyed by name), so `--cache build <region>`
  precomputes exactly the species a run over that region will need, `--cache
  clean <region>` removes that region's species (keeping the rest), and
  `--cache update` syncs the whole store to the current eBird tables - see
  *Data management* above.
- **±1-month grace (`--month-grace 1`, default on)**: a species whose recorded
  presence is off by a month or two still counts as a candidate - the month
  window is widened to `[month-grace, month+grace]`, wrapping across the year.
  The base region is always scored with the grace applied (never gated by the
  confidence threshold), and every wider region tier is grace-widened too, so
  a season-boundary photo is never mis-identified. `--month-grace 0` restores
  a strict single month.
- **Live background feedback**: before the first photo the model is loaded
  explicitly with a "loading BioCLIP 2 model (first load ~2-4 min)..." message
  and a running "working on this step for MM:SS" timer, so a long first-run
  build reads as *working*, not *crashed*. During each capture the stage
  message reports the granular step ("encoding image", "scoring 227 eBird
  candidates (SG ±1mo)", "encoding species embedding 42/85: Asian Openbill
  (one-time)", "expanding to 'AS-SOUTHEAST ±1mo' (1500 candidates)", "writing
  sidecar").
- **Bird pre-filter (default on)**: stage 1 classifies every subject into a
  coarse category (bird / reptile / insect / ...). A non-bird capture is
  recorded with status `non-bird` (species = the coarse category) and the
  expensive whole-tree-of-life stage is **skipped**, so non-bird shots cost
  almost nothing. `--analyze-all` disables the pre-filter: non-bird subjects
  get the full TreeOfLife species analysis, and previously skipped non-bird
  captures are re-analysed on the next run. A non-bird species result keeps
  its **scientific name** (e.g. "Felis catus"), so it can be resolved to a
  common name by the viewer's confirm dialog against the taxonomy store.
- **Burst mode (`--burst`, opt-in)**: a photographer holding down the shutter
  on a Canon 5D Mark IV (~7 fps) or R5 (12-20 fps) produces a burst of frames
  tens-to-hundreds of ms apart - all the same bird. `--burst` recognises these
  and combines them into one stronger ID instead of tagging each frame in
  isolation. Captures in the same folder whose **EXIF capture time**
  (`DateTimeOriginal` / `CreateDate` - the real shutter time, never the file
  mtime or the "pulled from the card" timestamp a properties GUI shows) falls
  within `--burst-gap` (default 3 s) are grouped; within a group only frames
  whose BioCLIP **image-embedding similarity** confirms the SAME bird (cosine
  ≥ `--burst-sim`, default 0.8, against the earliest frame) are merged. The
  merged frames are each scored with a **full softmax over the shared candidate
  ladder** (the same denominator for every frame) and combined by **logit-
  averaging** (the normalized geometric mean of the per-frame distributions:
  per-frame log-probabilities are averaged, then one softmax) - a species that
  is top in every frame dominates, so N looks at the same bird *accumulate*
  evidence and a 3-frame burst usually beats any single frame (a plain
  probability average would only smooth, not compound). The shared result is
  written to **every** frame's sidecar + manifest, so your photo software sees
  one consistent ID across the burst. Frames that fail the similarity gate (a different bird,
  or a non-bird subject that walked through the burst) keep their own
  single-frame result, so a rapid cut between subjects is never merged. Without
  `--burst` the per-capture mode is exactly unchanged.
- **Low-confidence handling** (`--min-confidence`, default 0.50): a capture
  whose top score stays below the threshold (blurry / distant / ambiguous bird)
  is *not* silently tagged. It still gets a sidecar with its best guess +
  confidence, but with `status = low-confidence` - so it shows in your photo
  software marked as uncertain. On re-runs such captures are **skipped** (they do not count as
  done) and the run summary lists them least-confident-first under
  "low-confidence photos for review". In TUI mode the run then asks whether to
  re-analyse them; a `yes` re-invokes the same command with
  `--include-low-confidence --no-tui` (a plain retag pass, quick now that the
  embedding cache is warm). Use `--include-low-confidence` to put flagged
  captures back in the processing queue, or lower `--min-confidence` to accept
  more marginal shots as `done`.
- **Sidecars are merged**, never blind-rewritten: existing XMP elements are
  preserved and only the `bird:` fields are updated. By default birdid writes
  **only its own `bird:*` fields** — the standard XMP fields `dc:subject` /
  `dc:description` are **opt-in** via `--dc-fields` (see below), and even then
  they are managed **only on sidecars birdid itself created** (it marks them
  with `bird:dcOwned`). On a sidecar written by other software (e.g. IMatch)
  birdid adds its `bird:*` fields and leaves `dc:subject` / `dc:description`
  untouched, so foreign keywords and captions are never clobbered — with or
  without `--dc-fields`.
- **Forcing a re-run**: a capture counts as *done* iff its sidecar is done, so
  reruns skip it. `--force` re-identifies **every** capture in place: existing
  sidecars are kept (nothing is deleted) and only the bird-ID fields are
  overwritten (`bird:*` always; `dc:subject`/`dc:description` on birdid-owned
  sidecars **only when `--dc-fields` is also given**), so a forced run is safe
  on a folder managed by your photo software - any other XMP content it wrote
  is preserved. The keep-best guard is bypassed (the new result is written even
  if it scores lower). **User-confirmed captures are exempt from `--force`**
  (see *User confirmation* below): a confirmed sidecar is never re-written.
  Without `--force`, delete the stale sidecars (+ manifest
  + report) first to re-tag a folder - originals are never touched.
- **User confirmation**: birdid's guess is a guess; the final word is yours.
  Set `bird:confirmed=<species>` on a capture (CLI below) and birdid treats
  that sidecar as **frozen** - no re-run, `--force`, review pass or burst will
  overwrite it. This is the guarantee that a verdict you verified manually is
  never clobbered by a later automated run. The confirmation travels in the
  sidecar (`bird:confirmed`), so photo software shows both the result and that
  it was verified. `birdid --unconfirm` lifts the freeze to let birdid re-ID
  later.

## Output per photo (XMP sidecar)

One sidecar per capture, `<base>.xmp` (e.g. `IMG_1234.xmp` for
`IMG_1234.CR2` + `IMG_1234.JPG`):

`bird:species` (Seq), `bird:confidence` (Seq), `bird:summary`
("Great Tit 95% | ..."), `bird:topSpecies`, `bird:scientificName`
(e.g. `Parus major`), `bird:avibaseId` (e.g. `E15BC0CB`), `bird:avibaseUrl`
(short link `https://avibase.ca/E15BC0CB` → the Avibase species page for the
top guess), `bird:topConfidence`, `bird:confirmed` (user-confirmed species,
present only after a manual confirmation — the record is then **frozen**),
`bird:status` (done / low-confidence / partial / non-bird / error), `bird:pipelineVersion`,
`bird:region`, `bird:month`, `bird:datetime`, `bird:reasoning`,
`bird:dcOwned` (set to `true` on sidecars birdid created, marking them as
birdid-owned). **Standard XMP fields are opt-in**: `dc:description` (includes
the scientific name, and the Avibase link) and `dc:subject` keywords
`Birds/<species>` are written **only when `--dc-fields` is given**, and only on
birdid-owned sidecars. By default birdid writes **only its `bird:*` fields**
and leaves the standard `dc:*` fields alone — existing captions/keywords are
never deleted, just not maintained by birdid. On a sidecar that pre-existed
from other software, only the `bird:*` fields are added and the foreign `dc:*`
content is left untouched either way.
Register `http://ns.birdpipeline/1.0/` as a custom metadata
namespace in your photo software (e.g. a DAM). Ready-made registration for
ExifTool and IMatch (so the tags show up as `bird:*` / `XMP-bird` with
friendly names instead of `XMP-ns0`) is in
[`../docs/birdid-xmp-namespace.md`](../docs/birdid-xmp-namespace.md).

Names are normalised against the official eBird taxonomy: the model's answer is
matched case-insensitively, a scientific-name answer is converted back to the
common name, and dropped leading qualifiers are restored (e.g. "Blue Tit" ->
"Eurasian Blue Tit", *Cyanistes caeruleus*). A whole-tree-of-life result (a
non-bird analysed with `--analyze-all`, or a bird in a no-data region) keeps
its **scientific name** from pybioclip — the exact binomial (e.g. "Felis
catus") is always stored, and a bird in the eBird taxonomy additionally gets
its eBird common name. A name that resolves to neither keeps a blank scientific
field and a note that it has no vernacular name associated to it (not a
spelling error). The Avibase id comes from the
bundled Clements checklist (`eBird-Clements_Integrated_Checklist.csv`,
'taxon concept ID' column); when that file is missing the Avibase fields are
simply omitted. The same link is printed on the per-capture console line and
stored in the report + manifest.

## User confirmation (`--confirm` / `--unconfirm`)

birdid's identification is a *suggestion*; the final verdict is yours. Once you
have verified a photo (in any viewer — the future birdid UI does this through
the same CLI), mark it confirmed and birdid will **never** overwrite it:

```bash
birdid ~/Pictures/birds --confirm "Great Tit"            # whole folder
birdid ~/Pictures/birds --confirm "Parus major" --photo IMG_1234   # one capture
birdid ~/Pictures/birds --unconfirm --photo IMG_1234     # lift the freeze
```

What `--confirm` does to the capture's `<base>.xmp`:

- writes `bird:confirmed=<species>` (the species is normalised against the
  eBird taxonomy; a scientific name is converted to the common name, and a name
  that isn't in the taxonomy prints a "has no vernacular name associated to it"
  note but is stored as given);
- aligns the species fields to the confirmed pick so the sidecar is
  self-consistent: `bird:species` becomes a single-entry list, `bird:confidence`
  → `1.00`, `bird:topSpecies`/`bird:topConfidence`/`bird:summary` reflect the
  confirmed species (100% — you verified it), and `bird:status` → `done`.
- writes a **DarwinCore XMP mirror** of the confirmation in the standard
  `http://rs.tdwg.org/dwc/index.htm` namespace, so photo software that knows
  nothing about the `bird` namespace can still read the verified species:
  `dwc:Occurrence/dwc:recordedBy` (the photographer, read from the photo's
  `Artist` tag — only when actually present), `dwc:Identification` with
  `dwc:dateIdentified`, `dwc:identificationVerificationStatus = "verified by
  Person"` and `dwc:verbatimIdentification` (the species you typed), and
  a `dwc:Taxon` block with `dwc:scientificName`/`dwc:vernacularName` plus the
  `kingdom`…`family`/`genus`/`specificEpithet` ladder from the Clements v2026
  checklist when available. `dwc:identifiedBy` is **not** written — birdid has
  no record of who assigned the taxon, so it never invents an identifier.

Once `bird:confirmed` is present the sidecar is **frozen**:

- `classify_capture` reports it as `confirmed`, which is **never** re-processed
  — not by a normal re-run, not by `--force`, not by `--include-low-confidence`,
  `--analyze-all`, a review pass or burst mode (the run summary counts these
  separately);
- `write_sidecar` also hard-refuses to modify a confirmed sidecar, so no future
  code path can clobber one either;
- the confirmation travels in the XMP itself (`bird:confirmed`), so it survives
  moves/re-imports and is visible to any tool that reads the namespace.

The DarwinCore status is a **second, independent freeze marker**: a sidecar
whose `dwc:identificationVerificationStatus` carries *any* non-empty value
counts as frozen even without `bird:confirmed` — `--force` won't rewrite it and
`classify_capture` reports it as `confirmed`. Checking non-empty rather than
birdid's exact value (`verified by Person`) is deliberate: birdid only writes
that field on `--confirm`, so any value — a verdict written by birdid *or by
other DarwinCore-aware software* — is respected as a human verdict and protects
the record. `--unconfirm` lifts both markers.

`--unconfirm` removes only the `bird:confirmed` element and its DarwinCore
mirror (so a stale "verified" claim can't linger) — the species fields are left
as they are, and a later run can re-identify the capture. Use `--photo` to
target a single capture (base name, e.g. `IMG_1234`) instead of the whole
folder. Confirmed captures are recorded in the manifest with a `confirmed`
entry so reports and review lists can reflect them.

## DarwinCore auto-import (v1.5.0)

birdid used to *respect* a foreign DarwinCore identification (it froze the
sidecar) but never record **which** species it was — a photo you identified in
IMatch / Lightroom / digiKam showed up frozen/"confirmed" but with birdid's old
verdict. Since v1.5.0 the pipeline **imports** the identification on every
normal run, automatically:

- a **species name** — `dwc:Taxon/dwc:scientificName` or
  `dwc:Identification/dwc:verbatimIdentification` — is resolved and imported as
  a **confirmation**: `bird:confirmed` + top species at 100% + status `done` +
  the standard dwc mirror, exactly like a local `--confirm`. The trigger
  deliberately does **not** require `dwc:identificationVerificationStatus`
  (most photo tools don't write it) — the presence of the identification itself
  is the trigger.
- a **species-less ladder** — a `dwc:Taxon` block with
  `dwc:kingdom`/`phylum`/`dwc:class`/... but no species name — is imported as a
  **group-partial pin** (`bird:status=partial`, re-runnable prefixed to the
  group). A coarse group *name* ("mammal", "a photo of a mammal") routes to the
  same pin; the Human group (a complete species) imports as a full
  confirmation.
- **resolution** tries the bundled eBird taxonomy first, then the **viewer's
  optional Catalogue of Life store** (read-only, auto-discovered at
  `~/.local/share/com.birdid.viewer/taxonomy/tree-of-life.sqlite`, override
  with `--dwc-taxonomy` / `$BIRDID_DWC_TAXONOMY`). An unresolvable name is
  **skipped** — left as-is, never guessed.
- a foreign identification **wins** over birdid's own auto-verdict
  (done/low-confidence), because it is a human's assignment made in another
  tool. It never touches a birdid **confirmation** (`bird:confirmed`), a
  birdid **group-partial** (`bird:status=partial`) or a multi-bird capture —
  those are birdid's own records.
- it is automatic (no flag) and idempotent (an imported capture is exempt on
  every later run). Opt out per run with `--no-dwc-import`.

```bash
birdid ~/Pictures/birds                 # foreign dwc identifications auto-import
birdid ~/Pictures/birds --no-dwc-import # keep the old freeze-only behaviour
birdid ~/Pictures/birds --dry-run       # list what would be imported, write nothing
```

## Group-partial confirmation (`bird:status = partial`)

A *partial* confirmation is a middle step between "nothing" and "confirmed":
the user knows the subject's coarse **group** (mammal / insect / plant / …)
but not the species. The viewer writes `bird:status=partial` together with the
group's ladder as a `dwc:Taxon` block (`dwc:class` + `dwc:phylum`/`dwc:kingdom`
above it) and **deliberately writes neither freeze marker** — no `bird:confirmed`
and no `dwc:identificationVerificationStatus` — so birdid can still re-run the
capture.

How birdid handles it:

- `classify_capture` reports it as `partial` and queues the capture for
  re-identification (like `pending`), and the group pin is honored even under
  `--force` — it is a deliberate restriction, not a verdict to override.
- The re-run **prefilters the tree of life to that group** instead of using the
  regional eBird ladder: the species pool is restricted to the pinned group's
  class (falling back to phylum, then kingdom — e.g. a `Reptilia` pin widens to
  phylum `Chordata`, because the TreeOfLife label set splits reptiles across
  the squamate orders rather than one `Reptilia` class). See
  `classify_partial_prefilter` for the exact fallback.
- Once birdid identifies the species, the **pin** is consumed: `bird:status`
  becomes `done` / `low-confidence`, so the partial marker cannot linger as the
  record's "current" verdict. The group's `dwc:Taxon` ladder is **kept**.
- The confirmed ladder is **monotonic**: the user has already verified the
  group, so no model run ever overrides or drops it — it can only be **added
  to**. The species identification keeps it (it is the identified species'
  class — birdid knows it for certain because the species was scored inside
  exactly that group), and a later `--confirm` **completes** it (e.g. a mammal
  resolved to "Cat" stays `Mammalia` instead of defaulting into `Aves` when
  the model label is not in the bundled bird taxonomy). The only way to discard
  a confirmed ladder is `--unconfirm`. (Only `--confirm` writes the full,
  verified per-species dwc mirror.)
- `--analyze-all` changes only the **search**: it means "no prefilter", so a
  partial is re-identified against the **whole tree of life** instead of its
  pinned group (the complement of `--partial-only`). The pin's `bird:status` is
  still consumed (the partial is resolved to a species) and the user-confirmed
  ladder is still kept — confirmed taxonomy is never overridden by a model run.

### Refining only the partials: `--partial-only`

By default a run processes every partial it finds alongside the rest of the
pending work. When you only want further clarity on the captures you already
know the group of (not a full folder re-scan), restrict the run to them:

```bash
birdid /path/to/photos --partial-only
```

This queues **only** group-partial captures — each identified prefixed to its
pinned group (`classify_partial_prefilter` above) — and skips everything else
(done, confirmed, fresh/pending, non-bird, low-confidence, no-data). No
`--force` is needed: a partial is always re-processed on its own. Because a
successful re-ID consumes the pin (`bird:status` becomes `done`/`low-confidence`),
re-running `--partial-only` is naturally idempotent — the next run has less to
do. A dry-run (`--dry-run --partial-only`) lists exactly which captures it would
refine.

## Report (CSV)

Every folder that has captures gets its own full-snapshot report
`<folder>/birdid_report.csv` with one row per capture (this run + previously
recorded, merged from the manifest): `capture, file, viewable, region, month,
species, scientific_name, confidence, status, gps, date_source, alternatives,
reasoning, avibase_url, datetime, central_added, central_outside`. `species` (the common name for birds, the exact scientific name for a
non-bird whole-tree result) and `scientific_name` are always recorded; `gps` /
`date_source` say where the location and date came from (embedded / folder-mean
/ tracker / none and exif / folder / today), `avibase_url` is the Avibase page for the top
guess (blank when the bundled Clements file is unavailable), and
`central_added` / `central_outside` list the central-checklist species used and
those missing from the region's table (feature 2).

Every folder that has subfolders-with-captures gets a **parent index**
`<folder>/birdid_index.csv` (feature 1): one row per immediate subfolder with a
pointer to that subfolder's report (or its own index) and summary counts
(`captures, done, error, pending, species`, aggregated over the subtree). The
hierarchy is therefore navigable top-down, new folders added to a parent are
picked up on rerun, and running on a subfolder alone also writes that
subfolder's report (its parent's index is refreshed the next time the parent is
run). `--report <path>` still writes a flat aggregate of the current run to an
explicit path on top of the per-folder files.

## Evaluating against user confirmations (`eval_ab.py`)

`eval_ab.py` measures how often the classifier's primary ID matches the species
you confirmed in the photos (the `<bird:confirmed>` XMP field), and A/B-tests
fix candidates against each other on the same captures. It runs the pipeline's
own classifier, so results reflect exactly what a re-run would produce.

Per capture it computes up to four variants:

| variant    | input         | region ladder        |
|------------|---------------|----------------------|
| `full`     | full frame    | widening (TH→SEA→Asia) — reproduces a `--no-detector-crop` run |
| `full_TH`  | full frame    | base region only      |
| `crop`     | detector crop | widening — reproduces the default (crop-on) run |
| `crop_TH`  | detector crop | base region only      |

Each is scored against the confirmed species; the summary gives top-1 accuracy,
top-4 recall, the detector hit rate, and per-species accuracy.

```bash
# whole tree (2612-Singapore), all confirmed species
.venv/bin/python pipeline/eval_ab.py --root /home/felix/Pictures/Felix-Bilder/Photography/2612-Singapore

# focus on the two species that were mis-ID'd most, quick sampled pass
.venv/bin/python pipeline/eval_ab.py --root <day-folder> \
    --targets "Red-bearded Bee-eater,Ashy Bulbul" --variants full,crop --limit 12

# cache lives in --out (default ./eval_ab_results.json); re-running only
# computes captures whose image changed or that aren't cached yet, so it is
# cheap to re-run after confirming more photos.
```

Notes: the species-embedding cache is primed for every region the days use
(one batched pass). The detector-crop variants use the top bird box with score
≥ `--detect-floor` (default 0.15, well below the pipeline's production 0.55,
so close-ups that the strict threshold would miss still get a crop); the
summary separately reports how many captures the detector would find at 0.55.

## Detector close-up crop (`--no-detector-crop`)

On the default single-bird path the classifier now runs the fine stage on the
**detector's best bird-box crop** instead of the full frame whenever the ONNX
detector is available. A 30MP frame squeezed to 224×224 makes a close-up look
like a DIFFERENT bird (the Red-bearded Bee-eater close-ups came back as
Olive-headed Lorikeet / Red-throated Barbet); cropping first was measured to
lift top-1 accuracy on those close-ups by ~9 pp (Red-bearded Bee-eater
88 % → 97 % on 237 confirmed photos; see `eval_ab.py`), at the cost of one
detector pass + one crop encode per photo (~1–2 s). The crop is only used when
a bird box is found — otherwise the full frame is classified, so the detector
only ever adds information. `--no-detector-crop` restores the always-full-frame
behaviour; when the ONNX detector is not installed the full frame is used
automatically. The detector also still powers automated multi-bird region
proposal for flagged captures (unchanged).

## Data

- `eBird_Taxonomy_v2023.csv` - full official taxonomy (downloaded from the
  eBird API, no key) used to normalise species names; if absent, the bundled
  Clements checklist (`eBird-Clements_Integrated_Checklist.csv`) is used
  instead (same 18,631 common→scientific pairs), so installs with no
  API/network access still get scientific names.
- `eBird-Clements_Integrated_Checklist.csv` - the bundled Clements checklist
  (version-agnostic name, so a newer release simply replaces the file). Besides
  being the taxonomy fallback it is the source of the Avibase ids: its
  `taxon concept ID` column (`avibase-XXXX...`) maps every species to its
  Avibase page (`https://avibase.ca/<id>`), surfaced for the highest-confidence
  guess.
- `regions/EUROPE.csv`, `regions/SEA.csv` - **committed curated seeds** for the
  two no-key pools (the GPS+time prior and the two-tier expansion target).
  Species names are the canonical eBird common names. A region without its own
  table (e.g. `DE`) falls back to its pool automatically.
- `regions_generated/` - **gitignored** API-derived tables written by
  `birdid --download <code>` (preferred over the seeds while present; never
  committed - eBird API data may not be redistributed). The smallest division
  is stored in a continent/subcontinent tree:
  `regions_generated/<CONTINENT>/<SUBCONTINENT>/<COUNTRY>.csv` (a country with
  subnational tables becomes `<COUNTRY>/<SUB>.csv`), with a pooled
  `<REGION>.csv` kept alongside. Every directory in the tree also acts as a
  queryable union region, so `AS-SOUTHEAST`/`AS` resolve even without a pooled
  file.
- `continents.csv` - **committed** static continent/subcontinent reference
  (250 country codes). Builds the continent + subcontinent pools for
  batch `--download region <code>`, and maps every country to its continent
  pool for the two-tier fallback (see `ebird/README.md`).
- `~/.config/birdid/checklists/` (or `--checklists-dir`) - your centralized
  eBird checklist exports, one file per checklist (feature 2).

## Known limits

- Text-image classifiers are good on common species, weaker on look-alikes /
  juveniles / females. Treat results as suggestions and confirm tricky IDs.
- Photos without GPS fall back to a GPS track file in the folder
  (`.gpx`/`.LOG`/`.TES`), then to `--region`.
