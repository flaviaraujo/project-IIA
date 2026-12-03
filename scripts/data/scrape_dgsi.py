#!/usr/bin/env python3
"""Scrape court rulings (acórdãos) from the DGSI legal databases (www.dgsi.pt).

The site is a Lotus Domino database, served as static HTML:

  * list view  /<db>.nsf/<view>?OpenView&Start=N&Count=1000
      at most 1000 rows per page, newest first; each row has the session date,
      case number, rapporteur, descriptors and a link to the ruling.
  * ruling     /<db>.nsf/<view>/<unid>?OpenDocument
      a two-column table "Label:" | value with all the metadata, the summary
      (Sumário) and the full text (Decisão Texto Integral).

The scraper runs in three steps:

  1. index  walk the list view until it passes --date-from, keep the rulings
            inside [--date-from, --date-to] and write them to <db>_index.csv.
            If the index already exists (e.g. the one committed to the
            repository) it is reused, so exactly the same rulings are fetched.
  2. fetch  download every ruling in the index into raw/<db>/html/<unid>.html
            (already-downloaded pages are skipped, so a run can be resumed)
  3. parse  turn the cached pages into <db>.json, a list of rulings, and
            fill the sha256 column of the index with a fingerprint of each
            ruling's content. On a rebuild, rulings whose fingerprint differs
            from the committed one (corrected or edited on dgsi.pt since the
            snapshot) are reported.

Usage (from the repository root):

  python scripts/data/scrape_dgsi.py                       # 2022-01-01 .. 2026-10-31
  python scripts/data/scrape_dgsi.py --limit 20            # quick test run
  python scripts/data/scrape_dgsi.py --parse-only          # rebuild the JSON offline
  python scripts/data/scrape_dgsi.py --date-from 2024-01-01 --delay 2

Everything is written to dataset/ at the repository root (see --out-dir).

The raw pages and the JSON are not to be redistributed (see the Data section of
the report); the index CSV lists only public URLs, so the corpus can be rebuilt.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import re
import sys
import time
import unicodedata
from datetime import date, datetime
from pathlib import Path

import requests

BASE_URL = "https://www.dgsi.pt"

# View that lists every ruling of a database, sorted by date (newest first).
# For jtrp this is the "Por Ano" view; for another court open its database in a
# browser, click any ruling and copy the first 32-hex id from the URL.
VIEWS = {
    "jtrp": "56a6e7121657f91e80257cda00381fdf",
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; UMinho-IIA-text-mining-project; "
                  "+https://github.com/flaviaraujo/project-IIA)",
    # With a Portuguese locale Domino renders dates as DD-MM-YYYY.
    "Accept-Language": "pt-PT,pt;q=0.9",
}

PAGE_SIZE = 1000          # Domino ignores larger Count values
TIMEOUT = 60              # seconds per request
MAX_RETRIES = 4

# Field labels on a ruling page -> keys in the JSON. Labels not listed here are
# kept as well, under a key derived from the label (see slugify).
FIELD_KEYS = {
    "Processo": "case_number",
    "Nº Convencional": "conventional_number",
    "Relator": "judge_rapporteur",
    "Descritores": "descriptors",
    "Nº do Documento": "document_number",
    "Data do Acordão": "decision_date",
    "Votação": "vote",
    "Texto Integral": "has_full_text",
    "Privacidade": "privacy",
    "Meio Processual": "procedural_type",
    "Decisão": "decision",
    "Indicações Eventuais": "notes",
    "Área Temática": "subject_area",
    "Sumário": "summary",
    "Reclamações": "complaints",
    "Decisão Texto Integral": "full_text",
    "Legislação Nacional": "national_legislation",
    "Jurisprudência Nacional": "national_case_law",
    "Tribunal Recorrido": "lower_court",
    "Processo no Tribunal Recorrido": "lower_court_case_number",
    "Data Dec. Recorrida": "lower_court_decision_date",
}

LIST_ROW_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S | re.I)
LIST_CELL_RE = re.compile(r"<td[^>]*>(.*?)</td>", re.S | re.I)
DOC_LINK_RE = re.compile(r'href="(/[a-z0-9]+\.nsf/[0-9a-f]{32}/([0-9a-f]{32})\?OpenDocument)"', re.I)
# Each field of a ruling page is a row whose first cell is 26% wide.
FIELD_RE = re.compile(
    r'<td width="26%"[^>]*>(?P<label>.*?)</td>\s*<td width="74%"[^>]*>', re.S | re.I
)
TAG_RE = re.compile(r"<[^>]+>")
BREAK_RE = re.compile(r"<br\s*/?>|</p>|</div>|</tr>|</li>|</h\d>", re.I)
DMY_RE = re.compile(r"(\d{2})[-/.](\d{2})[-/.](\d{4})")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def log(msg: str) -> None:
    """Print a message with the time to stderr, so progress is visible during a long
    download.

    Called by: Fetcher.get(), build_index(), fetch_all(), parse_all() and main().
    """
    print(f"[{datetime.now():%H:%M:%S}] {msg}", file=sys.stderr, flush=True)


def decode(raw: bytes) -> str:
    """DGSI pages declare no charset; they are Windows-1252 / Latin-1.

    Returns: the page as text.
    Called by: build_index(), fetch_all() and parse_all(), for every page downloaded;
      demo.fetch() and the demos' main(), to read a new ruling page.
    """
    try:
        return raw.decode("cp1252")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def html_to_text(fragment: str) -> str:
    """Strip tags, keeping line breaks, and normalise whitespace per line.

    Returns: plain text.
    Called by: parse_list_page(), for the cells of the list, and parse_ruling(), for the
      value of each field.
    """
    text = BREAK_RE.sub("\n", fragment)
    text = TAG_RE.sub("", text)
    text = html.unescape(text).replace("\xa0", " ").replace("\r", "")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def parse_dmy(value: str) -> str | None:
    """'28-10-2026' -> '2026-10-28' (ISO), or None.

    Called by: parse_list_page() and parse_ruling(), to store dates in ISO format.
    """
    m = DMY_RE.search(value)
    if not m:
        return None
    d, mth, y = map(int, m.groups())
    try:
        return date(y, mth, d).isoformat()
    except ValueError:
        return None


def slugify(label: str) -> str:
    """Turn a field label of the page into a key without accents, e.g. 'Meio Processual' ->
    'meio_processual'.

    Returns: the key.
    Called by: parse_ruling(), for labels that have no name in FIELD_KEYS.
    """
    s = unicodedata.normalize("NFKD", label).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


class Fetcher:
    """HTTP session with a fixed delay between requests and retries."""

    def __init__(self, delay: float):
        """Open an HTTP session with our headers and the delay to wait between requests.

        Called by: main(), which creates one Fetcher for the whole run.
        """
        self.delay = delay
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self._last = 0.0
        self.requests_made = 0

    def get(self, url: str) -> bytes:
        """Download one URL, waiting at least `delay` seconds after the previous request
        and retrying server errors with a growing wait.

        Returns: the raw bytes of the page (raises RuntimeError after MAX_RETRIES
          failures).
        Calls: log(), to report each retry.
        Called by: build_index(), for the list pages, and fetch_all(), for the ruling
          pages.
        """
        for attempt in range(1, MAX_RETRIES + 1):
            wait = self.delay - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            self.requests_made += 1
            try:
                r = self.session.get(url, timeout=TIMEOUT)
                if r.status_code == 200:
                    return r.content
                if r.status_code not in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"HTTP {r.status_code} for {url}")
                err = f"HTTP {r.status_code}"
            except requests.RequestException as e:
                err = type(e).__name__
            backoff = 10 * 2 ** (attempt - 1)
            log(f"  {err} (attempt {attempt}/{MAX_RETRIES}), retrying in {backoff}s")
            time.sleep(backoff)
        raise RuntimeError(f"giving up on {url}")


# --------------------------------------------------------------------------- #
# Step 1: index
# --------------------------------------------------------------------------- #

def parse_list_page(page: str) -> list[dict]:
    """Read one page of the date-ordered list of rulings.

    Returns: one dict per ruling with its id (unid), URL, date and case number.
    Calls: html_to_text() for each cell and parse_dmy() for the date.
    Called by: build_index(), for every list page.
    """
    rows = []
    for row in LIST_ROW_RE.findall(page):
        link = DOC_LINK_RE.search(row)
        if not link:
            continue
        cells = [html_to_text(c) for c in LIST_CELL_RE.findall(row)]
        rows.append({
            "unid": link.group(2).lower(),
            "url": BASE_URL + html.unescape(link.group(1)),
            "date": parse_dmy(cells[0]) if cells else None,
            "case_number": cells[1] if len(cells) > 1 else "",
        })
    return rows


def build_index(fetcher: Fetcher, db: str, view: str,
                date_from: str, date_to: str) -> list[dict]:
    """Go through the list of rulings of the database, newest first, and keep those decided
    between date_from and date_to.

    Returns: the rulings found, sorted by date and id.
    Calls: Fetcher.get(), decode() and parse_list_page() for each list page; log() for
      progress.
    Called by: main(), when there is no index yet or with --reindex.
    """
    index: dict[str, dict] = {}
    start = 1
    while True:
        url = f"{BASE_URL}/{db}.nsf/{view}?OpenView&Start={start}&Count={PAGE_SIZE}"
        rows = parse_list_page(decode(fetcher.get(url)))
        if not rows:
            break
        dates = [r["date"] for r in rows if r["date"]]
        if len(dates) < len(rows):
            raise RuntimeError(
                f"unparsed dates on list page Start={start}: is Accept-Language "
                "still giving DD-MM-YYYY?")
        for r in rows:
            if date_from <= r["date"] <= date_to:
                index.setdefault(r["unid"], r)
        log(f"list Start={start}: {dates[0]} .. {dates[-1]}, "
            f"{len(index)} rulings in range so far")
        # The view is sorted newest first, so once a whole page is older than
        # date_from there is nothing left to find.
        if max(dates) < date_from or len(rows) < PAGE_SIZE:
            break
        start += PAGE_SIZE
    return sorted(index.values(), key=lambda r: (r["date"], r["unid"]))


def write_index(rows: list[dict], path: Path) -> None:
    """Write the index (id, date, case number, URL, fingerprint) to dataset/jtrp_index.csv.

    Called by: main(), after building the index and again after parsing, to add the
      fingerprints.
    """
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["unid", "date", "case_number", "url", "sha256"],
                           restval="")
        w.writeheader()
        w.writerows(rows)


def read_index(path: Path) -> list[dict]:
    """Read the index CSV.

    Returns: a list of dicts, one per ruling.
    Called by: main(), so a rebuild downloads exactly the rulings of the snapshot.
    """
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------------------- #
# Step 2: fetch
# --------------------------------------------------------------------------- #

def fetch_all(fetcher: Fetcher, index: list[dict], html_dir: Path) -> None:
    """Download every ruling page of the index that is not cached yet, writing each one
    atomically to the HTML cache.

    Calls: Fetcher.get() to download, decode() to check that it is a ruling page, log()
      for progress.
    Called by: main(), unless --parse-only.
    """
    html_dir.mkdir(parents=True, exist_ok=True)
    todo = [r for r in index if not (html_dir / f"{r['unid']}.html").exists()]
    log(f"fetch: {len(index) - len(todo)} cached, {len(todo)} to download")
    t0 = time.monotonic()
    failed = []
    for i, r in enumerate(todo, 1):
        try:
            raw = fetcher.get(r["url"])
        except RuntimeError as e:
            log(f"  FAILED {r['unid']}: {e}")
            failed.append(r["unid"])
            continue
        if "Processo:" not in decode(raw):
            log(f"  {r['unid']}: not a ruling page, skipped")
            failed.append(r["unid"])
            continue
        tmp = html_dir / f"{r['unid']}.html.part"
        tmp.write_bytes(raw)
        tmp.replace(html_dir / f"{r['unid']}.html")      # atomic: no half files
        if i % 100 == 0 or i == len(todo):
            rate = i / (time.monotonic() - t0)
            eta = (len(todo) - i) / rate / 60
            log(f"  {i}/{len(todo)} downloaded, ~{eta:.0f} min left")
    if failed:
        log(f"fetch: {len(failed)} failed (rerun the script to retry): "
            + ", ".join(failed[:10]) + (" ..." if len(failed) > 10 else ""))


# --------------------------------------------------------------------------- #
# Step 3: parse
# --------------------------------------------------------------------------- #

def parse_ruling(page: str) -> dict:
    """Read every field of a ruling page (case number, judge, descriptors, date, section,
    summary, full text...).

    Returns: a dict with one key per field.
    Calls: html_to_text() for each field, slugify() for unknown labels and parse_dmy()
      for the date.
    Called by: parse_all(), for the corpus, and demo.from_page(), for a new ruling.
    """
    matches = list(FIELD_RE.finditer(page))
    fields: dict[str, str] = {}
    for m, nxt in zip(matches, matches[1:] + [None]):
        label = html_to_text(m.group("label"))
        if not label.endswith(":"):
            continue                       # spacer rows have no label
        label = label[:-1].strip()
        end = nxt.start() if nxt else page.lower().rfind("</table>")
        fields[label] = html_to_text(page[m.end():end])

    rec: dict = {}
    for label, value in fields.items():
        key = FIELD_KEYS.get(label) or slugify(label)
        rec[key] = value

    rec["descriptors"] = [d for d in rec.get("descriptors", "").split("\n") if d]
    if "decision_date" in rec:
        rec["decision_date"] = parse_dmy(rec["decision_date"]) or rec["decision_date"]
    if "has_full_text" in rec:
        rec["has_full_text"] = rec["has_full_text"].upper().startswith("S")
    return rec


def fix_misplaced_full_text(rec: dict) -> bool:
    """Recover full texts entered in the wrong field on dgsi.pt.

    On some pages the full text is in "Reclamações" (complaints) and
    "Decisão Texto Integral" is empty. In the 2022-2026 TRP snapshot this
    happens on 14 pages, and the complaints field is never used for actual
    complaints. The text is moved to full_text and the record is marked with
    full_text_source = "complaints". Returns True if the record was changed.

    Called by: parse_all(), for the corpus, and demo.from_page(), so a new ruling is
      read the same way.
    """
    if not rec.get("full_text") and len(rec.get("complaints", "")) > 1000:
        rec["full_text"] = rec["complaints"]
        rec["complaints"] = ""
        rec["full_text_source"] = "complaints"
        return True
    return False


def fingerprint(rec: dict) -> str:
    """Short hash of a parsed ruling, to check a rebuild against the snapshot.

    Returns: the first 16 hex digits of the SHA-256.
    Called by: parse_all(), to store the fingerprint in the index and to detect rulings
      edited since the snapshot.
    """
    blob = json.dumps(rec, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def parse_all(db: str, index: list[dict], html_dir: Path, out_path: Path) -> dict[str, str]:
    """Write the JSON; return {unid: fingerprint} of the rulings parsed.

    Also removes duplicates by document number and reports missing pages and edited
    rulings.
    Calls: decode() and parse_ruling() for each page, fingerprint(),
      fix_misplaced_full_text() and log().
    Called by: main().
    """
    n = missing = recovered = 0
    hashes: dict[str, str] = {}
    changed: list[str] = []
    no_text = 0
    seen_docnums: set[str] = set()
    dup = 0
    records = []
    for r in index:
        path = html_dir / f"{r['unid']}.html"
        if not path.exists():
            missing += 1
            continue
        rec = {"id": r["unid"], "database": db, "url": r["url"]}
        rec.update(parse_ruling(decode(path.read_bytes())))
        hashes[r["unid"]] = fingerprint(rec)
        if r.get("sha256") and r["sha256"] != hashes[r["unid"]]:
            changed.append(r["unid"])
        # After the fingerprint, which describes the page as published.
        recovered += fix_misplaced_full_text(rec)
        if rec.get("decision_date") != r["date"]:
            log(f"  {r['unid']}: list date {r['date']} != page date "
                f"{rec.get('decision_date')}")
        docnum = rec.get("document_number", "")
        if docnum and docnum in seen_docnums:
            dup += 1
            continue
        seen_docnums.add(docnum)
        if not rec.get("full_text"):
            no_text += 1
        records.append(rec)
        n += 1
    tmp = out_path.with_suffix(".json.part")
    with tmp.open("w", encoding="utf-8") as out:
        json.dump(records, out, ensure_ascii=False, indent=4)
    tmp.replace(out_path)
    log(f"parse: wrote {n} rulings to {out_path} "
        f"({no_text} without full text, {recovered} full texts recovered from the "
        f"complaints field, {dup} duplicate document numbers dropped, "
        f"{missing} not downloaded yet)")
    if changed:
        log(f"parse: {len(changed)} rulings differ from the snapshot in the index "
            "(edited on dgsi.pt since): " + ", ".join(changed[:10])
            + (" ..." if len(changed) > 10 else ""))
    elif any(r.get("sha256") for r in index):
        log("parse: all rulings with a fingerprint match the snapshot")
    return hashes


# --------------------------------------------------------------------------- #

def main() -> None:
    """Command line of the scraper: build or read the index, download the missing pages and
    parse them into dataset/jtrp.json.

    Calls: build_index() or read_index(), write_index(), fetch_all(), parse_all() and
      log().
    Called by: the command line (python scripts/data/scrape_dgsi.py, make corpus).
    """
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/
    from paths import DATASET as dataset_dir
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", default="jtrp", help="DGSI database code (default: jtrp)")
    ap.add_argument("--view", help="list view id (default: known id for --db)")
    ap.add_argument("--date-from", default="2022-01-01", help="YYYY-MM-DD, inclusive")
    ap.add_argument("--date-to", default="2026-10-31", help="YYYY-MM-DD, inclusive")
    ap.add_argument("--delay", type=float, default=1.0,
                    help="seconds between requests (default: 1.0; be polite)")
    ap.add_argument("--limit", type=int,
                    help="only fetch/parse the N most recent rulings (for testing); "
                         "the output then goes to <db>.sample.json, so the full "
                         "corpus is never overwritten")
    ap.add_argument("--out-dir", type=Path, default=dataset_dir,
                    help="where the index, cache and JSON go (default: dataset/)")
    ap.add_argument("--reindex", action="store_true",
                    help="rebuild the index even if <db>_index.csv exists")
    ap.add_argument("--parse-only", action="store_true",
                    help="no network: rebuild the JSON from cached pages")
    args = ap.parse_args()

    for d in (args.date_from, args.date_to):
        date.fromisoformat(d)                       # fail early on bad dates
    view = args.view or VIEWS.get(args.db)
    if not view:
        ap.error(f"no known list view for --db {args.db}; pass --view")

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / f"{args.db}_index.csv"
    html_dir = out_dir / "raw" / args.db / "html"
    out_path = out_dir / (f"{args.db}.sample.json" if args.limit else f"{args.db}.json")
    fetcher = Fetcher(args.delay)
    t0 = time.monotonic()

    if args.parse_only:
        if not index_path.exists():
            ap.error(f"{index_path} not found; run without --parse-only first")
    elif args.reindex or not index_path.exists():
        log(f"index: {args.db} from {args.date_from} to {args.date_to}")
        write_index(build_index(fetcher, args.db, view, args.date_from, args.date_to),
                    index_path)
    else:
        log(f"index: reusing {index_path} (pass --reindex to rebuild it)")

    full_index = read_index(index_path)
    index = [r for r in full_index if args.date_from <= r["date"] <= args.date_to]
    if args.limit:
        index = index[-args.limit:]                 # the most recent ones
    log(f"index: {len(index)} rulings, {index[0]['date'] if index else '-'} .. "
        f"{index[-1]['date'] if index else '-'}")

    if not args.parse_only:
        fetch_all(fetcher, index, html_dir)
    hashes = parse_all(args.db, index, html_dir, out_path)
    # Record fingerprints the first time; never overwrite existing ones, since
    # they are the reference snapshot (use --reindex to start a new snapshot).
    new = [r for r in full_index if not r.get("sha256") and r["unid"] in hashes]
    for r in new:
        r["sha256"] = hashes[r["unid"]]
    if new:
        write_index(full_index, index_path)
        log(f"index: stored fingerprints for {len(new)} rulings in {index_path}")
    log(f"done in {(time.monotonic() - t0) / 60:.1f} min, "
        f"{fetcher.requests_made} HTTP requests")


if __name__ == "__main__":
    main()
