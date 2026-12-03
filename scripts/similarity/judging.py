"""Judging pages for the similarity evaluation (RQ4): build them, collect the answers.

  python scripts/similarity/judging.py sheets     one HTML page per judge
  python scripts/similarity/judging.py collect    judges' CSVs -> annotation/similarity/judged.csv
  python scripts/similarity/judging.py tiebreak   pages for a third judge where two disagree

The 20 frozen queries (annotation/similarity/queries.csv) are split into equal
blocks, one per judge, and each judge also gets the first query of the next
judge's block, so that one query per judge is judged twice for agreement.
The five results of a query are shown in a shuffled order without their rank
or score. The pages hold ruling texts, so they are written to dataset/raw/
(not in git); the judges' CSVs hold only IDs and go into git.
See annotation/similarity/guidelines.md.
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/: paths and the stage packages
from paths import SIMILARITY, SIMILARITY_JUDGEMENTS, SIMILARITY_SHEETS
from text.rulings import rows, rulings

MANIFEST = SIMILARITY / "queries.csv"
JUDGED = SIMILARITY / "judged.csv"
JUDGES = {"diogo": "Diogo", "flavia": "Flávia", "miguel": "Miguel", "matilda": "Matilda"}
FIELDS = ["query_id", "query_url", "rank", "result_id", "result_url", "cosine",
          "judge", "relevant", "round", "note"]
SEED = 42


def manifest():
    """Read the frozen judging sheet, annotation/similarity/queries.csv.

    Returns: (the 100 query-result pairs, the 20 query ids in order).
    Calls: rows() (rulings.py).
    Called by: sheets(), read_votes() and collect().
    """
    pairs = rows(MANIFEST)
    queries = list(dict.fromkeys(r["query_id"] for r in pairs))
    return pairs, queries


def plan(queries, judges):
    """Queries per judge: an equal block, plus the first query of the next block.

    Returns: {judge: list of query ids}.
    Called by: sheets(), to build each judge's page, and collect(), to check that each
      judge judged all their pairs.
    """
    if len(queries) % len(judges):
        raise ValueError(f"{len(queries)} queries cannot be split equally among {len(judges)} judges")
    size = len(queries) // len(judges)
    blocks = [queries[i * size:(i + 1) * size] for i in range(len(judges))]
    order = {q: i for i, q in enumerate(queries)}
    assigned = {}
    for i, judge in enumerate(judges):
        extra = [blocks[(i + 1) % len(judges)][0]] if len(judges) > 1 else []
        assigned[judge] = sorted(blocks[i] + extra, key=order.get)
    return assigned


def texts(ids):
    """Get the summary, date and URL of the given rulings from the corpus, for the judging
    pages.

    Returns: {id: {'summary', 'date', 'url'}}; raises an error if a ruling is missing.
    Calls: rulings() (rulings.py).
    Called by: sheets() and tiebreak().
    """
    found = {}
    for r in rulings():
        if r["id"] in ids:
            found[r["id"]] = {"summary": (r.get("summary") or "").strip(),
                              "date": r.get("decision_date", ""), "url": r.get("url", "")}
            if len(found) == len(ids):
                break
    missing = ids - found.keys()
    if missing:
        raise ValueError(f"{len(missing)} rulings of the sheet are missing from dataset/jtrp.json")
    return found


def write_page(judge, round_, pairs, corpus, path):
    """Write one judge's HTML page with their queries and results, in a shuffled order
    without scores; answers are saved in the browser and downloaded as
    judgements_<judge>.csv.

    Called by: sheets(), for the first round, and tiebreak(), for the deciding votes.
    """
    by_query = defaultdict(list)
    for p in pairs:
        by_query[p["query_id"]].append(p)
    data = []
    for qid, results in by_query.items():
        results = sorted(results, key=lambda p: int(p["rank"]))
        random.Random(f"{SEED}-{qid}").shuffle(results)  # hide the ranking
        data.append({
            "query_id": qid, **corpus[qid],
            "results": [{"rank": p["rank"], "result_id": p["result_id"], **corpus[p["result_id"]]}
                        for p in results],
        })
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = (TEMPLATE.replace("__NAME__", JUDGES.get(judge, judge))
            .replace("__JUDGE__", judge).replace("__ROUND__", round_)
            .replace("__TIEBREAK__", " (deciding votes)" if round_ != "1" else "")
            .replace("__DATA__", payload))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    print(f"{path}  ({len(data)} queries, {sum(len(q['results']) for q in data)} pairs)")


def sheets(judges):
    """Write one judging page per judge in dataset/raw/similarity/ (not in git: the pages
    hold ruling texts).

    Calls: manifest(), texts(), plan() and write_page().
    Called by: main(), for `judging.py sheets`.
    """
    pairs, queries = manifest()
    corpus = texts({p["query_id"] for p in pairs} | {p["result_id"] for p in pairs})
    for judge, assigned in plan(queries, judges).items():
        mine = [p for p in pairs if p["query_id"] in assigned]
        write_page(judge, "1", mine, corpus, SIMILARITY_SHEETS / f"{judge}.html")
    twice = Counter(q for qs in plan(queries, judges).values() for q in qs)
    print(f"{sum(v > 1 for v in twice.values())} queries are judged twice, for agreement")


def read_votes(judges):
    """Read and check every judge's CSV in annotation/similarity/judgements/: each pair
    must be on the frozen sheet, the judge known and the answer 0 or 1, and no judge may
    judge a pair twice in the same round.

    Returns: (pairs of the sheet, valid votes, list of problems).
    Calls: manifest() and rows() (rulings.py).
    Called by: collect() and tiebreak().
    """
    pairs, _ = manifest()
    by_key = {(p["query_id"], p["rank"]): p for p in pairs}
    votes, problems, seen = [], [], set()
    for path in sorted(SIMILARITY_JUDGEMENTS.glob("*.csv")):
        for r in rows(path):
            key = r["query_id"], r["rank"]
            ref = by_key.get(key)
            where = f"{path.name}: query {r['query_id'][:8]} rank {r['rank']}"
            if ref is None or ref["result_id"] != r["result_id"]:
                problems.append(f"{where}: not a pair of the frozen sheet")
            elif r["judge"] not in judges:
                problems.append(f"{where}: unknown judge {r['judge']!r}")
            elif r["relevant"] == "":
                continue  # not answered yet: reported as missing
            elif r["relevant"] not in {"0", "1"}:
                problems.append(f"{where}: relevant must be 0 or 1")
            elif (key, r["judge"], r.get("round") or "1") in seen:
                problems.append(f"{where}: judged twice by {r['judge']} in the same round")
            else:
                # A judge may cast the deciding vote on a pair they judged in round 1,
                # when no other judge is left (reported in the paper).
                seen.add((key, r["judge"], r.get("round") or "1"))
                votes.append({k: ref[k] for k in FIELDS[:6]} | {
                    "judge": r["judge"], "relevant": r["relevant"],
                    "round": r.get("round") or "1", "note": (r.get("note") or "").strip()})
    return pairs, votes, problems


def ties(votes):
    """Find the pairs with as many 1s as 0s.

    Returns: a sorted list of (query id, rank) that need a deciding vote.
    Called by: collect(), to report them, and tiebreak(), to build the pages for the
      deciding votes.
    """
    split = defaultdict(list)
    for v in votes:
        split[v["query_id"], v["rank"]].append(int(v["relevant"]))
    return sorted(k for k, ratings in split.items() if 2 * sum(ratings) == len(ratings))


def collect(judges):
    """Merge every judge's CSV into annotation/similarity/judged.csv and report how many
    pairs each judge has done and how many are tied. Writes nothing if there are
    problems.

    Calls: read_votes(), manifest(), plan() and ties().
    Called by: main(), for `judging.py collect`.
    """
    pairs, votes, problems = read_votes(judges)
    if problems:
        print("\n".join(problems))
        sys.exit(f"{len(problems)} problems: nothing written")
    _, queries = manifest()
    done = {(v["query_id"], v["rank"], v["judge"]) for v in votes}
    complete = True
    for judge, assigned in plan(queries, judges).items():
        todo = [(p["query_id"], p["rank"]) for p in pairs if p["query_id"] in assigned]
        n = sum((q, r, judge) in done for q, r in todo)
        complete &= n == len(todo)
        print(f"{judge:10} {n:3} / {len(todo)} judged")
    order = {(p["query_id"], p["rank"]): i for i, p in enumerate(pairs)}
    votes.sort(key=lambda v: (order[v["query_id"], v["rank"]], v["round"] != "1", v["judge"]))
    with JUDGED.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(votes)
    print(f"{JUDGED}: {len(votes)} judgements")
    tied = ties(votes)
    if tied:
        print(f"{len(tied)} pairs are tied: run `judging.py tiebreak` for a deciding vote")
    elif complete:
        print("complete: run similarity.py --evaluate", JUDGED.relative_to(SIMILARITY.parent.parent))


def tiebreak(judges):
    """For each tied pair, choose a judge who has not seen that query (spreading the work)
    and write their tiebreak page.

    Calls: read_votes(), ties(), texts() and write_page().
    Called by: main(), for `judging.py tiebreak`.
    """
    pairs, votes, problems = read_votes(judges)
    if problems:
        sys.exit("run `judging.py collect` first and fix the problems it lists")
    tied = ties(votes)
    if not tied:
        print("no tied pairs")
        return
    voters = defaultdict(set)
    for v in votes:
        voters[v["query_id"]].add(v["judge"])
    load = Counter()
    chosen = defaultdict(list)
    for qid, rank in tied:
        eligible = [j for j in judges if j not in voters[qid]]
        if not eligible:
            sys.exit(f"every judge has already seen query {qid}: settle it by discussion")
        judge = min(eligible, key=lambda j: (load[j], judges.index(j)))
        load[judge] += 1
        chosen[judge].append((qid, rank))
    by_key = {(p["query_id"], p["rank"]): p for p in pairs}
    corpus = texts({q for q, _ in tied} | {by_key[k]["result_id"] for k in tied})
    for judge, keys in chosen.items():
        write_page(judge, "tiebreak", [by_key[k] for k in keys], corpus,
                   SIMILARITY_SHEETS / f"{judge}_tiebreak.html")


def main():
    """Command line: `sheets`, `collect` or `tiebreak`.

    Calls: sheets(), collect() or tiebreak().
    Called by: the command line (python scripts/similarity/judging.py ...).
    """
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("command", choices=["sheets", "collect", "tiebreak"])
    cli.add_argument("--judges", nargs="+", default=list(JUDGES), help="judge IDs, in block order")
    args = cli.parse_args()
    {"sheets": sheets, "collect": collect, "tiebreak": tiebreak}[args.command](args.judges)


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Similar rulings: __NAME____TIEBREAK__</title>
<style>
  :root { --bg:#f6f5f2; --card:#fff; --ink:#1d1d1b; --muted:#6b6a66; --line:#e2e0da;
          --accent:#1f5f8b; --yes:#2e7d4f; --no:#a3402e; --soft:#eef3f7; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#161615; --card:#21211f; --ink:#ecebe7; --muted:#a09e98; --line:#363532;
            --accent:#7db3d8; --yes:#7cc49a; --no:#e08a78; --soft:#1e2a33; } }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--ink);
         font:16px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }
  header { position:sticky; top:0; z-index:2; background:var(--card); border-bottom:1px solid var(--line);
           padding:.7rem 1.2rem; display:flex; gap:1rem; align-items:center; flex-wrap:wrap; }
  header h1 { font-size:1.05rem; margin:0; flex:1; }
  .bar { width:180px; height:8px; background:var(--line); border-radius:4px; overflow:hidden; }
  .bar span { display:block; height:100%; background:var(--accent); width:0; transition:width .2s; }
  #count { font-variant-numeric:tabular-nums; color:var(--muted); font-size:.9rem; }
  button { font:inherit; font-size:.9rem; padding:.45rem .9rem; border-radius:6px; cursor:pointer;
           border:1px solid var(--accent); background:var(--accent); color:var(--card); }
  main { max-width:920px; margin:0 auto; padding:1.2rem; }
  details.guide { background:var(--card); border:1px solid var(--line); border-radius:8px;
                  padding:.8rem 1.1rem; margin-bottom:1.5rem; }
  details.guide summary { cursor:pointer; font-weight:600; }
  section.query { margin:2rem 0 3rem; }
  .qhead { display:flex; justify-content:space-between; align-items:baseline; gap:1rem;
           border-bottom:2px solid var(--ink); padding-bottom:.3rem; margin-bottom:.8rem; }
  .qhead h2 { font-size:1.1rem; margin:0; }
  .meta { color:var(--muted); font-size:.85rem; }
  .meta a { color:var(--accent); }
  .text { white-space:pre-wrap; font-size:.95rem; }
  .qtext { background:var(--soft); border-radius:8px; padding:.9rem 1.1rem; margin-bottom:1.2rem; }
  .result { background:var(--card); border:1px solid var(--line); border-left:4px solid var(--line);
            border-radius:8px; padding:.9rem 1.1rem; margin:.9rem 0; }
  .result.r1 { border-left-color:var(--yes); }
  .result.r0 { border-left-color:var(--no); }
  .rhead { display:flex; justify-content:space-between; gap:1rem; margin-bottom:.4rem; }
  .rhead strong { font-size:.95rem; }
  .text.clip { max-height:16rem; overflow:auto; }
  .answer { display:flex; gap:1.2rem; flex-wrap:wrap; align-items:center; margin-top:.7rem;
            padding-top:.6rem; border-top:1px dashed var(--line); }
  .answer label { cursor:pointer; }
  .answer input[type=text] { flex:1; min-width:200px; font:inherit; font-size:.9rem; padding:.3rem .5rem;
                             border:1px solid var(--line); border-radius:5px; background:var(--bg); color:var(--ink); }
  table { border-collapse:collapse; font-size:.88rem; margin:.5rem 0; }
  td, th { border:1px solid var(--line); padding:.25rem .5rem; text-align:left; vertical-align:top; }
</style>
</head>
<body>
<header>
  <h1>Similar rulings: __NAME____TIEBREAK__</h1>
  <div class="bar"><span id="fill"></span></div>
  <span id="count"></span>
  <button id="download">Download judgements</button>
</header>
<main>
<details class="guide" open>
  <summary>How to judge (full rules: annotation/similarity/guidelines.md)</summary>
  <p>For each query, the search returned five earlier rulings, shown here in a
  <strong>shuffled order</strong>, without their scores. For each one, answer:
  <em>does it decide the same legal question as the query, so that a lawyer working on
  the query would want to read it?</em></p>
  <ul>
    <li><strong>1</strong>: it decides at least one of the <em>main</em> legal questions of the query
    (same rule or institute, same kind of situation). A different outcome still counts.</li>
    <li><strong>0</strong>: anything else, including a ruling that shares only the area of law, the code,
    the type of procedure or general vocabulary.</li>
  </ul>
  <table>
    <tr><th>Query</th><th>Result</th><th></th></tr>
    <tr><td>limitation of loan instalments</td><td>limitation of loan instalments</td><td>1</td></tr>
    <tr><td>limitation of loan instalments</td><td>limitation of a claim for damages</td><td>0</td></tr>
    <tr><td>dismissal for just cause (theft)</td><td>dismissal for just cause (absences)</td><td>1</td></tr>
    <tr><td>eviction for non-payment</td><td>res judicata in a lease action</td><td>0</td></tr>
  </table>
  <p><strong>Method.</strong> Write down every question the query decided, one per numbered
  point ("the court decided whether&hellip;"). Then read <em>every</em> point of each result,
  including the last ones (long boxes scroll). If one such sentence fits both rulings &rarr; 1;
  if you can only say "both are about X" &rarr; 0. Quick check: look for the query's article
  numbers and key terms in the result.</p>
  <table>
    <tr><th>Looks alike, but <strong>0</strong></th><th>Looks different, but <strong>1</strong></th></tr>
    <tr><td><b>Shared term</b>: same phrase, different question
      (<i>valores mobiliários</i> in a case on bearer shares and in one on a bank's duty to inform)</td>
      <td><b>Different facts</b>: a gym and an angle grinder, both judged as "dangerous activity"
      under art. 493(2) CC</td></tr>
    <tr><td><b>Same theme</b>: "both are about who the shareholder is"</td>
      <td><b>Different outcome</b>: dangerous in one, not dangerous in the other</td></tr>
    <tr><td><b>Same law, other article</b>: how a court decides vs. the deadline to appeal</td>
      <td><b>Same rule, other number</b>: old art. 198 CPC = current art. 191 CPC</td></tr>
    <tr><td><b>General principles</b>: defence rights, fair trial, <i>contraditório</i></td>
      <td><b>One point only</b>: a long result on other subjects with one matching point</td></tr>
    <tr><td><b>Boilerplate</b>: "(Sumário da responsabilidade do Relator)"</td><td></td></tr>
  </table>
  <p><strong>Notes</strong> (optional, but they help the paper): add one to each 0 whose cause you
  can name and to each borderline or surprising 1, starting with a tag:
  <code>[shared term]</code> <code>[same theme]</code> <code>[same law, other article]</code>
  <code>[general principles]</code> <code>[boilerplate]</code> <code>[unrelated]</code>
  <code>[equivalent rule]</code> <code>[borderline]</code>.</p>
  <p>At most 2&ndash;3 minutes per result; open the full text only if a summary is too short.
  <strong>Work alone, without AI assistants</strong>, and don't discuss the rulings until everyone
  has handed in. Answers are saved in this browser as you go. When all are done, press
  <strong>Download judgements</strong> and send the file.</p>
</details>
<div id="queries"></div>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const JUDGE = "__JUDGE__", ROUND = "__ROUND__";
const DATA = JSON.parse(document.getElementById("data").textContent);
const KEY = "similarity-judging:" + JUDGE + ":" + ROUND;
const state = JSON.parse(localStorage.getItem(KEY) || "{}");
const total = DATA.reduce((n, q) => n + q.results.length, 0);

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v; else node.setAttribute(k, v);
  }
  for (const c of children) node.append(c);
  return node;
}
function link(url) { return el("a", {href: url, target: "_blank", rel: "noopener"}, "full text on dgsi.pt"); }

function progress() {
  const n = Object.values(state).filter(s => s.relevant === "0" || s.relevant === "1").length;
  document.getElementById("count").textContent = n + " / " + total + " judged";
  document.getElementById("fill").style.width = (100 * n / total) + "%";
}
function save() { localStorage.setItem(KEY, JSON.stringify(state)); progress(); }

const root = document.getElementById("queries");
DATA.forEach((q, qi) => {
  const section = el("section", {class: "query"},
    el("div", {class: "qhead"},
      el("h2", {}, "Query " + (qi + 1) + " of " + DATA.length),
      el("span", {class: "meta"}, q.date + " · ", link(q.url))),
    el("div", {class: "qtext text"}, q.summary || "(no summary: open the full text)"));
  q.results.forEach((r, ri) => {
    const id = q.query_id + "|" + r.rank;
    const s = state[id] || (state[id] = {relevant: "", note: ""});
    const box = el("div", {class: "result" + (s.relevant ? " r" + s.relevant : "")});
    const answer = el("div", {class: "answer"});
    for (const [value, text] of [["1", "1 · same legal question"], ["0", "0 · different question"]]) {
      const input = el("input", {type: "radio", name: id, value});
      input.checked = s.relevant === value;
      input.addEventListener("change", () => { s.relevant = value; box.className = "result r" + value; save(); });
      answer.append(el("label", {}, input, " " + text));
    }
    const note = el("input", {type: "text", placeholder: "note (optional)"});
    note.value = s.note;
    note.addEventListener("input", () => { s.note = note.value; save(); });
    answer.append(note);
    box.append(
      el("div", {class: "rhead"},
        el("strong", {}, "Result " + "ABCDE"[ri]),
        el("span", {class: "meta"}, r.date + " · ", link(r.url))),
      el("div", {class: "text clip"}, r.summary || "(no summary: open the full text)"),
      answer);
    section.append(box);
  });
  root.append(section);
});
progress();

document.getElementById("download").addEventListener("click", () => {
  const missing = total - Object.values(state).filter(s => s.relevant).length;
  if (missing && !confirm(missing + " results are not judged yet. Download anyway?")) return;
  const quote = v => '"' + String(v).replace(/"/g, '""') + '"';
  const lines = [["query_id", "rank", "result_id", "judge", "relevant", "round", "note"].join(",")];
  for (const q of DATA) {
    for (const r of [...q.results].sort((a, b) => a.rank - b.rank)) {
      const s = state[q.query_id + "|" + r.rank] || {relevant: "", note: ""};
      lines.push([q.query_id, r.rank, r.result_id, JUDGE, s.relevant, ROUND, s.note].map(quote).join(","));
    }
  }
  const blob = new Blob([lines.join("\n") + "\n"], {type: "text/csv"});
  const a = el("a", {href: URL.createObjectURL(blob),
    download: "judgements_" + JUDGE + (ROUND === "1" ? "" : "_tiebreak") + ".csv"});
  document.body.append(a); a.click(); a.remove();
});
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
