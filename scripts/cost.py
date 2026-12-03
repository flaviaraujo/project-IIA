"""Time and peak memory of the stages whose cost the paper does not measure yet.

`classify.py test` measures the classification itself (results/classification/
test.json). This script runs the other stages the way the Makefile does, each
in its own process, and records wall-clock time and peak memory:

  topics             scripts/topics/topics.py (NMF for every candidate k)
  extraction         scripts/extraction/extract.py --evaluate (the 100 gold rulings)
  extraction-corpus  scripts/extraction/extract.py --corpus (every ruling)
  similarity         index the summaries and retrieve the 5 most similar
                     earlier rulings for every test ruling

Peak memory is the memory of the process and its child processes, sampled
every 0.1 s (on Windows, also the peak working set of each process). Times
include reading the corpus. Close other programs and keep the computer on
the charger while it runs. `topics` and `extraction` rewrite their own
results as they run (the same numbers, since their seeds are fixed): commit
only the cost files.
"""
import argparse
import json
import os
import platform
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/
from paths import EXTRACTION_DIR, GEN_DIR, RESULTS_COST, RESULTS_EXTRACTION, RESULTS_TOPICS, ROOT

STAGES = {
    "similarity": ["scripts/cost.py", "--bench-similarity"],
    "extraction": ["scripts/extraction/extract.py", "--evaluate"],
    "topics": ["scripts/topics/topics.py"],
    "extraction-corpus": ["scripts/extraction/extract.py", "--corpus"],
}


def bench_similarity(out: Path) -> None:
    """Child process of the `similarity` stage: index, then one query per test ruling.

    Writes the load, index and query times to the file `out`.
    Calls: summaries() (rulings.py), Search and Search.retrieve() (similarity.py).
    Called by: main(), when cost.py is run again by measure() with --bench-similarity,
      so its memory is measured in a process of its own.
    """
    from similarity.similarity import Search
    from text.rulings import summaries
    t0 = time.perf_counter()
    docs = summaries()
    t1 = time.perf_counter()
    engine = Search(docs)
    t2 = time.perf_counter()
    queries = [d for d in engine.docs if d["split"] == "test"]
    for q in queries:
        engine.retrieve(q, 5)
    t3 = time.perf_counter()
    out.write_text(json.dumps({
        "summaries": len(engine.docs), "queries": len(queries),
        "load_seconds": round(t1 - t0, 1), "index_seconds": round(t2 - t1, 1),
        "query_seconds": round(t3 - t2, 1),
        "ms_per_query": round(1000 * (t3 - t2) / max(1, len(queries)), 2)}), encoding="utf-8")


def measure(cmd: list[str]) -> dict:
    """Run cmd; wall time and peak memory of its process tree.

    Returns: {'returncode', 'seconds', 'peak_memory_mb'}.
    Called by: main(), once per stage, each stage running as a separate command.
    """
    t0 = time.perf_counter()
    proc = psutil.Popen(cmd, cwd=ROOT)
    peak_sum = peak_one = 0
    while proc.poll() is None:
        total = 0
        try:
            tree = [proc] + proc.children(recursive=True)
        except psutil.Error:
            tree = []
        for p in tree:
            try:
                mem = p.memory_info()
            except psutil.Error:
                continue
            total += mem.rss
            peak_one = max(peak_one, getattr(mem, "peak_wset", 0))
        peak_sum = max(peak_sum, total)
        time.sleep(0.1)
    return {"returncode": proc.returncode, "seconds": round(time.perf_counter() - t0, 1),
            "peak_memory_mb": round(max(peak_sum, peak_one) / 2 ** 20)}


def items(stage: str, details: dict) -> dict:
    """What each stage processed, read from its own output.

    Returns: {'rulings': number processed} (and ms per ruling for similarity).
    Called by: main(), to report the time per ruling.
    """
    if stage == "similarity":
        return {"rulings": details["queries"], "ms_per_ruling": details["ms_per_query"]}
    if stage == "extraction":
        return {"rulings": json.loads((RESULTS_EXTRACTION / "extraction.json")
                                      .read_text(encoding="utf-8"))["documents"]}
    if stage == "topics":
        return {"rulings": json.loads((RESULTS_TOPICS / "topics.json")
                                      .read_text(encoding="utf-8"))["civil_summaries"]}
    with (EXTRACTION_DIR / "rulings.jsonl").open(encoding="utf-8") as f:
        return {"rulings": sum(1 for _ in f)}


def hardware() -> dict:
    """Describe the computer: system, processor, logical cores, RAM and Python version.

    Returns: a dict, saved in cost.json so the times can be interpreted.
    Called by: main().
    """
    return {"system": f"{platform.system()} {platform.release()}", "machine": platform.machine(),
            "processor": platform.processor(), "logical_cores": os.cpu_count(),
            "ram_gb": round(psutil.virtual_memory().total / 2 ** 30),
            "python": platform.python_version()}


def duration(seconds: float) -> str:
    """Returns: a time for the LaTeX table, in seconds or minutes (e.g. 22\\,s, 2.2\\,min).
    Called by: table() and similarity_note().
    """
    if seconds < 10:
        return f"{seconds:.1f}\\,s"
    return f"{seconds:.0f}\\,s" if seconds < 120 else f"{seconds / 60:.1f}\\,min"


def memory(mb: int) -> str:
    """Returns: a memory size for the LaTeX table, in MB or GB.
    Called by: table().
    """
    return f"{mb}\\,MB" if mb < 1024 else f"{mb / 1024:.1f}\\,GB"


def thousands(n: int) -> str:
    """Returns: an integer with LaTeX thin spaces between the thousands.
    Called by: table() and similarity_note().
    """
    return f"{n:,}".replace(",", "\\,")


def similarity_note(info: dict) -> str:
    """Returns: a sentence for the table caption with the indexing and query times of the
      similarity search ('' if it was not measured).
    Calls: thousands() and duration().
    Called by: table().
    """
    s = info["stages"].get("similarity")
    if not s:
        return ""
    d = s["details"]
    return (f" For similarity, indexing the {thousands(d['summaries'])} summaries takes "
            f"{duration(d['index_seconds'])} and the {thousands(d['queries'])} queries "
            f"{duration(d['query_seconds'])}.")


def table(info: dict) -> None:
    """Write report/generated/tab_cost.tex: time, time per ruling and peak memory of each
    stage.

    Calls: duration(), memory(), thousands() and similarity_note().
    Called by: main(), after the measurements.
    """
    rows = {"topics": "Topics (NMF, all candidate $k$)",
            "extraction": "Extraction (gold sample)",
            "extraction-corpus": "Extraction (whole corpus)",
            "similarity": "Similarity (top 5, test rulings)"}
    hw = info["hardware"]
    body = []
    for stage, name in rows.items():
        s = info["stages"].get(stage)
        if not s:
            continue
        time_cell = duration(s["seconds"])
        per = s.get("ms_per_ruling")
        if per is None and stage == "extraction-corpus":
            per = round(1000 * s["seconds"] / max(1, s["rulings"]), 1)
        body.append(f"{name} & {thousands(s['rulings'])} & {time_cell} & "
                    f"{'--' if per is None else f'{per:.1f}' + chr(92) + ',ms'} & "
                    f"{memory(s['peak_memory_mb'])}\\\\")
    tex = ["\\begin{table}", "\\centering",
           f"\\caption{{Time and peak memory of the stages other than classification "
           f"(Table~\\ref{{tab:classification}}), measured with \\texttt{{scripts/cost.py}} on "
           f"{hw['system']}, {hw['logical_cores']} logical cores and {hw['ram_gb']}\\,GB of RAM. "
           f"Times include reading the corpus.{similarity_note(info)}}}",
           "\\label{tab:cost}", "\\small",
           "\\begin{tabular}{|l|r|l|r|r|}", "\\hline",
           "Stage & Rulings & Time & Per ruling & Peak memory\\\\", "\\hline", *body, "\\hline",
           "\\end{tabular}", "\\end{table}"]
    (GEN_DIR / "tab_cost.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def main():
    """Measure the time and peak memory of the topics, extraction and similarity stages,
    each in its own process, and write results/cost/cost.json and the table.

    Calls: measure(), items(), hardware() and table(); bench_similarity() when run as
      the similarity child process.
    Called by: the command line (python scripts/cost.py, make cost).
    """
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="*", metavar="stage",
                    help=f"stages to measure, among {', '.join(STAGES)} (default: all)")
    ap.add_argument("--bench-similarity", type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.bench_similarity:
        bench_similarity(args.bench_similarity)
        return
    unknown = [s for s in args.stages if s not in STAGES]
    if unknown:
        ap.error(f"unknown stage {unknown[0]!r}; choose among {', '.join(STAGES)}")
    path = RESULTS_COST / "cost.json"
    info = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"stages": {}}
    info["hardware"] = hardware()
    for stage in args.stages or STAGES:
        cmd = [sys.executable, *STAGES[stage]]
        details = {}
        with tempfile.TemporaryDirectory() as tmp:
            if stage == "similarity":
                cmd.append(str(Path(tmp) / "similarity.json"))
            print(f"== {stage}: {' '.join(STAGES[stage])}", flush=True)
            result = measure(cmd)
            if result["returncode"] != 0:
                sys.exit(f"{stage} failed (exit code {result['returncode']}); nothing recorded for it")
            if stage == "similarity":
                details = json.loads((Path(tmp) / "similarity.json").read_text(encoding="utf-8"))
        info["stages"][stage] = {"command": " ".join(STAGES[stage]),
                                 "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                 **result, **items(stage, details),
                                 **({"details": details} if details else {})}
        s = info["stages"][stage]
        print(f"   {s['seconds']:.0f} s, peak {s['peak_memory_mb']} MB, {s['rulings']} rulings", flush=True)
        RESULTS_COST.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        table(info)
    print(path.relative_to(ROOT), "and report/generated/tab_cost.tex")


if __name__ == "__main__":
    main()