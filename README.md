# project-IIA

# Dataset

The corpus is scraped directly from the DGSI legal databases (www.dgsi.pt):
rulings of the Tribunal da Relação do Porto (`jtrp`) from 2022-01-01 to
2026-10-31, with metadata, summary (Sumário) and full text (Texto Integral).

```bash
pip install -r requirements.txt
python dataset/scrape_dgsi.py            # ~10k rulings, ~3 h at 1 request/s
```

It writes, inside `dataset/`:

| File | Content | In git? |
|---|---|---|
| `jtrp_index.csv` | id, date, case number and URL of every ruling in range | yes |
| `raw/jtrp/html/` | the downloaded pages (cache; a rerun only fetches what is missing) | no |
| `jtrp.json` | list of rulings, all fields parsed (indented JSON) | no |

Useful options: `--limit 20` (quick test), `--parse-only` (rebuild the JSON
from the cache, no network), `--date-from/--date-to`, `--delay`, `--reindex`.
Run `python dataset/scrape_dgsi.py -h` for the full list.

The raw data is not redistributed in this repository; the script rebuilds it.
