# views: one runner for every workload's view comparison

Compares ways of cutting a document down before the model reads it ("views"), per query, on a fixed set of test
documents. Each row of the results spreadsheet is one query; each cell is one view.

| File | What it is |
|---|---|
| `menu.py` | The views, each with one fixed parameter: `full`, `head_1000`, `window_500`, `chunkjev_t0.5`, `section_n0` |
| `runner.py` | Phases `estimate`, `propose`, `score`, `run`, `report` for any workload (usage in its docstring) |
| `sections.py` | Headings and section extents for `section_n0` |
| `workloads/<name>.py` | One adapter per dataset: documents, queries, gold answers, scoring |

Jev chunking, requests and selection come from `docetl/retrieval/jev_chunks.py`, the same code as the
`jev_chunk_retrieve` operator.

## Reproduce a row

```bash
P=.venv/bin/python; S=experiments/sustainability-decomposition/views/runner.py; W=emissions; M=gemini/gemini-3.8-flash
$P -B $S $W estimate --model $M --views head_1000 window_500 chunkjev_t0.5 full                 # free
$P -B $S $W propose  --views window_500 --execute --max-usd 1                                     # keyword regex (3.5 Flash Lite)
$P -B $S $W score    --execute --max-usd 2                                                        # Jev scores every chunk
$P -B $S $W run      --model $M --views head_1000 window_500 chunkjev_t0.5 full --runs 1 --execute --max-usd 30
$P -B $S $W report   --model $M                                                                   # free: writes report_<model>.md
```

Spreadsheet cell = (quality, cost multiple) from `report_<model>.md`; the Full cell is (quality, full-text USD).
Every model and Jev response is cached on disk under `out/` (gitignored), so a rerun costs nothing.

Adapters here: `company` (queries `company_name`, `sector`), `emissions`, `assurance`, `targets` and `cuad`
(41 clause queries; first run `build_cuad_offsets.py` once). New workloads are run with this runner.

Where the current spreadsheet rows come from: company name, sector and the 41 CUAD rows were run with this runner
on gemini-3.8-flash. The emissions, assurance, materials and target deadlines rows were run earlier with
`new_workloads/test100_*.py` (gemini-3.8-flash, mean of 3 runs); their adapters here have not been run yet.

## Data (gitignored, not in the repository)

- Sustainability: `experiments/reasoning/data/test/sustainability*.json` and the matching
  `experiments/reasoning/data/sustainability_*_test_gt*.json`.
- CUAD: `experiments/reasoning/data/test/cuad.json` and `experiments/reasoning/data/CUAD-master_clauses.csv`.

## Add a workload

Add `workloads/<name>.py` with the interface in `runner.py`'s docstring: `NAME`, `OUT`, `QUALITY`, `docs(n)`,
`queries(spec)` (each `Query` names its Jev target: one evidence description), `gold(doc, query)`,
`score(query, answers, parsed)` and `quality(counts)`. `sustainability_common.py` holds what the Sustainability
adapters share. Then run the phases above with `W=<name>`.
