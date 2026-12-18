# LLM–ALC for production–logistics scheduling

Reproduce the selected PLaSS experiments with Python 3.11. Replay runs locally without an API key.

```sh
python -m pip install -r requirements.txt
python run.py --check
python run.py --demo
python run.py --orders 20 --case I1 --seed 31002
python run.py --orders 20 --case I1 --seed 31001 --omit Dispatch
python run.py --orders 10 --case I3 --seed 31005 --method rule_alc
```

## Files

| Folder | Contents |
| --- | --- |
| `prompts/` | System prompts, shared suffix, six assembly inputs and three first-round examples |
| `configs/` | Decoding settings, solver budgets, generation parameters and seeds |
| `artifacts/` | Business request, model outputs, verified GA and ALNS adapters |
| `data/` | 27 selected benchmark instances from Tables 4–5 |
| `src/` | Solvers, five coordination methods, validation and ablations |

## Results

| File | Study | Runs | Proposals |
| --- | --- | ---: | ---: |
| `results/demo.csv` | Section 5.2 | 1 | 21 |
| `results/main.csv` | Sections 5.3–5.4 | 135 | 2,165 |
| `results/ablation.csv` | Appendix | 90 | 1,147 |

The CSVs include adopted and declined adjustments only. Original round numbers are preserved. Replay uses unchanged controls in omitted rounds. Token counts and latency cover listed proposals only. The 20-order benchmark appears once.

- `phase` is S for structure or T for timing. `adopt` and feasibility flags use 1 for yes and 0 for no.
- `action` and `omit` identify proposed and disabled actions. Kit, Batch, Dispatch, Route, RhoUp and RhoDown denote kit synchronisation, batch merging, early or separate dispatch, route merging, and penalty increases or decreases. Order numbers appear in `o1`–`o6`.
- `ref`, `try` and `sel` identify the paired reference, proposed trial and selected schedule. Trial gaps measure maximum response differences in hours. The selected gap also includes deviations from the shared target.

## Model settings

The client appends `system_suffix.txt` to the system prompt and sends JSON input. The recorded API identifier was `deepseek-flash`. Temperature and top-p were omitted. The experiments used within-run feedback and an empty cross-task library. The offline experience prompt is included for reference.

The demo uses the generated adapters and preserves the original route focus. Benchmarks use built-in solvers and global route merging. Adapter inputs and integrity hashes reflect the cleaned code.

For new billable calls, set `DEEPSEEK_API_KEY` in the environment and add `--live`. Use `python run.py --live --build local_runs/build` to generate new adapters in a fresh directory.
