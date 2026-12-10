# Drafts on Two Clocks: batched decoding scheduler

LLM inference scheduler for Qwen2.5-1.5B (FP16, pinned revision 8faed761d45a263340a0528343f099c05c9a4323) on one Colab T4.

## What is here
- `submission.py`: judge adapter, `make_engine(context, variant)` with "optimized" and "ablation"
- `engine_baseline.py`: reference FIFO engine (one model call per request per step)
- `engine_batched.py`: optimized engine (all decoding requests share one model call per step)
- `driver.py`: real-time replay driver and metric summary used for the practice runs
- `run_practice.py`: runs baseline, optimized and ablation, 3 trials each, on both public workloads
- `results/practice.json`: raw measurements from a Colab T4
- `report.pdf`: report

## Variants
- baseline: target-only reference engine
- optimized: batched decoding with a near-tie check (margin 0.05)
- ablation: the same engine with the near-tie check switched off (margin 0.0)

## Reproduce results/practice.json
On a Colab T4 with the event kit extracted at /content/drafts-on-two-clocks, run these three commands from this repository's root directory:

    python /content/drafts-on-two-clocks/benchmark/setup_t4.py
    python /content/drafts-on-two-clocks/benchmark/prepare_inputs.py --out public-inputs.json
    python run_practice.py --inputs public-inputs.json --out results/practice.json

The last command is the one that reproduces the results file (about 8 minutes on a T4).
Do not run other GPU work while it runs.
