"""Reproduce results/practice.json: baseline, optimized and ablation, 3 trials each,
on the two public workloads (Burst and Streaming Pressure). Needs one Colab T4."""
import argparse, json, os, statistics, sys
from types import SimpleNamespace

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import driver, engine_baseline, submission

MODEL = "Qwen/Qwen2.5-1.5B"
REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
KEYS = ["peak_allocated_mib", "token_ids", "scheduled_arrival_ms", "commit_ms"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default="public-inputs.json")
    ap.add_argument("--out", default="results/practice.json")
    ap.add_argument("--trials", type=int, default=3)
    args = ap.parse_args()

    inputs = json.load(open(args.inputs))
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float16
    ).to("cuda").eval()
    ctx = SimpleNamespace(target=model, device="cuda", eos_id=tok.eos_token_id, max_active=8)

    makers = {
        "baseline": lambda: engine_baseline.BaselineEngine(ctx),
        "optimized": lambda: submission.make_engine(ctx, "optimized"),
        "ablation": lambda: submission.make_engine(ctx, "ablation"),
    }

    out = {
        "environment": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "target_revision": REVISION,
        },
        "workloads": {},
    }

    for wl, pressure in [("burst", False), ("pressure", True)]:
        reqs = inputs[wl]
        out["workloads"][wl] = {}
        reference = None
        for name, make in makers.items():
            trials, summaries, exact_flags = [], [], []
            for _ in range(args.trials):
                res = driver.run_trial(make, reqs, pressure)
                missing = [k for k in KEYS if k not in res]
                assert not missing, f"driver result lacks {missing}; has {list(res)}"
                trials.append({k: res[k] for k in KEYS})
                summaries.append(driver.summarize(res, reqs))
                if reference is None:
                    reference = res["token_ids"]          # first baseline trial
                exact_flags.append(all(reference[r] == res["token_ids"][r] for r in reference))
            out["workloads"][wl][name] = {"trials": trials}
            med = {k: round(statistics.median(s[k] for s in summaries), 1) for k in summaries[0]}
            print(f"{wl:9s} {name:9s} exact in {sum(exact_flags)}/{args.trials} trials | median {med}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w"))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
