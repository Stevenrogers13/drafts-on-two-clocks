import math, time
import torch

# Judges' warm-up: two short requests at time zero, 3 tokens each
WARMUP = [
    dict(request_id="w0", arrival_ms=0, prompt_ids=[17] * 32,  output_tokens=3),
    dict(request_id="w1", arrival_ms=0, prompt_ids=[21] * 160, output_tokens=3),
]

def p95(values):
    """Nearest-rank p95: sort, take the value at position ceil(0.95 * n)."""
    s = sorted(values)
    return s[math.ceil(0.95 * len(s)) - 1]

def replay(make_engine, requests, pressure=False):
    """Run one workload with a fresh engine and record every commit time."""
    engine = make_engine()
    order = {r["request_id"]: i for i, r in enumerate(requests)}
    steady = {r["request_id"] for r in requests if r.get("steady")}
    sort_key = lambda r: (r["arrival_ms"], order[r["request_id"]])

    # In pressure mode, non-steady requests are held back until the trigger
    held = [r for r in requests if pressure and r["request_id"] not in steady]
    pending = sorted((dict(r) for r in requests
                      if not (pressure and r["request_id"] not in steady)), key=sort_key)

    budget = {r["request_id"]: r["output_tokens"] for r in requests}
    scheduled = {r["request_id"]: r["arrival_ms"] for r in requests}
    commits = {rid: [] for rid in budget}     # commit times (ms)
    tokens = {rid: [] for rid in budget}      # emitted token ids
    released, state = set(), {"trigger": None}

    clock0 = time.perf_counter()
    now = lambda: (time.perf_counter() - clock0) * 1000

    def emit(rid, tok):
        t = now()                             # timestamp the moment of commit
        commits[rid].append(t)
        tokens[rid].append(tok)
        # Trigger: first time any steady stream commits its 4th token
        if pressure and state["trigger"] is None and rid in steady and len(commits[rid]) == 4:
            state["trigger"] = t
            for h in held:
                h = dict(h)
                h["arrival_ms"] = t + h["arrival_ms"]
                scheduled[h["request_id"]] = h["arrival_ms"]
                pending.append(h)
            pending.sort(key=sort_key)

    def finished():
        return all(len(commits[r]) == budget[r] for r in budget)

    while not finished():
        t = now()
        due = [r for r in pending if r["arrival_ms"] <= t]
        pending[:] = [r for r in pending if r["arrival_ms"] > t]
        busy = any(len(commits[r]) < budget[r] for r in released)
        if not due and not busy:                       # nothing to do: wait for next release
            if not pending:
                raise RuntimeError("driver stuck: no work and nothing pending")
            time.sleep(max(0.0, (pending[0]["arrival_ms"] - t) / 1000 - 0.0005))
            continue
        for r in due:
            released.add(r["request_id"])
        # the engine never sees the 'steady' label
        engine.step([{k: v for k, v in r.items() if k != "steady"} for r in due], emit)

    return dict(token_ids=tokens, scheduled_arrival_ms=scheduled, commit_ms=commits)

def run_trial(make_engine, requests, pressure=False):
    """Warm up, reset GPU memory counter, then run one timed replay."""
    replay(make_engine, WARMUP)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    res = replay(make_engine, requests, pressure)
    res["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    return res

def summarize(res, requests):
    """The numbers the judges look at."""
    ttft = [c[0] - res["scheduled_arrival_ms"][rid] for rid, c in res["commit_ms"].items()]
    out = dict(
        p95_ttft_ms=p95(ttft),
        makespan_ms=max(c[-1] for c in res["commit_ms"].values())
                    - min(res["scheduled_arrival_ms"].values()),
    )
    steady = [r["request_id"] for r in requests if r.get("steady")]
    if steady:   # worst gap between consecutive tokens, per steady stream
        worst = []
        for rid in steady:
            c = res["commit_ms"][rid]
            worst.append(max(b - a for a, b in zip(c, c[1:])))
        out["p95_worst_gap_ms"] = p95(worst)
    return out
