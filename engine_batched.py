import torch
import torch.nn.functional as F
from transformers import DynamicCache
from engine_baseline import BaselineEngine, Req, CHUNK

TIE_MARGIN = 0.05                          # if top-2 logits are closer than this, redo the step alone
stats = {"tie_fallbacks": 0, "writer_steps": 0, "log": []}   # counters, so we can see how often it triggers

class BatchedEngine(BaselineEngine):
    """Same as the baseline, except all writers share ONE model call per step."""

    @torch.no_grad()
    def _write_batch(self, writers, emit):
        dev = self.device
        lengths = [r.cache.get_seq_length() for r in writers]
        M, B = max(lengths), len(writers)

        # 1. glue everyone's notes together, padding shorter ones on the left
        layers = []
        for i in range(len(writers[0].cache)):
            ks, vs = [], []
            for r, n in zip(writers, lengths):
                k, v = r.cache.layers[i].keys, r.cache.layers[i].values
                if M - n:
                    k = F.pad(k, (0, 0, M - n, 0))
                    v = F.pad(v, (0, 0, M - n, 0))
                ks.append(k)
                vs.append(v)
            layers.append((torch.cat(ks), torch.cat(vs)))
        bcache = DynamicCache(ddp_cache_data=layers)

        # 2. mask (1 = real, 0 = filler), each user's own position, one token per user
        mask = torch.zeros(B, M + 1, dtype=torch.long, device=dev)
        for u, n in enumerate(lengths):
            mask[u, M - n:] = 1
        pos = torch.tensor(lengths, device=dev).unsqueeze(1)
        cur = torch.tensor([[r.last_tok] for r in writers], device=dev)

        # 3. ONE model call for everybody
        out = self.model(cur, past_key_values=bcache, attention_mask=mask,
                         position_ids=pos, use_cache=True)
        logits = out.logits[:, -1].float()                      # [users, vocab]
        top2 = logits.topk(2, dim=-1).values
        gaps = (top2[:, 0] - top2[:, 1]).tolist()               # how close is the runner-up?
        toks = logits.argmax(-1).tolist()

        # 4. per user: cut notes back out, or redo alone if it was a near-tie
        new = out.past_key_values
        for u, r in enumerate(writers):
            stats["writer_steps"] += 1
            if gaps[u] < 1.0:
                stats["log"].append((r.rid, r.emitted, round(gaps[u], 4), gaps[u] < TIE_MARGIN))
            if gaps[u] < TIE_MARGIN:
                stats["tie_fallbacks"] += 1
                solo_logits, r.cache = self._run([r.last_tok], r.cache)   # baseline path, one user
                tok = int(solo_logits.argmax())
            else:
                n = lengths[u] + 1
                r.cache = DynamicCache(ddp_cache_data=[
                    (l.keys[u:u + 1, :, M + 1 - n:, :], l.values[u:u + 1, :, M + 1 - n:, :])
                    for l in new.layers])
                tok = toks[u]
            r.last_tok = tok
            r.emitted += 1
            emit(r.rid, tok)

    def step(self, arrivals, emit):
        for a in arrivals:
            self.waiting.append(Req(a["request_id"], a["prompt_ids"], a["output_tokens"]))
        while self.waiting and len(self.active) < self.max_active:
            self.active.append(self.waiting.pop(0))

        writers = [r for r in self.active if r.read == len(r.prompt)]
        if writers:
            self._write_batch(writers, emit)

        readers = [r for r in self.active if r.read < len(r.prompt)]
        if readers:
            r = readers[0]
            chunk = r.prompt[r.read : r.read + CHUNK]
            logits, r.cache = self._run(chunk, r.cache)
            r.read += len(chunk)
            if r.read == len(r.prompt):
                r.last_tok = int(logits.argmax())
                r.emitted += 1
                emit(r.rid, r.last_tok)

        self.active = [r for r in self.active if r.emitted < r.out_n]
