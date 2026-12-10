from dataclasses import dataclass
import torch

CHUNK = 128   # baseline reads prompts 128 tokens at a time

@dataclass
class Req:
    rid: str
    prompt: list          # prompt token ids
    out_n: int            # how many tokens we must produce
    read: int = 0         # prompt tokens read so far
    emitted: int = 0      # answer tokens sent so far
    last_tok: int = -1    # latest answer token (input for the next write call)
    cache: object = None  # this user's saved notes (KV cache)

class BaselineEngine:
    def __init__(self, context):
        self.model = context.target
        self.device = context.device
        self.max_active = context.max_active
        self.waiting = []   # arrived, not admitted yet
        self.active = []    # admitted, in admission order

    @property
    def has_work(self):
        return bool(self.waiting or self.active)

    @torch.no_grad()
    def _run(self, token_ids, cache):
        """One model call for ONE request. Returns (logits of last position, new cache)."""
        ids = torch.tensor([token_ids], device=self.device)
        out = self.model(ids, past_key_values=cache, use_cache=True)
        return out.logits[0, -1], out.past_key_values

    def step(self, arrivals, emit):
        # 1. new arrivals join the waiting line; admit in order, up to 8 active
        for a in arrivals:
            self.waiting.append(Req(a["request_id"], a["prompt_ids"], a["output_tokens"]))
        while self.waiting and len(self.active) < self.max_active:
            self.active.append(self.waiting.pop(0))

        # 2. WRITING: one call per user who finished reading (one token each)
        writers = [r for r in self.active if r.read == len(r.prompt)]
        for r in writers:
            logits, r.cache = self._run([r.last_tok], r.cache)
            r.last_tok = int(logits.argmax())
            r.emitted += 1
            emit(r.rid, r.last_tok)

        # 3. READING: one 128-token chunk for the oldest user still reading
        readers = [r for r in self.active if r.read < len(r.prompt)]
        if readers:
            r = readers[0]
            chunk = r.prompt[r.read : r.read + CHUNK]
            logits, r.cache = self._run(chunk, r.cache)
            r.read += len(chunk)
            if r.read == len(r.prompt):          # last chunk -> first answer token
                r.last_tok = int(logits.argmax())
                r.emitted += 1
                emit(r.rid, r.last_tok)

        # 4. finished users leave (and their notes are freed)
        self.active = [r for r in self.active if r.emitted < r.out_n]
