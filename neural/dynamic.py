"""Segment recurrence for JARVIS. The original Decoder parameter layout is unchanged."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from neural.transformer import Decoder
from neural.tokenizer import Tokenizer


@dataclass(frozen=True)
class Memory:
    past: tuple
    position: int


class DynamicDecoder(Decoder):
    def stream(self, ids, state=None, *, limit=64, detach=True, features=False):
        """One continuous lane per batch row. Never reuse state across documents."""
        capacity = self.config["context"]
        if ids.ndim != 2 or not ids.numel() or not 0 <= limit < capacity:
            raise ValueError("Expected nonempty batch and 0 <= limit < context")
        batch, n = ids.shape
        offset = 0 if state is None else state.position
        if n > capacity-limit:
            raise ValueError("Shorten segment or memory")
        pos = (torch.arange(n, device=ids.device)+offset) % capacity
        x = self.token(ids) + self.position(pos)
        new = []
        if state is not None and len(state.past) != len(self.blocks):
            raise ValueError("Incompatible layer count")
        for i, layer in enumerate(self.blocks):
            q = layer.norm1(x)
            old = q[:, :0] if state is None else state.past[i]
            if old.shape[0] != batch or old.size(1)>limit or old.device != ids.device:
                raise ValueError("Reset state when changing lanes, capacity or device")
            kv = torch.cat((old, q), dim=1)
            # Only the queries in this segment are recomputed.
            mask = torch.ones(n,kv.size(1),device=x.device,dtype=torch.bool).triu(old.size(1)+1)
            h = layer.self_attn(q,kv,kv,attn_mask=mask,need_weights=False)[0]
            x = x + layer.dropout1(h)
            h = layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm2(x)))))
            x = x + layer.dropout2(h)
            keep = kv[:, max(0,kv.size(1)-limit):]
            new.append((keep.detach() if detach else keep).clone())
        z = self.norm(x)
        result = z if features else F.linear(z,self.token.weight)
        return result, Memory(tuple(new), (offset+n) % capacity)


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = DynamicDecoder(**ck["config"])
    weights = dict(ck["weights"] if "weights" in ck else ck["state"])
    if "route.weight" in weights:
        import warnings
        warnings.warn("Loading only the decoder. The separate V33 routing head stays in the original file.")
        del weights["route.weight"], weights["route.bias"]
    net.load_state_dict(weights, strict=True)
    if len(ck["words"])+259 > net.config["vocab"]:
        raise ValueError("Tokenizer does not match embedding capacity")
    return net.eval(), Tokenizer(ck["words"])


class Session:
    """One private session. Typed text alone can never change the correction bank."""
    def __init__(self, model, tokenizer, limit=64):
        if model.training:
            raise ValueError("Use model.eval()")
        if not 0 < limit < model.config["context"]:
            raise ValueError("Choose a smaller positive memory")
        self.model, self.tok, self.limit = model, tokenizer, limit
        self.reset()

    def reset(self):
        self.state = self.last = None
        self.edits = []

    @torch.no_grad()
    def read(self, text):
        ids = self.tok.encode(text)
        if self.state is None:
            ids.insert(0,self.tok.bos)
        if not ids:
            raise ValueError("Empty continuation")
        span = self.model.config["context"]-self.limit
        for j in range(0,len(ids),span):
            self._push(ids[j:j+span])
        return self.scores()

    def _push(self, ids):
        x = torch.tensor([ids],device=self.model.token.weight.device)
        z,self.state = self.model.stream(x,self.state,limit=self.limit,features=True)
        self.last = z[0,-1].clone()

    @torch.no_grad()
    def scores(self, hidden=None):
        z = self.last if hidden is None else hidden
        if z is None:
            raise ValueError("Read a prompt first")
        logits = F.linear(z,self.model.token.weight)[:259+len(self.tok.words)].float()
        logits[:2] = -torch.inf
        for key,token,gain in self.edits:
            sim = F.cosine_similarity(z.float(),key.float(),dim=0)
            logits[token] += gain*((sim-.995)/.005).clamp(0,1)
        return logits

    @torch.no_grad()
    def correct_next(self, verified_text):
        """Bounded one-token delta update. Caller supplies a verified label."""
        tokens = self.tok.encode(verified_text)
        if len(tokens)!=1 or len(self.edits)>=32:
            raise ValueError("Use one tokenizer token and at most 32 corrections")
        token = tokens[0]
        scores = self.scores()
        if scores.argmax().item()==token:
            return "already correct"
        gain = float(scores.max()-scores[token])+1
        self.edits.append((self.last.clone(),token,gain))
        if any(self.scores(k).argmax().item()!=t for k,t,_ in self.edits):
            self.edits.pop()
            return "rejected"
        return "accepted"

    @torch.no_grad()
    def reply(self, question, length=24):
        self.read(question+"\n")
        output = []
        for _ in range(length):
            token = int(self.scores().argmax())
            self._push([token])
            if token == self.tok.eos:
                break
            output.append(token)
        return self.tok.decode(output)
