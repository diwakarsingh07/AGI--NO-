"""CPU greedy continuations for the existing causal pre-norm Decoder."""

import torch
from torch.nn import functional as F


@torch.inference_mode()
def greedy(model, tok, rows, limit):
    """Prefill once. Mask padded prompt positions in all incremental attention."""
    if model.training or not rows or not all(rows) or limit < 1:
        raise ValueError("Expected an evaluation model and nonempty input")
    b = len(rows)
    n = max(map(len, rows))
    if n + limit > model.config["context"]:
        raise ValueError("Prompt exceeds model context")
    lengths = torch.tensor(list(map(len, rows)))
    ids = torch.tensor([row + [tok.pad] * (n - len(row)) for row in rows])
    valid = torch.arange(n + limit)[None, :] < lengths[:, None]
    valid[:, n:] = True
    pos = torch.arange(n)
    memory = []
    done = torch.zeros(b, dtype=torch.bool)
    results = [[] for _ in rows]
    for turn in range(limit):
        x = model.token(ids) + model.position(pos)
        for layer, block in enumerate(model.blocks):
            attn = block.self_attn
            heads = attn.num_heads
            width = attn.embed_dim
            z = F.linear(block.norm1(x), attn.in_proj_weight, attn.in_proj_bias)
            q, k, v = (
                z.view(b, x.size(1), 3, heads, width // heads)
                .permute(2, 0, 3, 1, 4)
                .unbind(0)
            )
            if turn == 0:
                memory.append((k, v))
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                prev_k, prev_v = memory[layer]
                k = torch.cat([prev_k, k], dim=2)
                v = torch.cat([prev_v, v], dim=2)
                memory[layer] = (k, v)
                out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=valid[:, None, None, : n + turn]
                )
            x = x + attn.out_proj(out.transpose(1, 2).reshape(b, x.size(1), width))
            x = x + block.linear2(block.activation(block.linear1(block.norm2(x))))
        last = x[torch.arange(b), lengths - 1] if turn == 0 else x[:, 0]
        logits = F.linear(
            model.norm(last), model.token.weight[2 : 259 + len(tok.words)]
        )
        nxt = logits.argmax(-1) + 2
        done |= nxt == tok.eos
        for answer, stop, token in zip(results, done.tolist(), nxt.tolist()):
            if not stop:
                answer.append(token)
        if done.all():
            break
        ids = nxt[:, None]
        pos = (lengths + turn)[:, None]
    return results
