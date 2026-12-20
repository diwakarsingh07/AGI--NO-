"""Joint causal text + optional recurrent evidence. Compatible V146 parameter layout."""
from dataclasses import dataclass
from pathlib import Path
import math
import torch
import torch.nn.functional as F
from neural.dynamic_train import atomic
from v146.model import batch, load_model
from v146.runtime import supported, support
from v146.data import training

@dataclass
class Example:
    context: list
    target: list
    evidence: str = ''

    def __len__(self):
        return len(self.context) + max(0, len(self.target)-1)

def load(path, device='cpu'):
    model, tok = load_model(path, device)
    model.groups = support([r.text for r in training(146,1024)], model.vocab)
    return model, tok

def save(path, model, tok, step):
    atomic(Path(path), dict(weights=model.state_dict(), config=model.net.config, words=tok.words,
                            vocab=model.vocab, step=step, interface='v147'))

def encode(model, tok, question, answer=None, evidence=True):
    if not isinstance(question, str) or not question.strip():
        raise ValueError('Empty question')
    ctx = [tok.bos]+tok.encode(question+'\n')
    use = evidence and supported(question, model.vocab, model.groups)
    if use:
        ctx.append(tok.pad)  # Replaced by the projected state, never a label.
    return Example(ctx, [] if answer is None else tok.encode(answer)+[tok.eos], question if use else '')

def windows(tok, text, size):
    # One token of left context across chunks. Only the real document end predicts EOS.
    tokens = [tok.bos]+tok.encode(text)+[tok.eos]
    for i in range(0,len(tokens)-1,size):
        yield Example(tokens[i:i+1],tokens[i+1:i+1+size])

def inputs(model, rows):
    dev = next(model.parameters()).device
    n = max(map(len,rows))
    if n > model.net.config['context']:
        raise ValueError(f'{n} input positions exceed model context')
    x = torch.zeros((len(rows),n),dtype=torch.long)
    y = torch.full_like(x,-100)
    evidence, indices = [], []
    for i,r in enumerate(rows):
        ids = r.context+r.target[:-1]
        x[i,:len(ids)] = torch.tensor(ids)
        if r.target:
            y[i,len(r.context)-1:len(ids)] = torch.tensor(r.target)
        if r.evidence:
            evidence.append(r.evidence)
            indices.append((i,len(r.context)-1))
    x = model.net.token(x.to(dev))
    pos = torch.arange(n,device=dev).expand(len(rows),n).clone()
    bias = None
    if indices:
        state = model.reader(*batch(evidence,model.vocab,dev))
        proj = model.project(state).to(x.dtype)*.12
        # Preserve the original position origin at the evidence token. Give all
        # prompt keys finite attention mass independent of prompt length.
        bias = x.new_zeros(len(rows),1,n,n)
        for j,(i,start) in enumerate(indices):
            x[i,start] = proj[j]
            pos[i,start:] -= start
            bias[i,0,start:,:start] = -math.log(start)-2.0
        bias.masked_fill_(torch.ones(n,n,device=dev,dtype=torch.bool).triu(1),-torch.inf)
    return x+model.net.position(pos), y.to(dev), bias

def hidden(model, rows):
    x,y,bias = inputs(model,rows)
    return blocks(model,x,bias),y

def blocks(model,x,bias,cache=None):
    b,n,d = x.shape
    for i,layer in enumerate(model.net.blocks):
        attn = layer.self_attn
        h = attn.num_heads
        q,k,v = F.linear(layer.norm1(x),attn.in_proj_weight,attn.in_proj_bias).view(
            b,n,3,h,d//h).permute(2,0,3,1,4).unbind(0)
        incremental = cache is not None and i<len(cache)
        if incremental:
            old_k,old_v = cache[i]
            k,v = torch.cat((old_k,k),2),torch.cat((old_v,v),2)
            cache[i] = (k,v)
        elif cache is not None:
            cache.append((k,v))
        z = F.scaled_dot_product_attention(q,k,v,attn_mask=bias,is_causal=bias is None and not incremental)
        x = x + attn.out_proj(z.transpose(1,2).reshape(b,n,d))
        x = x + layer.linear2(layer.activation(layer.linear1(layer.norm2(x))))
    return model.net.norm(x)

def loss(model, rows):
    z, y = hidden(model,rows)
    keep = y != -100
    if not keep.any():
        raise ValueError('Missing training labels')
    return F.cross_entropy(F.linear(z[keep],model.net.token.weight).float(), y[keep])

def next_logits(model, rows):
    z,_ = hidden(model,rows)
    return F.linear(torch.stack([z[i,len(r)-1] for i,r in enumerate(rows)]),model.net.token.weight)

def decode_steps(model,r,limit):
    """One private KV cache per request. The caller runs in inference mode."""
    x,_,bias = inputs(model,[r])
    cache = []
    prefix = len(r.context)-1 if r.evidence else 0
    for i in range(limit):
        z = blocks(model,x,bias,cache)
        logits = F.linear(z[0,-1],model.net.token.weight)
        token = yield logits
        if token is None: return
        pos = len(r.context)+i
        if pos>=model.net.config['context']: return
        x = (model.net.token.weight[token]+model.net.position.weight[pos-prefix])[None,None,:]
        if prefix:
            bias = x.new_zeros(1,1,1,pos+1)
            bias[..., :prefix] = -math.log(prefix)-2.0

@torch.inference_mode()
def generate(model,tok,question,limit=128,evidence=True):
    if limit < 1: raise ValueError('Positive generation limit required')
    model.eval()
    r = encode(model,tok,question,evidence=evidence)
    if len(r)>model.net.config['context']: raise ValueError('Prompt exceeds context')
    out = []
    it = decode_steps(model,r,limit)
    logits = next(it)
    reason = 'limit'
    for i in range(limit):
        token = int(logits[2:259+len(tok.words)].argmax())+2
        if token==tok.eos:
            reason = 'eos'
            break
        out.append(token)
        if i+1<limit:
            try: logits = it.send(token)
            except StopIteration:
                reason = 'context'
                break
    return dict(text=tok.decode(out),stop=reason,reader=bool(r.evidence))

if __name__=='__main__':
    import argparse,json
    p = argparse.ArgumentParser()
    p.add_argument('question')
    p.add_argument('--weights',default='weights/model.pt')
    p.add_argument('--limit',type=int,default=128)
    p.add_argument('--math',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(2)
    m,t=load(args.weights)
    from neural.combo_data import MATH_INSTRUCTION
    q = (MATH_INSTRUCTION if args.math else '')+args.question
    print(json.dumps(generate(m,t,q,args.limit),ensure_ascii=False))
