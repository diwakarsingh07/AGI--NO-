import os,unittest
from v147.model import *
from neural.combo_data import transform
from v147.check import final_number
from v147.data import group

Q = 'K before M. M before R. Is K before R?'
class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        checkpoint = Path(os.environ.get("WEIGHTS", "weights/model.pt"))
        if checkpoint.is_file() or "WEIGHTS" in os.environ:
            cls.m, cls.t = load(checkpoint)
            return
        # Structural checks also run in a fresh clone without downloading weights.
        import json
        from neural.dynamic import DynamicDecoder
        from neural.tokenizer import Tokenizer
        from v146.model import ReasonDecoder
        from v146.train import vocabulary
        examples = training(146, 1024)
        vocab = vocabulary(examples)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(147)
            cls.m = ReasonDecoder(DynamicDecoder(), vocab).eval()
        cls.m.groups = support([row.text for row in examples], vocab)
        cls.t = Tokenizer(json.loads((Path(__file__).parent / 'v146/vocab.json').read_text()))

    def test_solution(self):
        row = {'question':'Add 7 and 3.', 'answer':'7 + 3 = <<7+3=10>>10\n#### 10'}
        q,a=transform('math',row)
        self.assertEqual(a,row['answer'])
        self.assertNotIn('10',q)
        self.assertEqual(final_number(a),10)
        self.assertEqual(transform('math',row,final_only=True)[1],'10')
        self.assertIsNone(transform('math',dict(row,answer='#### 10')))
        self.assertIsNone(final_number('#### 123\nwrong'))

    def test_mask(self):
        r=encode(self.m,self.t,'test '*160,'7+5=12\n#### 12')
        self.assertGreater(len(r),192)
        self.assertFalse(r.evidence)
        _,y,_=inputs(self.m,[r])
        self.assertEqual(y[y!=-100].tolist(),r.target)
        self.assertEqual(r.target[-1],self.t.eos)
        self.assertTrue((y[0,:len(r.context)-1]==-100).all())

    @torch.no_grad()
    def test_influence(self):
        qs = [Q,'X before Y. Y before Z. Is X before Z?']
        h=self.m.reader(*batch(qs,self.m.vocab))
        torch.testing.assert_close(h[0],h[1])
        a,b=next_logits(self.m,[encode(self.m,self.t,q) for q in qs])
        self.assertGreater((a-b).abs().max().item(),1e-5)

    @torch.no_grad()
    def test_causal(self):
        for q in [Q,'Add 3 and 5.']:
            r=encode(self.m,self.t,q)
            infer=next_logits(self.m,[r])[0]
            for a in ['NO', 'YES plus extra text']:
                z,_=hidden(self.m,[encode(self.m,self.t,q,a),encode(self.m,self.t,Q)])
                pred=F.linear(z[0,len(r)-1],self.m.net.token.weight)
                torch.testing.assert_close(infer,pred,atol=3e-5,rtol=1e-4)

    @torch.no_grad()
    def test_cache(self):
        for q in [Q,'1 + 2 =']:
            r=encode(self.m,self.t,q)
            it=decode_steps(self.m,r,5)
            v=next(it)
            out=[]
            for token in [10,28,500]:
                out.append(token)
                r.target=out+[self.t.eos]
                torch.testing.assert_close(it.send(token),next_logits(self.m,[r])[0],atol=3e-5,rtol=1e-4)

    def test_gradients(self):
        self.m.zero_grad(set_to_none=True)
        loss(self.m,[encode(self.m,self.t,Q,'YES'),encode(self.m,self.t,'Add 2 and 2','4')]).backward()
        for part in [self.m.reader,self.m.project,*self.m.net.blocks]:
            self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all()
                                and p.grad.abs().max()>0 for p in part.parameters()))
        self.m.zero_grad(set_to_none=True)

    def test_windows(self):
        s='नमस्ते local. '*20
        chunks=list(windows(self.t,s,7))
        self.assertEqual(sum((r.target for r in chunks),[]),self.t.encode(s)+[self.t.eos])
        self.assertTrue(max(map(len,chunks))<=7)

    def test_groups(self):
        self.assertEqual(group({'background':'Light'},'a','x'),group({'background':'Light'},'b','y'))

    def test_limit(self):
        with self.assertRaises(ValueError):
            inputs(self.m,[encode(self.m,self.t,'a '*2500,'a')])

if __name__=='__main__':unittest.main()
