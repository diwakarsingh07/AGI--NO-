import json
import random
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
from v100 import causal, perception, representation, runtime
from v100.memory import Memory
from v100.evaluation import score


class GraphChecks(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root=Path(folder.name)
        self.db=Memory(self.root)

    def test_premises_and_cycles(self):
        self.db.teach(["a","b"],"c","one")
        self.db.teach(["c"],"a","two")
        self.db.teach(["c","a"],"d","three")
        self.assertEqual(self.db.infer(["a","a"],"d")["status"],"unknown")
        proof=self.db.infer(["a","b"],"d")["proof"]
        self.assertEqual([r["id"] for r in proof],[1,3])

    def test_temporal(self):
        r=self.db.teach(["sun"],"day","observation")
        self.assertEqual(self.db.teach(["sun"],"day","observation"),r)
        self.db.review(r,False,"correction")
        db=Memory(self.root)
        self.assertEqual(db.infer(["sun"],"day")["status"],"unknown")
        self.assertEqual(db.infer(["sun"],"day",1)["status"],"derived")
        with self.assertRaises(ValueError):db.review(r,True,"correction")
        db.review(r,True,"new measurement")
        self.assertEqual(db.infer(["sun"],"day")["status"],"derived")
        self.assertEqual(len(db.search("sun")),1)

    def test_random_reference(self):
        rng=random.Random(312)
        nodes=[str(i) for i in range(31)]
        rules=[]
        for _ in range(85):
            needs=rng.sample(nodes,rng.randint(1,3))
            head=rng.choice(nodes)
            rules.append((set(needs),head))
            self.db.teach(needs,head,"random")
        for _ in range(35):
            givens=rng.sample(nodes,4)
            known=set(givens)
            while True:
                extended=known|{h for deps,h in rules if deps<=known}
                if extended==known:break
                known=extended
            for goal in nodes:
                self.assertEqual(self.db.infer(givens,goal)["status"]!="unknown",goal in known)

    def test_empty(self):
        self.assertEqual(self.db.infer([],"new")["status"],"unknown")
        with self.assertRaises(ValueError):self.db.teach([],"new","source")
        with self.assertRaises(ValueError):self.db.snapshot()[2].run([999])


class ExperimentChecks(unittest.TestCase):
    def test_no_budget(self):
        self.assertIsNone(representation.train([(1,2,3,4)],sum,0)["rule"])

    def test_failure(self):
        pool=[(k,k,k,k) for k in range(8)]
        self.assertIsNone(representation.train(pool,lambda x:900000)["rule"])

    def test_transfer(self):
        r=representation.evaluate()
        self.assertEqual(r["transfer"]["correct"],102)
        self.assertEqual(r["deep"]["correct"],102)
        self.assertEqual(r["cold"]["abstained"],102)

    def test_causal(self):
        r=causal.evaluate(count=4)
        self.assertEqual(r["correct"],40)
        self.assertEqual(r["plan"]["final"],r["plan"]["replayed"])

    def test_nonlinear_rejected(self):
        def square(z):
            x=z.get(0,0)
            return [x,z.get(1,x*x)]
        with self.assertRaises(ValueError):causal.experiments(square,2)

    def test_planner(self):
        self.assertEqual(causal.thermal_plan(0,5,lambda t,p:t+p,2)["status"],"unreachable")
        self.assertEqual(causal.thermal_plan(0,3,lambda t,p:t+p,3)["energy"],3)

    def test_silence(self):
        with self.assertRaises(ValueError):perception.observe(np.zeros(2560),"audio")

    def test_audio_template(self):
        with tempfile.TemporaryDirectory() as d:
            files={}
            for tone in (210,620,1500):
                path=Path(d)/f"{tone}.wav"
                x=np.sin(2*np.pi*tone*np.arange(4096)/8000)
                with wave.open(str(path),"wb") as f:
                    f.setparams((1,2,8000,0,"NONE","uncompressed"))
                    f.writeframes((x*28000).astype("<i2").tobytes())
                files[str(tone)]=str(path)
            result=runtime.request(Path(d),dict(op="voice",file=files["620"],templates=files))
            self.assertEqual(result["label"],"620")

    def test_model(self):
        with tempfile.TemporaryDirectory() as d:
            r=perception.evaluate(Path(d),limit=12)
            self.assertTrue(r["selected"]["eligible"])
            self.assertEqual(perception.classify(Path(d),np.arange(8),"series")["label"],"rising")

    def test_export_excludes_questions(self):
        import sqlite3
        from contextlib import closing
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"memory.db"
            with closing(sqlite3.connect(path)) as db:
                for name in ("edges","world_log","laws","measurements","hypotheses","audit"):
                    db.execute(f"CREATE TABLE {name}(value TEXT)")
                db.execute("INSERT INTO audit VALUES ('private-question-sentinel')")
                db.execute("INSERT INTO edges VALUES ('retained')")
                db.commit()
                data = runtime.export_memory(path)
                self.assertNotIn(b"private-question-sentinel", data)
                self.assertEqual(db.execute("SELECT count(*) FROM audit").fetchone()[0], 1)
                with closing(sqlite3.connect(":memory:")) as copy:
                    copy.deserialize(data)
                    self.assertEqual(copy.execute("SELECT count(*) FROM audit").fetchone()[0], 0)
                    self.assertEqual(copy.execute("SELECT value FROM edges").fetchone()[0], "retained")

    def test_duplicate_eval(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            report={"representation":{"transfer":{"rule":["sum"]}}}
            (root/"report.json").write_text(json.dumps(report))
            path=root/"test"
            path.write_text('{"task":"sequence","input":[1,2,3,4],"expected":10}\n'*2)
            with self.assertRaises(ValueError):score(root,path)


if __name__=="__main__":
    unittest.main()
