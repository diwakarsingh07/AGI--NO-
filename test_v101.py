import copy
import json
from pathlib import Path
import tempfile
import unittest

from v101 import audit, induction, integer, lab, signals
from v101.agent import Agent
from v101.evaluate import HERE, code_questions, language, transfer
from v101.runtime import request
from v100 import representation


class Workspace(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def demo(self):
        a = Agent(self.root)
        a.put("demo",json.loads((HERE/"sample.json").read_text()))
        return a

    def test_retraction_reroutes_after_restart(self):
        a = self.demo()
        q = "Where is Mira's school located?"
        result = a.state.ask(q)
        self.assertEqual(result["status"],"predicted")
        self.assertEqual(result["answer"],"Patna")
        self.assertEqual(len(result["proof"]),2)
        change = a.put("dispute",{"facts":[["Dev","campus","Paris"]]})
        self.assertIn("campus",change["retired"])
        self.assertEqual(Agent(self.root).state.ask(q)["status"],"unknown")
        a.restore("dispute",1)
        self.assertEqual(Agent(self.root).state.ask(q)["answer"],"Patna")

    def test_conflict_and_correction(self):
        a = self.demo()
        a.put("other",{"statements":["Mira resides in Agra."]})
        self.assertEqual(a.state.ask("Where does Mira live?")["status"],"conflict")
        a.put("other",{"statements":["Mira lives in Gaya."]})
        self.assertEqual(a.state.ask("Where does Mira live?")["answer"],"Gaya")
        a.put("demo",None)
        self.assertEqual(a.state.ask("Where does Mira live?")["proof"][0]["sources"],["other"])

    def test_feedback_transfer_and_invalidation(self):
        a = self.demo()
        question = "Which institution educates {}?"
        self.assertEqual(a.state.ask(question.format("Mira"))["status"],"unknown")
        for name,letter in zip(["Avi","Bina","Chris"],"ABC"):
            a.feedback("answers",question.format(name),"Campus "+letter)
        b = Agent(self.root)
        self.assertEqual(b.state.ask(question.format("Mira"))["answer"],"Aurora Academy")
        b.put("conflict",{"facts":[["Avi","studies","Another"]]})
        self.assertEqual(b.state.ask(question.format("Mira"))["status"],"unknown")

    def test_ambiguous_relation_asks_then_recovers(self):
        facts = []
        for i in range(5):
            a = "box"+str(i)
            b = "via"+str(i)
            c = "place"+str(i)
            facts.extend([[a,"left",b],[b,"port",c],[a,"right",b+"r"],
                          [b+"r","port",c if i<4 else "other"]])
            if i<4:
                facts.append([a,"dest",c])
        a = Agent(self.root)
        out = a.put("map",{"facts":facts})
        self.assertEqual(out["gaps"]["dest"]["subject"],"box4")
        self.assertEqual(a.state.graph.follow("box4",["dest"])["status"],"unknown")
        out = a.put("verified",{"facts":[["box4","dest","place4"]]})
        self.assertEqual(out["induced"]["dest"]["path"],["left","port"])

    def test_invalid_ingestion_is_atomic(self):
        a = self.demo()
        raw = a.path.read_bytes()
        with self.assertRaises(ValueError):
            a.put("demo",{"statements":["Does Mira not attend this school?"]})
        self.assertEqual(raw, a.path.read_bytes())
        with self.assertRaises(ValueError):
            a.feedback("notes","Who maintains Staxr?","Invalid")
        self.assertEqual(raw, a.path.read_bytes())

    def test_text_fallback_is_not_an_answer(self):
        a = self.demo()
        out = a.state.ask("When is the lab meeting?")
        self.assertEqual(out["status"],"unknown")
        self.assertIn("Friday",out["passages"][0]["excerpt"])
        self.assertNotIn("answer",out)

    def test_new_questions(self):
        r = language(self.root)["scores"]
        self.assertGreaterEqual(r["correct"],14)
        self.assertEqual(r["wrong"]+r["false_answers"],0)

    def test_code_navigation(self):
        self.assertEqual(code_questions(self.root)["correct"],10)

    def test_structure(self):
        self.assertTrue(all(t["correct"]==20 for t in transfer(self.root).values()))

    def test_audit_meaning(self):
        good, partial, empty = audit.demo(self.root)
        self.assertEqual(good["active_nodes"],8)
        self.assertEqual(good["active_rules"],6)
        self.assertEqual(good["unreviewed_rule_ids"],[1,2,5,6,7,8])
        self.assertIn("review:trend",good["derived"])
        self.assertNotIn("review:trend",partial["derived"])
        self.assertEqual(partial["missing_by_rule"]["1"],["source:series"])
        self.assertEqual(len(empty["unreachable"]),8)
        self.assertEqual(audit.journal(self.root/"journal.jsonl",[]),empty)

    def test_cold_regression(self):
        for seed in (120000,120100,120200,120300,120400):
            rows,test = lab.pool(seed)
            new = induction.identify(rows,lab.variety)
            self.assertLessEqual(len(new["probes"]),10)
            self.assertTrue(all(induction.run(new["rule"],x)==lab.variety(x) for x in test))
            if seed==120000:
                old = representation.train(rows,lab.variety,depth=1)
                self.assertEqual(sum(induction.run(old["rule"],x)==lab.variety(x) for x in test),38)

    def test_ambiguous_observations(self):
        flat = [(x,)*6 for x in range(8)]
        self.assertEqual(induction.identify(flat,lab.variety)["status"],"unknown")
        pool,_ = lab.pool(3)
        self.assertEqual(induction.identify(pool,lab.variety,budget=1)["status"],"unknown")
        with self.assertRaises(ValueError):
            induction.identify(flat+flat,lab.variety)

    def test_known_label_not_ignored(self):
        xs,_ = lab.pool(9)
        ys = [[list(x),lab.variety(x)] for x in xs]
        a = Agent(self.root)
        a.put("readings",{"tasks":{"test":ys}})
        self.assertEqual(a.state.predict("test",[2,5,2,5])["answer"],1)
        ys[-1][1] += 100
        a.put("readings",{"tasks":{"test":ys}})
        self.assertEqual(a.state.predict("test",[2,5,2,5])["status"],"unknown")

    def test_experiment_replay(self):
        a = Agent(self.root)
        report = lab.investigate(a)
        self.assertEqual(report["trace"]["variety"]["depth"],1)
        self.assertEqual(len(a.state.macros),1)
        self.assertEqual(Agent(self.root).state.predict("variety",[2,5,2,5])["answer"],1)

    def test_two_ended_cold(self):
        report = integer.benchmark()
        self.assertEqual(report["wrong"],0)
        self.assertEqual(report["accepted"],21)
        self.assertLessEqual(report["attempts"],40000)
        self.assertEqual(report["unsupported"],["compressed"])

    def test_check_cannot_be_skipped(self):
        f = {i:3*i+1 for i in integer.FIT}
        c = {i:3*i+1 for i in integer.CHECK}
        c[127] = 0
        self.assertEqual(integer.synthesize({"q":f},{"q":c})[0],{})
        self.assertEqual(integer.synthesize({"q":f},{"q":c},budget=8),({},8))

    def test_signal_guard(self):
        report = signals.experiment(self.root)
        self.assertTrue(report["selected"])
        b, a = report["replay"]["before"], report["replay"]["after"]
        self.assertEqual(b["noise"]["score_only"],71)
        self.assertEqual(b["noise"]["wrong"],9)
        self.assertEqual(a["noise"]["wrong"],0)
        self.assertLess(a["noise"]["score_only"],71)
        for k in signals.KINDS:
            self.assertEqual(a[k]["old_raw"],300)
        for k in ("sd3","sd4"):
            self.assertGreater(a[k]["correct"],b[k]["correct"])
            self.assertEqual(a[k]["wrong"],0)
        lower = copy.deepcopy(report["after"])
        lower["image"]["old_raw"] = 0
        self.assertFalse(signals.passes(report["before"],lower))
        self.assertTrue((self.root/"previous.npz").exists())
        ans = request(Agent(self.root),{"op":"observe","values":[5,7,9,11,13,15,17,19]})
        self.assertEqual(ans["label"],"rising")
        self.assertEqual(signals.observe(self.root,[0,1,-1,0,1,-1,1,0])["label"],"unknown")


if __name__ == "__main__":
    unittest.main()
