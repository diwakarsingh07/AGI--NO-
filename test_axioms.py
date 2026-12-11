import unittest

from agi_engine import AxiomGraph


class PhysicsCase(unittest.TestCase):
    def setUp(self):
        g = self.g = AxiomGraph(":memory:")
        self.addCleanup(g.db.close)
        def node(kind, text):
            return g.node(kind, text, "kinematics-v1")
        self.law = node("axiom", "For constant acceleration, final velocity v=u+a*t.")
        self.data = node("variable", "u=2 m/s, a=3 m/s², t=4 s")
        self.uniform = node("condition", "Acceleration constant over interval")
        self.varying = node("condition", "Acceleration varies over interval")
        g.contradicts(self.uniform, self.varying)
        self.facts = [self.law, self.data, self.uniform]

    def test_verifier_updates_only_checked_step(self):
        g = self.g
        axiom, = g.candidates("uniform speed", 1)
        self.assertEqual(axiom[0], self.law)
        for proposed in (14, 20):
            conclusion = g.node("conclusion", f"v={proposed} m/s", "candidate-v1")
            bid = g.bridge("DERIVES_FROM", [self.law, self.data], [self.uniform],
                           conclusion, "ground substitution v1")
            trace = g.replay(self.facts, [bid], conclusion)
            self.assertEqual(trace, [(bid, conclusion)])
            # Independent fixed gold from this benchmark, separate from graph replay.
            for retry in range(2):
                g.feedback("constant-a-case-01:v1", bid, proposed == 14)
            self.assertEqual(g.db.execute("SELECT wins,losses FROM ax_bridge WHERE id=?",
                                          (bid,)).fetchone(), (1, 0) if proposed == 14 else (0, 1))
            with self.assertRaisesRegex(ValueError, "REQUIRES_CONDITION"):
                g.replay([self.law, self.data, self.varying], [bid], conclusion)
            with self.assertRaisesRegex(ValueError, "Contradictory"):
                g.replay(self.facts+[self.varying], [bid], conclusion)

    def test_multistep_retrieval(self):
        g = self.g
        mid = g.node("conclusion", "delta v = 12 m/s", "gold")
        goal = g.node("conclusion", "v = 14 m/s", "gold")
        first = g.bridge("DERIVES_FROM", [self.law,self.data], [self.uniform], mid, "v1")
        last = g.bridge("IMPLIES", [mid,self.data], [], goal, "v1")
        def run():
            return g.retrieve_path("constant velocity", [self.data,self.uniform], [self.law], goal)
        self.assertEqual(run(), [(first, mid), (last, goal)])
        g.feedback("regression:v2", first, False)
        with self.assertRaisesRegex(ValueError, "No grounded path"):
            run()
