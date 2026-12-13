import tempfile
import unittest
from pathlib import Path

from agi_engine import GraphModel
from cognition.dialogue import Dialogue


class DialogueTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = str(Path(tmp.name) / "chat.db")
        self.open()

    def open(self):
        graph = GraphModel(self.path)
        self.addCleanup(graph.db.close)
        self.chat = Dialogue(graph)

    def ask(self, text):
        return self.chat.turn("os", text)

    def test_resume_and_confirm(self):
        r = self.ask(
            "Build comes before Test. Deploy follows Package. Does Build come before Deploy?"
        )
        self.assertEqual(r["gap"], ("Test", "Package"))
        self.chat.db.close()
        self.open()
        self.assertEqual(self.ask("No")["verdict"], "CLARIFY")
        r = self.ask("Yes.")
        self.assertEqual(r["verdict"], "YES")
        self.assertEqual(len(r["evidence"]), 3)
        self.assertEqual(self.ask("yes")["verdict"], "CLARIFY")

    def test_stale_confirmation(self):
        self.ask("A before B. C before D. Is A before D?")
        self.chat.agent.teach("os", "order", [("C", "B")], "external")
        self.assertEqual(self.ask("yes")["verdict"], "CLARIFY")
        self.assertEqual(self.ask("Is C before B?")["verdict"], "YES")

    def test_choice_and_correction(self):
        self.assertEqual(
            self.ask("Dog is bigger than Cat. Which is smaller, Dog or Cat?")["choice"],
            "Cat",
        )
        self.assertEqual(self.ask("Cat is larger than Dog.")["verdict"], "CLARIFY")
        self.assertEqual(self.ask("Is Cat larger than Dog?")["verdict"], "NO")
        self.assertEqual(
            self.ask(
                "Correction: Cat is bigger than Dog. Which is larger, Dog or Cat?"
            )["choice"],
            "Cat",
        )

    def test_abstain_and_rollback(self):
        for msg in (
            "A before B. Is it before C?",
            "A precedes B. B precedes C. C precedes A.",
            "A before B. It is before C.",
            "A is not before B.",
            "Maybe A before B.",
            "A before B. B before A.",
            "A before B? C after D?",
            "Is it larger than A?",
        ):
            self.assertEqual(self.ask(msg)["verdict"], "CLARIFY", msg)
            self.assertEqual(self.chat.agent._facts("os", "order"), {})

    def test_grounding(self):
        self.assertEqual(self.ask("Learn from A trails B.")["verdict"], "CLARIFY")
        self.ask("A follows C. B precedes C.")
        self.assertEqual(self.ask("Learn from A trails B.")["meaning"], "after")
        self.chat.db.close()
        self.open()
        self.assertEqual(
            self.ask("K trails M. Does M come before K?")["verdict"], "YES"
        )
        self.assertEqual(self.chat.turn("other", "K trails M.")["verdict"], "CLARIFY")
        self.ask("A is smaller than B.")
        self.assertEqual(self.ask("Learn from A ranks above B.")["verdict"], "CLARIFY")
        self.assertEqual(
            self.ask("Learn from A is not before B.")["verdict"], "CLARIFY"
        )

    def test_joined_sentences_and_forgetting(self):
        self.ask("Compile precedes Test and Test precedes Deploy.")
        self.assertEqual(
            self.ask("Which comes last between Deploy and Compile?")["choice"], "Deploy"
        )
        self.assertEqual(
            self.ask("Learn from Compile leads Deploy.")["meaning"], "before"
        )
        self.assertEqual(self.ask("Forget phrase leads.")["verdict"], "FORGOTTEN")
        self.assertEqual(self.ask("A leads B.")["verdict"], "CLARIFY")

    def test_question_does_not_teach(self):
        for q in (
            "A before B?",
            "Can you tell me if A comes before B?",
            "Does A precede B",
        ):
            self.assertEqual(self.ask(q)["verdict"], "UNKNOWN")
            self.assertEqual(self.chat.agent._facts("os", "order"), {})
        self.assertEqual(self.ask("A precedes B.")["verdict"], "YES")
        self.assertEqual(self.ask("Is A smaller than B?")["verdict"], "UNKNOWN")
        self.assertEqual(self.ask("cancel")["verdict"], "CANCELLED")
        self.assertEqual(self.ask("A is larger than B.")["verdict"], "STORED")
