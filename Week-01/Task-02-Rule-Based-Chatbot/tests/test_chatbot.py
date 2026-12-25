import json
import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.chatbot import find_intent, get_response, load_intents
from src.main import main
from src.preprocessing import clean_text


class TestPreprocessing(unittest.TestCase):
    def test_case_and_spaces(self):
        self.assertEqual(clean_text("  HoW   MANY\trounds?  "), "how many rounds")

    def test_punctuation_between_words(self):
        self.assertEqual(clean_text("Hi,CV! HR-round"), "hi cv hr round")

    def test_decimal_cgpa(self):
        self.assertEqual(clean_text("7.5 CGPA?"), "7.5 cgpa")

    def test_empty_input(self):
        for text in ("", "   ", "\t", "?!@#"):
            with self.subTest(text=text):
                self.assertEqual(clean_text(text), "")

    def test_non_string_input(self):
        with self.assertRaises(TypeError):
            clean_text(None)


class TestChatbot(unittest.TestCase):
    def setUp(self):
        self.data = load_intents()
        self.intents = self.data["intents"]

    def test_greetings(self):
        for message in ("hi", "HELLO!", "Good morning"):
            with self.subTest(message=message):
                self.assertEqual(find_intent(message, self.intents), "greeting")

    def test_placement_topics(self):
        examples = {
            "eligibility": ["Minimum CGPA?", "Can I apply for the drive?"],
            "resume": ["CV tips", "How do I write a curriculum vitae?"],
            "interview": ["Interview tips", "HR-round preparation"],
            "recruitment": ["Aptitude test", "How many   rounds?"],
        }
        for tag, messages in examples.items():
            for message in messages:
                with self.subTest(message=message):
                    self.assertEqual(find_intent(message, self.intents), tag)

    def test_help_commands(self):
        for message in ("help", "MENU", "What can you do?"):
            with self.subTest(message=message):
                self.assertEqual(find_intent(message, self.intents), "help")

    def test_farewells(self):
        for message in ("bye", "see you", "EXIT!", "quit"):
            with self.subTest(message=message):
                self.assertEqual(find_intent(message, self.intents), "farewell")

    def test_exit_inside_question(self):
        message = "What is an exit interview?"
        self.assertEqual(find_intent(message, self.intents), "interview")

    def test_topic_before_greeting(self):
        self.assertEqual(find_intent("Hi! CV tips?", self.intents), "resume")

    def test_multiple_clues_for_one_topic(self):
        message = "Am I eligible with a 7.5 CGPA and no backlogs?"
        self.assertEqual(find_intent(message, self.intents), "eligibility")

    def test_two_topics_need_clarification(self):
        tag, reply = get_response("Hello, resume and interview tips?", self.data)
        self.assertEqual(tag, "ambiguous")
        self.assertIn("one at a time", reply)

    def test_hi_inside_other_words(self):
        for message in ("this", "shipping"):
            with self.subTest(message=message):
                self.assertEqual(find_intent(message, self.intents), "fallback")

    def test_fallback_response(self):
        for message in ("Will it rain?", "123 @#$", "!!!"):
            with self.subTest(message=message):
                tag, reply = get_response(message, self.data)
                self.assertEqual(tag, "fallback")
                self.assertIn(reply, self.data["fallback"])

    def test_response_selection(self):
        # Force each possible choice so the test never depends on luck.
        resume = next(item for item in self.intents if item["tag"] == "resume")
        for answer in resume["responses"]:
            with patch("src.chatbot.random.choice", return_value=answer) as choose:
                self.assertEqual(get_response("CV tips", self.data), ("resume", answer))
                choose.assert_called_once_with(resume["responses"])


class TestDataset(unittest.TestCase):
    def setUp(self):
        # Invalid examples stay in a temporary folder.
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "intents.json"

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            load_intents(self.path)

    def test_invalid_json(self):
        self.path.write_text('{"intents":', encoding="utf-8")
        with self.assertRaises(json.JSONDecodeError):
            load_intents(self.path)

    def test_invalid_structure(self):
        self.path.write_text('{"intents": "hello"}', encoding="utf-8")
        with self.assertRaises(ValueError):
            load_intents(self.path)

    def test_invalid_rules(self):
        for field, value in [("patterns", ["["]), ("responses", []), ("keywords", 5)]:
            with self.subTest(field=field):
                data = load_intents()
                data["intents"][0][field] = value
                self.path.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_intents(self.path)


class TestTerminal(unittest.TestCase):
    def test_blank_input_then_exit(self):
        with patch("builtins.input", side_effect=["", "   ", "exit"]) as ask:
            with patch("sys.stdout", new_callable=StringIO) as output:
                main()
        self.assertEqual(output.getvalue().count("Please enter a message."), 2)
        self.assertEqual(ask.call_count, 3)

    def test_interrupted_input(self):
        for error in (KeyboardInterrupt, EOFError):
            with self.subTest(error=error):
                with patch("builtins.input", side_effect=error):
                    with patch("sys.stdout", new_callable=StringIO) as output:
                        main()
                self.assertIn("Goodbye!", output.getvalue())


if __name__ == "__main__":
    unittest.main()
