"""Regression and unit tests for the Adapted LOCM2 code.

Run with:  python -m unittest -v

The regression tests run the algorithm on every input in tests/ and compare
the result with the matching file in output/, which holds the results from
the report. A difference means a change altered the learned FSMs.
"""
import io
import json
import logging
import os
import tempfile
import unittest

import AdaptedLOCM2
import testing_utilities

HERE = os.path.dirname(os.path.abspath(__file__))
INPUTS = os.path.join(HERE, "tests")
EXPECTED = os.path.join(HERE, "output")
BIG_TRACE = "traces_fixed"


def read_expected(path):
    # Some saved outputs were written on Windows (cp1252), the rest are UTF-8.
    with open(path, "rb") as f:
        raw = f.read()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252")


def learn(json_name):
    with open(os.path.join(INPUTS, json_name), "r", encoding="utf-8") as f:
        data = json.load(f)
    data_list = data if isinstance(data, list) else [data]
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "out.txt")
        open(out, "w").close()
        AdaptedLOCM2.LOCM2(out).learn(data_list)
        with open(out, "r", encoding="utf-8") as f:
            return f.read()


def cases():
    names = sorted(n[:-5] for n in os.listdir(INPUTS) if n.endswith(".json"))
    return [n for n in names if os.path.exists(os.path.join(EXPECTED, n + ".txt"))]


class RegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The algorithm logs a warning for every loop it cuts; keep the test output readable.
        logging.disable(logging.WARNING)

    @classmethod
    def tearDownClass(cls):
        logging.disable(logging.NOTSET)

    def test_there_are_cases(self):
        self.assertGreaterEqual(len(cases()), 10)

    def test_small_traces_match_saved_output(self):
        for name in cases():
            if name == BIG_TRACE:
                continue
            with self.subTest(trace=name):
                expected = read_expected(os.path.join(EXPECTED, name + ".txt"))
                self.assertEqual(learn(name + ".json"), expected)

    def test_full_story_dataset_matches_saved_output(self):
        expected = read_expected(os.path.join(EXPECTED, BIG_TRACE + ".txt"))
        actual = learn(BIG_TRACE + ".json")
        self.assertEqual(len(actual), len(expected))
        self.assertTrue(actual == expected, "learned FSMs differ from output/traces_fixed.txt")


class FSMTests(unittest.TestCase):
    def test_add_transition_records_both_states(self):
        fsm = AdaptedLOCM2.FSM()
        fsm.add_transition("State_0", "open", "State_1")
        self.assertEqual(fsm.states, {"State_0", "State_1"})
        self.assertEqual(fsm.transitions["State_0"], {("open", "State_1")})

    def test_print_orders_states_by_number(self):
        fsm = AdaptedLOCM2.FSM()
        fsm.object_sort = "door"
        fsm.add_transition("State_10", "close", "State_0")
        fsm.add_transition("State_2", "open", "State_10")
        out = io.StringIO()
        fsm.print_fsm(out, "d1")
        self.assertEqual(
            out.getvalue(),
            "FSM for object d1, sort door:\n"
            "  State_2 --[open]--> State_10\n"
            "  State_10 --[close]--> State_0\n\n",
        )

    def test_empty_fsm_prints_nothing(self):
        out = io.StringIO()
        AdaptedLOCM2.FSM().print_fsm(out, "x")
        self.assertEqual(out.getvalue(), "")


class UtilityTests(unittest.TestCase):
    def setUp(self):
        self.cyclic = os.path.join(EXPECTED, "cyclic1.txt")

    def test_count_transitions(self):
        self.assertEqual(testing_utilities.count_string_in_file(self.cyclic, "--["), 5)

    def test_sum_of_state_counts(self):
        # One FSM whose highest state is State_4, so it has 5 states.
        self.assertEqual(testing_utilities.extract_max_state_number(self.cyclic), 5)

    def test_sum_across_several_fsms(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("FSM for object a, sort s:\n  State_0 --[x]--> State_2\n\n"
                    "FSM for object b, sort s:\n  State_0 --[y]--> State_1\n")
        try:
            self.assertEqual(testing_utilities.extract_max_state_number(f.name), 5)
        finally:
            os.unlink(f.name)

    def test_missing_file_returns_none(self):
        self.assertIsNone(testing_utilities.count_string_in_file("no-such-file.txt", "x"))


if __name__ == "__main__":
    unittest.main()
