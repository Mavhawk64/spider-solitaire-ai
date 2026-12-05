import os
import shutil
import subprocess
import sys
import unittest

from spider_gui_core import (
    Action, Card, Game, SetupError, describe, parse_setup,
)

try:
    import tkinter
except ImportError:  # Python built without Tk
    tkinter = None

SAMPLE = """0 - AD10DKCAH7DAS8CKDJD3D
1 - QH8D8C5C2HJS2D6CAS9S
2 - 3S10H5H10H7S7C7C7D4S10D
3 - 4C10SJC6D5D3D10SQD8D3H
4 - 5H3C9HAH8HKH6H4SAD3C
5 - 6HJD6S4DQDKS9CQSQC5S"""
HERE = os.path.dirname(os.path.abspath(__file__))


class ParseTests(unittest.TestCase):
    def test_parses_six_rows_of_ten(self):
        rows = parse_setup(SAMPLE)
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(len(row) == 10 for row in rows))
        self.assertEqual(rows[0][0], Card(1, 1))    # AD
        self.assertEqual(rows[0][1], Card(10, 1))   # 10D
        self.assertEqual(rows[0][2], Card(13, 0))   # KC
        self.assertEqual(rows[1][0], Card(12, 3))   # QH

    def test_tolerates_spacing_case_and_ten_as_t(self):
        self.assertEqual(len(parse_setup(SAMPLE.lower().replace("10", "t"))), 6)
        spaced = SAMPLE.replace("0 - AD", "0:  A d ")
        self.assertEqual(parse_setup(spaced)[0][0], Card(1, 1))

    def test_rejects_wrong_card_count(self):
        bad = SAMPLE.replace("0 - AD10D", "0 - AD")
        with self.assertRaisesRegex(SetupError, "Row 0: expected 10 cards, found 9"):
            parse_setup(bad)

    def test_rejects_missing_row_and_bad_text(self):
        with self.assertRaisesRegex(SetupError, "Missing row"):
            parse_setup("\n".join(SAMPLE.splitlines()[:5]))
        with self.assertRaisesRegex(SetupError, "cannot read card"):
            parse_setup(SAMPLE.replace("KC", "ZZ", 1))

    def test_rejects_three_copies_of_a_card(self):
        bad = SAMPLE.replace("0 - AD", "0 - 6H", 1).replace("1 - QH", "1 - 6H", 1)
        # 6H already sits in row 5, so this is its third appearance.
        with self.assertRaisesRegex(SetupError, "more than 2 times"):
            parse_setup(bad)


class BoardTests(unittest.TestCase):
    def setUp(self):
        self.game = Game.from_setup(SAMPLE)

    def test_initial_board(self):
        game = self.game
        self.assertEqual([game.hidden_count(c) for c in range(10)], [5] * 4 + [4] * 6)
        self.assertEqual(game.stocks_remaining, 5)
        self.assertEqual(game.completed_runs, 0)
        self.assertEqual(game.hidden_total, 44)
        self.assertEqual(game.exposed(1), (Card(10, 1),))

    def test_describe_uses_one_indexed_columns_and_suit_symbols(self):
        text = describe(self.game.position, Action("move", 1, 8, 1))
        self.assertEqual(text, "10\u2666 --> J\u2666 (2 --> 9)")
        self.assertEqual(Card(5, 0).text(), "5\u2667")  # white club, distinct from spade
        self.assertNotEqual(Card(5, 0).text(), Card(5, 2).text())

    def test_stock_deal_transition(self):
        game = self.game
        self.assertEqual(game.apply(Action("draw")), [])
        self.assertEqual(game.stocks_remaining, 4)
        self.assertEqual(game.exposed(0), (Card(1, 1), Card(12, 3)))  # AD then QH from row 1
        self.assertEqual(game.exposed(9)[-1], Card(9, 2))
        game.undo()
        self.assertEqual(game.stocks_remaining, 5)
        self.assertEqual(game.exposed(0), (Card(1, 1),))

    def test_recommendation_is_deterministic_and_legal(self):
        first = self.game.recommend()
        again = Game.from_setup(SAMPLE).recommend()
        self.assertEqual(first.plan, again.plan)
        self.assertEqual(first.status, "plan")
        self.assertIn(first.first, [action for action, _ in self.game.legal()])


class RevealMemoryTests(unittest.TestCase):
    def test_move_reveal_requires_card_then_remembers_after_undo(self):
        game = Game.from_setup(SAMPLE)
        move = Action("move", 1, 8, 1)  # 10D onto JD empties column 2
        self.assertEqual(game.apply(move), [1])
        self.assertEqual(game.hidden_count(1), 5)  # still counted until the card is given
        self.assertEqual(game.exposed(1), ())
        game.reveal_card(1, Card(9, 0))
        self.assertEqual(game.exposed(1), (Card(9, 0),))
        self.assertEqual(game.hidden_count(1), 4)
        self.assertEqual(game.pending, [])
        # Undo keeps the Ledger; replaying the same move flips automatically.
        game.undo()
        self.assertEqual(game.hidden_count(1), 5)
        self.assertEqual(game.exposed(1), (Card(10, 1),))
        self.assertEqual(game.apply(move), [])
        self.assertEqual(game.exposed(1), (Card(9, 0),))

    def test_stock_memory_survives_undo(self):
        game = Game.from_setup(SAMPLE)
        game.apply(Action("draw"))
        game.undo()
        self.assertEqual(sorted(game.ledger.stock), [0, 1, 2, 3, 4])

    def test_rejects_third_copy_and_moves_blocked_while_pending(self):
        game = Game.from_setup(SAMPLE)
        game.apply(Action("move", 1, 8, 1))
        with self.assertRaises(ValueError):
            game.apply(Action("draw"))
        with self.assertRaisesRegex(ValueError, "already accounted"):
            game.reveal_card(1, Card(4, 2))  # 4S is already in the setup twice

    def test_undo_without_history_is_noop(self):
        game = Game.from_setup(SAMPLE)
        self.assertIsNone(game.undo())
        self.assertFalse(game.can_undo())


def _tk_root():
    if tkinter is None:
        raise unittest.SkipTest("tkinter is not available in this Python")
    try:
        return tkinter.Tk()
    except tkinter.TclError as error:
        raise unittest.SkipTest(f"no display: {error}")


class GuiTests(unittest.TestCase):
    def setUp(self):
        self.root = _tk_root()
        from spider_gui import SpiderApp
        self.app = SpiderApp(self.root)
        self.app.load_sample()
        self.assertTrue(self.app.start())
        self.app.advise(sync=True)

    def tearDown(self):
        self.root.destroy()

    def test_board_shows_recommendation_and_columns(self):
        self.assertEqual(self.app.advice_var.get(), "10\u2666 --> J\u2666 (2 --> 9)")
        self.assertIn("Stock rows remaining: 5", self.app.status_var.get())
        self.assertIn("Completed runs: 0 / 8", self.app.status_var.get())
        self.assertGreater(self.app.legal_list.size(), 0)

    def test_invalid_setup_shows_error(self):
        self.app.new_setup()
        self.assertFalse(self.app.start("0 - AD"))
        self.assertIn("expected 10 cards", self.app.setup_error.cget("text"))

    def test_reveal_requires_two_step_confirmation(self):
        picks, prompts = [Card(5, 0), Card(5, 2)], []
        self.app.picker = lambda column: picks.pop(0)

        def confirm(text):
            prompts.append(text)
            return len(prompts) == 2  # reject first pick, accept second

        self.app.confirm = confirm
        self.app.advise = lambda sync=False: None
        self.app.play(Action("move", 1, 8, 1))
        self.assertEqual(len(prompts), 2)
        self.assertIn("Confirm revealed card: 5\u2667", prompts[0])
        self.assertIn("Confirm revealed card: 5\u2660", prompts[1])
        self.assertEqual(self.app.game.exposed(1), (Card(5, 2),))

    def test_cancelled_picker_rolls_back_move(self):
        self.app.picker = lambda column: None
        self.app.advise = lambda sync=False: None
        self.app.play(Action("move", 1, 8, 1))
        self.assertEqual(self.app.game.exposed(1), (Card(10, 1),))
        self.assertFalse(self.app.game.can_undo())

    def test_undo_button_restores_board(self):
        self.app.advise = lambda sync=False: None
        self.app.play(Action("draw"))
        self.assertEqual(self.app.game.stocks_remaining, 4)
        self.app.undo()
        self.assertEqual(self.app.game.stocks_remaining, 5)


class LaunchSmokeTest(unittest.TestCase):
    def test_gui_script_launches_and_exits(self):
        candidates = [sys.executable, shutil.which("python3"), "/usr/bin/python3"]
        for python in dict.fromkeys(filter(None, candidates)):
            probe = subprocess.run([python, "-c", "import tkinter; tkinter.Tk().destroy()"],
                                   capture_output=True)
            if probe.returncode == 0:
                break
        else:
            self.skipTest("no Python with Tk and a display")
        result = subprocess.run([python, os.path.join(HERE, "spider_gui.py"), "--smoke"],
                                capture_output=True, text=True, timeout=60, cwd=HERE)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("GUI smoke OK", result.stdout)


if __name__ == "__main__":
    unittest.main()
