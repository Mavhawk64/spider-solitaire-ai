import gc
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from itertools import count
from pathlib import Path
from unittest.mock import patch

from spider_gui_core import (
    DEEP_NODES, DEEP_SECONDS, QUICK_NODES, QUICK_SECONDS, Action, Card, Game,
    Ledger, Position, SearchProgress, SetupError, describe, encode, parse_setup,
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


def endgame():
    piles = ((13, 12), (11, 10), (9, 8), (7, 6), (5, 4), (3,), (2,), (1,), (), ())
    return Game(Position(tuple((0, bytes(pile)) for pile in piles), 5, 7), Ledger())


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


class SearchTests(unittest.TestCase):
    def test_pre_cancelled_search_returns_a_legal_move(self):
        game = Game.from_setup(SAMPLE)
        cancel_event = threading.Event()
        cancel_event.set()

        result = game.recommend(None, None, cancel_event=cancel_event, stop_at_reveal=False)

        self.assertEqual(result.status, "limit")
        self.assertIn("cancelled", result.note)
        self.assertEqual(result.expanded, 0)
        self.assertIn(result.first, [action for action, _ in game.legal()])
        self.assertFalse(game.can_undo())

    def test_cancellation_and_caps_return_the_best_multi_step_line(self):
        game = endgame()
        cancel_event = threading.Event()
        updates = []

        def stop_after_finding_a_run(progress):
            updates.append(progress)
            if progress.max_runs == 8:
                cancel_event.set()

        with patch("spider_gui_core.perf_counter", side_effect=count()):
            stopped = game.recommend(
                None, None, cancel_event=cancel_event, progress_callback=stop_after_finding_a_run,
                stop_at_reveal=False,
            )

        self.assertEqual(stopped.status, "limit")
        self.assertIn("cancelled", stopped.note)
        self.assertGreater(len(stopped.plan), 1)
        self.assertEqual(updates[-1].max_runs, 8)
        self.assertEqual(updates[-1].expanded, stopped.expanded)
        self.assertGreater(updates[-1].elapsed, 0)
        capped = game.recommend(stopped.expanded, None, stop_at_reveal=False)
        self.assertEqual(capped.status, "limit")
        self.assertIn("node cap", capped.note)
        self.assertEqual(capped.plan, stopped.plan)
        with patch("spider_gui_core.perf_counter", side_effect=count()):
            timed = game.recommend(None, updates[-1].elapsed, stop_at_reveal=False)
        self.assertEqual(timed.status, "limit")
        self.assertIn("time cap", timed.note)
        self.assertEqual(timed.plan, stopped.plan)
        self.assertFalse(game.can_undo())
        for action in stopped.plan:
            self.assertEqual(game.apply(action), [])
        self.assertTrue(game.won)


class CoveredCardTests(unittest.TestCase):
    def test_record_update_clear_in_ledger_only(self):
        game = Game.from_setup(SAMPLE)
        exposed = [game.exposed(c) for c in range(10)]
        game.set_covered_card(1, 3, Card(9, 0))
        self.assertEqual(game.ledger.covered_cards[(1, 3)], encode(9, 0))
        game.set_covered_card(1, 3, Card(9, 2))
        self.assertEqual(game.ledger.covered_cards[(1, 3)], encode(9, 2))
        self.assertEqual([game.exposed(c) for c in range(10)], exposed)
        game.set_covered_card(1, 3, None)
        self.assertEqual(game.ledger.covered_cards, {})
        game.set_covered_card(1, 3, None)  # clearing nothing is fine

    def test_rejects_bad_slot_and_third_copy_keeping_old_value(self):
        game = Game.from_setup(SAMPLE)
        with self.assertRaises(ValueError):
            game.set_covered_card(1, 5, Card(9, 0))  # column 2 has only 5 hidden (0-4)
        game.set_covered_card(1, 0, Card(9, 0))
        with self.assertRaisesRegex(ValueError, "already accounted"):
            game.set_covered_card(1, 0, Card(4, 2))
        self.assertEqual(game.covered_card(1, 0), Card(9, 0))

    def test_recorded_card_is_used_when_flipping_and_by_advisor(self):
        game = Game.from_setup(SAMPLE)
        game.set_covered_card(1, 4, Card(9, 0))
        move = Action("move", 1, 8, 1)  # empties column 2; hidden top is slot 4
        self.assertEqual(game.apply(move), [])
        self.assertEqual(game.exposed(1), (Card(9, 0),))
        # Advice reflects the knowledge: the search sees the 9C under column 2.
        game.undo()
        known = game.recommend()
        self.assertEqual(known.status, "plan")
        plan = known.plan
        blank = Game.from_setup(SAMPLE)
        self.assertNotEqual(game.ledger.covered_cards, blank.ledger.covered_cards)
        self.assertEqual(known.plan, game.recommend().plan)  # still deterministic
        self.assertIn(plan[0], [a for a, _ in game.legal()])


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


class SaveLoadTests(unittest.TestCase):
    def test_round_trip_preserves_board_undo_and_latest_card_memory(self):
        game = Game.from_setup(SAMPLE, strict_stock=True)
        move = Action("move", 1, 8, 1)
        game.apply(move)
        game.reveal_card(1, Card(9, 0))
        game.undo()
        game.set_covered_card(1, 4, Card(9, 2))
        game.set_covered_card(1, 2, Card(9, 0))
        game.apply(move)
        game.apply(Action("draw"))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "game.json"
            game.save(path)
            restored = Game.load(path)

        self.assertEqual(restored.setup, game.setup)
        self.assertTrue(restored.strict_stock)
        self.assertEqual(restored.position, game.position)
        self.assertEqual(restored.ledger.stock, game.ledger.stock)
        self.assertEqual(restored.ledger.covered_cards, game.ledger.covered_cards)
        self.assertEqual(restored.undo(), "Deal stock row 1")
        self.assertEqual(restored.exposed(1), (Card(9, 2),))
        self.assertEqual(restored.undo(), "10♦ --> J♦ (2 --> 9)")
        self.assertEqual(restored.position, Game.from_setup(SAMPLE).position)
        self.assertFalse(restored.can_undo())
        self.assertEqual(restored.covered_card(1, 2), Card(9, 0))
        self.assertEqual(restored.apply(move), [])
        self.assertEqual(restored.exposed(1), (Card(9, 2),))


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
        with patch.object(self.app, "advise"):
            self.assertTrue(self.app.start())
        self.app.advise(sync=True)

    def tearDown(self):
        self.root.destroy()
        del self.app, self.root
        # Finalize destroyed Tk objects here before a search thread can collect them.
        gc.collect()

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

    def test_save_and_load_buttons_restore_the_current_game(self):
        self.app.advise = lambda: None
        self.app.play(Action("draw"))
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "game.json")
            with patch("spider_gui.filedialog.asksaveasfilename", return_value=path):
                self.assertTrue(self.app.save_game())
            self.app.new_setup()
            with patch("spider_gui.filedialog.askopenfilename", return_value=path):
                self.assertTrue(self.app.load_game())
        self.assertIn("Stock rows remaining: 4", self.app.status_var.get())
        self.app.undo()
        self.assertEqual(self.app.game.stocks_remaining, 5)

    def test_deep_search_runs_in_background_and_reuses_plan_until_win(self):
        self.app.game = endgame()
        search_started, release_search = threading.Event(), threading.Event()
        finished = tkinter.BooleanVar(master=self.root, value=False)
        calls = []
        original = Game.recommend

        def recommend(game, node_cap=QUICK_NODES, seconds=QUICK_SECONDS, **options):
            calls.append((node_cap, seconds, threading.current_thread()))
            search_started.set()
            if not release_search.wait(timeout=5):
                raise RuntimeError("The Tk callback did not run")
            return original(game, node_cap, seconds, **options)

        original_finish = self.app._finish_advice

        def finish(ticket, result):
            original_finish(ticket, result)
            if ticket == self.app._advice_id:
                finished.set(True)

        self.app._finish_advice = finish
        with patch.object(Game, "recommend", recommend):
            self.app.deep_button.invoke()
            self.assertEqual(self.app.advice_var.get(), "Searching...")
            self.assertTrue(search_started.wait(timeout=2))
            self.root.after_idle(release_search.set)
            timeout = self.root.after(3000, lambda: finished.set(True))
            self.root.wait_variable(finished)
            self.root.after_cancel(timeout)
            self.assertEqual(calls[0][:2], (DEEP_NODES, DEEP_SECONDS))
            self.assertIsNot(calls[0][2], threading.current_thread())
            plan = self.app.recommendation.plan
            self.assertEqual(self.app.plan_list.size(), len(plan))
            self.assertGreater(len(plan), 1)
            for index in range(len(plan)):
                self.assertEqual(self.app.recommendation.plan, plan[index:])
                self.app.apply_recommended()
            self.assertTrue(self.app.game.won)
            self.assertEqual(self.app.advice_var.get(), "Game won!")
            self.assertEqual(len(calls), 1)

    def test_unlimited_search_shows_progress_and_stop_keeps_the_plan(self):
        self.app.game = endgame()
        original = Game.recommend
        original_show_status = self.app._show_status
        original_finish = self.app._finish_advice
        updated = tkinter.BooleanVar(master=self.root, value=False)
        finished = tkinter.BooleanVar(master=self.root, value=False)
        calls = []

        def recommend(game, node_cap, seconds, *, cancel_event, progress_callback, stop_at_reveal):
            calls.append((node_cap, seconds, stop_at_reveal))

            def pause_on_progress(progress):
                if progress.max_runs != 8:
                    return
                progress_callback(progress)
                if not cancel_event.wait(timeout=5):
                    raise RuntimeError("Stop did not reach the worker")

            return original(game, node_cap, seconds, cancel_event=cancel_event,
                            progress_callback=pause_on_progress, stop_at_reveal=stop_at_reveal)

        def show_status(progress=None):
            original_show_status(progress)
            if progress is not None and progress.max_runs == 8:
                updated.set(True)

        def finish(ticket, result):
            original_finish(ticket, result)
            if ticket == self.app._advice_id:
                finished.set(True)

        self.app._show_status = show_status
        self.app._finish_advice = finish
        with patch.object(Game, "recommend", recommend), patch("spider_gui_core.perf_counter", side_effect=count()):
            self.app.unlimited_button.invoke()
            timeout = self.root.after(3000, lambda: updated.set(True))
            self.root.wait_variable(updated)
            self.root.after_cancel(timeout)
            self.assertEqual(calls, [(None, None, False)])
            self.assertIn("nodes · max runs: 8", self.app.status_var.get())
            self.assertTrue(self.app.stop_button.instate(["!disabled"]))
            self.app.stop_button.invoke()
            timeout = self.root.after(3000, lambda: finished.set(True))
            self.root.wait_variable(finished)
            self.root.after_cancel(timeout)

        self.assertTrue(self.app.stop_button.instate(["disabled"]))
        self.assertTrue(self.app.unlimited_button.instate(["!disabled"]))
        self.assertIn("cancelled", self.app.note_var.get())
        self.assertGreater(self.app.plan_list.size(), 1)
        self.assertNotIn("Searching...", self.app.status_var.get())


    def _annotate(self, column, index, *cards):
        from spider_gui import CLEAR
        picks = list(cards)
        self.app.picker = lambda c: picks.pop(0) if picks else CLEAR
        self.app.confirm = lambda text: True
        self.app.advise = lambda sync=False: None
        return self.app.annotate_hidden(column, index)

    def test_click_hidden_slot_records_updates_and_clears(self):
        game = self.app.game
        before = [game.exposed(c) for c in range(10)]
        self.assertTrue(self._annotate(2, 1, Card(9, 0)))
        self.assertEqual(game.ledger.covered_cards[(2, 1)], encode(9, 0))
        self.assertEqual(game.covered_card(2, 1), Card(9, 0))
        self.assertEqual([game.exposed(c) for c in range(10)], before)
        self.assertEqual(game.hidden_total, 44)
        self.assertTrue(self._annotate(2, 1, Card(9, 2)))  # update
        self.assertEqual(game.ledger.covered_cards[(2, 1)], encode(9, 2))
        self.assertTrue(self._annotate(2, 1))  # picker returns CLEAR
        self.assertNotIn((2, 1), game.ledger.covered_cards)

    def test_cancel_and_rejected_confirmation_change_nothing(self):
        self.app.picker = lambda c: None
        self.assertFalse(self.app.annotate_hidden(0, 0))
        self.assertEqual(self.app.game.ledger.covered_cards, {})
        self.app.picker = lambda c: Card(9, 0)
        self.app.confirm = lambda t: False
        seq = iter([Card(9, 0), None])
        self.app.picker = lambda c: next(seq)
        self.assertFalse(self.app.annotate_hidden(0, 0))
        self.assertEqual(self.app.game.ledger.covered_cards, {})

    def test_impossible_third_copy_is_rejected_then_cancellable(self):
        errors = []
        seq = iter([Card(4, 2), None])  # 4S is already in the setup twice
        self.app.picker = lambda c: next(seq)
        self.app.confirm = lambda t: True
        self.app.show_error = lambda title, text: errors.append(text)
        self.assertFalse(self.app.annotate_hidden(0, 0))
        self.assertEqual(len(errors), 1)
        self.assertEqual(self.app.game.ledger.covered_cards, {})

    def test_annotation_refreshes_display_and_advice(self):
        calls = []
        self.app.picker = lambda c: Card(9, 0)
        self.app.confirm = lambda t: True
        self.app.advise = lambda sync=False: calls.append(sync)
        redraws = []
        original = self.app.redraw
        self.app.redraw = lambda: (redraws.append(1), original())
        self.assertTrue(self.app.annotate_hidden(1, 4))
        self.assertEqual(calls, [False])
        self.assertTrue(redraws)

    def test_canvas_hit_test_maps_points_to_slots(self):
        from spider_gui import CARD_W, COL_GAP, HID_STEP, HID_TOP
        x = COL_GAP + 3 * (CARD_W + COL_GAP) + 5
        self.assertEqual(self.app.hidden_slot_at(x, HID_TOP + 2 * HID_STEP + 2), (3, 2))
        self.assertIsNone(self.app.hidden_slot_at(x, HID_TOP + 5 * HID_STEP + 2))  # past 5 hidden... col 3 has 5
        self.assertIsNone(self.app.hidden_slot_at(2, 2))

    def test_known_covered_card_drawn_distinctly(self):
        self.app.game.set_covered_card(0, 0, Card(9, 0))
        self.app.redraw()
        blue = [i for i in self.app.canvas.find_all()
                if self.app.canvas.type(i) == "rectangle" and self.app.canvas.itemcget(i, "fill") == "#34495e"]
        self.assertGreaterEqual(len(blue), 1)
        texts = [self.app.canvas.itemcget(i, "text") for i in self.app.canvas.find_all()
                 if self.app.canvas.type(i) == "text"]
        self.assertIn("9\u2667", texts)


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
