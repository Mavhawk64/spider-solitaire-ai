import unittest

from Moves import Move
from SpiderSolitaire import SpiderSolitaire
from spider_advisor import Action
from spider_undo_search import (
    DRAW, UNDO, Ledger, Position, Table, Weights, reveal, run_game, successors,
)


class UndoSearchTests(unittest.TestCase):
    def test_scout_observes_each_row_and_restores_public_opening(self):
        table = Table(0, 100, strict_stock=True)
        initial = table.position
        table.scout()
        self.assertEqual(table.position, initial)
        self.assertEqual(table.trace, [DRAW] * 5 + [UNDO] * 5)
        self.assertEqual(len(table.ledger.stock), 5)
        self.assertEqual(table.ledger.covered_cards, {})

        for row in range(5):
            card_row = table.ledger.stock[row]
            table.play(DRAW)
            self.assertEqual(card_row, tuple(cards[-1] for _, cards in table.position.columns))

    def test_undo_retains_only_observed_coordinates(self):
        table = Table(0, 100, strict_stock=False)
        opening = table.position
        self.assertEqual(table.ledger.covered_cards, {})
        action = Action("move", 1, 8, 1)
        table.play(action)
        exposed = table.position.columns[1][1][0]
        covered = table.position.columns[1][0]
        table.play(UNDO)
        self.assertEqual(table.position, opening)
        self.assertEqual(table.ledger.covered_cards, {(1, covered): exposed})

        candidates = dict(successors(opening, table.ledger, False, False))
        predicted, unknown = reveal(candidates[action], table.ledger)
        self.assertFalse(unknown)
        table.play(action)
        self.assertEqual(predicted, table.position)

    def test_unknown_flip_cannot_be_simulated_until_observed(self):
        table = Table(0, 100, strict_stock=False)
        action = Action("move", 1, 8, 1)
        candidates = dict(successors(table.position, table.ledger, False, False))
        predicted, unknown = reveal(candidates[action], table.ledger)
        self.assertTrue(unknown)
        self.assertEqual(predicted.columns[1][1], b"")
        self.assertEqual(table.ledger.covered_cards, {})
        table.play(action)
        predicted, unknown = reveal(predicted, table.ledger)
        self.assertFalse(unknown)
        self.assertEqual(predicted, table.position)

    def test_pending_draw_keeps_row_when_dealt_card_is_removed(self):
        ledger = Ledger()
        ledger.stock[4] = (1,) + (5,) * 9
        position = Position(
            ((1, bytes(range(13, 1, -1))),) + ((0, b"\x06"),) * 9, 4, 0,
        )
        candidates = dict(successors(position, ledger, False, False))
        self.assertEqual(candidates[DRAW].runs, 1)
        self.assertEqual(candidates[DRAW].columns[0], (1, b""))
        ledger.covered_cards[0, 0] = 9
        predicted, unknown = reveal(candidates[DRAW], ledger)
        self.assertFalse(unknown)
        self.assertEqual(predicted.columns[0], (0, b"\x09"))

    def test_strict_draw_policy_and_optional_pruning(self):
        ledger = Ledger()
        ledger.stock[0] = (1,) * 10
        position = Position(
            ((0, b"\x05\x04"), (0, b"\x15"), (0, b"")) + ((1, b"\x06"),) * 7,
            0, 0,
        )
        split_off_suit = Action("move", 0, 1, 1)
        permissive = dict(successors(position, ledger, False, False))
        strict = dict(successors(position, ledger, True, False))
        pruned = dict(successors(position, ledger, False, True))
        self.assertIn(DRAW, permissive)
        self.assertNotIn(DRAW, strict)
        self.assertIn(split_off_suit, strict)
        self.assertNotIn(split_off_suit, pruned)

    def test_node_and_action_caps_are_reported_separately(self):
        args = (False, Weights(), True, True)
        self.assertEqual(run_game(0, "search", 5, 0, 5, *args)["status"], "action cap")
        self.assertEqual(run_game(0, "search", 10, 0, 5, *args)["status"], "node cap")
        self.assertEqual(run_game(0, "search", 10, 10, 0, *args)["status"], "time cap")

    def test_seed_zero_winning_trace_replays_using_only_the_engine(self):
        result = run_game(0, "search", 5000, 100000, 60, False, Weights(), True, True)
        self.assertEqual(result["status"], "win")
        self.assertEqual(result["learned_stock"], 50)
        self.assertGreater(result["undos"], 5)
        engine = SpiderSolitaire(suits=4, seed=0)
        for action in result["trace"]:
            move = Move(*action)
            self.assertGreaterEqual(engine.get_possible_moves().index(move), 0)
            engine.execute_move(move)
        self.assertTrue(engine.has_won())
        self.assertEqual(result["runs"], 8)
        self.assertEqual(result["actions"], engine.move_count)
        self.assertEqual(result["observations"], engine.move_count + 1)


if __name__ == "__main__":
    unittest.main()
