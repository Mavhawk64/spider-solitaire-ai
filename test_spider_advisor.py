import unittest
from unittest.mock import patch

from Moves import Move
from SpiderSolitaire import SpiderSolitaire
from spider_advisor import (
    Action,
    Observation,
    VisibleCard,
    VisibleColumn,
    choose_action,
    legal_actions,
    observe,
    run_game,
)
from test_spider_solitaire import board_with, card, run


class AdvisorTest(unittest.TestCase):
    def test_different_hidden_deals_produce_same_public_inputs_and_advice(self):
        first = SpiderSolitaire(4, 0)
        second = SpiderSolitaire(4, 0)
        hidden = [column[0] for column in second.tableau]
        self.assertGreater(len({c.rank for c in hidden}), 1)
        for index, column in enumerate(second.tableau):
            covered = hidden[(index + 1) % len(hidden)]
            covered.known = True
            column[0] = covered
        second.deck.cards.reverse()
        self.assertNotEqual(
            [col[0] for col in first.tableau], [col[0] for col in second.tableau]
        )
        self.assertNotEqual(first.deck.cards, second.deck.cards)

        expected = Observation(
            tuple(
                VisibleColumn(
                    len(column) - 1, (VisibleCard(column[-1].rank, column[-1].suit),)
                )
                for column in first.tableau
            ),
            50,
            0,
        )
        captured = []

        def record_advice(observation, actions, visited):
            choice = choose_action(observation, actions, visited)
            captured.append((observation, actions, visited, choice))
            return choice

        for game in (first, second):
            with patch("spider_advisor.SpiderSolitaire", return_value=game):
                run_game(0, 1, advisor=record_advice)

        self.assertEqual(captured[0], captured[1])
        observation, actions, visited, choice = captured[0]
        self.assertEqual(observation, expected)
        self.assertEqual(visited, frozenset())
        self.assertIsInstance(actions, tuple)
        self.assertTrue(all(type(action) is Action for action in actions))
        self.assertIn(choice, actions)
        with self.assertRaises(AttributeError):
            observation.columns[0].exposed[0].rank = 1

    def test_forward_actions_match_engine_and_exclude_undo(self):
        game = SpiderSolitaire(4, 0)
        game.execute_move(Move(*Action("draw")))
        engine_actions = tuple(
            (move.move_type, move.source, move.target, move.bundle_length)
            for move in game.get_possible_moves()
        )
        self.assertIn(("undo", -1, -1, -1), engine_actions)
        actions = legal_actions(game)
        self.assertEqual(
            actions, tuple(action for action in engine_actions if action[0] != "undo")
        )
        self.assertIn(choose_action(observe(game), actions), actions)

    def test_ties_resolve_by_columns_regardless_of_action_order(self):
        game = board_with(
            [card(12, face_up=False), card(6)],
            [card(7)],
            [card(7)],
        )
        actions = legal_actions(game)
        expected = Action("move", 0, 1, 1)
        self.assertEqual(choose_action(observe(game), actions), expected)
        self.assertEqual(choose_action(observe(game), actions[::-1]), expected)

    def test_stock_competes_with_tableau_moves(self):
        game = board_with([card(7), card(6)])
        game.deck.cards = [card(12, suit=2, face_up=False) for _ in range(10)]
        actions = legal_actions(game)
        self.assertIn(Action("move", 0, 1, 1), actions)
        self.assertEqual(choose_action(observe(game), actions), Action("draw"))

    def test_suited_join_beats_same_rank_mixed_join(self):
        game = board_with([card(6)], [card(7, suit=1)], [card(7)])
        self.assertEqual(
            choose_action(observe(game), legal_actions(game)), Action("move", 0, 2, 1)
        )

    def test_permuting_empty_column_is_a_visible_no_op(self):
        game = board_with([card(6)])
        actions = legal_actions(game)
        self.assertTrue(actions)
        self.assertIsNone(choose_action(observe(game), actions))

    def test_visible_history_stops_a_reversible_cycle(self):
        game = board_with(
            [card(7, suit=1), card(6)], [card(7, suit=2)], *([card(13)] for _ in range(8))
        )
        with patch("spider_advisor.SpiderSolitaire", return_value=game):
            result = run_game(0, 10, trace=True)
        self.assertEqual((result.status, result.actions), ("stuck", 1))
        self.assertEqual(result.trace, (Action("move", 0, 1, 1),))
        self.assertIn(Action("move", 1, 0, 1), legal_actions(game))
        self.assertEqual(game.undo_count, 0)

    def test_history_resets_after_stock_draw(self):
        game = board_with(
            [card(7, suit=1), card(6)], [card(7, suit=2)], *([card(13)] for _ in range(8))
        )
        game.deck.cards = [card(12, suit=2, face_up=False) for _ in range(10)]
        histories = []

        def take_neutral_move_first(observation, actions, visited):
            histories.append(visited)
            if len(histories) == 1:
                return Action("move", 0, 1, 1)
            if len(histories) == 2:
                return choose_action(observation, actions, visited)
            return None

        with patch("spider_advisor.SpiderSolitaire", return_value=game):
            result = run_game(0, 10, trace=True, advisor=take_neutral_move_first)
        self.assertEqual(result.trace, (Action("move", 0, 1, 1), Action("draw")))
        self.assertEqual([len(history) for history in histories], [0, 1, 0])

    def test_win_on_last_budgeted_action(self):
        final_run = run(3)
        game = board_with(final_run[-1:], final_run[:-1])
        game.completed_sets = 7
        with patch("spider_advisor.SpiderSolitaire", return_value=game):
            result = run_game(0, 1)
        self.assertEqual((result.status, result.runs, result.actions), ("win", 8, 1))
        self.assertEqual(result.trace, ())

    def test_seeded_trace_is_repeatable_and_replays_within_budget(self):
        seed, cap = 0, 12
        first = run_game(seed, cap, trace=True)
        second = run_game(seed, cap, trace=True)
        other_seed = run_game(1, cap, trace=True)
        self.assertEqual((first.status, first.actions), ("budget exhausted", cap))
        self.assertEqual(first.trace, second.trace)
        self.assertNotEqual(first.trace, other_seed.trace)
        replay = SpiderSolitaire(4, seed)
        for action in first.trace:
            self.assertIn(action, legal_actions(replay))
            replay.execute_move(Move(*action))
        self.assertEqual(
            (replay.completed_sets, replay.move_count, replay.undo_count), (first.runs, cap, 0)
        )

        zero = run_game(seed, 0, trace=True)
        self.assertEqual((zero.status, zero.actions, zero.trace), ("budget exhausted", 0, ()))
        with self.assertRaises(ValueError):
            run_game(seed, -1)


if __name__ == "__main__":
    unittest.main()
