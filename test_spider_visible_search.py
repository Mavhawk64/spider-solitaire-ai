import unittest

from Moves import Move
from SpiderSolitaire import SpiderSolitaire
from spider_advisor import Action, legal_actions, observe
from spider_visible_search import (
    DRAW,
    Config,
    encode,
    plan,
    play,
    replay,
    score,
    tableau_actions,
    transfer,
)
from test_spider_solitaire import board_with, card, run


def fixture(columns, stock=0):
    tableau = []
    for hidden, exposed in columns:
        visible = [
            card("0A23456789TJQK".index(rank), "SHDC".index(suit))
            for rank, suit in exposed.split()
        ]
        tableau.append([card(13, face_up=False) for _ in range(hidden)] + visible)
    game = board_with(*tableau)
    game.deck.cards = [card(13, face_up=False) for _ in range(stock)]
    return game


class VisibleSearchTest(unittest.TestCase):
    def test_hidden_cards_and_stock_order_do_not_change_the_plan(self):
        first = SpiderSolitaire(4, 17)
        second = SpiderSolitaire(4, 17)
        hidden = [column[0] for column in second.tableau]
        for index, column in enumerate(second.tableau):
            column[0] = hidden[(index + 1) % len(hidden)]
            column[0].known = True
        second.deck.cards.reverse()
        second.seed = 999
        self.assertNotEqual(first.deck.cards, second.deck.cards)
        self.assertNotEqual([col[0] for col in first.tableau], [col[0] for col in second.tableau])
        observation = observe(first)
        actions = legal_actions(first)
        self.assertEqual(observation, observe(second))
        self.assertEqual(actions, legal_actions(second))
        self.assertEqual(plan(observation, actions), plan(observe(second), legal_actions(second)[::-1]))

    def test_backstep_reopens_workspace_and_preserves_a_long_suited_run(self):
        game = fixture(
            [
                (0, "4S 3S 2S"),
                (5, "8D"),
                (5, "KD QD JD TD"),
                (2, "KH"),
                (2, "KD"),
                (0, ""),
                (3, "QS"),
                (3, "3C 2H AC"),
                (4, "9H 8C 7H 6C 5D 4D 3D"),
                (2, "QC JS TS 9S 8S 7S 6C"),
            ],
            stock=50,
        )
        observation = observe(game)
        board = encode(observation)
        config = Config(profile="access")
        result = plan(observation, legal_actions(game), config)
        self.assertEqual(result.actions[:4], (
            Action("move", 9, 5, 1),
            Action("move", 9, 1, 1),
            Action("move", 5, 1, 1),
            Action("move", 9, 6, 4),
        ))
        first, _, flips = transfer(board, result.actions[0])
        self.assertFalse(flips)
        self.assertLess(score(first, config.profile), score(board, config.profile))
        self.assertEqual(first.count(b""), 0)
        for index, action in enumerate(result.actions):
            self.assertIn(action, legal_actions(game))
            board, _, flips = transfer(board, action)
            self.assertEqual(bool(flips), index == len(result.actions) - 1)
            game.execute_move(Move(*action))
            if not flips:
                self.assertEqual(board, encode(observe(game)))
            if index == 2:
                self.assertEqual(board.count(b""), 1)
            if index == 3:
                self.assertEqual(board[6][-5:], bytes([12, 11, 10, 9, 8]))
        self.assertEqual(flips, (6,))
        self.assertEqual(observation.columns[6].covered - 1, observe(game).columns[6].covered)

    def test_finishing_run_bypasses_fragment_score(self):
        final_run = run(3)
        game = board_with(final_run[-4:], final_run[:-4])
        game.completed_sets = 7
        observation = observe(game)
        expected = (Action("move", 0, 1, 4),)
        for endgame_budget in (0, 100):
            config = Config(endgame_nodes=endgame_budget)
            self.assertEqual(plan(observation, legal_actions(game), config).actions, expected)

    def test_exact_candidates_and_transition_match_engine_along_a_win(self):
        seed = 12
        outcome = play(seed, Config(), 500)
        self.assertEqual((outcome.status, outcome.runs, outcome.moves), ("win", 8, 153))
        self.assertEqual(replay(seed, outcome.trace), (True, 8, 153))
        self.assertEqual(outcome.trace.count(DRAW), 5)
        game = SpiderSolitaire(4, seed)
        for action in outcome.trace:
            public = observe(game)
            legal = legal_actions(game)
            board = encode(public)
            self.assertEqual(set(tableau_actions(board)), {item for item in legal if item != DRAW})
            self.assertIn(action, legal)
            game.execute_move(Move(*action))
            if action != DRAW:
                successor, runs, flips = transfer(board, action)
                actual = observe(game)
                self.assertEqual(runs, actual.completed_runs - public.completed_runs)
                self.assertEqual(
                    set(flips),
                    {i for i, col in enumerate(actual.columns) if col.covered < public.columns[i].covered},
                )
                if not flips:
                    self.assertEqual(successor, encode(actual))
        self.assertTrue(game.has_won())
        self.assertEqual(game.undo_count, 0)

    def test_policy_prunes_empty_column_swaps_and_distinguishes_stock_modes(self):
        game = fixture([(0, "2S")], stock=10)
        observation = observe(game)
        legal = legal_actions(game)
        swap = Action("move", 0, 1, 1)
        self.assertIn(swap, legal)
        self.assertNotIn(swap, tuple(tableau_actions(encode(observation), prune_empty_targets=True)))
        self.assertEqual(plan(observation, legal).actions, (DRAW,))
        self.assertEqual(plan(observation, legal, Config(strict_stock=True)).actions, ())

    def test_strict_stock_can_rearrange_to_fill_workspace_before_dealing(self):
        game = fixture([(0, "KS QS")] + [(0, "KC")] * 8, stock=10)
        result = plan(observe(game), legal_actions(game), Config(strict_stock=True))
        self.assertEqual(result.actions, (Action("move", 0, 9, 1), DRAW))
        game.execute_move(Move(*result.actions[0]))
        self.assertEqual(game.get_num_clear_piles(), 0)

    def test_deterministic_node_cap_and_replay_rejects_undo(self):
        game = SpiderSolitaire(4, 17)
        config = Config(nodes=1)
        observation = observe(game)
        actions = legal_actions(game)
        first = plan(observation, actions, config)
        self.assertEqual((first.nodes, first.limited), (1, True))
        self.assertEqual(first, plan(observation, actions, config))
        self.assertIn(first.actions[0], actions)
        with self.assertRaisesRegex(ValueError, "Illegal forward action at step 2"):
            replay(17, (DRAW, Action("undo")))


if __name__ == "__main__":
    unittest.main()
