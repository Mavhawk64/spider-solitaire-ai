import copy
import io
import unittest
from contextlib import redirect_stdout

from Card import Card
from Moves import Move, Moves
from SpiderSolitaire import SpiderSolitaire


def card(rank, suit=0, face_up=True):
    result = Card(suit, rank)
    if face_up:
        result.turn_face_up()
    return result


def run(suit=0):
    return [card(rank, suit) for rank in range(13, 0, -1)]


def board_with(*columns):
    game = SpiderSolitaire(seed=0)
    game.tableau = list(columns) + [[] for _ in range(10 - len(columns))]
    game.deck.cards = []
    return game


def card_state(cards):
    return [(card.rank, card.suit, card.face_up, card.known) for card in cards]


def board_state(game):
    return (
        [card_state(column) for column in game.tableau],
        card_state(game.deck.cards),
        game.completed_sets,
        game.draw_count,
        game.stuck_moves,
        game.latest_move,
        game.just_drew,
    )


def move_key(move):
    return move.move_type, move.source, move.target, move.bundle_length


class SpiderSolitaireRulesTest(unittest.TestCase):
    def test_initial_deal(self):
        game = SpiderSolitaire(4, 0)
        self.assertEqual([len(col) for col in game.tableau], [6] * 4 + [5] * 6)
        self.assertEqual(len(game.deck.cards), 50)
        for column in game.tableau:
            self.assertEqual([c.face_up for c in column], [False] * (len(column) - 1) + [True])
        self.assertTrue(all(not c.face_up for c in game.deck.cards))
        self.assertEqual(board_state(game), board_state(SpiderSolitaire(4, 0)))
        for suits in (1, 2, 3, 4):
            with self.subTest(suits=suits):
                suited_game = SpiderSolitaire(suits, 0)
                cards = suited_game.deck.cards + [c for col in suited_game.tableau for c in col]
                self.assertEqual(len(cards), 104)
                self.assertEqual({c.suit for c in cards}, set(range(suits)))

    def test_same_suit_bundle_can_land_on_different_suit(self):
        game = board_with([card(7), card(6)], [card(8, suit=1)])
        self.assertIn(("move", 0, 1, 2), map(move_key, game.get_possible_moves()))
        self.assertTrue(game.move_bundle(0, 1, 2))
        self.assertEqual(game.tableau[0], [])
        self.assertEqual([(c.rank, c.suit) for c in game.tableau[1]], [(8, 1), (7, 0), (6, 0)])

    def test_invalid_attempts_leave_board_and_history_intact(self):
        game = board_with(
            [card(7), card(6)],
            [card(8)],
            [card(7, face_up=False), card(6)],
            [card(7), card(5)],
            [card(7), card(6, suit=1)],
        )
        with redirect_stdout(io.StringIO()):
            self.assertFalse(game.undo())
            self.assertFalse(game.can_undo())
            self.assertEqual((game.undo_count, game.move_count), (0, 0))
            self.assertTrue(game.move_bundle(0, 6, 2))
            before = board_state(game)
            history = tuple(game.state_history)
            reward_state = vars(game.reward_state).copy()
            invalid_moves = [
                (-1, 1, 1), (6, -1, 1), (10, 1, 1), (6, 10, 1), (6, 6, 1),
                (6, 1, 0), (6, 1, -1), (6, 1, 3), (6, 1, None), (6, 1, 1.5),
                (6, 1, True), (6, 1), (6, 1, 1), (5, 7, 1),
                (2, 1, 2), (3, 1, 2), (4, 1, 2),
            ]
            for args in invalid_moves:
                with self.subTest(move=args):
                    self.assertFalse(game.move_bundle(*args))
                    with self.assertRaises(ValueError):
                        game.execute_move(Move("move", *args))
            self.assertFalse(game.draw_cards())
            with self.assertRaises(ValueError):
                game.execute_move(Move("draw", -1, -1, -1))
            self.assertEqual(board_state(game), before)
            self.assertEqual(tuple(game.state_history), history)
            self.assertEqual(vars(game.reward_state), reward_state)
            self.assertEqual((game.move_count, game.undo_count, game.undo_from_stock_count), (1, 0, 0))
            self.assertTrue(game.undo())

    def test_hidden_top_cards_are_neither_movable_nor_valid_targets(self):
        game = board_with([card(7)], [card(8, face_up=False)])
        with redirect_stdout(io.StringIO()):
            self.assertFalse(game.move_bundle(0, 1, 1))
            self.assertFalse(game.move_bundle(1, 2, 1))
        listed = {move_key(move) for move in game.get_possible_moves()}
        self.assertNotIn(("move", 0, 1, 1), listed)
        self.assertNotIn(("move", 1, 2, 1), listed)
        self.assertFalse(game.can_undo())

    def test_catalog_and_execution_agree_before_and_after_draw(self):
        game = SpiderSolitaire(4, 0)
        for draw_count in range(2):
            with self.subTest(draw_count=draw_count), redirect_stdout(io.StringIO()):
                listed = {move_key(move) for move in game.get_possible_moves()}
                accepted = set()
                for move in game.all_moves:
                    key = move_key(move)
                    # Try masked actions on the original board and legal actions on a copy.
                    candidate = copy.deepcopy(game) if key in listed else game
                    try:
                        candidate.execute_move(move)
                    except ValueError:
                        continue
                    accepted.add(key)
                    self.assertIn(key, listed)
                self.assertEqual(accepted, listed)
                self.assertTrue(game.draw_cards())

    def test_eighth_run_undo_and_replay(self):
        last_run = run(3)
        game = board_with(last_run[-1:], last_run[:-1])
        game.completed_sets = 7
        final_move = Move("move", 0, 1, 1)
        before = board_state(game)
        self.assertFalse(game.has_won())
        self.assertTrue(game.execute_move(final_move)[1])
        self.assertEqual(game.completed_sets, 8)
        self.assertEqual(game.execute_move(Move("undo", -1, -1, -1)), (-5, False))
        self.assertEqual(board_state(game), before)
        self.assertTrue(game.execute_move(final_move)[1])
        self.assertEqual(game.completed_sets, 8)
        self.assertEqual((game.move_count, game.undo_count), (3, 1))

    def test_hidden_card_prevents_complete_run_removal(self):
        incomplete_run = run()
        incomplete_run[0] = card(13, face_up=False)
        game = board_with(incomplete_run[-1:], incomplete_run[:-1])
        self.assertTrue(game.move_bundle(0, 1, 1))
        self.assertEqual(game.completed_sets, 0)
        self.assertEqual(len(game.tableau[1]), 13)
        self.assertFalse(game.tableau[1][0].face_up)

    def test_undo_retains_knowledge_of_tableau_cards_across_multiple_actions(self):
        hidden = card(9, face_up=False)
        completed = run()
        game = board_with(completed[-1:], [hidden, *completed[:-1]], [card(5)], [card(6)])
        self.assertTrue(game.move_bundle(2, 3, 1))
        self.assertTrue(game.move_bundle(0, 1, 1))
        self.assertTrue(hidden.face_up)
        self.assertTrue(game.undo())
        self.assertFalse(game.tableau[1][0].face_up)
        self.assertTrue(game.tableau[1][0].known)
        self.assertTrue(game.undo())
        self.assertFalse(game.tableau[1][0].face_up)
        self.assertTrue(game.tableau[1][0].known)

    def test_stock_completion_and_consecutive_undos(self):
        game = board_with(run()[:-1])
        game.deck.cards = [card(8, face_up=False) for _ in range(19)] + [card(1, face_up=False)]
        draw = Move("draw", -1, -1, -1)
        undo = Move("undo", -1, -1, -1)
        before = board_state(game)
        self.assertEqual(game.execute_move(draw), (130, False))
        self.assertEqual((game.draw_count, game.completed_sets), (1, 1))
        self.assertEqual(len(game.deck.cards), 10)
        self.assertEqual([len(col) for col in game.tableau], [0] + [1] * 9)
        after_first_draw = board_state(game)
        self.assertEqual(game.execute_move(draw), (0, False))
        self.assertEqual((game.draw_count, game.completed_sets), (2, 1))
        self.assertEqual(game.execute_move(undo), (-105, False))
        self.assertEqual(board_state(game), after_first_draw)
        self.assertEqual(game.execute_move(undo), (-105, False))
        self.assertEqual(board_state(game), before)
        self.assertEqual((game.move_count, game.undo_count, game.undo_from_stock_count), (4, 2, 2))
        self.assertEqual(game.execute_move(draw), (130, False))
        self.assertEqual((game.draw_count, game.completed_sets), (1, 1))

    def test_undo_move_after_draw_gets_only_regular_penalty(self):
        game = board_with()
        game.deck.cards = [card(7, face_up=False) for _ in range(9)] + [card(6, face_up=False)]
        self.assertTrue(game.draw_cards())
        self.assertTrue(game.move_bundle(0, 1, 1))
        undo = Move("undo", -1, -1, -1)
        self.assertEqual(game.execute_move(undo), (-5, False))
        self.assertTrue(game.just_drew)
        self.assertEqual(game.execute_move(undo), (-105, False))
        self.assertFalse(game.just_drew)
        self.assertEqual((game.undo_count, game.undo_from_stock_count), (2, 1))

    def test_win_requires_eight_runs_and_no_remaining_cards(self):
        game = board_with()
        for count in (0, 7, 9):
            game.completed_sets = count
            self.assertFalse(game.has_won())
        game.completed_sets = 8
        self.assertTrue(game.has_won())
        game.deck.cards.append(card(1, face_up=False))
        self.assertFalse(game.has_won())
        game.deck.cards.clear()
        game.tableau[0].append(card(1, face_up=False))
        self.assertFalse(game.has_won())

    def test_move_catalogs_are_independent_and_keep_action_ids(self):
        first = SpiderSolitaire(seed=0).all_moves
        second = SpiderSolitaire(seed=0).all_moves
        expected = [
            ("move", source, target, length)
            for source in range(10)
            for target in range(10)
            if source != target
            for length in range(1, 13)
        ] + [("draw", -1, -1, -1), ("undo", -1, -1, -1)]
        self.assertEqual(list(map(move_key, first)), expected)
        self.assertEqual(list(map(move_key, second)), expected)
        self.assertEqual(second.index(Move("draw", -1, -1, -1)), 1080)
        self.assertEqual(second.index(Move("undo", -1, -1, -1)), 1081)
        first.append(Move("undo", -1, -1, -1))
        self.assertEqual(len(second), 1082)
        source = []
        Moves(source).append(Move("draw", -1, -1, -1))
        self.assertEqual(source, [])


if __name__ == "__main__":
    unittest.main()
