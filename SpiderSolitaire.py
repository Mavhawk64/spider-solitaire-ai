from numbers import Integral
from typing import List

from bcolors import *
from Card import Card
from Deck import Deck
from Moves import Move, Moves


class SpiderSolitaire:
    MAX_MOVABLE_CARDS = 12  # A completed 13-card run is removed automatically.

    class RewardState:
        def __init__(
            self,
            exposed_hidden_card=False,
            created_empty_pile=False,
            built_sequence=False,
            built_on_higher_card_out_of_suit=False,
            maximized_card_exposure_before_new_deal=False,
        ):
            self.exposed_hidden_card = exposed_hidden_card
            self.created_empty_pile = created_empty_pile
            self.built_sequence = built_sequence
            self.built_on_higher_card_out_of_suit = built_on_higher_card_out_of_suit
            self.maximized_card_exposure_before_new_deal = (
                maximized_card_exposure_before_new_deal
            )
            self.undid_stock_draw = False

    def __init__(
        self, suits: int = 4, seed: int | float | str | bytes | bytearray | None = None
    ):
        # History stack for undo functionality.
        self.state_history: List[dict] = []
        self.stuck_moves = 0
        self.reward_state = self.RewardState()
        self.draw_count = 0
        self.completed_sets = 0
        self.undo_count = 0
        self.undo_from_stock_count = 0
        self.move_count = 0
        self.suits = suits
        self.seed = seed
        self.latest_move: Move = None
        self.all_moves = self.get_all_moves()

        # Build the deck based on the number of suits.
        if suits == 1:
            self.deck = Deck(8, 1, seed)
        elif suits == 2:
            self.deck = Deck(4, 2, seed)
        elif suits == 3:
            self.deck = Deck(2, 3, seed)
            self.deck.add_suit(0)
            self.deck.add_suit(1)
        else:
            # Standard Spider Solitaire uses 2 decks.
            self.deck = Deck(2, 4, seed)
        self.deck.shuffle()
        self.tableau: List[List[Card]] = [[] for _ in range(10)]  # 10 columns.
        self.deal_initial_cards()

    def get_all_moves(self) -> Moves:
        moves = Moves()
        for i in range(10):
            for j in range(10):
                for k in range(1, self.MAX_MOVABLE_CARDS + 1):
                    if i != j:
                        moves.append(Move("move", i, j, k))
        moves.append(Move("draw", -1, -1, -1))
        moves.append(Move("undo", -1, -1, -1))
        return moves

    def deal_initial_cards(self):
        """Deal cards to the tableau according to Spider Solitaire rules."""
        for i in range(10):
            for _ in range(6 if i < 4 else 5):
                card = self.deck.cards.pop()
                self.tableau[i].append(card)
        # Turn the top card of each column face up.
        for column in self.tableau:
            if column:
                column[-1].turn_face_up()

    def save_state(self):
        """Save reversible board state before applying an action."""
        snapshot = {
            "tableau": [
                [(card, card.face_up) for card in column] for column in self.tableau
            ],
            "deck": [(card, card.face_up, card.known) for card in self.deck.cards],
            "draw_count": self.draw_count,
            "stuck_moves": self.stuck_moves,
            "completed_sets": self.completed_sets,
            "latest_move": self.latest_move,
        }
        self.state_history.append(snapshot)
        self.reward_state = self.RewardState()

    def restore_state(self, snapshot: dict):
        """Restore card locations and visibility while retaining tableau knowledge."""
        self.tableau = []
        for saved_column in snapshot["tableau"]:
            column = []
            for card, face_up in saved_column:
                card.face_up = face_up
                column.append(card)
            self.tableau.append(column)

        self.deck.cards = []
        for card, face_up, known in snapshot["deck"]:
            card.face_up = face_up
            card.known = known
            self.deck.cards.append(card)
        self.draw_count = snapshot["draw_count"]
        self.stuck_moves = snapshot["stuck_moves"]
        self.completed_sets = snapshot["completed_sets"]
        self.reward_state = self.RewardState()
        self.latest_move = snapshot["latest_move"]

    @property
    def just_drew(self) -> bool:
        return self.latest_move is not None and self.latest_move.move_type == "draw"

    def can_undo(self) -> bool:
        """Check if there are any saved states to undo."""
        return bool(self.state_history)

    def can_draw(self) -> bool:
        """Check if the deck has enough cards to draw."""
        return len(self.deck.cards) >= 10

    def undo(self) -> bool:
        """
        Undo the player's latest move.
        Returns True if successful, False if no previous state exists.
        """
        if not self.state_history:
            print("No moves to undo.")
            return False
        undid_stock_draw = self.just_drew
        self.restore_state(self.state_history.pop())
        self.reward_state.undid_stock_draw = undid_stock_draw

        self.undo_count += 1
        if undid_stock_draw:
            self.undo_from_stock_count += 1
        self.move_count += 1
        return True

    def draw_cards(self) -> bool:
        """Save the board and deal one card to each column, including empty columns."""
        if not self.can_draw():
            print("Not enough cards in the deck to draw.")
            return False
        self.save_state()
        for column in self.tableau:
            card = self.deck.deal()
            if card:
                card.turn_face_up()
                column.append(card)
        self.remove_complete_sets()
        self.draw_count += 1
        self.move_count += 1
        self.latest_move = Move("draw", -1, -1, -1)
        return True

    def get_game_state(self) -> str:
        """Return a string representation of the current game state."""
        state = ""
        for column in self.tableau:
            state += "".join([f"{card.display()}" for card in column if card.face_up])
            state += "|"
        return state

    def get_num_clear_piles(self) -> int:
        """Return the number of empty piles."""
        return sum([1 for column in self.tableau if len(column) == 0])

    def get_possible_moves(self) -> Moves:
        """Find all possible valid moves in the current game state."""
        moves = Moves()

        # Check for valid card movements
        for i, column in enumerate(self.tableau):
            bundles = self.find_bundles(column)
            if not bundles:
                continue
            for bundle in bundles:
                for j, target_column in enumerate(self.tableau):
                    if i == j:
                        continue
                    if self.can_move_bundle(bundle, target_column):
                        moves.append(Move("move", i, j, len(bundle)))

        # Check if a draw is possible
        if self.can_draw():
            moves.append(Move("draw", -1, -1, -1))

        # Check if undo is possible
        if self.can_undo():
            moves.append(Move("undo", -1, -1, -1))

        return moves

    def find_bundles(self, column: List[Card]) -> List[List[Card]]:
        """
        Find all possible movable bundles in a given column.
        A bundle is a sequence of face-up cards in descending order and of the same suit.
        """
        bundles: List[List[Card]] = []
        for length in range(1, min(len(column), self.MAX_MOVABLE_CARDS) + 1):
            bundle = column[-length:]
            if not self.is_suited_sequence(bundle):
                break
            bundles.append(bundle)
        return bundles

    @staticmethod
    def is_suited_sequence(cards: List[Card]) -> bool:
        return bool(cards) and all(card.face_up for card in cards) and all(
            upper.suit == lower.suit and upper.rank == lower.rank + 1
            for upper, lower in zip(cards, cards[1:])
        )

    def can_move_bundle(self, bundle: List[Card], target_column: List[Card]) -> bool:
        """
        Check if a bundle can be moved to the target column.
        """
        if not self.is_suited_sequence(bundle) or len(bundle) > self.MAX_MOVABLE_CARDS:
            return False
        return not target_column or (
            target_column[-1].face_up and target_column[-1].rank == bundle[0].rank + 1
        )

    def move_bundle(
        self,
        source_column_index: int,
        target_column_index: int,
        bundle_length: int | None = None,
    ) -> bool:
        """Save the board and move a legal bundle between tableau columns."""
        if not all(
            isinstance(value, Integral) and not isinstance(value, bool)
            for value in (source_column_index, target_column_index, bundle_length)
        ):
            print("Invalid move: Column indices and bundle length must be integers.")
            return False
        column_count = len(self.tableau)
        if not (
            0 <= source_column_index < column_count
            and 0 <= target_column_index < column_count
            and source_column_index != target_column_index
        ):
            print("Invalid move: Choose two distinct tableau columns.")
            return False

        source_column = self.tableau[source_column_index]
        target_column = self.tableau[target_column_index]

        if not 1 <= bundle_length <= len(source_column):
            print("Invalid move: No such bundle in the source column.")
            return False

        bundle = source_column[-bundle_length:]
        if self.can_move_bundle(bundle, target_column):
            self.save_state()
            self.tableau[source_column_index] = source_column[:-bundle_length]
            target_column.extend(bundle)
            self.remove_complete_sets()
            self.move_count += 1
            self.latest_move = Move(
                "move", source_column_index, target_column_index, bundle_length
            )
            return True
        print("Invalid move: Bundle cannot be moved to the target column.")
        return False

    def remove_complete_sets(self):
        """
        Remove complete sets (King to Ace of the same suit) from the tableau.
        Also, flip the next card in a column if it is face down.
        Note: Automatic flips and removals are not separately saved; they are part of the move.
        """
        for column in self.tableau:
            while len(column) >= 13 and self.is_complete_set(column[-13:]):
                del column[-13:]
                self.reward_state.built_sequence = True
                self.completed_sets += 1
            if column and not column[-1].face_up:
                column[-1].turn_face_up()
                self.reward_state.exposed_hidden_card = True
            elif len(column) == 0:
                self.reward_state.created_empty_pile = True

    def is_complete_set(self, cards: List[Card]) -> bool:
        """
        Check if the given 13 cards form a complete set (King to Ace) of the same suit.
        """
        return len(cards) == 13 and cards[0].rank == 13 and self.is_suited_sequence(cards)

    def show_bundles(self):
        """Display all movable bundles in each column."""
        for i in range(10):
            print("Column %d:" % i)
            for bundle in self.find_bundles(self.tableau[i]):
                print("[", end="")
                for card in bundle:
                    print(card.display(), end=" ")
                print("]", end=" ")
            print()

    def has_won(self) -> bool:
        """Check for eight completed runs and no cards left to play."""
        return self.completed_sets == 8 and not self.deck.cards and not any(self.tableau)

    def get_reward(self, move: Move) -> int:
        """
        Calculate the reward for the given move.
        The reward is based on the changes in the game state.
        Card Revealed: +10 points
        Foundation Completed: +130 points
        Undo: -5 points
        Hints: No points deducted
        Undo from Stock: -100 points
        """
        reward = 0
        if self.reward_state.exposed_hidden_card:
            reward += 10
        if self.reward_state.built_sequence:
            reward += 130
        if move.move_type == "undo":
            reward -= 5
            if self.reward_state.undid_stock_draw:
                reward -= 100
        if self.has_won():
            reward += 1e6 / self.move_count
        return reward

    def execute_move(self, move: Move) -> tuple[int, bool]:
        """
        Execute a move based on the given Move object.
        Returns the reward and a boolean indicating if the game is over.
        """
        if move.move_type == "move":
            applied = self.move_bundle(move.source, move.target, move.bundle_length)
        elif move.move_type == "draw":
            applied = self.draw_cards()
        elif move.move_type == "undo":
            applied = self.undo()
        else:
            raise ValueError("Invalid move type.")
        if not applied:
            raise ValueError(f"Illegal action: {move}")
        return self.get_reward(move), self.has_won()

    def display_board(self):
        """Display the current state of the game board."""
        print("Spider Solitaire Board:")
        max_length = max([len(column) for column in self.tableau])
        for row in range(max_length):
            row_display = []
            for column in self.tableau:
                if row < len(column):
                    row_display.append(column[row].display())
                else:
                    row_display.append("   ")
            print(" ".join(row_display))
        print("\nDraw Pile: {} cards".format(len(self.deck.cards)))
