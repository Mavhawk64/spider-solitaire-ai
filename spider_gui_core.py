"""GUI-independent model for the interactive four-suit Spider undo assistant.

Parses the "cheaty" opening (deal 0 plus five stock rows), tracks the board
as a ``spider_undo_search.Position`` with a persistent ``Ledger`` of learned
hidden and stock cards, and asks the deterministic search for the next move.
"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from heapq import heappop, heappush
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event
from time import perf_counter
from typing import NamedTuple

from spider_undo_search import (
    COLUMN_COUNT, STOCK_ROWS, Action, Ledger, Node, Position, Weights,
    encode, key, reveal, score, successors,
)

RANK_TEXT = {1: "A", 11: "J", 12: "Q", 13: "K"}
RANK_CODES = {"A": 1, "T": 10, "J": 11, "Q": 12, "K": 13, **{str(n): n for n in range(2, 10)}, "10": 10}
# Suit indexes follow Card.suit_names: Clubs, Diamonds, Spades, Hearts.
SUIT_LETTERS = "CDSH"
SUIT_NAMES = ("Clubs", "Diamonds", "Spades", "Hearts")
# Clubs are the white club and Spades the white spade so they are never confused.
SUIT_SYMBOLS = ("\u2667", "\u2666", "\u2660", "\u2665")  # ♧ ♦ ♠ ♥
COPIES_PER_CARD = 2  # two decks
TOTAL_RUNS = 8
QUICK_NODES, QUICK_SECONDS = 8000, 2.0
DEEP_NODES, DEEP_SECONDS = 100_000, 20.0
SAVE_VERSION = 1

_ROW_RE = re.compile(r"^\s*([0-5])\s*[-:=.)]\s*(.*?)\s*$")
_CARD_RE = re.compile(r"(10|[A2-9TJQK])([CDSH])", re.IGNORECASE)


class SetupError(ValueError):
    pass


class Card(NamedTuple):
    rank: int
    suit: int

    def text(self) -> str:
        return f"{RANK_TEXT.get(self.rank, str(self.rank))}{SUIT_SYMBOLS[self.suit]}"

    def code(self) -> str:
        return f"{RANK_TEXT.get(self.rank, str(self.rank))}{SUIT_LETTERS[self.suit]}"


def card_from_code(code: int) -> Card:
    return Card(code & 15, code >> 4)


def parse_row(body: str, label: int) -> tuple[Card, ...]:
    compact = re.sub(r"[\s,;|]+", "", body)
    cards, index = [], 0
    while index < len(compact):
        match = _CARD_RE.match(compact, index)
        if not match:
            raise SetupError(f"Row {label}: cannot read card text at {compact[index:index + 4]!r}")
        cards.append(Card(RANK_CODES[match.group(1).upper()], SUIT_LETTERS.index(match.group(2).upper())))
        index = match.end()
    if len(cards) != COLUMN_COUNT:
        raise SetupError(f"Row {label}: expected {COLUMN_COUNT} cards, found {len(cards)}")
    return tuple(cards)


def parse_setup(text: str) -> tuple[tuple[Card, ...], ...]:
    """Return six rows (deal 0, then stock rows 1-5) of ten cards each."""
    rows: dict[int, tuple[Card, ...]] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        match = _ROW_RE.match(line)
        if not match:
            raise SetupError(f"Cannot read line {line.strip()[:30]!r}; expected '0 - 2S7D...'")
        label = int(match.group(1))
        if label in rows:
            raise SetupError(f"Row {label} appears more than once")
        rows[label] = parse_row(match.group(2), label)
    missing = [str(n) for n in range(6) if n not in rows]
    if missing:
        raise SetupError(f"Missing row(s): {', '.join(missing)}; need rows 0 through 5")
    ordered = tuple(rows[n] for n in range(6))
    counts: dict[Card, int] = {}
    for row in ordered:
        for card in row:
            counts[card] = counts.get(card, 0) + 1
            if counts[card] > COPIES_PER_CARD:
                raise SetupError(f"{card.text()} appears more than {COPIES_PER_CARD} times")
    return ordered


def card_text_at(code: int) -> str:
    return card_from_code(code).text()


def describe(position: Position, action: Action) -> str:
    if action.kind == "draw":
        return f"Deal stock row {position.drawn + 1}"
    _, cards = position.columns[action.source]
    _, target = position.columns[action.target]
    bundle = card_text_at(cards[-action.length])
    landing = card_text_at(target[-1]) if target else "empty"
    text = f"{bundle} --> {landing} ({action.source + 1} --> {action.target + 1})"
    return text + (f" [{action.length} cards]" if action.length > 1 else "")


@dataclass
class Recommendation:
    plan: tuple[Action, ...] = ()
    status: str = "none"  # plan | won | deadlock | limit
    note: str = ""
    expanded: int = 0

    @property
    def first(self) -> Action | None:
        return self.plan[0] if self.plan else None


class SearchProgress(NamedTuple):
    expanded: int
    max_runs: int
    elapsed: float


class _PlanSearch:
    """Explore known moves. Paths end at a win or the first unknown flip."""

    def __init__(self, position: Position, ledger: Ledger, strict_stock: bool):
        self.ledger = ledger
        self.strict_stock = strict_stock
        self.weights = Weights()
        self.queues = [[] for _ in range(STOCK_ROWS + 1)]
        self.nodes = [Node(-1, None, 0)]
        self.seen = {key(position): 0}
        self.expanded = 0
        self.max_runs = position.runs
        self.best = None
        self.best_reveal = None
        self.push(0, 0, position, False)

    def push(self, depth: int, node: int, position: Position, unknown: bool):
        value = score(position, self.weights) - depth * self.weights.step
        heappush(self.queues[position.drawn], (-value, node, position, unknown))
        self.max_runs = max(self.max_runs, position.runs)
        if node:
            rank = (position.runs, unknown, value)
            if self.best is None or rank > self.best[0]:
                self.best = rank, node
            if unknown and (self.best_reveal is None or rank > self.best_reveal[0]):
                self.best_reveal = rank, node

    def run(
        self, node_cap: int | None, seconds: float | None, cancel_event: Event | None,
        progress_callback: Callable[[SearchProgress], None] | None, stop_at_reveal: bool,
    ) -> tuple[int, str]:
        started = perf_counter()
        next_update = started
        queue_index = 0
        while any(self.queues):
            now = perf_counter()
            if progress_callback is not None and now >= next_update:
                progress_callback(SearchProgress(self.expanded, self.max_runs, now - started))
                next_update = now + 0.1
            if cancel_event is not None and cancel_event.is_set():
                limit = "cancelled"
                break
            if node_cap is not None and self.expanded >= node_cap:
                limit = "node cap"
                break
            if seconds is not None and now - started >= seconds:
                limit = "time cap"
                break

            queue_index = (queue_index + 1) % len(self.queues)
            queue = self.queues[queue_index]
            if not queue:
                continue
            _, node, position, unknown = heappop(queue)
            depth = self.nodes[node].depth
            if self.seen[key(position)] < depth:
                continue
            if position.runs == TOTAL_RUNS or (unknown and stop_at_reveal):
                return node, ""
            if unknown:
                continue

            self.expanded += 1
            for action, successor in successors(position, self.ledger, self.strict_stock, prune=True):
                successor, pending = reveal(successor, self.ledger)
                candidate_key = key(successor)
                candidate_depth = depth + 1
                if self.seen.get(candidate_key, candidate_depth + 1) <= candidate_depth:
                    continue
                self.seen[candidate_key] = candidate_depth
                candidate = len(self.nodes)
                self.nodes.append(Node(node, action, candidate_depth))
                self.push(candidate_depth, candidate, successor, pending)
        else:
            return (self.best_reveal[1] if self.best_reveal else 0), ""
        return (self.best[1] if self.best else 0), limit

    def actions(self, destination: int) -> tuple[Action, ...]:
        actions = []
        while destination > 0:
            actions.append(self.nodes[destination].action)
            destination = self.nodes[destination].parent
        return tuple(reversed(actions))


@dataclass
class Snapshot:
    position: Position
    description: str


def _saved_position(data) -> Position:
    columns, drawn, runs = data["columns"], data["drawn"], data["runs"]
    if len(columns) != COLUMN_COUNT or not (
        type(drawn) is int and 0 <= drawn <= STOCK_ROWS
        and type(runs) is int and 0 <= runs <= TOTAL_RUNS
    ):
        raise ValueError("Invalid saved board")
    piles = []
    for column, (covered, cards) in enumerate(columns):
        if type(covered) is not int or not 0 <= covered <= (5 if column < 4 else 4):
            raise ValueError("Invalid saved hidden-card count")
        piles.append((covered, bytes(_saved_card(code) for code in cards)))
    return Position(tuple(piles), drawn, runs)


def _saved_card(code: int) -> int:
    if type(code) is not int or not 0 <= code < 64 or not 1 <= (code & 15) <= 13:
        raise ValueError("Invalid saved card code")
    return code


def _position_data(position: Position) -> dict:
    return {
        "columns": [[covered, list(cards)] for covered, cards in position.columns],
        "drawn": position.drawn,
        "runs": position.runs,
    }


@dataclass
class Game:
    position: Position
    ledger: Ledger
    strict_stock: bool = False
    history: list = field(default_factory=list)
    setup: tuple = ()
    pending: list = field(default_factory=list)  # columns awaiting a revealed card

    # ---- construction -------------------------------------------------
    @classmethod
    def from_setup(cls, text_or_rows, strict_stock: bool = False) -> "Game":
        rows = parse_setup(text_or_rows) if isinstance(text_or_rows, str) else text_or_rows
        columns = tuple(
            (5 if index < 4 else 4, bytes((encode(card.rank, card.suit),)))
            for index, card in enumerate(rows[0])
        )
        ledger = Ledger()
        for number, row in enumerate(rows[1:]):
            ledger.stock[number] = tuple(encode(card.rank, card.suit) for card in row)
        return cls(Position(columns, 0, 0), ledger, strict_stock, setup=tuple(rows))

    def save(self, path) -> None:
        """Save the current board, every undo snapshot and the latest card memory."""
        data = {
            "version": SAVE_VERSION,
            "setup": "\n".join(
                f"{index} - {''.join(card.code() for card in row)}" for index, row in enumerate(self.setup)
            ),
            "strict_stock": self.strict_stock,
            "position": _position_data(self.position),
            "history": [
                {"position": _position_data(snapshot.position), "description": snapshot.description}
                for snapshot in self.history
            ],
            "covered_cards": [
                [column, index, code] for (column, index), code in sorted(self.ledger.covered_cards.items())
            ],
        }
        path = Path(path)
        # Finish writing before replacing an existing save.
        stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
        temporary = Path(stream.name)
        try:
            with stream:
                json.dump(data, stream, indent=2)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path) -> "Game":
        """Restore a saved game with the original stock rules and undo behavior."""
        with Path(path).open(encoding="utf-8") as stream:
            data = json.load(stream)
        try:
            if data["version"] != SAVE_VERSION:
                raise ValueError("Unsupported save version")
            if not isinstance(data["setup"], str) or type(data["strict_stock"]) is not bool:
                raise ValueError("Invalid saved setup")
            game = cls.from_setup(data["setup"], strict_stock=data["strict_stock"])
            for column, index, code in data["covered_cards"]:
                if type(column) is not int or type(index) is not int or (column, index) in game.ledger.covered_cards:
                    raise ValueError("Invalid saved hidden slot")
                game.set_covered_card(column, index, card_from_code(_saved_card(code)))
            # A later correction to the ledger can change how a move would replay.
            # Restore the exact boards used by Undo.
            for item in data["history"]:
                if not isinstance(item["description"], str):
                    raise ValueError("Invalid saved move description")
                game.history.append(Snapshot(_saved_position(item["position"]), item["description"]))
            game.position = _saved_position(data["position"])
            game.pending = [
                column for column, (covered, cards) in enumerate(game.position.columns) if covered and not cards
            ]
        except (IndexError, KeyError, TypeError, ValueError) as error:
            raise SetupError(f"Invalid save file: {error}") from error
        return game

    # ---- board facts --------------------------------------------------
    @property
    def stocks_remaining(self) -> int:
        return STOCK_ROWS - self.position.drawn

    @property
    def completed_runs(self) -> int:
        return self.position.runs

    @property
    def hidden_total(self) -> int:
        return sum(covered for covered, _ in self.position.columns)

    @property
    def won(self) -> bool:
        return self.position.runs == TOTAL_RUNS

    def hidden_count(self, column: int) -> int:
        return self.position.columns[column][0]

    def exposed(self, column: int) -> tuple[Card, ...]:
        return tuple(card_from_code(code) for code in self.position.columns[column][1])

    def copies_known(self, card: Card) -> int:
        code = encode(card.rank, card.suit)
        total = sum(
            1 for row in self.setup for item in row if item == card
        )
        return total + sum(1 for value in self.ledger.covered_cards.values() if value == code)

    # ---- moves --------------------------------------------------------
    def legal(self):
        """Every legal (action, resulting position) pair, in deterministic order."""
        if self.pending:
            return []
        return sorted(
            successors(self.position, self.ledger, self.strict_stock, False),
            key=lambda pair: (pair[0].kind != "draw", pair[0].source, pair[0].target, pair[0].length),
        )

    def apply(self, action: Action) -> list[int]:
        """Apply an action; return columns whose revealed card must be supplied."""
        if self.pending:
            raise ValueError("Confirm the revealed card before moving")
        for candidate, successor in successors(self.position, self.ledger, self.strict_stock, False):
            if candidate == action:
                break
        else:
            raise ValueError(f"Illegal action: {action}")
        self.history.append(Snapshot(self.position, describe(self.position, action)))
        resolved, _ = reveal(successor, self.ledger)
        self.position = resolved
        self.pending = [
            index for index, (covered, cards) in enumerate(resolved.columns) if covered and not cards
        ]
        return list(self.pending)

    def reveal_card(self, column: int, card: Card):
        """Record the card found in a column after the move emptied its exposed pile."""
        if column not in self.pending:
            raise ValueError(f"Column {column + 1} is not waiting for a card")
        if self.copies_known(card) >= COPIES_PER_CARD:
            raise ValueError(f"All {COPIES_PER_CARD} copies of {card.text()} are already accounted for")
        covered, _ = self.position.columns[column]
        code = encode(card.rank, card.suit)
        self.ledger.covered_cards[(column, covered - 1)] = code
        columns = list(self.position.columns)
        columns[column] = (covered - 1, bytes((code,)))
        self.position = self.position._replace(columns=tuple(columns))
        self.pending.remove(column)
        # A remembered card may also sit under another still-pending column.
        resolved, _ = reveal(self.position, self.ledger)
        self.position = resolved
        self.pending = [
            index for index, (cov, cards) in enumerate(resolved.columns) if cov and not cards
        ]

    def covered_card(self, column: int, index: int) -> Card | None:
        """The recorded value of hidden slot ``index`` (0 = deepest) in ``column``, if known."""
        code = self.ledger.covered_cards.get((column, index))
        return None if code is None else card_from_code(code)

    def set_covered_card(self, column: int, index: int, card: Card | None):
        """Record, update or (card=None) clear what a still-covered slot holds.

        The board's exposed cards are untouched; only the Ledger learns the value.
        """
        if not 0 <= column < len(self.position.columns):
            raise ValueError(f"No column {column + 1}")
        if not 0 <= index < self.hidden_count(column):
            raise ValueError(f"Column {column + 1} has no hidden card at slot {index + 1}")
        key = (column, index)
        if card is None:
            self.ledger.covered_cards.pop(key, None)
            return
        code = encode(card.rank, card.suit)
        previous = self.ledger.covered_cards.pop(key, None)
        if self.copies_known(card) >= COPIES_PER_CARD:
            if previous is not None:
                self.ledger.covered_cards[key] = previous
            raise ValueError(f"All {COPIES_PER_CARD} copies of {card.text()} are already accounted for")
        self.ledger.covered_cards[key] = code

    def can_undo(self) -> bool:
        return bool(self.history)

    def undo(self) -> str | None:
        """Step back one action. The ledger keeps everything learned so far."""
        if not self.history:
            return None
        snapshot = self.history.pop()
        self.position = snapshot.position
        self.pending = []
        return snapshot.description

    # ---- advice -------------------------------------------------------
    def recommend(
        self, node_cap: int | None = QUICK_NODES, seconds: float | None = QUICK_SECONDS, *,
        cancel_event: Event | None = None,
        progress_callback: Callable[[SearchProgress], None] | None = None,
        stop_at_reveal: bool = True,
    ) -> Recommendation:
        """Use None to remove a cap. Report progress from the calling thread."""
        if self.pending:
            return Recommendation(status="none", note="Confirm the revealed card first.")
        if self.won:
            return Recommendation(status="won", note="All eight runs completed.")
        search = _PlanSearch(self.position, self.ledger, self.strict_stock)
        destination, limit = search.run(node_cap, seconds, cancel_event, progress_callback, stop_at_reveal)
        plan = search.actions(destination)
        if limit:
            if not plan:
                plan = self._fallback_plan()
            if plan:
                note = f"Search stopped ({limit}). Showing the best {len(plan)}-step line found."
                return Recommendation(plan, "limit", note, search.expanded)
            return Recommendation(status="deadlock", note="No legal moves. Undo.", expanded=search.expanded)
        if plan:
            return Recommendation(plan, "plan", self.plan_note(plan), search.expanded)
        # Pruning can hide moves; a deadlocked branch means the player should undo.
        return Recommendation(
            status="deadlock", expanded=search.expanded,
            note="No line found from here. Undo to try another branch (what you learned is kept).",
        )

    @staticmethod
    def plan_note(plan: tuple[Action, ...]) -> str:
        return f"{len(plan)}-step line up to the next unknown card or win."

    def _fallback_plan(self) -> tuple[Action, ...]:
        options = self.legal()
        if not options:
            return ()
        weights = Weights()

        def rank(option):
            position, unknown = reveal(option[1], self.ledger)
            return position.runs, unknown, score(position, weights)

        return (max(options, key=rank)[0],)

    def plan_descriptions(self, plan: tuple[Action, ...]) -> list[str]:
        """Describe a plan along the modeled positions (before any unknown reveal)."""
        position, lines = self.position, []
        for action in plan:
            lines.append(describe(position, action))
            for candidate, successor in successors(position, self.ledger, self.strict_stock, False):
                if candidate == action:
                    position, _ = reveal(successor, self.ledger)
                    break
        return lines
