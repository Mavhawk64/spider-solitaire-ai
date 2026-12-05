"""Four-suit Spider planning with stock and tableau memory acquired through Undo."""

import argparse
import heapq
import json
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter
from typing import Literal, NamedTuple

from Moves import Move
from SpiderSolitaire import SpiderSolitaire
from spider_advisor import (
    Action, Observation, STOCK_RULE, choose_action, legal_actions, observe,
    position_key,
)


class UndoAction(NamedTuple):
    kind: Literal["undo"] = "undo"
    source: int = -1
    target: int = -1
    length: int = -1


UNDO = UndoAction()
DRAW = Action("draw")
STOCK_ROWS = 5
COLUMN_COUNT = 10


def encode(rank: int, suit: int) -> int:
    return suit * 16 + rank


class Position(NamedTuple):
    columns: tuple[tuple[int, bytes], ...]
    drawn: int
    runs: int

    @classmethod
    def from_observation(cls, observation: Observation):
        return cls(
            tuple(
                (column.covered, bytes(encode(*card) for card in column.exposed))
                for column in observation.columns
            ),
            STOCK_ROWS - observation.stock_count // COLUMN_COUNT,
            observation.completed_runs,
        )


class Ledger:
    """Original tableau coordinates and actual stock deal order, by column."""

    def __init__(self):
        self.covered_cards: dict[tuple[int, int], int] = {}
        self.stock: dict[int, tuple[int, ...]] = {}

    def record(self, action: Action | UndoAction, before: Position, after: Position):
        if action == DRAW and before.drawn not in self.stock and before.runs == after.runs:
            # During reconnaissance the opening starts with one exposed card
            # per pile, so five successive deals cannot complete a run.
            self.stock[before.drawn] = tuple(cards[-1] for _, cards in after.columns)
        if action == UNDO:
            return
        for column, ((previous, _), (covered, cards)) in enumerate(
            zip(before.columns, after.columns)
        ):
            if covered < previous:
                if previous != covered + 1:
                    raise ValueError("Expected at most one automatic flip per column")
                key = column, covered
                known = self.covered_cards.setdefault(key, cards[0])
                if known != cards[0]:
                    raise ValueError("The observed flip conflicts with tableau memory")


class Table:
    """Simulator adapter. The search gets observations, never the simulator."""

    def __init__(self, seed: int, action_cap: int, strict_stock: bool):
        self._game = SpiderSolitaire(suits=4, seed=seed)
        self.action_cap = action_cap
        self.strict_stock = strict_stock
        self.trace: list[Action | UndoAction] = []
        self.observation = observe(self._game)
        self.position = Position.from_observation(self.observation)
        self.ledger = Ledger()
        self.peak_runs = 0

    def play(self, action: Action | UndoAction):
        if len(self.trace) >= self.action_cap:
            raise ActionLimit
        if action == DRAW and self.strict_stock and (0, b"") in self.position.columns:
            raise ValueError("Strict stock mode requires all columns to be occupied")
        self._game.execute_move(Move(*action))
        self.trace.append(action)
        self.observation = observe(self._game)
        successor = Position.from_observation(self.observation)
        self.ledger.record(action, self.position, successor)
        self.position = successor
        self.peak_runs = max(self.peak_runs, successor.runs)

    def scout(self):
        opening = self.position
        for _ in range(STOCK_ROWS):
            self.play(DRAW)
        for _ in range(STOCK_ROWS):
            self.play(UNDO)
        if self.position != opening:
            raise ValueError("Undo did not restore the original opening")
        if len(self.ledger.stock) != STOCK_ROWS:
            raise ValueError("Reconnaissance failed to record every stock row")

    def legal(self) -> tuple[Action, ...]:
        actions = legal_actions(self._game)
        if self.strict_stock and (0, b"") in self.position.columns:
            return tuple(action for action in actions if action != DRAW)
        return actions

    def won(self) -> bool:
        return self._game.has_won()


class ActionLimit(Exception):
    pass


class SearchLimit(Exception):
    pass


@lru_cache(maxsize=131072)
def tail_length(cards: bytes) -> int:
    if not cards:
        return 0
    length = 1
    for index in range(len(cards) - 1, 0, -1):
        if cards[index - 1] != cards[index] + 1:
            break
        length += 1
    return length


@lru_cache(maxsize=131072)
def pile_features(cards: bytes) -> tuple[int, int, int, int]:
    """Suited links, length bonus, blocked segments, and low-card burial."""
    if not cards:
        return 0, 0, 0, 0
    links = 0
    cohesion = 0
    blocked = 0
    burial = 0
    length = 1
    for index, (lower, upper) in enumerate(zip(cards, cards[1:])):
        if lower == upper + 1:
            links += 1
            cohesion += min(length, 5)
            length += 1
        else:
            blocked += 1
            burial += max(0, 9 - (lower & 15)) * min(3, len(cards) - index - 1)
            length = 1
    return links, cohesion, blocked, burial


def finish_pile(covered: int, cards: bytes) -> tuple[int, bytes, int]:
    runs = 0
    while len(cards) >= 13 and (cards[-1] & 15) == 1 and tail_length(cards) == 13:
        cards = cards[:-13]
        runs += 1
    return covered, cards, runs


def reveal(position: Position, ledger: Ledger) -> tuple[Position, bool]:
    columns = list(position.columns)
    unknown = False
    for column, (covered, cards) in enumerate(columns):
        if covered and not cards:
            card = ledger.covered_cards.get((column, covered - 1))
            if card is None:
                unknown = True
            else:
                columns[column] = (covered - 1, bytes((card,)))
    return position._replace(columns=tuple(columns)), unknown


def successors(position: Position, ledger: Ledger, strict_stock: bool, prune: bool):
    """Generate forward candidates from public card identities and known stock."""
    columns, drawn, runs = position
    stock_row = ledger.stock.get(drawn)
    empties = [index for index, (covered, cards) in enumerate(columns) if not covered and not cards]
    if stock_row is not None and (not strict_stock or not empties):
        changed = []
        count = runs
        for (covered, cards), dealt in zip(columns, stock_row):
            new_covered, new_cards, removed = finish_pile(covered, cards + bytes((dealt,)))
            changed.append((new_covered, new_cards))
            count += removed
        yield DRAW, Position(tuple(changed), drawn + 1, count)

    targets: dict[int, list[int]] = {}
    for target, (_, cards) in enumerate(columns):
        if cards:
            targets.setdefault((cards[-1] & 15) - 1, []).append(target)
    # Without remaining stock, empty destinations are interchangeable.
    eligible_empty = empties if drawn < STOCK_ROWS else empties[:1]
    for source, (covered, cards) in enumerate(columns):
        tail = tail_length(cards)
        for length in range(1, tail + 1):
            bundle = cards[-length:]
            rank = bundle[0] & 15
            destinations = targets.get(rank, [])
            if eligible_empty and (drawn < STOCK_ROWS or covered or length < len(cards)):
                destinations = destinations + eligible_empty
            if not destinations:
                continue
            sc, source_cards, source_runs = finish_pile(covered, cards[:-length])
            for target in destinations:
                if source == target:
                    continue
                target_covered, target_cards = columns[target]
                if prune and length < tail and (
                    not target_cards or target_cards[-1] != bundle[0] + 1
                ):
                    continue
                if prune and not covered and length == len(cards) and not target_cards:
                    # A whole-pile transfer to an empty changes which known
                    # stock card lands on the pile. Keep immediate suited gains.
                    if stock_row is None or (
                        stock_row[target] + 1 != cards[-1] or stock_row[source] + 1 == cards[-1]
                    ):
                        continue
                tc, target_cards, target_runs = finish_pile(target_covered, target_cards + bundle)
                changed = list(columns)
                changed[source] = (sc, source_cards)
                changed[target] = (tc, target_cards)
                yield Action("move", source, target, length), Position(
                    tuple(changed), drawn, runs + source_runs + target_runs,
                )


def key(position: Position):
    if position.drawn != STOCK_ROWS:
        return position
    # Covered cards retain identity via column and original depth.
    fixed = tuple((index, pile) for index, pile in enumerate(position.columns) if pile[0])
    free = tuple(sorted(cards for covered, cards in position.columns if not covered))
    return fixed, free, position.runs


@dataclass(frozen=True)
class Weights:
    covered: int = 145
    empty: int = 120
    link: int = 45
    cohesion: int = 8
    blocked: int = 10
    burial: int = 2
    run: int = 650
    draw: int = 10
    step: int = 2


def score(position: Position, weights: Weights) -> int:
    value = position.runs * weights.run + position.drawn * weights.draw
    empties = 0
    for covered, cards in position.columns:
        # A pending observation already guarantees one flip.
        value -= (covered - int(bool(covered and not cards))) * weights.covered
        if not covered and not cards:
            empties += 1
        links, cohesion, blocked, burial = pile_features(cards)
        value += (
            weights.link * links + weights.cohesion * cohesion
            - weights.blocked * blocked - weights.burial * burial
        )
    return value + weights.empty * (min(empties, 3) * 3 + max(0, empties - 3)) // 3


class Node(NamedTuple):
    parent: int
    action: Action | None
    depth: int


class Search:
    def __init__(
        self, position: Position, ledger: Ledger, strict_stock: bool, weights: Weights,
        prune: bool, stratify: bool,
    ):
        self.ledger = ledger
        self.strict_stock = strict_stock
        self.weights = weights
        self.prune = prune
        self.stratify = stratify
        self.queues = [[] for _ in range(STOCK_ROWS + 1)] if stratify else [[]]
        self.push(0, 0, position, False)
        self.nodes = [Node(-1, None, 0)]
        self.seen = {key(position): 0}
        self.expanded = 0
        self.planned_runs = 0
        self.deepest_draw = position.drawn

    def push(self, depth, node, position, pending):
        queue = self.queues[position.drawn if self.stratify else 0]
        heapq.heappush(queue, (
            depth * self.weights.step - score(position, self.weights), node, position, pending,
        ))

    def advance(self, apply, initial: Position, node_cap: int, deadline: float):
        """Ask the adapter for real actions only at unknown flips or a solved leaf."""
        current = 0
        observed = initial
        queue_index = 0
        while any(self.queues):
            if self.expanded >= node_cap:
                raise SearchLimit("node cap")
            if perf_counter() >= deadline:
                raise SearchLimit("time cap")
            queue_index = (queue_index + 1) % len(self.queues)
            queue = self.queues[queue_index]
            if not queue:
                continue
            _, node, position, pending = heapq.heappop(queue)
            depth = self.nodes[node].depth
            if self.seen[key(position)] < depth:
                continue
            self.planned_runs = max(self.planned_runs, position.runs)
            self.deepest_draw = max(self.deepest_draw, position.drawn)
            if pending:
                known, unknown = reveal(position, self.ledger)
                if unknown:
                    current, observed = self.visit(apply, current, node, observed)
                    known, unknown = reveal(position, self.ledger)
                    if unknown:
                        raise ValueError("A real action failed to reveal the modeled card")
                    if known != observed:
                        raise ValueError("An observed position differs from the model")
                seen_key = key(known)
                if self.seen.get(seen_key, depth + 1) > depth:
                    self.seen[seen_key] = depth
                    self.push(depth, node, known, False)
                continue
            if position.runs == 8:
                _, observed = self.visit(apply, current, node, observed)
                if observed != position:
                    raise ValueError("The winning plan differs from the actual game")
                return True
            self.expanded += 1
            for action, successor in successors(position, self.ledger, self.strict_stock, self.prune):
                successor, pending = reveal(successor, self.ledger)
                candidate_depth = depth + 1
                candidate_key = key(successor)
                if self.seen.get(candidate_key, candidate_depth + 1) <= candidate_depth:
                    continue
                self.seen[candidate_key] = candidate_depth
                candidate = len(self.nodes)
                self.nodes.append(Node(node, action, candidate_depth))
                self.push(candidate_depth, candidate, successor, pending)
        return False

    def visit(self, apply, current: int, destination: int, observed: Position):
        target = destination
        forward = []
        while self.nodes[target].depth > self.nodes[current].depth:
            forward.append(self.nodes[target].action)
            target = self.nodes[target].parent
        while self.nodes[current].depth > self.nodes[target].depth:
            observed = apply(UNDO)
            current = self.nodes[current].parent
        while current != target:
            observed = apply(UNDO)
            current = self.nodes[current].parent
            forward.append(self.nodes[target].action)
            target = self.nodes[target].parent
        for action in reversed(forward):
            observed = apply(action)
        return destination, observed


def greedy(table: Table) -> bool:
    """Human-effort comparison. Build, expose, empty a column, then deal."""
    visited = frozenset()
    while not table.won():
        before = table.observation
        action = choose_action(before, table.legal(), visited)
        if action is None:
            return False
        table.play(action)
        after = table.observation
        if (
            before.stock_count != after.stock_count
            or before.completed_runs != after.completed_runs
            or sum(col.covered for col in before.columns) != sum(col.covered for col in after.columns)
        ):
            visited = frozenset()
        else:
            visited |= {position_key(before)}
    return True


def run_game(seed, policy, action_cap, node_cap, seconds, strict_stock, weights, prune, stratify):
    started = perf_counter()
    table = Table(seed, action_cap, strict_stock)
    search = None
    status = "policy stuck"
    try:
        if policy == "greedy":
            won = greedy(table)
        else:
            table.scout()
            search = Search(table.position, table.ledger, strict_stock, weights, prune, stratify)

            def apply(action):
                table.play(action)
                return table.position

            won = search.advance(apply, table.position, node_cap, started + seconds)
        if won:
            if not table.won():
                raise ValueError("Policy win failed the engine check")
            status = "win"
    except ActionLimit:
        status = "action cap"
    except SearchLimit as limit:
        status = str(limit)
    return {
        "seed": seed, "status": status, "runs": table.position.runs,
        "peak_runs": table.peak_runs, "actions": len(table.trace),
        "moves": sum(action.kind == "move" for action in table.trace),
        "draws": table.trace.count(DRAW), "undos": table.trace.count(UNDO),
        "observations": len(table.trace) + 1,
        "learned_covered": len(table.ledger.covered_cards),
        "learned_stock": COLUMN_COUNT * len(table.ledger.stock),
        "nodes": search.expanded if search else 0,
        "planned_runs": search.planned_runs if search else 0,
        "deepest_draw": search.deepest_draw if search else 0,
        "seconds": round(perf_counter() - started, 6), "trace": table.trace,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=STOCK_RULE)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--policy", choices=("search", "greedy"), default="search")
    parser.add_argument("--action-cap", type=int, default=5000)
    parser.add_argument("--node-cap", type=int, default=100000)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--strict-stock", action="store_true")
    parser.add_argument(
        "--prune", action=argparse.BooleanOptionalAction, default=True,
        help="omit selected suit splits and empty-column transfers",
    )
    parser.add_argument(
        "--stratify", action=argparse.BooleanOptionalAction, default=True,
        help="interleave frontiers by stock round",
    )
    parser.add_argument("--trace", action="store_true", help="print all zero-based actions")
    for name, weight in vars(Weights()).items():
        parser.add_argument(f"--{name}-weight", type=int, default=weight)
    args = parser.parse_args()
    if args.action_cap < 0 or args.node_cap < 0 or args.seconds < 0:
        parser.error("action, node and time caps must be nonnegative")
    weights = Weights(**{name: getattr(args, f"{name}_weight") for name in vars(Weights())})
    print(json.dumps({
        "policy": args.policy, "strict_stock": args.strict_stock, "weights": vars(weights),
        "prune": args.prune, "stratify": args.stratify,
        "action_cap": args.action_cap, "node_cap": args.node_cap, "seconds": args.seconds,
    }), flush=True)
    statuses = Counter()
    total_runs = 0
    total_peak = 0
    for seed in args.seeds:
        result = run_game(
            seed, args.policy, args.action_cap, args.node_cap, args.seconds,
            args.strict_stock, weights, args.prune, args.stratify,
        )
        statuses[result["status"]] += 1
        total_runs += result["runs"]
        total_peak += result["peak_runs"]
        if not args.trace and result["status"] != "win":
            del result["trace"]
        print(json.dumps(result), flush=True)
    print(json.dumps({
        "games": len(args.seeds), "statuses": statuses, "runs": total_runs,
        "peak_runs": total_peak,
    }), flush=True)


if __name__ == "__main__":
    main()
