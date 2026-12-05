"""Solve four-suit Spider with bounded search over the visible tableau."""

import argparse
import heapq
import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import count
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

from spider_advisor import Action, Observation, STOCK_RULE


# A column is encoded bottom to top. Zero represents a covered card.
# The high nibble of a visible card is its suit; the low nibble is its rank.
Board = tuple[bytes, ...]
DRAW = Action("draw")


def encode(observation: Observation) -> Board:
    return tuple(
        bytes(column.covered)
        + bytes(16 * card.suit + card.rank for card in column.exposed)
        for column in observation.columns
    )


def tableau_actions(
    board: Board, *, prune_empty_targets: bool = False
) -> Iterator[Action]:
    """Generate legal transfers, optionally merging equivalent empty targets."""
    targets = [[] for _ in range(14)]
    empty = []
    for index, column in enumerate(board):
        if not column:
            empty.append(index)
        elif column[-1]:
            targets[column[-1] & 15].append(index)
    if prune_empty_targets:
        empty = empty[:1]

    for source, column in enumerate(board):
        for length in range(1, min(len(column), 12) + 1):
            card = column[-length]
            if not card or (length > 1 and card != column[1 - length] + 1):
                break
            rank = card & 15
            if rank < 13:
                for target in targets[rank + 1]:
                    if target != source:
                        yield Action("move", source, target, length)
            if not prune_empty_targets or length < len(column):
                for target in empty:
                    yield Action("move", source, target, length)


def _remove_runs(column: bytes) -> tuple[bytes, int]:
    removed = 0
    while len(column) >= 13:
        head = column[-13]
        if head & 15 != 13 or any(
            card != head - offset for offset, card in enumerate(column[-12:], 1)
        ):
            break
        column = column[:-13]
        removed += 1
    return column, removed


def transfer(board: Board, action: Action) -> tuple[Board, int, tuple[int, ...]]:
    """Apply a legal transfer. Return its visible effects and any unknown flips."""
    source, target, length = action.source, action.target, action.length
    remainder, source_runs = _remove_runs(board[source][:-length])
    receiving, target_runs = _remove_runs(board[target] + board[source][-length:])
    successor = list(board)
    successor[source] = remainder
    successor[target] = receiving
    flips = tuple(
        index for index in (source, target) if successor[index] and not successor[index][-1]
    )
    return tuple(successor), source_runs + target_runs, flips


class ColumnFeatures(NamedTuple):
    hidden: int
    length: int
    pairs: int
    joins: int
    breaks: int
    buried: int
    movable: int


@lru_cache(maxsize=80_000)
def _features(column: bytes) -> ColumnFeatures:
    hidden = len(column) - len(column.lstrip(b"\0"))
    cards = column[hidden:]
    if not cards:
        return ColumnFeatures(hidden, 0, 0, 0, 0, 0, 0)
    pairs = joins = breaks = buried = 0
    run = 1
    for upper, lower in zip(cards, cards[1:]):
        if upper == lower + 1:
            pairs += run
            joins += 1
            run += 1
        else:
            if (upper & 15) != (lower & 15) + 1:
                breaks += 1
            # Count higher cards obstructed by another independently movable block.
            buried += (upper & 15) // 3
            run = 1
    return ColumnFeatures(hidden, len(cards), pairs, joins, breaks, buried, run)


@dataclass(frozen=True)
class Config:
    depth: int = 9
    width: int = 28
    nodes: int = 3500
    endgame_nodes: int = 50_000
    profile: str = "runs"
    early_deal: bool = False
    strict_stock: bool = False
    exact_stock: bool = True

    def __post_init__(self):
        if min(self.depth, self.width, self.nodes) < 1 or self.endgame_nodes < 0:
            raise ValueError("Depth, width and nodes must be positive. Endgame nodes may be zero.")
        if self.profile not in ("workspace", "runs", "access"):
            raise ValueError(f"Unknown scoring profile: {self.profile}")


def score(board: Board, profile: str) -> int:
    """Value empty space, suited runs, fewer blockers and reachable joins."""
    empties = board.count(b"")
    value = (0, 38, 67, 88, 103, 115, 125, 134, 142, 149, 155)[empties]
    heads = 0
    tops = 0
    for column in board:
        if not column:
            continue
        features = _features(column)
        hidden, length, pairs, joins, breaks, buried, movable = features
        if profile == "runs":
            value += 4 * pairs + 7 * joins - 6 * breaks - buried
        else:
            value += 2 * pairs + 9 * joins - 8 * breaks - 2 * buried
        if hidden:
            value -= 4 * (length - movable)
            if not length:
                # Favor revealing the last hidden card in a column.
                value += max(0, 15 - 3 * hidden)
        if movable:
            heads |= 1 << (column[-movable] + 1)
            tops |= 1 << column[-1]
    if profile == "access":
        value += 50 * min(empties, 3)
        value += _access_value(board)
    return value + 3 * (heads & tops).bit_count()


@lru_cache(maxsize=80_000)
def _burial_costs(column: bytes) -> tuple[tuple[int, int], ...]:
    costs = []
    segments = 0
    last = 0
    for card in reversed(column):
        if not card:
            break
        if last and card != last + 1:
            segments += 2 + (4 if last & 15 == 13 else 0)
        costs.append((card, segments))
        last = card
    return tuple(costs)


def _access_value(board: Board) -> int:
    costs = [20] * 64
    workspace = 0
    for column in board:
        if not column:
            continue
        features = _features(column)
        if features.length:
            # A short, nearly excavated pile is easier to turn into a workspace.
            distance = 2 * features.hidden + features.length - features.joins
            workspace += max(0, 24 - 3 * distance)
        for card, cost in _burial_costs(column):
            costs[card] = min(costs[card], cost)
    per_suit = [sum(costs[16 * suit + 1:16 * suit + 14]) for suit in range(4)]
    # Favor cheap access to a full set of ranks in any one suit.
    return workspace - 2 * min(per_suit) - sum(per_suit) // 3


class Plan(NamedTuple):
    actions: tuple[Action, ...]
    nodes: int
    limited: bool


class SearchNode(NamedTuple):
    board: Board
    actions: tuple[Action, ...]
    runs: int


def _key(board: Board, exact: bool) -> Board:
    return board if exact else tuple(sorted(board))


def _endgame(board: Board, allowed: frozenset[Action], config: Config) -> Plan:
    """Best-first search for a complete visible finish with no stock or flips."""
    serial = count()
    root = SearchNode(board, (), 0)
    frontier = [(0, next(serial), root)]
    seen = {_key(board, False)}
    best = root
    best_value = score(board, config.profile)
    nodes = 0
    while frontier:
        _, _, parent = heapq.heappop(frontier)
        candidates = tableau_actions(parent.board, prune_empty_targets=True)
        for action in candidates:
            if not parent.actions and action not in allowed:
                continue
            if nodes == config.endgame_nodes:
                return Plan(best.actions, nodes, True)
            nodes += 1
            successor, runs, _ = transfer(parent.board, action)
            key = _key(successor, False)
            if key in seen:
                continue
            seen.add(key)
            child = SearchNode(successor, parent.actions + (action,), parent.runs + runs)
            if not any(successor):
                return Plan(child.actions, nodes, False)
            heuristic = score(successor, config.profile) + 500 * child.runs
            value = heuristic - len(child.actions)
            if value > best_value:
                best_value, best = value, child
            heapq.heappush(frontier, (-heuristic + 2 * len(child.actions), next(serial), child))
    return Plan(best.actions, nodes, False)


def plan(
    observation: Observation,
    legal: tuple[Action, ...],
    config: Config = Config(),
) -> Plan:
    """Search through rearrangements and stop paths at unseen observations.

    The returned actions form a committed path within the visible phase. Any
    reveal or draw is its last action. The policy accepts public values only.
    """
    board = encode(observation)
    allowed = frozenset(legal)
    stock_available = DRAW in allowed
    can_draw = stock_available and (not config.strict_stock or all(board))
    full_information = not observation.stock_count and not any(
        column.covered for column in observation.columns
    )
    if full_information and config.endgame_nodes:
        return _endgame(board, allowed, config)

    # With stock remaining, swapping columns changes which position gets each draw.
    exact = bool(observation.stock_count and config.exact_stock)
    root = SearchNode(board, (), 0)
    frontier = [root]
    seen = {_key(board, exact)}
    best_actions = ()
    draw_path = (DRAW,) if can_draw else ()
    base_score = score(board, config.profile)
    best_value = base_score + (18 if config.early_deal and can_draw else 0)
    nodes = 0
    limited = False
    for _ in range(config.depth):
        layer = []
        for parent in frontier:
            for action in tableau_actions(parent.board, prune_empty_targets=True):
                if not parent.actions and action not in allowed:
                    continue
                if nodes == config.nodes:
                    break
                nodes += 1
                successor, runs, flips = transfer(parent.board, action)
                key = _key(successor, exact)
                if key in seen:
                    continue
                seen.add(key)
                child = SearchNode(successor, parent.actions + (action,), parent.runs + runs)
                value = score(successor, config.profile) - 2 * len(child.actions)
                value += 500 * child.runs + 75 * len(flips)
                if value > best_value:
                    best_value, best_actions = value, child.actions
                if not flips:
                    layer.append((value, child))
                    if stock_available and not draw_path and all(successor):
                        draw_path = child.actions + (DRAW,)
            if nodes == config.nodes:
                break
        if nodes == config.nodes or not layer:
            limited |= nodes == config.nodes
            break
        limited |= len(layer) > config.width
        layer.sort(key=lambda candidate: candidate[0], reverse=True)
        frontier = [child for _, child in layer[:config.width]]
    else:
        limited |= bool(frontier)
    if not best_actions:
        best_actions = draw_path
    return Plan(best_actions, nodes, limited)


class Result(NamedTuple):
    seed: int
    status: str
    runs: int
    moves: int
    nodes: int
    seconds: float
    trace: tuple[Action, ...]


def play(seed: int, config: Config, move_cap: int, time_cap: float = 0) -> Result:
    """Run the solver against a seeded engine with a public-state boundary."""
    from Moves import Move
    from SpiderSolitaire import SpiderSolitaire
    from spider_advisor import legal_actions, observe

    started = perf_counter()
    game = SpiderSolitaire(4, seed)
    trace = []
    nodes = 0
    seen = set()
    status = "move cap"
    while len(trace) < move_cap:
        if time_cap and perf_counter() - started >= time_cap:
            status = "time cap"
            break
        observation = observe(game)
        if observation in seen:
            legal = legal_actions(game)
            if DRAW in legal and (not config.strict_stock or all(encode(observation))):
                itinerary = Plan((DRAW,), 0, False)
            else:
                status = "policy cycle"
                break
        else:
            itinerary = plan(observation, legal_actions(game), config)
        seen.add(observation)
        nodes += itinerary.nodes
        if not itinerary.actions:
            if not legal_actions(game):
                status = "no legal actions"
            elif itinerary.limited:
                status = "search limit"
            else:
                status = "policy exhausted"
            break

        for action in itinerary.actions[:move_cap - len(trace)]:
            if time_cap and perf_counter() - started >= time_cap:
                status = "time cap"
                break
            if action not in legal_actions(game):
                raise ValueError(f"Planned action {action} is illegal after {len(trace)} moves")
            game.execute_move(Move(*action))
            trace.append(action)
        if game.has_won():
            status = "win"
            break
        if status == "time cap":
            break

    return Result(
        seed, status, game.completed_sets, len(trace), nodes,
        perf_counter() - started, tuple(trace),
    )


def replay(seed: int, trace: tuple[Action, ...]) -> tuple[bool, int, int]:
    from Moves import Move
    from SpiderSolitaire import SpiderSolitaire
    from spider_advisor import legal_actions

    game = SpiderSolitaire(4, seed)
    for step, action in enumerate(trace, 1):
        if game.has_won() or action not in legal_actions(game):
            raise ValueError(f"Illegal forward action at step {step}: {action}")
        game.execute_move(Move(*action))
    return game.has_won(), game.completed_sets, game.move_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, epilog=STOCK_RULE)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--depth", type=int, default=Config.depth)
    parser.add_argument("--width", type=int, default=Config.width)
    parser.add_argument(
        "--nodes", type=int, default=Config.nodes,
        help="maximum simulated transfers per beam search (default: %(default)s)",
    )
    parser.add_argument(
        "--endgame-nodes", type=int, default=Config.endgame_nodes,
        help="maximum simulated transfers for a fully visible endgame (default: %(default)s)",
    )
    parser.add_argument("--move-cap", type=int, default=500)
    parser.add_argument("--time-cap", type=float, default=0, help="seconds per game, 0 disables")
    parser.add_argument("--profile", choices=("workspace", "runs", "access"), default=Config.profile)
    parser.add_argument("--early-deal", action="store_true")
    parser.add_argument("--strict-stock", action="store_true")
    parser.add_argument("--symmetric-stock", action="store_true")
    parser.add_argument("--trace-dir", type=Path, help="write one JSON trace per seed")
    parser.add_argument("--replay", type=Path, help="verify one saved trace in the engine")
    args = parser.parse_args()
    if args.replay:
        record = json.loads(args.replay.read_text())
        won, runs, moves = replay(record["seed"], tuple(Action(*action) for action in record["trace"]))
        print(f"seed={record['seed']} win={won} runs={runs} moves={moves}")
        if (won, runs, moves) != (record["status"] == "win", record["runs"], record["moves"]):
            parser.error("replayed result differs from trace metadata")
        return
    if min(args.move_cap, args.time_cap) < 0:
        parser.error("Move and time caps must be nonnegative.")
    try:
        config = Config(
            args.depth, args.width, args.nodes, args.endgame_nodes, args.profile,
            args.early_deal, args.strict_stock, not args.symmetric_stock,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.trace_dir:
        args.trace_dir.mkdir(parents=True, exist_ok=True)
    print(f"config={asdict(config)} move_cap={args.move_cap} time_cap={args.time_cap}", flush=True)
    results = []
    for seed in args.seeds:
        result = play(seed, config, args.move_cap, args.time_cap)
        results.append(result)
        print(
            f"seed={seed} status={result.status} runs={result.runs} moves={result.moves} "
            f"nodes={result.nodes} seconds={result.seconds:.3f}",
            flush=True,
        )
        if args.trace_dir:
            path = args.trace_dir / f"{seed}.json"
            path.write_text(json.dumps(result._asdict() | {"config": asdict(config)}) + "\n")
    print(
        f"games={len(results)} statuses={dict(Counter(result.status for result in results))} "
        f"total_runs={sum(result.runs for result in results)} "
        f"total_moves={sum(result.moves for result in results)}"
    )


if __name__ == "__main__":
    main()
