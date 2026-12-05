"""Visible-card Spider Solitaire advice and a seeded four-suit benchmark."""

import argparse
import json
from collections import Counter
from collections.abc import Callable
from time import perf_counter
from typing import Literal, NamedTuple

from Moves import Move
from SpiderSolitaire import SpiderSolitaire


DEFAULT_ACTION_CAP = 1000
SCORING = (
    "Tableau score: +400 per run completed, +100 per covered card exposed, "
    "+35 per net empty column, and +4 per net pair in descending same-suit runs. "
    "Stock scores 0 and wins ties with tableau moves. "
    "Tableau ties use ascending source, target, then bundle length."
)
STOCK_RULE = (
    "The simulator deals ten cards, including to empty columns. "
    "Switch stock rules are unconfirmed."
)


class VisibleCard(NamedTuple):
    rank: int
    suit: int


class VisibleColumn(NamedTuple):
    covered: int
    exposed: tuple[VisibleCard, ...]  # Bottom to top.


class Observation(NamedTuple):
    columns: tuple[VisibleColumn, ...]
    stock_count: int
    completed_runs: int


class Action(NamedTuple):
    kind: Literal["move", "draw"]
    source: int = -1
    target: int = -1
    length: int = -1


Advisor = Callable[
    [Observation, tuple[Action, ...], frozenset[Observation]], Action | None
]


def observe(game: SpiderSolitaire) -> Observation:
    """Copy only the public board data across the simulator boundary."""
    columns = []
    for column in game.tableau:
        exposed = tuple(VisibleCard(c.rank, c.suit) for c in column if c.face_up)
        columns.append(VisibleColumn(len(column) - len(exposed), exposed))
    return Observation(tuple(columns), len(game.deck), game.completed_sets)


def legal_actions(game: SpiderSolitaire) -> tuple[Action, ...]:
    """Copy the engine's legal tableau and stock actions for forward play."""
    return tuple(
        Action(move.move_type, move.source, move.target, move.bundle_length)
        for move in game.get_possible_moves()
        if move.move_type in ("move", "draw")
    )


def position_key(observation: Observation) -> Observation:
    """Treat permutations of public columns as equivalent between reveals."""
    return Observation(
        tuple(sorted(observation.columns)),
        observation.stock_count,
        observation.completed_runs,
    )


def _same_run(upper: VisibleCard, lower: VisibleCard) -> bool:
    return upper.suit == lower.suit and upper.rank == lower.rank + 1


def _remove_runs(cards: tuple[VisibleCard, ...]) -> tuple[tuple[VisibleCard, ...], int]:
    completed = 0
    while len(cards) >= 13:
        tail = cards[-13:]
        if not all(_same_run(upper, lower) for upper, lower in zip(tail, tail[1:])):
            break
        cards = cards[:-13]
        completed += 1
    return cards, completed


def _column_value(column: VisibleColumn) -> int:
    if not column.covered and not column.exposed:
        return 35

    # A contiguous run of length n contains n*(n-1)/2 same-run pairs.
    pairs = 0
    run_length = 1
    for upper, lower in zip(column.exposed, column.exposed[1:]):
        if _same_run(upper, lower):
            pairs += run_length
            run_length += 1
        else:
            run_length = 1
    return 4 * pairs


def choose_action(
    observation: Observation,
    actions: tuple[Action, ...],
    visited: frozenset[Observation] = frozenset(),
) -> Action | None:
    """Rank forward actions using a history of position keys since last progress.

    The caller clears visited after a deal, a reveal, or a completed run.
    A covered card exposed by a candidate contributes only its reveal bonus.
    """
    best_action = None
    best_score = float("-inf")
    visited = visited | {position_key(observation)}

    # Action ordering puts draw first and resolves remaining ties numerically.
    for action in sorted(actions):
        score = 0
        if action.kind == "move":
            source = observation.columns[action.source]
            target = observation.columns[action.target]
            source_cards, source_runs = _remove_runs(source.exposed[:-action.length])
            target_cards, target_runs = _remove_runs(
                target.exposed + source.exposed[-action.length:]
            )
            new_source = VisibleColumn(source.covered, source_cards)
            new_target = VisibleColumn(target.covered, target_cards)
            reveals = sum(
                col.covered > 0 and not col.exposed for col in (new_source, new_target)
            )
            completed = source_runs + target_runs

            if not reveals and not completed:
                columns = list(observation.columns)
                columns[action.source] = new_source
                columns[action.target] = new_target
                successor = observation._replace(columns=tuple(columns))
                if position_key(successor) in visited:
                    continue

            score = (
                400 * completed
                + 100 * reveals
                + _column_value(new_source)
                + _column_value(new_target)
                - _column_value(source)
                - _column_value(target)
            )

        if score > best_score:
            best_score = score
            best_action = action
    return best_action


Status = Literal["win", "stuck", "budget exhausted"]


class Result(NamedTuple):
    seed: int
    status: Status
    runs: int
    actions: int
    seconds: float
    trace: tuple[Action, ...]


def run_game(
    seed: int,
    action_cap: int,
    *,
    trace: bool = False,
    advisor: Advisor = choose_action,
) -> Result:
    """Play one seeded four-suit game using only forward legal actions."""
    if action_cap < 0:
        raise ValueError("action cap must be nonnegative")

    started = perf_counter()
    game = SpiderSolitaire(suits=4, seed=seed)
    observation = observe(game)
    visited = frozenset()
    decisions = []
    actions = 0
    while True:
        if game.has_won():
            status = "win"
            break
        if actions == action_cap:
            status = "budget exhausted"
            break

        legal = legal_actions(game)
        action = advisor(observation, legal, visited)
        if action is None:
            status = "stuck"
            break
        if action not in legal:
            raise ValueError(f"Advisor selected an illegal forward action: {action}")

        game.execute_move(Move(*action))
        actions += 1
        if trace:
            decisions.append(action)
        successor = observe(game)
        if (
            successor.stock_count != observation.stock_count
            or successor.completed_runs != observation.completed_runs
            or sum(col.covered for col in successor.columns)
            != sum(col.covered for col in observation.columns)
        ):
            visited = frozenset()
        else:
            # Keep the full phase without eviction. The action cap bounds memory.
            visited = visited | {position_key(observation)}
        observation = successor

    return Result(
        seed, status, observation.completed_runs, actions,
        perf_counter() - started, tuple(decisions),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=SCORING + " " + STOCK_RULE,
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=range(20), help="default: 0 through 19"
    )
    parser.add_argument(
        "--action-cap", type=int, default=DEFAULT_ACTION_CAP, help="per game (default: %(default)s)"
    )
    parser.add_argument(
        "--trace", action="store_true",
        help="print JSON descriptors [kind, source, target, length] with zero-based columns",
    )
    args = parser.parse_args()
    if args.action_cap < 0:
        parser.error("--action-cap must be nonnegative")

    print(f"Four suits, action cap {args.action_cap} per seed")
    print(SCORING)
    print(STOCK_RULE)
    print("Stuck means the policy found no eligible move or draw.")
    results = []
    for seed in args.seeds:
        result = run_game(seed, args.action_cap, trace=args.trace)
        results.append(result)
        print(
            f"seed={seed} status={result.status} runs={result.runs} "
            f"actions={result.actions} seconds={result.seconds:.6f}"
        )
        if args.trace:
            print(f"trace seed={seed} {json.dumps(result.trace)}")

    counts = Counter(result.status for result in results)
    print(
        f"games={len(results)} wins={counts['win']} stuck={counts['stuck']} "
        f"budget_exhausted={counts['budget exhausted']} "
        f"total_runs={sum(result.runs for result in results)} "
        f"total_actions={sum(result.actions for result in results)} "
        f"total_seconds={sum(result.seconds for result in results):.6f}"
    )


if __name__ == "__main__":
    main()
