"""Monte Carlo simulation of MLB standings through settlement date."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np

from combined_probs import CombinedWinProbability, fetch_combined_win_probabilities, load_combined_win_probabilities_csv
from espn import through_august_9
from game_probs import _espn_to_feature_name
from model import fetch_standings

BUCKET_VALUES = (0, 25, 50, 75, 100)
DEFAULT_SIMULATIONS = 50_000
ProbSource = Literal["espn", "model", "combined"]
PROB_SOURCES: tuple[ProbSource, ...] = ("espn", "model", "combined")
PROB_SOURCE_LABELS: dict[ProbSource, str] = {
    "espn": "ESPN",
    "model": "Model",
    "combined": "Combined",
}


@dataclass(frozen=True)
class RemainingGame:
    game_id: str
    game_date: date
    away_team: str
    home_team: str
    away_win_prob: float
    home_win_prob: float


@dataclass(frozen=True)
class TeamSnapshot:
    name: str
    division: str
    league: str
    wins: int
    losses: int

    @property
    def win_pct(self) -> float:
        total = self.wins + self.losses
        return self.wins / total if total else 0.0


@dataclass(frozen=True)
class SettlementResult:
    prob_source: str
    team: str
    league: str
    division: str
    tv: float
    payout_sd: float
    risk_tier: str
    suggested_edge: float
    raw_bid: float
    raw_ask: float
    bid: int
    ask: int
    p0: float
    p25: float
    p50: float
    p75: float
    p100: float


def _same_record(a: TeamSnapshot, b: TeamSnapshot) -> bool:
    return a.wins == b.wins and a.losses == b.losses


def _sort_key(team: TeamSnapshot) -> tuple[float, int]:
    return (team.win_pct, team.wins)


def _sorted_teams(teams: list[TeamSnapshot]) -> list[TeamSnapshot]:
    return sorted(teams, key=_sort_key, reverse=True)


def _tied_group_at_index(teams: list[TeamSnapshot], start: int) -> list[TeamSnapshot]:
    if start >= len(teams):
        return []
    group = [teams[start]]
    for index in range(start + 1, len(teams)):
        if _same_record(teams[start], teams[index]):
            group.append(teams[index])
        else:
            break
    return group


def _tied_group_at_end(teams: list[TeamSnapshot]) -> list[TeamSnapshot]:
    if not teams:
        return []
    group = [teams[-1]]
    for index in range(len(teams) - 2, -1, -1):
        if _same_record(teams[-1], teams[index]):
            group.append(teams[index])
        else:
            break
    group.reverse()
    return group


def _average_slot_values(slot_values: list[float], count: int) -> float:
    values = slot_values[:count]
    if not values:
        return 0.0
    if len(values) < count:
        values.extend([values[-1]] * (count - len(values)))
    return sum(values[:count]) / count


def _assign_wild_cards(teams: list[TeamSnapshot], *, spots: int = 3) -> dict[str, float]:
    """Assign wild-card payouts with tie averaging at the playoff boundary."""
    position_values = [75.0] * spots + [50.0, 25.0, 0.0]
    payouts: dict[str, float] = {}
    position = 0
    index = 0
    while index < len(teams):
        if position >= spots:
            break
        group = _tied_group_at_index(teams, index)
        slots = position_values[position : position + len(group)]
        if len(slots) < len(group):
            slots = position_values[position:]
        avg = sum(slots[: len(group)]) / len(group)
        for team in group:
            payouts[team.name] = avg
        position += len(group)
        index += len(group)
    return payouts


def assign_settlement_payouts(teams: dict[str, TeamSnapshot]) -> dict[str, float]:
    """Assign settlement bucket payouts for one simulated season end."""
    payouts: dict[str, float] = {}
    division_winners: set[str] = set()

    divisions: dict[str, list[TeamSnapshot]] = defaultdict(list)
    for team in teams.values():
        divisions[team.division].append(team)

    for division_teams in divisions.values():
        ordered = _sorted_teams(division_teams)
        top_group = _tied_group_at_index(ordered, 0)
        if len(top_group) == 1:
            payouts[top_group[0].name] = 100.0
            division_winners.add(top_group[0].name)
        else:
            slot_values = [100.0] + [75.0] * (len(top_group) - 1)
            avg = _average_slot_values(slot_values, len(top_group))
            for team in top_group:
                payouts[team.name] = avg
                division_winners.add(team.name)

    for league in ("AL", "NL"):
        remaining = [team for team in teams.values() if team.name not in payouts and team.league == league]
        ordered = _sorted_teams(remaining)
        payouts.update(_assign_wild_cards(ordered, spots=3))

    for division_teams in divisions.values():
        remaining = [team for team in division_teams if team.name not in payouts]
        ordered = _sorted_teams(remaining)
        if not ordered:
            continue

        last_group = _tied_group_at_end(ordered)
        for team in last_group:
            payouts[team.name] = 12.5 if len(last_group) > 1 else 0.0

        for team in ordered:
            if team.name in payouts:
                continue
            if team.win_pct >= 0.5:
                payouts[team.name] = 50.0
            else:
                payouts[team.name] = 25.0

    for team_name in teams:
        payouts.setdefault(team_name, 0.0)

    return payouts


def _build_team_snapshots(*, season: int) -> dict[str, TeamSnapshot]:
    snapshots: dict[str, TeamSnapshot] = {}
    for standing in fetch_standings(season=season):
        snapshots[standing.team_name] = TeamSnapshot(
            name=standing.team_name,
            division=standing.division,
            league=standing.league,
            wins=standing.wins,
            losses=standing.losses,
        )
    return snapshots


def _games_from_combined(
    probs: list[CombinedWinProbability],
    team_names: set[str],
    *,
    source: ProbSource = "combined",
) -> list[RemainingGame]:
    games: list[RemainingGame] = []

    for prob in probs:
        away = _espn_to_feature_name(prob.away_team, team_names)
        home = _espn_to_feature_name(prob.home_team, team_names)
        if away is None or home is None:
            continue
        if source == "espn":
            away_win_prob = prob.espn_away_win_prob
            home_win_prob = prob.espn_home_win_prob
        elif source == "model":
            away_win_prob = prob.model_away_win_prob
            home_win_prob = prob.model_home_win_prob
        else:
            away_win_prob = prob.final_away_win_prob
            home_win_prob = prob.final_home_win_prob
        games.append(
            RemainingGame(
                game_id=prob.game_id,
                game_date=prob.game_date,
                away_team=away,
                home_team=home,
                away_win_prob=away_win_prob,
                home_win_prob=home_win_prob,
            )
        )
    return games


def _simulate_once(
    teams: dict[str, TeamSnapshot],
    games: list[RemainingGame],
    rng: np.random.Generator,
) -> dict[str, float]:
    state = {
        name: TeamSnapshot(
            name=team.name,
            division=team.division,
            league=team.league,
            wins=team.wins,
            losses=team.losses,
        )
        for name, team in teams.items()
    }

    for game in games:
        if rng.random() < game.home_win_prob:
            state[game.home_team] = TeamSnapshot(
                name=state[game.home_team].name,
                division=state[game.home_team].division,
                league=state[game.home_team].league,
                wins=state[game.home_team].wins + 1,
                losses=state[game.home_team].losses,
            )
            state[game.away_team] = TeamSnapshot(
                name=state[game.away_team].name,
                division=state[game.away_team].division,
                league=state[game.away_team].league,
                wins=state[game.away_team].wins,
                losses=state[game.away_team].losses + 1,
            )
        else:
            state[game.away_team] = TeamSnapshot(
                name=state[game.away_team].name,
                division=state[game.away_team].division,
                league=state[game.away_team].league,
                wins=state[game.away_team].wins + 1,
                losses=state[game.away_team].losses,
            )
            state[game.home_team] = TeamSnapshot(
                name=state[game.home_team].name,
                division=state[game.home_team].division,
                league=state[game.home_team].league,
                wins=state[game.home_team].wins,
                losses=state[game.home_team].losses + 1,
            )

    return assign_settlement_payouts(state)


def _split_payout_to_buckets(payout: float) -> dict[int, float]:
    """Map a simulation payout (including tie averages) to discrete bucket weights."""
    if payout in BUCKET_VALUES:
        return {int(payout): 1.0}

    known_splits = {
        12.5: {0: 0.5, 25: 0.5},
        87.5: {100: 0.5, 75: 0.5},
        66.66666666666667: {75: 2 / 3, 50: 1 / 3},
    }
    for value, split in known_splits.items():
        if abs(payout - value) < 0.01:
            return split

    for lower, upper in zip(BUCKET_VALUES, BUCKET_VALUES[1:]):
        if lower <= payout <= upper:
            upper_weight = (payout - lower) / (upper - lower)
            lower_weight = 1.0 - upper_weight
            return {lower: lower_weight, upper: upper_weight}

    nearest = min(BUCKET_VALUES, key=lambda bucket: abs(bucket - payout))
    return {nearest: 1.0}


def _bucket_probs_from_samples(samples: np.ndarray) -> dict[int, float]:
    totals = {bucket: 0.0 for bucket in BUCKET_VALUES}
    for payout in samples:
        for bucket, weight in _split_payout_to_buckets(float(payout)).items():
            totals[bucket] += weight
    count = len(samples)
    return {bucket: totals[bucket] / count for bucket in BUCKET_VALUES}


def _boundary_risk_add(bucket_probs: dict[int, float]) -> float:
    significant = sum(1 for value in bucket_probs.values() if value >= 0.15)
    if significant >= 4:
        return 3.0
    if significant >= 3:
        return 2.0
    if significant >= 2 and max(bucket_probs.values()) < 0.70:
        return 1.0
    return 0.0


def _risk_tier(payout_sd: float, bucket_probs: dict[int, float]) -> str:
    boundary = _boundary_risk_add(bucket_probs)
    if payout_sd >= 25 or boundary >= 3:
        return "high"
    if payout_sd >= 15 or boundary >= 2:
        return "medium"
    return "low"


def _suggested_edge(payout_sd: float, bucket_probs: dict[int, float]) -> float:
    return 2.0 + 0.10 * payout_sd + _boundary_risk_add(bucket_probs)


def _compute_quote(tv: float, edge: float) -> tuple[float, float, int, int]:
    """Return raw bid/ask and bounded, rounded final bid/ask."""
    raw_bid = tv - edge
    raw_ask = tv + edge
    bid = math.floor(max(0.0, raw_bid))
    ask = math.ceil(min(100.0, raw_ask))
    if bid > ask:
        bid = ask
    return raw_bid, raw_ask, bid, ask


def run_simulation(
    *,
    season: int | None = None,
    simulations: int = DEFAULT_SIMULATIONS,
    start_date: date | None = None,
    end_date: date | None = None,
    combined_probs: list[CombinedWinProbability] | None = None,
    seed: int | None = 42,
    prob_source: ProbSource = "combined",
) -> list[SettlementResult]:
    if season is None:
        season = date.today().year
    if start_date is None:
        start_date = date.today()
    if end_date is None:
        end_date = through_august_9(year=start_date.year)

    teams = _build_team_snapshots(season=season)
    if combined_probs is None:
        combined_probs = fetch_combined_win_probabilities(
            start_date=start_date,
            end_date=end_date,
            season=season,
        )
    games = _games_from_combined(combined_probs, set(teams), source=prob_source)
    if not games:
        raise RuntimeError("No remaining games found for simulation.")

    rng = np.random.default_rng(seed)
    payout_history: dict[str, list[float]] = {name: [] for name in teams}

    for _ in range(simulations):
        payouts = _simulate_once(teams, games, rng)
        for team_name, payout in payouts.items():
            payout_history[team_name].append(payout)

    results: list[SettlementResult] = []
    for team_name in sorted(teams):
        samples = np.array(payout_history[team_name], dtype=float)
        bucket_probs = _bucket_probs_from_samples(samples)
        tv = float(np.mean(samples))
        payout_sd = float(np.std(samples))
        tier = _risk_tier(payout_sd, bucket_probs)
        edge = _suggested_edge(payout_sd, bucket_probs)
        raw_bid, raw_ask, bid, ask = _compute_quote(tv, edge)
        team = teams[team_name]
        results.append(
            SettlementResult(
                prob_source=prob_source,
                team=team_name,
                league=team.league,
                division=team.division,
                tv=tv,
                payout_sd=payout_sd,
                risk_tier=tier,
                suggested_edge=edge,
                raw_bid=raw_bid,
                raw_ask=raw_ask,
                bid=bid,
                ask=ask,
                p0=bucket_probs[0],
                p25=bucket_probs[25],
                p50=bucket_probs[50],
                p75=bucket_probs[75],
                p100=bucket_probs[100],
            )
        )

    return results


def run_all_simulations(
    *,
    season: int | None = None,
    simulations: int = DEFAULT_SIMULATIONS,
    start_date: date | None = None,
    end_date: date | None = None,
    combined_probs: list[CombinedWinProbability] | None = None,
    seed: int | None = 42,
) -> dict[ProbSource, list[SettlementResult]]:
    results: dict[ProbSource, list[SettlementResult]] = {}
    for index, source in enumerate(PROB_SOURCES):
        source_seed = None if seed is None else seed + index
        results[source] = run_simulation(
            season=season,
            simulations=simulations,
            start_date=start_date,
            end_date=end_date,
            combined_probs=combined_probs,
            seed=source_seed,
            prob_source=source,
        )
    return results


def settlement_table(results: list[SettlementResult], *, title: str | None = None) -> str:
    lines: list[str] = []
    if title:
        lines.extend([title, ""])
    lines.extend([
        f"{'Team':<14} {'TV':>5} {'SD':>5} {'Tier':<6} {'Edge':>5} "
        f"{'Raw Quote':>13} {'Quote':>9} {'P0':>5} {'P25':>5} {'P50':>5} {'P75':>5} {'P100':>5}",
        "-" * 98,
    ])
    for row in sorted(results, key=lambda item: item.tv, reverse=True):
        raw_quote = f"{row.raw_bid:.1f} / {row.raw_ask:.1f}"
        quote = f"{row.bid} / {row.ask}"
        lines.append(
            f"{row.team:<14} {row.tv:>5.1f} {row.payout_sd:>5.1f} {row.risk_tier:<6} "
            f"{row.suggested_edge:>5.1f} {raw_quote:>13} {quote:>9} "
            f"{row.p0:>4.0%} {row.p25:>4.0%} {row.p50:>4.0%} "
            f"{row.p75:>4.0%} {row.p100:>4.0%}"
        )
    return "\n".join(lines)


def all_settlement_tables(results_by_source: dict[ProbSource, list[SettlementResult]]) -> str:
    sections = []
    for source in PROB_SOURCES:
        label = PROB_SOURCE_LABELS[source]
        sections.append(settlement_table(results_by_source[source], title=f"{label} probabilities"))
    return "\n\n".join(sections)


def flatten_settlement_results(
    results_by_source: dict[ProbSource, list[SettlementResult]],
) -> list[SettlementResult]:
    rows: list[SettlementResult] = []
    for source in PROB_SOURCES:
        rows.extend(results_by_source[source])
    return rows


def save_settlement_results_csv(results: list[SettlementResult], path: str) -> None:
    fieldnames = [
        "prob_source",
        "team",
        "league",
        "division",
        "tv",
        "payout_sd",
        "risk_tier",
        "suggested_edge",
        "raw_bid",
        "raw_ask",
        "bid",
        "ask",
        "p0",
        "p25",
        "p50",
        "p75",
        "p100",
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(
                {
                    "prob_source": row.prob_source,
                    "team": row.team,
                    "league": row.league,
                    "division": row.division,
                    "tv": row.tv,
                    "payout_sd": row.payout_sd,
                    "risk_tier": row.risk_tier,
                    "suggested_edge": row.suggested_edge,
                    "raw_bid": row.raw_bid,
                    "raw_ask": row.raw_ask,
                    "bid": row.bid,
                    "ask": row.ask,
                    "p0": row.p0,
                    "p25": row.p25,
                    "p50": row.p50,
                    "p75": row.p75,
                    "p100": row.p100,
                }
            )


def save_all_settlement_results(
    results_by_source: dict[ProbSource, list[SettlementResult]],
    *,
    combined_path: str,
    output_dir: str | Path = ".",
) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_settlement_results_csv(flatten_settlement_results(results_by_source), combined_path)
    for source in PROB_SOURCES:
        save_settlement_results_csv(
            results_by_source[source],
            str(out / f"settlement_results_{source}.csv"),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate MLB settlement probabilities through Aug 9.")
    parser.add_argument("--season", type=int, default=date.today().year)
    parser.add_argument("--simulations", type=int, default=DEFAULT_SIMULATIONS)
    parser.add_argument("--output", default="settlement_results.csv")
    parser.add_argument("--probs-input", default=None, help="Load combined_probs.csv instead of refetching")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    combined_probs = None
    if args.probs_input:
        combined_probs = load_combined_win_probabilities_csv(args.probs_input)

    results_by_source = run_all_simulations(
        season=args.season,
        simulations=args.simulations,
        seed=args.seed,
        combined_probs=combined_probs,
    )
    print(
        f"Simulated {args.simulations:,} seasons across {len(results_by_source['combined'])} teams "
        f"(ESPN, model, combined)."
    )
    print()
    print(all_settlement_tables(results_by_source))
    save_all_settlement_results(
        results_by_source,
        combined_path=args.output,
        output_dir=Path(args.output).parent,
    )
    print()
    print(f"Saved combined CSV to {args.output}")
    print("Also wrote settlement_results_espn.csv, settlement_results_model.csv, settlement_results_combined.csv")


if __name__ == "__main__":
    main()
