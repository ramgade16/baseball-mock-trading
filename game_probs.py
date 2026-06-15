"""Compute model win probabilities for unplayed MLB games."""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import asdict, dataclass
from datetime import date

from espn import fetch_games_between, through_august_9
from team_features import ESPN_TEAM_NAMES, TeamFeatureRow, compute_team_features

PROB_FLOOR = 0.20
PROB_CEILING = 0.80

INTERCEPT = 0.14
WEIGHTS = {
    "expwp_diff": 0.08,
    "run_diff_diff": 0.06,
    "win_pct_diff": 0.04,
    "rpi_diff": 0.04,
    "scoring_edge": 0.035,
    "split_diff": 0.02,
}


@dataclass(frozen=True)
class GameWinProbability:
    game_id: str
    game_date: date
    away_team: str
    home_team: str
    away_win_prob: float
    home_win_prob: float
    x: float
    expwp_diff: float
    run_diff_diff: float
    win_pct_diff: float
    rpi_diff: float
    scoring_edge: float
    split_diff: float


def _espn_to_feature_name(espn_name: str, feature_names: set[str]) -> str | None:
    for mlb, espn in ESPN_TEAM_NAMES.items():
        if espn_name == espn:
            return mlb
    for mlb_name in sorted(feature_names, key=len, reverse=True):
        if espn_name == mlb_name or espn_name.endswith(f" {mlb_name}"):
            return mlb_name
    return None


def _build_feature_lookup(features: list[TeamFeatureRow]) -> dict[str, TeamFeatureRow]:
    return {team.team_name: team for team in features}


def _clip_probability(probability: float) -> float:
    return max(PROB_FLOOR, min(PROB_CEILING, probability))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _matchup_differences(home: TeamFeatureRow, away: TeamFeatureRow) -> dict[str, float]:
    home_scoring_edge = home.hitting_score - away.pitching_score
    away_scoring_edge = away.hitting_score - home.pitching_score

    return {
        "expwp_diff": home.expwp_z - away.expwp_z,
        "run_diff_diff": home.run_diff_pg_z - away.run_diff_pg_z,
        "win_pct_diff": home.win_pct_z - away.win_pct_z,
        "rpi_diff": home.rpi_z - away.rpi_z,
        "scoring_edge": home_scoring_edge - away_scoring_edge,
        "split_diff": home.home_split_edge_z - away.away_split_edge_z,
    }


def _compute_x(diffs: dict[str, float]) -> float:
    return INTERCEPT + sum(WEIGHTS[key] * diffs[key] for key in WEIGHTS)


def compute_game_win_probability(
    *,
    game_id: str,
    game_date: date,
    home_team_espn: str,
    away_team_espn: str,
    features_by_name: dict[str, TeamFeatureRow],
) -> GameWinProbability:
    feature_names = set(features_by_name)
    home_name = _espn_to_feature_name(home_team_espn, feature_names)
    away_name = _espn_to_feature_name(away_team_espn, feature_names)
    if home_name is None or away_name is None:
        raise ValueError(f"Unrecognized teams: {away_team_espn} @ {home_team_espn}")

    home = features_by_name[home_name]
    away = features_by_name[away_name]
    diffs = _matchup_differences(home, away)
    x = _compute_x(diffs)
    home_win_prob = _clip_probability(_sigmoid(x))
    away_win_prob = 1.0 - home_win_prob

    return GameWinProbability(
        game_id=game_id,
        game_date=game_date,
        away_team=away_team_espn,
        home_team=home_team_espn,
        away_win_prob=away_win_prob,
        home_win_prob=home_win_prob,
        x=x,
        expwp_diff=diffs["expwp_diff"],
        run_diff_diff=diffs["run_diff_diff"],
        win_pct_diff=diffs["win_pct_diff"],
        rpi_diff=diffs["rpi_diff"],
        scoring_edge=diffs["scoring_edge"],
        split_diff=diffs["split_diff"],
    )


def fetch_model_win_probabilities(
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    season: int | None = None,
) -> list[GameWinProbability]:
    """Return model win probabilities for all unplayed games in the date range."""
    if season is None:
        season = date.today().year
    if start_date is None:
        start_date = date.today()
    if end_date is None:
        end_date = through_august_9(year=start_date.year)

    features_by_name = _build_feature_lookup(compute_team_features(season=season))
    results: list[GameWinProbability] = []

    for game in fetch_games_between(start_date=start_date, end_date=end_date):
        if game.state != "pre":
            continue
        if game.game_date < start_date or game.game_date > end_date:
            continue

        try:
            prob = compute_game_win_probability(
                game_id=game.game_id,
                game_date=game.game_date,
                home_team_espn=game.home_team,
                away_team_espn=game.away_team,
                features_by_name=features_by_name,
            )
        except ValueError:
            continue

        results.append(prob)

    return sorted(results, key=lambda row: (row.game_date, row.game_id))


def model_probability_table(probs: list[GameWinProbability]) -> str:
    if not probs:
        return "No unplayed games in range."

    lines = [
        f"{'Date':<10} {'Matchup':<35} {'Away%':>6} {'Home%':>6}",
        "-" * 61,
    ]
    for prob in probs:
        matchup = f"{prob.away_team} @ {prob.home_team}"[:35]
        lines.append(
            f"{prob.game_date.isoformat():<10} {matchup:<35} "
            f"{prob.away_win_prob:>5.1%} {prob.home_win_prob:>5.1%}"
        )
    return "\n".join(lines)


def save_model_win_probabilities_csv(probs: list[GameWinProbability], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(probs[0]).keys()))
        writer.writeheader()
        for row in probs:
            record = asdict(row)
            record["game_date"] = row.game_date.isoformat()
            writer.writerow(record)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute model win probabilities for unplayed games.")
    parser.add_argument("--season", type=int, default=date.today().year)
    parser.add_argument(
        "--through",
        type=date.fromisoformat,
        default=None,
        help="End date inclusive (default: August 9)",
    )
    parser.add_argument("--output", default="model_probs.csv", help="CSV output path")
    parser.add_argument("--limit", type=int, default=25, help="Rows to print")
    args = parser.parse_args()

    start_date = date.today()
    end_date = args.through or through_august_9(year=start_date.year)
    probs = fetch_model_win_probabilities(
        start_date=start_date,
        end_date=end_date,
        season=args.season,
    )

    print(
        f"Computed model probabilities for {len(probs)} unplayed games "
        f"from {start_date.isoformat()} through {end_date.isoformat()} "
        f"(capped {PROB_FLOOR:.0%}–{PROB_CEILING:.0%})."
    )
    print()
    print(model_probability_table(probs[: args.limit]))
    if len(probs) > args.limit:
        print()
        print(f"... and {len(probs) - args.limit} more games")

    save_model_win_probabilities_csv(probs, args.output)
    print()
    print(f"Saved CSV to {args.output}")


if __name__ == "__main__":
    main()
