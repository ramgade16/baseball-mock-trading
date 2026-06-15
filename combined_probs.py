"""Blend model and ESPN predictor win probabilities by days until game."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import date

from espn import fetch_predictor_probabilities_between, through_august_9
from game_probs import GameWinProbability, fetch_model_win_probabilities


@dataclass(frozen=True)
class CombinedWinProbability:
    game_id: str
    game_date: date
    away_team: str
    home_team: str
    days_until_game: int
    espn_weight: float
    model_weight: float
    espn_away_win_prob: float
    espn_home_win_prob: float
    model_away_win_prob: float
    model_home_win_prob: float
    final_away_win_prob: float
    final_home_win_prob: float


def blend_weights(days_until_game: int) -> tuple[float, float]:
    """Return (espn_weight, model_weight) based on days until game."""
    if days_until_game <= 7:
        return 0.85, 0.15
    if days_until_game <= 14:
        return 0.80, 0.20
    if days_until_game <= 21:
        return 0.75, 0.25
    if days_until_game <= 28:
        return 0.70, 0.30
    if days_until_game <= 35:
        return 0.65, 0.35
    return 0.60, 0.40


def _days_until_game(game_date: date, *, as_of: date) -> int:
    return (game_date - as_of).days


def combine_probabilities(
    model_prob: GameWinProbability,
    *,
    espn_away_win_prob: float,
    espn_home_win_prob: float,
    as_of: date | None = None,
) -> CombinedWinProbability:
    if as_of is None:
        as_of = date.today()

    days = _days_until_game(model_prob.game_date, as_of=as_of)
    espn_weight, model_weight = blend_weights(days)

    final_home = espn_weight * espn_home_win_prob + model_weight * model_prob.home_win_prob
    final_away = espn_weight * espn_away_win_prob + model_weight * model_prob.away_win_prob

    return CombinedWinProbability(
        game_id=model_prob.game_id,
        game_date=model_prob.game_date,
        away_team=model_prob.away_team,
        home_team=model_prob.home_team,
        days_until_game=days,
        espn_weight=espn_weight,
        model_weight=model_weight,
        espn_away_win_prob=espn_away_win_prob,
        espn_home_win_prob=espn_home_win_prob,
        model_away_win_prob=model_prob.away_win_prob,
        model_home_win_prob=model_prob.home_win_prob,
        final_away_win_prob=final_away,
        final_home_win_prob=final_home,
    )


def fetch_combined_win_probabilities(
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    season: int | None = None,
    as_of: date | None = None,
) -> list[CombinedWinProbability]:
    """Return blended win probabilities for all unplayed games in the date range."""
    if as_of is None:
        as_of = date.today()
    if start_date is None:
        start_date = as_of
    if end_date is None:
        end_date = through_august_9(year=start_date.year)

    model_probs = fetch_model_win_probabilities(
        start_date=start_date,
        end_date=end_date,
        season=season,
    )
    espn_probs = {
        prob.game_id: prob
        for prob in fetch_predictor_probabilities_between(
            start_date=start_date,
            end_date=end_date,
            unplayed_only=True,
        )
    }

    combined: list[CombinedWinProbability] = []
    for model_prob in model_probs:
        espn_prob = espn_probs.get(model_prob.game_id)
        if espn_prob is None:
            continue

        combined.append(
            combine_probabilities(
                model_prob,
                espn_away_win_prob=espn_prob.away_win_pct,
                espn_home_win_prob=espn_prob.home_win_pct,
                as_of=as_of,
            )
        )

    return combined


def combined_probability_table(probs: list[CombinedWinProbability]) -> str:
    if not probs:
        return "No combined probabilities available."

    lines = [
        f"{'Date':<10} {'Matchup':<32} {'Days':>4} {'ESPN':>5} {'Mdl':>5} "
        f"{'Away%':>6} {'Home%':>6}",
        "-" * 74,
    ]
    for prob in probs:
        matchup = f"{prob.away_team} @ {prob.home_team}"[:32]
        lines.append(
            f"{prob.game_date.isoformat():<10} {matchup:<32} {prob.days_until_game:>4} "
            f"{prob.espn_weight:>4.0%} {prob.model_weight:>4.0%} "
            f"{prob.final_away_win_prob:>5.1%} {prob.final_home_win_prob:>5.1%}"
        )
    return "\n".join(lines)


def save_combined_win_probabilities_csv(probs: list[CombinedWinProbability], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(probs[0]).keys()))
        writer.writeheader()
        for row in probs:
            record = asdict(row)
            record["game_date"] = row.game_date.isoformat()
            writer.writerow(record)


def load_combined_win_probabilities_csv(path: str) -> list[CombinedWinProbability]:
    probs: list[CombinedWinProbability] = []
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            probs.append(
                CombinedWinProbability(
                    game_id=row["game_id"],
                    game_date=date.fromisoformat(row["game_date"]),
                    away_team=row["away_team"],
                    home_team=row["home_team"],
                    days_until_game=int(row["days_until_game"]),
                    espn_weight=float(row["espn_weight"]),
                    model_weight=float(row["model_weight"]),
                    espn_away_win_prob=float(row["espn_away_win_prob"]),
                    espn_home_win_prob=float(row["espn_home_win_prob"]),
                    model_away_win_prob=float(row["model_away_win_prob"]),
                    model_home_win_prob=float(row["model_home_win_prob"]),
                    final_away_win_prob=float(row["final_away_win_prob"]),
                    final_home_win_prob=float(row["final_home_win_prob"]),
                )
            )
    return probs


def main() -> None:
    parser = argparse.ArgumentParser(description="Blend model and ESPN win probabilities.")
    parser.add_argument("--season", type=int, default=date.today().year)
    parser.add_argument(
        "--through",
        type=date.fromisoformat,
        default=None,
        help="End date inclusive (default: August 9)",
    )
    parser.add_argument("--output", default="combined_probs.csv", help="CSV output path")
    parser.add_argument("--limit", type=int, default=25, help="Rows to print")
    args = parser.parse_args()

    start_date = date.today()
    end_date = args.through or through_august_9(year=start_date.year)
    probs = fetch_combined_win_probabilities(
        start_date=start_date,
        end_date=end_date,
        season=args.season,
    )

    print(
        f"Computed combined probabilities for {len(probs)} unplayed games "
        f"from {start_date.isoformat()} through {end_date.isoformat()}."
    )
    print()
    print(combined_probability_table(probs[: args.limit]))
    if len(probs) > args.limit:
        print()
        print(f"... and {len(probs) - args.limit} more games")

    save_combined_win_probabilities_csv(probs, args.output)
    print()
    print(f"Saved CSV to {args.output}")


if __name__ == "__main__":
    main()
