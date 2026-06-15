"""Compute standardized team feature z-scores for the win probability model."""

from __future__ import annotations

import argparse
import csv
import statistics
from dataclasses import asdict, dataclass
from datetime import date

from espn import fetch_rpi_standings
from model import fetch_standings, fetch_team_hitting_stats, fetch_team_pitching_stats

# MLB short name -> ESPN RPI page team name
ESPN_TEAM_NAMES: dict[str, str] = {
    "D-backs": "Arizona Diamondbacks",
    "Athletics": "Athletics Athletics",
}


@dataclass(frozen=True)
class TeamFeatureRow:
    team_id: int
    team_name: str
    league: str
    run_diff_per_game: float
    win_pct: float
    expwp: float
    rpi: float
    team_ops: float
    era: float
    whip: float
    opp_avg: float
    kbb9: float
    hr9: float
    home_wp: float
    away_wp: float
    home_split_edge: float
    away_split_edge: float
    run_diff_pg_z: float
    win_pct_z: float
    expwp_z: float
    rpi_z: float
    hitting_score: float
    era_strength_z: float
    whip_strength_z: float
    opp_avg_strength_z: float
    kbb9_strength_z: float
    hr9_strength_z: float
    pitching_score: float
    home_split_edge_z: float
    away_split_edge_z: float


def _zscores(values: list[float]) -> list[float]:
    if len(values) < 2:
        return [0.0] * len(values)
    mean = statistics.mean(values)
    std = statistics.stdev(values)
    if std == 0:
        return [0.0] * len(values)
    return [(value - mean) / std for value in values]


def _parse_record(record: str | None) -> tuple[int, int, float]:
    if not record:
        return 0, 0, 0.0
    wins, losses = (int(part) for part in record.split("-"))
    total = wins + losses
    if total == 0:
        return wins, losses, 0.0
    return wins, losses, wins / total


def _parse_innings_pitched(value: str) -> float:
    if "." not in value:
        return float(value)
    whole, fraction = value.split(".", 1)
    if len(fraction) == 1:
        outs = int(fraction)
    else:
        outs = int(fraction[0])
    return int(whole) + outs / 3


def _match_espn_team(mlb_name: str, espn_names: dict[str, float]) -> str:
    if mlb_name in ESPN_TEAM_NAMES:
        return ESPN_TEAM_NAMES[mlb_name]
    for espn_name in espn_names:
        if espn_name.endswith(f" {mlb_name}") or espn_name == mlb_name:
            return espn_name
    raise KeyError(f"No ESPN RPI match for MLB team {mlb_name!r}")


def _build_espn_lookup(season: int) -> dict[str, tuple[float, float]]:
    lookup: dict[str, tuple[float, float]] = {}
    for team in fetch_rpi_standings():
        lookup[team.team] = (team.rpi, team.expected_win_pct)
    if not lookup:
        raise RuntimeError("ESPN RPI standings returned no teams")
    return lookup


def _pitching_score(
    era_strength_z: float,
    whip_strength_z: float,
    opp_avg_strength_z: float,
    kbb9_strength_z: float,
    hr9_strength_z: float,
) -> float:
    return (
        0.35 * era_strength_z
        + 0.25 * whip_strength_z
        + 0.15 * opp_avg_strength_z
        + 0.15 * kbb9_strength_z
        + 0.10 * hr9_strength_z
    )


def compute_team_features(*, season: int | None = None) -> list[TeamFeatureRow]:
    """Compute raw values and z-scores for every MLB team."""
    if season is None:
        season = date.today().year

    standings = {team.team_id: team for team in fetch_standings(season=season)}
    hitting = {team.team_id: team for team in fetch_team_hitting_stats(season=season)}
    pitching = {team.team_id: team for team in fetch_team_pitching_stats(season=season)}
    espn_lookup = _build_espn_lookup(season)

    raw_rows: list[dict[str, float | int | str]] = []

    for team_id, standing in standings.items():
        hit = hitting.get(team_id)
        pitch = pitching.get(team_id)
        if hit is None or pitch is None:
            continue

        espn_name = _match_espn_team(standing.team_name, espn_lookup)
        rpi, expwp = espn_lookup[espn_name]

        overall_wp = standing.pct
        _, _, home_wp = _parse_record(standing.home_record)
        _, _, away_wp = _parse_record(standing.away_record)
        innings = _parse_innings_pitched(pitch.innings_pitched)
        kbb9 = 9 * (pitch.strikeouts - pitch.walks) / innings if innings else 0.0
        hr9 = 9 * pitch.home_runs / innings if innings else 0.0

        raw_rows.append(
            {
                "team_id": team_id,
                "team_name": standing.team_name,
                "league": standing.league,
                "run_diff_per_game": standing.run_differential / standing.games_played,
                "win_pct": overall_wp,
                "expwp": expwp,
                "rpi": rpi,
                "team_ops": hit.ops,
                "era": pitch.era,
                "whip": pitch.whip,
                "opp_avg": pitch.opponent_avg,
                "kbb9": kbb9,
                "hr9": hr9,
                "home_wp": home_wp,
                "away_wp": away_wp,
                "home_split_edge": home_wp - overall_wp,
                "away_split_edge": away_wp - overall_wp,
            }
        )

    z_fields = {
        "run_diff_pg_z": "run_diff_per_game",
        "win_pct_z": "win_pct",
        "expwp_z": "expwp",
        "rpi_z": "rpi",
        "hitting_score": "team_ops",
        "era_strength_z": "era",
        "whip_strength_z": "whip",
        "opp_avg_strength_z": "opp_avg",
        "kbb9_strength_z": "kbb9",
        "hr9_strength_z": "hr9",
        "home_split_edge_z": "home_split_edge",
        "away_split_edge_z": "away_split_edge",
    }

    computed_z: dict[str, list[float]] = {}
    for z_name, raw_name in z_fields.items():
        raw_values = [float(row[raw_name]) for row in raw_rows]
        if z_name.endswith("_strength_z") and z_name != "kbb9_strength_z":
            raw_values = [-value for value in raw_values]
        computed_z[z_name] = _zscores(raw_values)

    results: list[TeamFeatureRow] = []
    for index, row in enumerate(raw_rows):
        era_z = computed_z["era_strength_z"][index]
        whip_z = computed_z["whip_strength_z"][index]
        opp_avg_z = computed_z["opp_avg_strength_z"][index]
        kbb9_z = computed_z["kbb9_strength_z"][index]
        hr9_z = computed_z["hr9_strength_z"][index]

        results.append(
            TeamFeatureRow(
                team_id=int(row["team_id"]),
                team_name=str(row["team_name"]),
                league=str(row["league"]),
                run_diff_per_game=float(row["run_diff_per_game"]),
                win_pct=float(row["win_pct"]),
                expwp=float(row["expwp"]),
                rpi=float(row["rpi"]),
                team_ops=float(row["team_ops"]),
                era=float(row["era"]),
                whip=float(row["whip"]),
                opp_avg=float(row["opp_avg"]),
                kbb9=float(row["kbb9"]),
                hr9=float(row["hr9"]),
                home_wp=float(row["home_wp"]),
                away_wp=float(row["away_wp"]),
                home_split_edge=float(row["home_split_edge"]),
                away_split_edge=float(row["away_split_edge"]),
                run_diff_pg_z=computed_z["run_diff_pg_z"][index],
                win_pct_z=computed_z["win_pct_z"][index],
                expwp_z=computed_z["expwp_z"][index],
                rpi_z=computed_z["rpi_z"][index],
                hitting_score=computed_z["hitting_score"][index],
                era_strength_z=era_z,
                whip_strength_z=whip_z,
                opp_avg_strength_z=opp_avg_z,
                kbb9_strength_z=kbb9_z,
                hr9_strength_z=hr9_z,
                pitching_score=_pitching_score(era_z, whip_z, opp_avg_z, kbb9_z, hr9_z),
                home_split_edge_z=computed_z["home_split_edge_z"][index],
                away_split_edge_z=computed_z["away_split_edge_z"][index],
            )
        )

    return sorted(results, key=lambda team: team.team_name)


def team_features_table(features: list[TeamFeatureRow] | None = None) -> str:
    if features is None:
        features = compute_team_features()

    lines = [
        f"{'Team':<14} {'RD/G':>5} {'RDz':>5} {'WP':>5} {'WPz':>5} "
        f"{'EXP':>5} {'EXPz':>5} {'RPI':>5} {'RPIz':>5} {'HIT':>5} {'PITCH':>6} "
        f"{'HmEdg':>6} {'AwEdg':>6} {'HmEdz':>6} {'AwEdz':>6}",
        "-" * 96,
    ]
    for team in features:
        lines.append(
            f"{team.team_name:<14} "
            f"{team.run_diff_per_game:>5.2f} {team.run_diff_pg_z:>5.2f} "
            f"{team.win_pct:>5.3f} {team.win_pct_z:>5.2f} "
            f"{team.expwp:>5.3f} {team.expwp_z:>5.2f} "
            f"{team.rpi:>5.3f} {team.rpi_z:>5.2f} "
            f"{team.hitting_score:>5.2f} {team.pitching_score:>6.2f} "
            f"{team.home_split_edge:>6.3f} {team.away_split_edge:>6.3f} "
            f"{team.home_split_edge_z:>6.2f} {team.away_split_edge_z:>6.2f}"
        )
    return "\n".join(lines)


def save_team_features_csv(features: list[TeamFeatureRow], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(features[0]).keys()))
        writer.writeheader()
        for row in features:
            writer.writerow(asdict(row))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute team feature z-scores.")
    parser.add_argument("--season", type=int, default=date.today().year)
    parser.add_argument("--output", help="Optional CSV output path")
    args = parser.parse_args()

    features = compute_team_features(season=args.season)
    print(f"Computed features for {len(features)} teams.")
    print()
    print(team_features_table(features))
    if args.output:
        save_team_features_csv(features, args.output)
        print()
        print(f"Saved CSV to {args.output}")


if __name__ == "__main__":
    main()
