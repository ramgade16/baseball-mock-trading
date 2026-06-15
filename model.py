"""Fetch MLB standings and team stats from the official MLB Stats API."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from datetime import date
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

BASE_URL = "https://statsapi.mlb.com/api/v1"

LEAGUE_IDS = {
    "AL": 103,
    "NL": 104,
    "both": "103,104",
}

DIVISION_NAMES = {
    200: "American League West",
    201: "American League East",
    202: "American League Central",
    203: "National League West",
    204: "National League East",
    205: "National League Central",
}


@dataclass(frozen=True)
class TeamStanding:
    team_id: int
    team_name: str
    division: str
    league: str
    season: str
    wins: int
    losses: int
    pct: float
    games_back: float | None
    division_rank: int
    league_rank: int
    games_played: int
    runs_scored: int
    runs_allowed: int
    run_differential: int
    streak: str
    last_ten: str | None = None
    home_record: str | None = None
    away_record: str | None = None


@dataclass(frozen=True)
class TeamHittingStats:
    team_id: int
    team_name: str
    league: str
    season: str
    games: int
    at_bats: int
    runs: int
    hits: int
    doubles: int
    triples: int
    home_runs: int
    rbi: int
    walks: int
    strikeouts: int
    stolen_bases: int
    caught_stealing: int
    avg: float
    obp: float
    slg: float
    ops: float


@dataclass(frozen=True)
class TeamPitchingStats:
    team_id: int
    team_name: str
    league: str
    season: str
    games: int
    wins: int
    losses: int
    era: float
    saves: int
    innings_pitched: str
    hits: int
    earned_runs: int
    home_runs: int
    walks: int
    strikeouts: int
    whip: float
    opponent_avg: float


class MLBAPIError(RuntimeError):
    pass


def _get_json(path: str, params: dict | None = None) -> dict:
    query = f"?{urlencode(params)}" if params else ""
    url = f"{BASE_URL}{path}{query}"
    request = Request(url, headers={"User-Agent": "baseball-mock-trading/1.0"})

    try:
        with urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode())
    except HTTPError as exc:
        raise MLBAPIError(f"MLB API HTTP {exc.code} for {url}") from exc
    except URLError as exc:
        raise MLBAPIError(f"MLB API request failed for {url}: {exc.reason}") from exc


def _parse_games_back(value: str) -> float | None:
    if value in ("-", ""):
        return None
    return float(value)


def _parse_pct(value: str | float) -> float:
    return float(value)


def _split_record(records: dict, record_type: str) -> str | None:
    for split in records.get("splitRecords", []):
        if split.get("type") == record_type:
            return f"{split['wins']}-{split['losses']}"
    return None


def _league_label(league_id: int) -> str:
    return "AL" if league_id == 103 else "NL"


def _parse_rate(value: str | float | int) -> float:
    if isinstance(value, str):
        return float(value)
    return float(value)


def _team_league_map(
    *,
    season: int | None = None,
    league: Literal["AL", "NL", "both"] = "both",
) -> dict[int, str]:
    return {team.team_id: team.league for team in fetch_standings(season=season, league=league)}


def _fetch_team_stats_group(*, group: Literal["hitting", "pitching"], season: int) -> list[dict]:
    params = {
        "season": season,
        "stats": "season",
        "group": group,
        "sportId": 1,
    }
    payload = _get_json("/teams/stats", params)
    return payload["stats"][0]["splits"]


def fetch_team_hitting_stats(
    *,
    season: int | None = None,
    league: Literal["AL", "NL", "both"] = "both",
) -> list[TeamHittingStats]:
    """Return season hitting stats for all MLB teams."""
    if season is None:
        season = date.today().year

    leagues = _team_league_map(season=season, league=league)
    stats: list[TeamHittingStats] = []

    for split in _fetch_team_stats_group(group="hitting", season=season):
        team = split["team"]
        team_id = team["id"]
        team_league = leagues.get(team_id)
        if team_league is None:
            continue
        if league != "both" and team_league != league:
            continue

        stat = split["stat"]
        stats.append(
            TeamHittingStats(
                team_id=team_id,
                team_name=team["name"],
                league=team_league,
                season=split["season"],
                games=stat["gamesPlayed"],
                at_bats=stat["atBats"],
                runs=stat["runs"],
                hits=stat["hits"],
                doubles=stat["doubles"],
                triples=stat["triples"],
                home_runs=stat["homeRuns"],
                rbi=stat["rbi"],
                walks=stat["baseOnBalls"],
                strikeouts=stat["strikeOuts"],
                stolen_bases=stat["stolenBases"],
                caught_stealing=stat["caughtStealing"],
                avg=_parse_rate(stat["avg"]),
                obp=_parse_rate(stat["obp"]),
                slg=_parse_rate(stat["slg"]),
                ops=_parse_rate(stat["ops"]),
            )
        )

    return sorted(stats, key=lambda row: row.home_runs, reverse=True)


def fetch_team_pitching_stats(
    *,
    season: int | None = None,
    league: Literal["AL", "NL", "both"] = "both",
) -> list[TeamPitchingStats]:
    """Return season pitching stats for all MLB teams."""
    if season is None:
        season = date.today().year

    leagues = _team_league_map(season=season, league=league)
    stats: list[TeamPitchingStats] = []

    for split in _fetch_team_stats_group(group="pitching", season=season):
        team = split["team"]
        team_id = team["id"]
        team_league = leagues.get(team_id)
        if team_league is None:
            continue
        if league != "both" and team_league != league:
            continue

        stat = split["stat"]
        stats.append(
            TeamPitchingStats(
                team_id=team_id,
                team_name=team["name"],
                league=team_league,
                season=split["season"],
                games=stat["gamesPlayed"],
                wins=stat["wins"],
                losses=stat["losses"],
                era=_parse_rate(stat["era"]),
                saves=stat["saves"],
                innings_pitched=stat["inningsPitched"],
                hits=stat["hits"],
                earned_runs=stat["earnedRuns"],
                home_runs=stat["homeRuns"],
                walks=stat["baseOnBalls"],
                strikeouts=stat["strikeOuts"],
                whip=_parse_rate(stat["whip"]),
                opponent_avg=_parse_rate(stat["avg"]),
            )
        )

    return sorted(stats, key=lambda row: row.era)


def team_hitting_table(
    stats: list[TeamHittingStats] | None = None,
    *,
    season: int | None = None,
    league: Literal["AL", "NL", "both"] = "both",
) -> str:
    """Format team hitting stats as a table sorted by home runs."""
    if stats is None:
        stats = fetch_team_hitting_stats(season=season, league=league)

    lines = [
        f"{'#':>2}  {'Team':<22} {'Lg':>2} {'G':>3} {'AB':>4} {'R':>4} {'H':>4} "
        f"{'2B':>3} {'3B':>3} {'HR':>3} {'RBI':>4} {'BB':>4} {'SO':>4} "
        f"{'SB':>3} {'CS':>3} {'AVG':>5} {'OBP':>5} {'SLG':>5} {'OPS':>5}",
        "-" * 98,
    ]
    for rank, team in enumerate(stats, start=1):
        lines.append(
            f"{rank:>2}  {team.team_name:<22} {team.league:>2} {team.games:>3} "
            f"{team.at_bats:>4} {team.runs:>4} {team.hits:>4} "
            f"{team.doubles:>3} {team.triples:>3} {team.home_runs:>3} {team.rbi:>4} "
            f"{team.walks:>4} {team.strikeouts:>4} {team.stolen_bases:>3} "
            f"{team.caught_stealing:>3} {team.avg:>5.3f} {team.obp:>5.3f} "
            f"{team.slg:>5.3f} {team.ops:>5.3f}"
        )
    return "\n".join(lines)


def team_pitching_table(
    stats: list[TeamPitchingStats] | None = None,
    *,
    season: int | None = None,
    league: Literal["AL", "NL", "both"] = "both",
) -> str:
    """Format team pitching stats as a table sorted by ERA."""
    if stats is None:
        stats = fetch_team_pitching_stats(season=season, league=league)

    lines = [
        f"{'#':>2}  {'Team':<22} {'Lg':>2} {'G':>3} {'W':>3} {'L':>3} {'ERA':>5} "
        f"{'SV':>3} {'IP':>6} {'H':>4} {'ER':>4} {'HR':>3} {'BB':>4} {'SO':>4} "
        f"{'WHIP':>5} {'OBA':>5}",
        "-" * 88,
    ]
    for rank, team in enumerate(stats, start=1):
        lines.append(
            f"{rank:>2}  {team.team_name:<22} {team.league:>2} {team.games:>3} "
            f"{team.wins:>3} {team.losses:>3} {team.era:>5.2f} {team.saves:>3} "
            f"{team.innings_pitched:>6} {team.hits:>4} {team.earned_runs:>4} "
            f"{team.home_runs:>3} {team.walks:>4} {team.strikeouts:>4} "
            f"{team.whip:>5.2f} {team.opponent_avg:>5.3f}"
        )
    return "\n".join(lines)


def save_team_hitting_stats_csv(stats: list[TeamHittingStats], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(stats[0]).keys()))
        writer.writeheader()
        for row in stats:
            writer.writerow(asdict(row))


def save_team_pitching_stats_csv(stats: list[TeamPitchingStats], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(stats[0]).keys()))
        writer.writeheader()
        for row in stats:
            writer.writerow(asdict(row))


def fetch_standings(
    *,
    season: int | None = None,
    league: Literal["AL", "NL", "both"] = "both",
    as_of: date | None = None,
) -> list[TeamStanding]:
    """Return current division standings with GB, run differential, and splits."""
    params: dict[str, str | int] = {
        "leagueId": LEAGUE_IDS[league],
        "standingsTypes": "regularSeason",
    }
    if season is not None:
        params["season"] = season
    if as_of is not None:
        params["date"] = as_of.isoformat()

    payload = _get_json("/standings", params)
    standings: list[TeamStanding] = []

    for division_block in payload.get("records", []):
        division_id = division_block["division"]["id"]
        league_id = division_block["league"]["id"]
        division_name = DIVISION_NAMES.get(division_id, f"Division {division_id}")

        for team_record in division_block.get("teamRecords", []):
            league_rec = team_record["leagueRecord"]
            standings.append(
                TeamStanding(
                    team_id=team_record["team"]["id"],
                    team_name=team_record["team"]["name"],
                    division=division_name,
                    league=_league_label(league_id),
                    season=team_record["season"],
                    wins=team_record["wins"],
                    losses=team_record["losses"],
                    pct=_parse_pct(league_rec["pct"]),
                    games_back=_parse_games_back(team_record["gamesBack"]),
                    division_rank=int(team_record["divisionRank"]),
                    league_rank=int(team_record["leagueRank"]),
                    games_played=team_record["gamesPlayed"],
                    runs_scored=team_record["runsScored"],
                    runs_allowed=team_record["runsAllowed"],
                    run_differential=team_record["runDifferential"],
                    streak=team_record.get("streak", {}).get("streakCode", ""),
                    last_ten=_split_record(team_record.get("records", {}), "lastTen"),
                    home_record=_split_record(team_record.get("records", {}), "home"),
                    away_record=_split_record(team_record.get("records", {}), "away"),
                )
            )

    return standings


def standings_table(
    standings: list[TeamStanding] | None = None,
    *,
    season: int | None = None,
    league: Literal["AL", "NL", "both"] = "both",
) -> str:
    """Format standings as a readable text table grouped by division."""
    if standings is None:
        standings = fetch_standings(season=season, league=league)

    by_division: dict[str, list[TeamStanding]] = {}
    for row in standings:
        by_division.setdefault(row.division, []).append(row)

    lines: list[str] = []
    for division in sorted(by_division):
        lines.append(division)
        lines.append(
            f"{'Rk':>2}  {'Team':<14} {'W':>3} {'L':>3} {'PCT':>5} {'GB':>5} "
            f"{'RS':>4} {'RA':>4} {'RD':>4} {'Strk':>4} {'L10':>5}"
        )
        lines.append("-" * 62)

        for team in sorted(by_division[division], key=lambda t: t.division_rank):
            gb = "-" if team.games_back is None else f"{team.games_back:.1f}"
            lines.append(
                f"{team.division_rank:>2}  {team.team_name:<14} "
                f"{team.wins:>3} {team.losses:>3} {team.pct:>5.3f} {gb:>5} "
                f"{team.runs_scored:>4} {team.runs_allowed:>4} "
                f"{team.run_differential:>+4} {team.streak:>4} "
                f"{team.last_ten or '':>5}"
            )
        lines.append("")

    return "\n".join(lines).rstrip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch MLB team data.")
    parser.add_argument(
        "--stats",
        choices=["standings", "hitting", "pitching"],
        default="standings",
        help="Data to fetch (default: standings)",
    )
    parser.add_argument("--season", type=int, default=date.today().year)
    parser.add_argument("--league", choices=["AL", "NL", "both"], default="both")
    parser.add_argument("--output", help="Optional CSV output path")
    args = parser.parse_args()

    if args.stats == "standings":
        print(standings_table(season=args.season, league=args.league))
    elif args.stats == "hitting":
        stats = fetch_team_hitting_stats(season=args.season, league=args.league)
        print(team_hitting_table(stats))
        if args.output:
            save_team_hitting_stats_csv(stats, args.output)
            print(f"\nSaved CSV to {args.output}")
    else:
        stats = fetch_team_pitching_stats(season=args.season, league=args.league)
        print(team_pitching_table(stats))
        if args.output:
            save_team_pitching_stats_csv(stats, args.output)
            print(f"\nSaved CSV to {args.output}")
