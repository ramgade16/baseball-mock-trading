#!/usr/bin/env python3
"""
MLB mock trading model — single-file pipeline.

Pulls standings/stats, ESPN predictor probabilities, computes blended game
probabilities, simulates standings through August 9 using ESPN-only, model-only,
and blended probabilities, and outputs settlement results for all three.

Requirements: Python 3.10+, numpy
    pip install numpy

Usage:
    python final_model.py run --skip-fetch          # settlement TVs only
    python final_model.py run-all --skip-fetch     # settlement + one-week + spreads
    python final_model.py trades                   # enter weekly trades (cumulative)
    python final_model.py positions                # show saved positions
    python final_model.py one-week --skip-fetch    # one-week TV forecast
    python final_model.py spreads --skip-fetch     # baskets + middle spreads

    python final_model.py run --simulations 50000 --output-dir ./output

    python final_model.py standings
    python final_model.py espn --output predictor_probs.csv
    python final_model.py features --output team_features.csv
    python final_model.py model-probs --output model_probs.csv
    python final_model.py combine --output combined_probs.csv
    python final_model.py simulate --probs-input combined_probs.csv --output settlement_results.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta
from itertools import combinations
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np


# ========================================================================
# MLB API
# ========================================================================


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


def _mlb_get_json(path: str, params: dict | None = None) -> dict:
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
    payload = _mlb_get_json("/teams/stats", params)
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

    payload = _mlb_get_json("/standings", params)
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

# ========================================================================
# ESPN API
# ========================================================================


ESPN_SITE = "https://site.api.espn.com/apis/site/v2/sports/baseball/mlb"
ESPN_CORE = "https://sports.core.api.espn.com/v2/sports/baseball/leagues/mlb"
ESPN_RPI_URL = "https://www.espn.com/mlb/stats/rpi"
SCOREBOARD_CHUNK_DAYS = 7

RPI_ROW_PATTERN = re.compile(
    r'<tr class="(?:even|odd)row[^"]*"[^>]*>\s*'
    r'<td[^>]*>(\d+)</td>\s*'
    r'<td[^>]*><a[^>]*>([^<]+)</a></td>\s*'
    r'<td class="sortcell">([\.\d]+)</td>\s*'
    r'<td>(\d+)</td>\s*<td>(\d+)</td>\s*<td>([\.\d]+)</td>\s*'
    r'<td>([\.\d]+)</td>\s*<td>(\d+)</td>\s*'
    r'<td>(\d+)</td>\s*<td>(\d+)</td>\s*'
    r'<td>([\d\-]+)</td>\s*<td>([\.\d]+)</td>',
    re.IGNORECASE,
)


def through_august_9(*, year: int | None = None) -> date:
    """Return August 9 for the given year (default: current year)."""
    return date(year or date.today().year, 8, 9)


class ESPNAPIError(RuntimeError):
    pass


@dataclass(frozen=True)
class GameInfo:
    game_id: str
    name: str
    short_name: str
    status: str
    state: Literal["pre", "in", "post"]
    start_time: datetime
    game_date: date
    home_team: str
    away_team: str
    home_score: int | None
    away_score: int | None


@dataclass(frozen=True)
class PredictorWinProbability:
    game_id: str
    game_date: date
    home_team: str
    away_team: str
    home_win_pct: float
    away_win_pct: float
    status: str
    as_of: datetime | None = None


@dataclass(frozen=True)
class TeamRPI:
    rank: int
    team: str
    rpi: float
    wins: int
    losses: int
    win_pct: float
    sos: float
    runs_scored: int
    runs_allowed: int
    expected_record: str
    expected_win_pct: float


def _espn_get_json(url: str) -> dict:
    request = Request(url, headers={"User-Agent": "baseball-mock-trading/1.0"})
    try:
        with urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode())
    except HTTPError as exc:
        raise ESPNAPIError(f"ESPN API HTTP {exc.code} for {url}") from exc
    except URLError as exc:
        raise ESPNAPIError(f"ESPN API request failed for {url}: {exc.reason}") from exc


def _get_json_or_none(url: str) -> dict | None:
    try:
        return _espn_get_json(url)
    except ESPNAPIError as exc:
        if "HTTP 400" in str(exc) or "HTTP 404" in str(exc):
            return None
        raise


def _parse_datetime(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _stat_value(stats: list[dict], name: str) -> float | None:
    for stat in stats:
        if stat.get("name") == name:
            return float(stat["value"])
    return None


def _parse_games(payload: dict) -> list[GameInfo]:
    games: list[GameInfo] = []

    for event in payload.get("events", []):
        competition = event["competitions"][0]
        status = competition["status"]["type"]
        competitors = {c["homeAway"]: c for c in competition["competitors"]}
        start_time = _parse_datetime(competition["date"])

        games.append(
            GameInfo(
                game_id=event["id"],
                name=event["name"],
                short_name=event["shortName"],
                status=status["description"],
                state=status["state"],
                start_time=start_time,
                game_date=start_time.date(),
                home_team=competitors["home"]["team"]["displayName"],
                away_team=competitors["away"]["team"]["displayName"],
                home_score=int(competitors["home"]["score"])
                if competitors["home"].get("score") not in (None, "")
                else None,
                away_score=int(competitors["away"]["score"])
                if competitors["away"].get("score") not in (None, "")
                else None,
            )
        )

    return games


def _parse_pct_string(value: str) -> float:
    return float(value)


def fetch_rpi_standings() -> list[TeamRPI]:
    """Return ESPN Relative Power Index standings, including SOS and expected W-L."""
    request = Request(ESPN_RPI_URL, headers={"User-Agent": "baseball-mock-trading/1.0"})
    try:
        with urlopen(request, timeout=30) as response:
            html = response.read().decode()
    except HTTPError as exc:
        raise ESPNAPIError(f"ESPN RPI page HTTP {exc.code}") from exc
    except URLError as exc:
        raise ESPNAPIError(f"ESPN RPI page request failed: {exc.reason}") from exc

    rows = RPI_ROW_PATTERN.findall(html)
    if not rows:
        raise ESPNAPIError("Could not parse RPI standings from ESPN")

    standings: list[TeamRPI] = []
    for row in rows:
        rank, team, rpi, wins, losses, pct, sos, _pwr, rs, ra, exp_wl, exp_wp = row
        standings.append(
            TeamRPI(
                rank=int(rank),
                team=team,
                rpi=_parse_pct_string(rpi),
                wins=int(wins),
                losses=int(losses),
                win_pct=_parse_pct_string(pct),
                sos=_parse_pct_string(sos),
                runs_scored=int(rs),
                runs_allowed=int(ra),
                expected_record=exp_wl,
                expected_win_pct=_parse_pct_string(exp_wp),
            )
        )
    return standings


def rpi_table(standings: list[TeamRPI] | None = None) -> str:
    """Format RPI standings as a readable text table."""
    if standings is None:
        standings = fetch_rpi_standings()

    lines = [
        f"{'Rk':>2}  {'Team':<22} {'RPI':>5} {'SOS':>5} {'W':>3} {'L':>3} "
        f"{'PCT':>5} {'RS':>4} {'RA':>4} {'EXPW-L':>7} {'EXPWP':>6}",
        "-" * 78,
    ]
    for team in standings:
        lines.append(
            f"{team.rank:>2}  {team.team:<22} {team.rpi:>5.3f} {team.sos:>5.3f} "
            f"{team.wins:>3} {team.losses:>3} {team.win_pct:>5.3f} "
            f"{team.runs_scored:>4} {team.runs_allowed:>4} "
            f"{team.expected_record:>7} {team.expected_win_pct:>5.3f}"
        )
    return "\n".join(lines)


def save_rpi_standings_csv(standings: list[TeamRPI], path: str) -> None:
    """Write RPI standings to a CSV file."""
    fieldnames = [
        "rank",
        "team",
        "rpi",
        "sos",
        "wins",
        "losses",
        "win_pct",
        "runs_scored",
        "runs_allowed",
        "expected_record",
        "expected_win_pct",
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for team in standings:
            writer.writerow(asdict(team))


def fetch_games(*, on_date: date | None = None) -> list[GameInfo]:
    """Return MLB games from ESPN's scoreboard for a given date (default: today)."""
    params: dict[str, str] = {}
    if on_date is not None:
        params["dates"] = on_date.strftime("%Y%m%d")

    query = f"?{urlencode(params)}" if params else ""
    payload = _espn_get_json(f"{ESPN_SITE}/scoreboard{query}")
    return _parse_games(payload)


def fetch_games_between(*, start_date: date, end_date: date) -> list[GameInfo]:
    """Return MLB games between two dates, inclusive.

    ESPN caps scoreboard responses at 100 events, so this fetches in weekly chunks.
    """
    if end_date < start_date:
        raise ValueError("end_date must be on or after start_date")

    games_by_id: dict[str, GameInfo] = {}
    current = start_date

    while current <= end_date:
        chunk_end = min(current + timedelta(days=SCOREBOARD_CHUNK_DAYS - 1), end_date)
        params = {
            "dates": f"{current.strftime('%Y%m%d')}-{chunk_end.strftime('%Y%m%d')}"
        }
        payload = _espn_get_json(f"{ESPN_SITE}/scoreboard?{urlencode(params)}")

        for game in _parse_games(payload):
            games_by_id[game.game_id] = game

        current = chunk_end + timedelta(days=1)

    return sorted(games_by_id.values(), key=lambda game: game.start_time)


def fetch_predictor_win_probability(game_id: str) -> PredictorWinProbability | None:
    """Return ESPN's BPI predictor win probability for a game."""
    payload = _get_json_or_none(
        f"{ESPN_CORE}/events/{game_id}/competitions/{game_id}/predictor"
    )
    if payload is None:
        return None

    home_wp = _stat_value(payload["homeTeam"]["statistics"], "winProbability")
    away_wp = _stat_value(payload["awayTeam"]["statistics"], "winProbability")
    if home_wp is None or away_wp is None:
        return None

    as_of = _parse_datetime(payload["lastModified"]) if payload.get("lastModified") else None
    return PredictorWinProbability(
        game_id=game_id,
        game_date=date.min,
        home_team=payload["name"].split(" at ")[-1] if " at " in payload["name"] else "",
        away_team=payload["shortName"].split(" @ ")[0] if " @ " in payload["shortName"] else "",
        home_win_pct=home_wp / 100,
        away_win_pct=away_wp / 100,
        status="predictor",
        as_of=as_of,
    )


def fetch_game_predictor(game: GameInfo | str) -> PredictorWinProbability | None:
    """Return ESPN predictor win probability for a game."""
    if isinstance(game, str):
        game_info = None
        for candidate in fetch_games():
            if candidate.game_id == game:
                game_info = candidate
                break
        if game_info is None:
            raise ESPNAPIError(f"Game {game} not found on today's scoreboard")
        game = game_info

    prob = fetch_predictor_win_probability(game.game_id)
    if prob is None:
        return None

    return PredictorWinProbability(
        game_id=prob.game_id,
        game_date=game.game_date,
        home_team=game.home_team,
        away_team=game.away_team,
        home_win_pct=prob.home_win_pct,
        away_win_pct=prob.away_win_pct,
        status=game.status,
        as_of=prob.as_of,
    )


def fetch_all_predictor_probabilities(
    *,
    on_date: date | None = None,
    unplayed_only: bool = True,
) -> list[PredictorWinProbability]:
    """Return ESPN predictor win probabilities for every game on the scoreboard."""
    results: list[PredictorWinProbability] = []
    for game in fetch_games(on_date=on_date):
        if unplayed_only and game.state != "pre":
            continue
        prob = fetch_game_predictor(game)
        if prob is not None:
            results.append(prob)
    return results


def fetch_predictor_probabilities() -> list[PredictorWinProbability]:
    """Return ESPN predictor win probabilities from today through August 9."""
    return fetch_predictor_probabilities_between()


def fetch_predictor_probabilities_between(
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    unplayed_only: bool = True,
) -> list[PredictorWinProbability]:
    """Return ESPN predictor win probabilities for all games in a date range.

    Defaults to today through August 9 of the current year.
    When unplayed_only is True, only scheduled (not started) games are included.
    """
    if start_date is None:
        start_date = date.today()
    if end_date is None:
        end_date = through_august_9(year=start_date.year)

    results: list[PredictorWinProbability] = []
    for game in fetch_games_between(start_date=start_date, end_date=end_date):
        if game.game_date < start_date or game.game_date > end_date:
            continue
        if unplayed_only and game.state != "pre":
            continue
        prob = fetch_game_predictor(game)
        if prob is not None:
            results.append(prob)
    return results


def predictor_table(probs: list[PredictorWinProbability]) -> str:
    """Format predictor win probabilities as a readable text table."""
    if not probs:
        return "No predictor win probability data available."

    lines = [
        f"{'Date':<10} {'Matchup':<28} {'Status':<12} {'Home%':>6} {'Away%':>6}",
        "-" * 68,
    ]
    for prob in probs:
        matchup = f"{prob.away_team} @ {prob.home_team}"[:28]
        lines.append(
            f"{prob.game_date.isoformat():<10} {matchup:<28} {prob.status:<12} "
            f"{prob.home_win_pct:>5.1%} {prob.away_win_pct:>5.1%}"
        )
    return "\n".join(lines)


def save_predictor_probabilities_csv(
    probs: list[PredictorWinProbability],
    path: str,
) -> None:
    """Write predictor probabilities to a CSV file."""
    fieldnames = [
        "game_id",
        "game_date",
        "away_team",
        "home_team",
        "away_win_pct",
        "home_win_pct",
        "status",
        "as_of",
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for prob in probs:
            writer.writerow(
                {
                    "game_id": prob.game_id,
                    "game_date": prob.game_date.isoformat(),
                    "away_team": prob.away_team,
                    "home_team": prob.home_team,
                    "away_win_pct": prob.away_win_pct,
                    "home_win_pct": prob.home_win_pct,
                    "status": prob.status,
                    "as_of": prob.as_of.isoformat() if prob.as_of else "",
                }
            )


def save_predictor_probabilities_json(
    probs: list[PredictorWinProbability],
    path: str,
) -> None:
    """Write predictor probabilities to a JSON file."""
    payload = []
    for prob in probs:
        row = asdict(prob)
        row["game_date"] = prob.game_date.isoformat()
        row["as_of"] = prob.as_of.isoformat() if prob.as_of else None
        payload.append(row)

    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def _parse_cli_date(value: str) -> date:
    return date.fromisoformat(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch ESPN MLB data.")
    parser.add_argument(
        "--rpi",
        action="store_true",
        help="Fetch RPI standings (includes SOS and expected W-L) instead of predictor probs",
    )
    parser.add_argument(
        "--through",
        type=_parse_cli_date,
        default=None,
        help="End date inclusive (default: August 9 of the current year)",
    )
    parser.add_argument(
        "--from",
        dest="start_date",
        type=_parse_cli_date,
        default=None,
        help="Start date inclusive (default: today)",
    )
    parser.add_argument(
        "--output",
        help="Optional CSV output path",
    )
    args = parser.parse_args()

    if args.rpi:
        standings = fetch_rpi_standings()
        print(f"Fetched RPI standings for {len(standings)} teams.")
        print()
        print(rpi_table(standings))
        if args.output:
            save_rpi_standings_csv(standings, args.output)
            print()
            print(f"Saved CSV to {args.output}")
        return

    start_date = args.start_date or date.today()
    end_date = args.through or through_august_9(year=start_date.year)
    probs = fetch_predictor_probabilities_between(
        start_date=start_date,
        end_date=end_date,
    )

    print(
        f"Fetched {len(probs)} predictor probabilities "
        f"from {start_date.isoformat()} through {end_date.isoformat()}."
    )
    print()
    print(predictor_table(probs[:20]))
    if len(probs) > 20:
        print()
        print(f"... and {len(probs) - 20} more games")

    if args.output:
        save_predictor_probabilities_csv(probs, args.output)
        print()
        print(f"Saved CSV to {args.output}")

# ========================================================================
# Team features
# ========================================================================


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

# ========================================================================
# Game probabilities
# ========================================================================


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

# ========================================================================
# Combined probabilities
# ========================================================================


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

# ========================================================================
# Monte Carlo simulation
# ========================================================================


BUCKET_VALUES = (0, 25, 50, 75, 100)
DEFAULT_SIMULATIONS = 50_000
DEFAULT_ONE_WEEK_OUTER = 1_000
DEFAULT_ONE_WEEK_INNER = 500
BOUNDARY_TV_LEVELS = (0, 25, 50, 75, 100)
BOUNDARY_PROXIMITY = 15.0
TOP_TWO_STRUCTURAL_SUM = 175.0
BASKET_EDGE_BUFFER = 5.0
P_BOTTOM_VALID_MIN = 0.70
P_TOP2_175_MIN = 0.70
SESSION_TZ = ZoneInfo("America/New_York")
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


def _copy_team_state(teams: dict[str, TeamSnapshot]) -> dict[str, TeamSnapshot]:
    return {
        name: TeamSnapshot(
            name=team.name,
            division=team.division,
            league=team.league,
            wins=team.wins,
            losses=team.losses,
        )
        for name, team in teams.items()
    }


def _apply_games(
    state: dict[str, TeamSnapshot],
    games: list[RemainingGame],
    rng: np.random.Generator,
) -> dict[str, TeamSnapshot]:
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
    return state


def _simulate_payouts_from_state(
    state: dict[str, TeamSnapshot],
    games: list[RemainingGame],
    rng: np.random.Generator,
) -> dict[str, float]:
    working = _copy_team_state(state)
    _apply_games(working, games, rng)
    return assign_settlement_payouts(working)


def _simulate_once(
    teams: dict[str, TeamSnapshot],
    games: list[RemainingGame],
    rng: np.random.Generator,
) -> dict[str, float]:
    return _simulate_payouts_from_state(teams, games, rng)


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
    """Run Monte Carlo simulation for ESPN, model, and combined probabilities."""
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
    """Write one combined CSV plus per-source CSVs."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_settlement_results_csv(flatten_settlement_results(results_by_source), combined_path)
    for source in PROB_SOURCES:
        save_settlement_results_csv(
            results_by_source[source],
            str(out / f"settlement_results_{source}.csv"),
        )



# ========================================================================
# One-week TV forecast & spreads/baskets
# ========================================================================

def next_session_datetime(*, now: datetime | None = None) -> datetime:
    if now is None:
        now = datetime.now(SESSION_TZ)
    elif now.tzinfo is None:
        now = now.replace(tzinfo=SESSION_TZ)
    else:
        now = now.astimezone(SESSION_TZ)
    days_since_monday = now.weekday()
    this_monday = now.date() - timedelta(days=days_since_monday)
    candidate = datetime.combine(this_monday, time(16, 0), tzinfo=SESSION_TZ)
    if now < candidate:
        return candidate
    return candidate + timedelta(days=7)


def _split_week_and_remaining_games(
    combined_probs: list[CombinedWinProbability],
    team_names: set[str],
    *,
    start_date: date,
    session_date: date,
) -> tuple[list[RemainingGame], list[RemainingGame]]:
    espn_games = {
        g.game_id: g for g in _games_from_combined(combined_probs, team_names, source="espn")
    }
    combined_games = {
        g.game_id: g for g in _games_from_combined(combined_probs, team_names, source="combined")
    }
    week_games: list[RemainingGame] = []
    remaining_games: list[RemainingGame] = []
    for game_id, espn_game in espn_games.items():
        if start_date <= espn_game.game_date <= session_date:
            week_games.append(espn_game)
        elif espn_game.game_date > session_date:
            combined = combined_games.get(game_id)
            if combined is not None:
                remaining_games.append(combined)
    week_games.sort(key=lambda g: (g.game_date, g.game_id))
    remaining_games.sort(key=lambda g: (g.game_date, g.game_id))
    return week_games, remaining_games


@dataclass(frozen=True)
class OneWeekTVResult:
    team: str
    league: str
    division: str
    tv_today: float
    tv_next_week: float
    delta_tv: float
    suggested_edge: float
    week_games: int
    expected_week_wins: float
    avg_opponent_strength: float
    nearest_boundary: str
    p_cross_boundary: float
    main_risk: str
    action: str


def _nearest_boundary_label(tv: float) -> str:
    nearest = min(BOUNDARY_TV_LEVELS, key=lambda level: abs(level - tv))
    labels = {0: "last place (0)", 25: ".500 line (25)", 50: "wild card (50)",
              75: "division lead (75)", 100: "division winner (100)"}
    return labels[nearest]


def _is_near_boundary(tv: float) -> bool:
    return any(abs(tv - level) <= BOUNDARY_PROXIMITY for level in BOUNDARY_TV_LEVELS)


def _discrete_bucket(payout: float) -> int:
    return min(BOUNDARY_TV_LEVELS, key=lambda bucket: abs(bucket - payout))


def run_one_week_tv_forecast(
    *,
    teams: dict[str, TeamSnapshot],
    combined_probs: list[CombinedWinProbability],
    combined_settlement: list[SettlementResult],
    start_date: date,
    outer_simulations: int = DEFAULT_ONE_WEEK_OUTER,
    inner_simulations: int = DEFAULT_ONE_WEEK_INNER,
    seed: int | None = 42,
) -> tuple[list[OneWeekTVResult], datetime]:
    session_dt = next_session_datetime()
    session_date = session_dt.date()
    week_games, remaining_games = _split_week_and_remaining_games(
        combined_probs, set(teams), start_date=start_date, session_date=session_date,
    )
    tv_today = {r.team: r.tv for r in combined_settlement}
    edge = {r.team: r.suggested_edge for r in combined_settlement}
    game_counts: dict[str, int] = defaultdict(int)
    expected_wins: dict[str, float] = defaultdict(float)
    opp_strength: dict[str, list[float]] = defaultdict(list)
    for game in week_games:
        game_counts[game.away_team] += 1
        game_counts[game.home_team] += 1
        expected_wins[game.away_team] += game.away_win_prob
        expected_wins[game.home_team] += game.home_win_prob
        opp_strength[game.away_team].append(game.home_win_prob)
        opp_strength[game.home_team].append(game.away_win_prob)
    avg_opp = {t: float(np.mean(v)) if v else 0.0 for t, v in opp_strength.items()}

    rng = np.random.default_rng(seed)
    tv_next_accum = {name: 0.0 for name in teams}
    cross_counts = {name: 0 for name in teams}
    bucket_today = {
        n: _discrete_bucket(p) for n, p in assign_settlement_payouts(teams).items()
    }
    for _ in range(outer_simulations):
        state = _copy_team_state(teams)
        _apply_games(state, week_games, rng)
        for name, payout in assign_settlement_payouts(state).items():
            if _discrete_bucket(payout) != bucket_today[name]:
                cross_counts[name] += 1
        inner_totals = {name: 0.0 for name in teams}
        for _ in range(inner_simulations):
            payouts = _simulate_payouts_from_state(state, remaining_games, rng)
            for name, payout in payouts.items():
                inner_totals[name] += payout
        for name in teams:
            tv_next_accum[name] += inner_totals[name] / inner_simulations

    results: list[OneWeekTVResult] = []
    for name in sorted(teams):
        team = teams[name]
        tv_n = tv_next_accum[name] / outer_simulations
        dtv = tv_n - tv_today[name]
        wg = game_counts.get(name, 0)
        xw = expected_wins.get(name, 0.0)
        os_ = avg_opp.get(name, 0.0)
        e = edge[name]
        half = e / 2
        if abs(dtv) <= half:
            act = "Neutral"
        elif dtv > half:
            act = "Raise bid / buy bias"
        else:
            act = "Lower ask / sell bias"
        sched = "tough" if os_ >= 0.55 else "easy" if os_ <= 0.45 else "mixed"
        risk = f"Near {_nearest_boundary_label(tv_today[name])}; {sched} week ({xw:.1f} xW/{wg}G)"
        results.append(OneWeekTVResult(
            team=name, league=team.league, division=team.division,
            tv_today=tv_today[name], tv_next_week=tv_n, delta_tv=dtv,
            suggested_edge=e, week_games=wg, expected_week_wins=xw,
            avg_opponent_strength=os_, nearest_boundary=_nearest_boundary_label(tv_today[name]),
            p_cross_boundary=cross_counts[name] / outer_simulations,
            main_risk=risk, action=act,
        ))
    return results, session_dt


def one_week_tv_table(
    results: list[OneWeekTVResult], *, session_dt: datetime, start_date: date,
    outer: int, inner: int, boundary_only: bool = False,
) -> str:
    rows = [r for r in results if _is_near_boundary(r.tv_today)] if boundary_only else results
    rows = sorted(rows, key=lambda r: abs(r.delta_tv), reverse=True)
    title = "One-week TV (ESPN week + combined remainder)"
    if boundary_only:
        title += " — near boundaries"
    lines = [
        title,
        f"Window: {start_date} → {session_dt.date()} (session {session_dt.strftime('%A %I:%M %p %Z')})",
        f"Outer: {outer:,}  Inner: {inner:,}",
        f"{'Team':<14} {'TV':>5} {'E[TV]':>6} {'dTV':>6} {'Edge':>5} {'WkG':>4} {'xW':>4} {'P(x)':>5} {'Action':<22} Risk",
        "-" * 110,
    ]
    for r in rows:
        lines.append(
            f"{r.team:<14} {r.tv_today:>5.1f} {r.tv_next_week:>6.1f} {r.delta_tv:>+6.1f} "
            f"{r.suggested_edge:>5.1f} {r.week_games:>4d} {r.expected_week_wins:>4.1f} "
            f"{r.p_cross_boundary:>4.0%} {r.action:<22} {r.main_risk}"
        )
    return "\n".join(lines)


def save_one_week_tv_csv(results: list[OneWeekTVResult], path: str) -> None:
    fields = ["team", "league", "division", "tv_today", "tv_next_week", "delta_tv",
              "suggested_edge", "week_games", "expected_week_wins", "avg_opponent_strength",
              "nearest_boundary", "p_cross_boundary", "main_risk", "action"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow({k: getattr(r, k) for k in fields})


def load_one_week_tv_csv(path: str) -> list[OneWeekTVResult]:
    results: list[OneWeekTVResult] = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            results.append(OneWeekTVResult(
                team=row["team"], league=row["league"], division=row["division"],
                tv_today=float(row["tv_today"]), tv_next_week=float(row["tv_next_week"]),
                delta_tv=float(row["delta_tv"]), suggested_edge=float(row["suggested_edge"]),
                week_games=int(row["week_games"]),
                expected_week_wins=float(row["expected_week_wins"]),
                avg_opponent_strength=float(row["avg_opponent_strength"]),
                nearest_boundary=row["nearest_boundary"],
                p_cross_boundary=float(row["p_cross_boundary"]),
                main_risk=row["main_risk"], action=row["action"],
            ))
    return results


# ---- Spreads / baskets ----

def _teams_by_division(teams: dict[str, TeamSnapshot]) -> dict[str, list[str]]:
    d: dict[str, list[str]] = defaultdict(list)
    for t in teams.values():
        d[t.division].append(t.name)
    return {k: sorted(v) for k, v in d.items()}


def collect_combined_simulation_paths(
    teams: dict[str, TeamSnapshot],
    combined_probs: list[CombinedWinProbability],
    simulations: int,
    seed: int,
) -> list[tuple[dict[str, TeamSnapshot], dict[str, float]]]:
    games = _games_from_combined(combined_probs, set(teams), source="combined")
    rng = np.random.default_rng(seed)
    paths = []
    for _ in range(simulations):
        state = _copy_team_state(teams)
        _apply_games(state, games, rng)
        paths.append((state, assign_settlement_payouts(state)))
    return paths


def _is_playoff_payout(p: float) -> bool:
    return p >= 74.99 or np.isclose(p, 66.66666666666667, atol=0.01)


def _is_exact_bottom_two_pair(state: dict[str, TeamSnapshot], a: str, b: str) -> bool:
    div_teams = [t for t in state.values() if t.division == state[a].division]
    ta, tb = state[a], state[b]
    for t in div_teams:
        if t.name in (a, b):
            continue
        if _sort_key(t) > _sort_key(ta) or _sort_key(t) > _sort_key(tb):
            continue
        if _same_record(t, ta) or _same_record(t, tb):
            return False
        return False
    return True


def _is_exact_top_two_pair(state: dict[str, TeamSnapshot], a: str, b: str) -> bool:
    div_teams = [t for t in state.values() if t.division == state[a].division]
    ta, tb = state[a], state[b]
    for t in div_teams:
        if t.name in (a, b):
            continue
        if _sort_key(t) < _sort_key(ta) and _sort_key(t) < _sort_key(tb):
            continue
        if _same_record(t, ta) or _same_record(t, tb):
            return False
        return False
    return True


def _bottom_payout_ok(pa: float, pb: float) -> tuple[bool, bool, bool]:
    if _is_playoff_payout(pa) or _is_playoff_payout(pb):
        return False, False, False
    total = pa + pb
    if np.isclose(total, 25.0, atol=0.01):
        low, mid = (0.0, 12.5), (25.0,)
        has_low = any(np.isclose(p, x, atol=0.01) for p in (pa, pb) for x in low)
        has_mid = any(np.isclose(p, x, atol=0.01) for p in (pa, pb) for x in mid)
        tied = np.isclose(pa, 12.5, atol=0.01) and np.isclose(pb, 12.5, atol=0.01)
        return ((has_low and has_mid) or tied), True, False
    if np.isclose(total, 50.0, atol=0.01):
        ok = any(np.isclose(p, 0.0, atol=0.01) for p in (pa, pb)) and any(
            np.isclose(p, 50.0, atol=0.01) for p in (pa, pb))
        return ok, False, ok
    return False, False, False


def _top_payout_ok(pa: float, pb: float) -> bool:
    if not np.isclose(pa + pb, TOP_TWO_STRUCTURAL_SUM, atol=0.01):
        return False
    o = sorted((pa, pb), reverse=True)
    return (np.isclose(o[0], 100, atol=0.01) and np.isclose(o[1], 75, atol=0.01)) or (
        np.isclose(o[0], 87.5, atol=0.01) and np.isclose(o[1], 87.5, atol=0.01))


@dataclass(frozen=True)
class BasketPairStats:
    team_a: str
    team_b: str
    basket_tv: float
    basket_sd: float
    p_valid: float
    p_sum_25: float
    p_sum_50: float
    p_sum_175: float


@dataclass(frozen=True)
class BottomTwoBasketResult:
    division: str
    team_a: str
    team_b: str
    tv_a: float
    tv_b: float
    market_sum_proxy: float
    basket_tv: float
    basket_sd: float
    p_valid_bottom_two: float
    p_sum_25: float
    p_sum_50: float
    action: str


@dataclass(frozen=True)
class TopTwoBasketResult:
    division: str
    team_a: str
    team_b: str
    tv_a: float
    tv_b: float
    market_sum_proxy: float
    basket_tv: float
    basket_sd: float
    p_sum_175: float
    action: str


@dataclass(frozen=True)
class MiddleSpreadResult:
    division: str
    long_team: str
    short_team: str
    spread_ev_today: float
    spread_sd_today: float
    long_sd: float
    short_sd: float
    spread_ev_next_week: float
    delta_spread_ev: float
    one_week_divergence: float
    correlation: float
    action: str


@dataclass(frozen=True)
class SpreadsForecastOutput:
    bottom_two: list[BottomTwoBasketResult]
    top_two: list[TopTwoBasketResult]
    middle_spreads: list[MiddleSpreadResult]
    simulations: int


def _analyze_bottom(paths, a, b) -> BasketPairStats:
    totals, valid, s25, s50 = [], 0, 0, 0
    for state, pay in paths:
        totals.append(pay[a] + pay[b])
        if not _is_exact_bottom_two_pair(state, a, b):
            continue
        ok, is25, is50 = _bottom_payout_ok(pay[a], pay[b])
        if not ok:
            continue
        valid += 1
        s25 += int(is25)
        s50 += int(is50)
    n = len(paths)
    arr = np.array(totals, dtype=float)
    return BasketPairStats(a, b, float(arr.mean()), float(arr.std()), valid / n, s25 / n, s50 / n, 0.0)


def _analyze_top(paths, a, b) -> BasketPairStats:
    totals, v175 = [], 0
    for state, pay in paths:
        totals.append(pay[a] + pay[b])
        if _is_exact_top_two_pair(state, a, b) and _top_payout_ok(pay[a], pay[b]):
            v175 += 1
    n = len(paths)
    arr = np.array(totals, dtype=float)
    return BasketPairStats(a, b, float(arr.mean()), float(arr.std()), 0.0, 0.0, 0.0, v175 / n)


def _settlement_results_from_paths(
    paths: list[tuple[dict[str, TeamSnapshot], dict[str, float]]],
    teams: dict[str, TeamSnapshot],
    *,
    prob_source: ProbSource = "combined",
) -> list[SettlementResult]:
    """Derive per-team settlement stats from stored simulation paths."""
    if not paths:
        return []
    samples_by_team = {
        name: np.array([payouts[name] for _, payouts in paths], dtype=float)
        for name in teams
    }
    results: list[SettlementResult] = []
    for team_name in sorted(teams):
        samples = samples_by_team[team_name]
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


def _basket_action(market: float, basket_tv: float, p_ok: float, thresh: float) -> str:
    if p_ok < thresh:
        return "Not structural — relationship unreliable"
    edge = market - basket_tv
    if abs(edge) <= BASKET_EDGE_BUFFER:
        return f"Near fair vs E[sum]={basket_tv:.1f}"
    return f"Market {market:.0f} vs E[sum] {basket_tv:.1f} — {'sell' if edge > 0 else 'buy'} basket"


def run_spreads_forecast(
    *,
    teams: dict[str, TeamSnapshot],
    combined_probs: list[CombinedWinProbability],
    one_week_results: list[OneWeekTVResult],
    simulations: int = DEFAULT_SIMULATIONS,
    seed: int = 42,
) -> tuple[SpreadsForecastOutput, list[SettlementResult]]:
    """Run spreads/baskets from one path simulation plus one-week TV for middle spreads."""
    one_week = {r.team: r for r in one_week_results}
    print(f"Running combined path simulation ({simulations:,} sims)...")
    paths = collect_combined_simulation_paths(teams, combined_probs, simulations, seed + 200)
    combined_settlement = _settlement_results_from_paths(paths, teams)
    settlement = {r.team: r for r in combined_settlement}
    samples = {n: np.array([p[n] for _, p in paths], dtype=float) for n in teams}

    bottom_two: list[BottomTwoBasketResult] = []
    for div_teams in _teams_by_division(teams).values():
        if len(div_teams) < 2:
            continue
        best, best_score = None, -1.0
        for a, b in combinations(div_teams, 2):
            st = _analyze_bottom(paths, a, b)
            if st.p_valid < P_BOTTOM_VALID_MIN:
                continue
            score = st.p_valid - 0.01 * st.basket_sd
            if score > best_score:
                best_score, best = score, st
        if best:
            m = settlement[best.team_a].tv + settlement[best.team_b].tv
            bottom_two.append(BottomTwoBasketResult(
                teams[best.team_a].division, best.team_a, best.team_b,
                settlement[best.team_a].tv, settlement[best.team_b].tv, m,
                best.basket_tv, best.basket_sd, best.p_valid, best.p_sum_25, best.p_sum_50,
                _basket_action(m, best.basket_tv, best.p_valid, P_BOTTOM_VALID_MIN),
            ))

    top_two: list[TopTwoBasketResult] = []
    for div_teams in _teams_by_division(teams).values():
        if len(div_teams) < 2:
            continue
        best, best_score = None, -1.0
        for a, b in combinations(div_teams, 2):
            st = _analyze_top(paths, a, b)
            if st.p_sum_175 < P_TOP2_175_MIN:
                continue
            score = st.p_sum_175 - 0.01 * st.basket_sd
            if score > best_score:
                best_score, best = score, st
        if best:
            m = settlement[best.team_a].tv + settlement[best.team_b].tv
            top_two.append(TopTwoBasketResult(
                teams[best.team_a].division, best.team_a, best.team_b,
                settlement[best.team_a].tv, settlement[best.team_b].tv, m,
                best.basket_tv, best.basket_sd, best.p_sum_175,
                _basket_action(m, best.basket_tv, best.p_sum_175, P_TOP2_175_MIN),
            ))

    excluded = {tuple(sorted((r.team_a, r.team_b))) for r in bottom_two}
    middle: list[MiddleSpreadResult] = []
    cands: list[tuple[str, str, float]] = []
    for div_teams in _teams_by_division(teams).values():
        near = [n for n in div_teams if _is_near_boundary(settlement[n].tv)]
        for a, b in combinations(near, 2):
            if tuple(sorted((a, b))) in excluded:
                continue
            if a not in one_week or b not in one_week:
                continue
            corr = float(np.corrcoef(samples[a], samples[b])[0, 1])
            if corr > -0.15:
                continue
            div = abs(one_week[a].delta_tv - one_week[b].delta_tv) * (0.5 - corr)
            if div <= 0:
                continue
            long_t, short_t = (a, b) if one_week[a].delta_tv >= one_week[b].delta_tv else (b, a)
            cands.append((long_t, short_t, div))
    cands.sort(key=lambda x: x[2], reverse=True)
    for long_t, short_t, _ in cands[:6]:
        spread = samples[long_t] - samples[short_t]
        ev = float(spread.mean())
        sd = float(spread.std())
        lsd, ssd = float(samples[long_t].std()), float(samples[short_t].std())
        delta_x = one_week[long_t].delta_tv - one_week[short_t].delta_tv
        ev_n = ev + delta_x
        corr = float(np.corrcoef(samples[long_t], samples[short_t])[0, 1])
        prot = "limited" if sd >= min(lsd, ssd) * 0.95 else "spread lowers SD"
        act = f"One-week spread {'widening' if delta_x > 2 else 'narrowing' if delta_x < -2 else 'flat'} ({delta_x:+.1f}); {prot}"
        middle.append(MiddleSpreadResult(
            teams[long_t].division, long_t, short_t, ev, sd, lsd, ssd, ev_n, delta_x, delta_x, corr, act,
        ))

    return SpreadsForecastOutput(bottom_two, top_two, middle, simulations), combined_settlement


def spreads_forecast_table(output: SpreadsForecastOutput) -> str:
    lines = [
        f"Spreads & baskets (combined, {output.simulations:,} season sims)",
        "",
        "Bottom-two (bottom 2 in division → sum 25 or 50)",
        f"{'Division':<26} {'Pair':<24} {'TVs':>9} {'E[Sum]':>7} {'SD':>5} {'P(val)':>6} {'P25':>5} {'P50':>5} Action",
    ]
    for r in output.bottom_two:
        lines.append(
            f"{r.division:<26} {r.team_a}+{r.team_b:<16} "
            f"{r.tv_a:.0f}+{r.tv_b:.0f}={r.market_sum_proxy:.0f} "
            f"{r.basket_tv:>7.1f} {r.basket_sd:>5.1f} {r.p_valid_bottom_two:>5.0%} "
            f"{r.p_sum_25:>4.0%} {r.p_sum_50:>4.0%} {r.action}"
        )
    if not output.bottom_two:
        lines.append("(none)")
    lines += ["", "Top-two (division winner 100 + wild card 75 = 175)",
              f"{'Division':<26} {'Pair':<24} {'TVs':>9} {'E[Sum]':>7} {'SD':>5} {'P175':>6} Action"]
    for r in output.top_two:
        lines.append(
            f"{r.division:<26} {r.team_a}+{r.team_b:<16} "
            f"{r.tv_a:.0f}+{r.tv_b:.0f}={r.market_sum_proxy:.0f} "
            f"{r.basket_tv:>7.1f} {r.basket_sd:>5.1f} {r.p_sum_175:>5.0%} {r.action}"
        )
    if not output.top_two:
        lines.append("(none)")
    lines += ["", "Middle spreads (long/short; ΔX from one-week TV forecast)",
              f"{'Long':<12} {'Short':<12} {'E[X]':>6} {'SD':>5} {'ΔX':>6} {'E[X+]':>6} {'Corr':>6} Action"]
    for r in output.middle_spreads:
        lines.append(
            f"{r.long_team:<12} {r.short_team:<12} {r.spread_ev_today:>+6.1f} {r.spread_sd_today:>5.1f} "
            f"{r.delta_spread_ev:>+6.1f} {r.spread_ev_next_week:>+6.1f} {r.correlation:>6.2f} {r.action}"
        )
    return "\n".join(lines)


def save_spreads_forecast_csv(output: SpreadsForecastOutput, path: str) -> None:
    fields = ["spread_type", "division", "team_a", "team_b", "long_team", "short_team",
              "tv_a", "tv_b", "market_sum_proxy", "basket_tv", "basket_sd",
              "p_valid_bottom_two", "p_sum_25", "p_sum_50", "p_sum_175",
              "spread_ev_today", "spread_sd_today", "spread_ev_next_week", "delta_spread_ev",
              "one_week_divergence", "correlation", "action"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in output.bottom_two:
            w.writerow({"spread_type": "bottom_two", "division": r.division, "team_a": r.team_a,
                "team_b": r.team_b, "tv_a": r.tv_a, "tv_b": r.tv_b, "market_sum_proxy": r.market_sum_proxy,
                "basket_tv": r.basket_tv, "basket_sd": r.basket_sd, "p_valid_bottom_two": r.p_valid_bottom_two,
                "p_sum_25": r.p_sum_25, "p_sum_50": r.p_sum_50, "action": r.action})
        for r in output.top_two:
            w.writerow({"spread_type": "top_two", "division": r.division, "team_a": r.team_a,
                "team_b": r.team_b, "tv_a": r.tv_a, "tv_b": r.tv_b, "market_sum_proxy": r.market_sum_proxy,
                "basket_tv": r.basket_tv, "basket_sd": r.basket_sd, "p_sum_175": r.p_sum_175, "action": r.action})
        for r in output.middle_spreads:
            w.writerow({"spread_type": "middle", "division": r.division, "long_team": r.long_team,
                "short_team": r.short_team, "spread_ev_today": r.spread_ev_today,
                "spread_sd_today": r.spread_sd_today, "spread_ev_next_week": r.spread_ev_next_week,
                "delta_spread_ev": r.delta_spread_ev,
                "one_week_divergence": r.one_week_divergence, "correlation": r.correlation, "action": r.action})


def _load_combined_probs(output_dir: Path, combined_input: str | None) -> list[CombinedWinProbability]:
    path = Path(combined_input) if combined_input else output_dir / "combined_probs.csv"
    if not path.exists():
        raise FileNotFoundError(f"Need {path} — run settlement first or pass --probs-input")
    return load_combined_win_probabilities_csv(str(path))


def cmd_one_week(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    combined = _load_combined_probs(out, args.probs_input)
    season = args.season or date.today().year
    teams = _build_team_snapshots(season=season)
    print("Running combined settlement for TV baseline...")
    combined_settlement = run_simulation(
        season=season, simulations=args.settlement_sims, combined_probs=combined,
        seed=args.seed, prob_source="combined",
    )
    print(f"Running one-week forecast (outer={args.outer:,}, inner={args.inner:,})...")
    results, session_dt = run_one_week_tv_forecast(
        teams=teams, combined_probs=combined, combined_settlement=combined_settlement,
        start_date=date.today(), outer_simulations=args.outer,
        inner_simulations=args.inner, seed=args.seed + 100,
    )
    csv_path = out / args.output
    save_one_week_tv_csv(results, str(csv_path))
    print(f"Saved {csv_path}")
    print(one_week_tv_table(results, session_dt=session_dt, start_date=date.today(),
                            outer=args.outer, inner=args.inner,
                            boundary_only=getattr(args, "boundary_only", False)))
    _print_portfolio_if_exists(out, combined_settlement)


def _resolve_combined_settlement(
    *,
    out: Path,
    season: int,
    combined_probs: list[CombinedWinProbability],
    simulations: int,
    seed: int,
    cached: list[SettlementResult] | None = None,
    force_resim: bool = False,
) -> list[SettlementResult]:
    """Reuse in-memory or on-disk combined settlement when available."""
    if cached is not None and not force_resim:
        print(f"Reusing combined settlement from prior run ({len(cached)} teams)")
        return cached
    if not force_resim:
        csv_path = out / "settlement_results_combined.csv"
        loaded = _load_combined_settlement_from_csv(csv_path)
        if loaded:
            print(f"Loaded combined settlement from {csv_path} ({len(loaded)} teams)")
            return loaded
    print(f"Running combined settlement ({simulations:,} sims)...")
    return run_simulation(
        season=season,
        simulations=simulations,
        combined_probs=combined_probs,
        seed=seed,
        prob_source="combined",
    )


def cmd_spreads(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    combined = _load_combined_probs(out, args.probs_input)
    season = args.season or date.today().year
    teams = _build_team_snapshots(season=season)
    force_resim = getattr(args, "resim_settlement", False)
    cached_settlement: list[SettlementResult] | None = getattr(args, "combined_settlement", None)
    one_week_path = out / args.one_week_input
    if one_week_path.exists():
        print(f"Loading one-week results from {one_week_path}")
        one_week_results = load_one_week_tv_csv(str(one_week_path))
    else:
        print("No one_week_tv.csv — running one-week forecast first...")
        combined_settlement = _resolve_combined_settlement(
            out=out,
            season=season,
            combined_probs=combined,
            simulations=getattr(args, "settlement_sims", args.simulations),
            seed=args.seed,
            cached=cached_settlement,
            force_resim=force_resim,
        )
        cached_settlement = combined_settlement
        one_week_results, session_dt = run_one_week_tv_forecast(
            teams=teams, combined_probs=combined, combined_settlement=combined_settlement,
            start_date=date.today(), outer_simulations=args.one_week_outer,
            inner_simulations=args.one_week_inner, seed=args.seed + 100,
        )
        print(one_week_tv_table(
            one_week_results, session_dt=session_dt, start_date=date.today(),
            outer=args.one_week_outer, inner=args.one_week_inner,
            boundary_only=getattr(args, "boundary_only", False),
        ))
        print()
    if not one_week_path.exists():
        save_one_week_tv_csv(one_week_results, str(one_week_path))
        print(f"Saved {one_week_path}")
    output, combined_settlement = run_spreads_forecast(
        teams=teams, combined_probs=combined,
        one_week_results=one_week_results,
        simulations=args.simulations, seed=args.seed,
    )
    csv_path = out / args.output
    save_spreads_forecast_csv(output, str(csv_path))
    print(f"Saved {csv_path}")
    print(spreads_forecast_table(output))
    _print_portfolio_if_exists(out, combined_settlement)

POSITIONS_FILENAME = "positions.csv"
TRADES_LOG_FILENAME = "trades_log.csv"


@dataclass
class Position:
    team: str
    net_position: float
    avg_price: float
    week_updated: str


def _valid_team_names(*, season: int | None = None) -> set[str]:
    if season is None:
        season = date.today().year
    return {snap.name for snap in _build_team_snapshots(season=season).values()}


def _resolve_team_name(name: str, valid: set[str]) -> str | None:
    cleaned = name.strip()
    if not cleaned:
        return None
    if cleaned in valid:
        return cleaned
    lower = cleaned.lower()
    exact_ci = [team for team in valid if team.lower() == lower]
    if len(exact_ci) == 1:
        return exact_ci[0]
    prefix = [team for team in valid if team.lower().startswith(lower)]
    if len(prefix) == 1:
        return prefix[0]
    contains = [team for team in valid if lower in team.lower()]
    if len(contains) == 1:
        return contains[0]
    return None


def _apply_trade(pos: float, avg: float, qty: float, price: float) -> tuple[float, float]:
    """Update net position and average entry price after a trade."""
    if qty == 0:
        return pos, avg

    new_pos = pos + qty
    if pos == 0:
        return (new_pos, price if new_pos != 0 else 0.0)

    same_direction = (pos > 0 and qty > 0) or (pos < 0 and qty < 0)
    if same_direction:
        new_avg = (abs(pos) * avg + abs(qty) * price) / abs(new_pos)
        return new_pos, new_avg

    if new_pos == 0:
        return 0.0, 0.0
    if (pos > 0 > new_pos) or (pos < 0 < new_pos):
        return new_pos, price
    return new_pos, avg


def load_positions(path: Path) -> dict[str, Position]:
    if not path.exists():
        return {}
    positions: dict[str, Position] = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            team = row["team"]
            positions[team] = Position(
                team=team,
                net_position=float(row["net_position"]),
                avg_price=float(row["avg_price"]),
                week_updated=row.get("week_updated", ""),
            )
    return positions


def save_positions(path: Path, positions: dict[str, Position]) -> None:
    rows = sorted(positions.values(), key=lambda p: p.team)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["team", "net_position", "avg_price", "week_updated"],
        )
        writer.writeheader()
        for row in rows:
            if abs(row.net_position) < 1e-9:
                continue
            writer.writerow(
                {
                    "team": row.team,
                    "net_position": row.net_position,
                    "avg_price": row.avg_price,
                    "week_updated": row.week_updated,
                }
            )


def append_trade_log(
    path: Path,
    *,
    week_date: str,
    team: str,
    quantity: float,
    price: float,
    net_position_after: float,
    avg_price_after: float,
) -> None:
    write_header = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "week_date",
                "recorded_at",
                "team",
                "quantity",
                "price",
                "net_position_after",
                "avg_price_after",
            ],
        )
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "week_date": week_date,
                "recorded_at": datetime.now(SESSION_TZ).isoformat(),
                "team": team,
                "quantity": quantity,
                "price": price,
                "net_position_after": net_position_after,
                "avg_price_after": avg_price_after,
            }
        )


def portfolio_table(positions: dict[str, Position]) -> str:
    open_positions = [p for p in positions.values() if abs(p.net_position) >= 1e-9]
    if not open_positions:
        return "Portfolio: (no open positions)"

    lines = [
        "Portfolio (cumulative positions)",
        f"{'Team':<14} {'Net':>6} {'AvgPx':>7} {'Week':>12}",
        "-" * 44,
    ]
    for row in sorted(open_positions, key=lambda p: p.team):
        lines.append(
            f"{row.team:<14} {row.net_position:>+6.0f} {row.avg_price:>7.2f} {row.week_updated:>12}"
        )
    return "\n".join(lines)


def portfolio_vs_model_table(
    positions: dict[str, Position],
    settlement: list[SettlementResult],
) -> str:
    tv_by_team = {row.team: row.tv for row in settlement}
    open_positions = [p for p in positions.values() if abs(p.net_position) >= 1e-9]
    if not open_positions:
        return ""

    lines = [
        "",
        "Portfolio vs combined model TV",
        f"{'Team':<14} {'Net':>6} {'AvgPx':>7} {'TV':>6} {'MtmPnL':>8}",
        "-" * 46,
    ]
    total_pnl = 0.0
    for row in sorted(open_positions, key=lambda p: p.team):
        tv = tv_by_team.get(row.team)
        if tv is None:
            continue
        mtm = row.net_position * (tv - row.avg_price)
        total_pnl += mtm
        lines.append(
            f"{row.team:<14} {row.net_position:>+6.0f} {row.avg_price:>7.2f} "
            f"{tv:>6.1f} {mtm:>+8.1f}"
        )
    lines.append(f"{'TOTAL':<14} {'':>6} {'':>7} {'':>6} {total_pnl:>+8.1f}")
    return "\n".join(lines)


def _print_portfolio_if_exists(output_dir: Path, settlement: list[SettlementResult] | None = None) -> None:
    positions_path = output_dir / POSITIONS_FILENAME
    if not positions_path.exists():
        return
    positions = load_positions(positions_path)
    if not positions:
        return
    print()
    print(portfolio_table(positions))
    if settlement is not None:
        print(portfolio_vs_model_table(positions, settlement))


def _load_combined_settlement_from_csv(path: Path) -> list[SettlementResult]:
    if not path.exists():
        return []
    return [
        SettlementResult(
            prob_source=row["prob_source"],
            team=row["team"],
            league=row["league"],
            division=row["division"],
            tv=float(row["tv"]),
            payout_sd=float(row["payout_sd"]),
            risk_tier=row["risk_tier"],
            suggested_edge=float(row["suggested_edge"]),
            raw_bid=float(row["raw_bid"]),
            raw_ask=float(row["raw_ask"]),
            bid=int(row["bid"]),
            ask=int(row["ask"]),
            p0=float(row["p0"]),
            p25=float(row["p25"]),
            p50=float(row["p50"]),
            p75=float(row["p75"]),
            p100=float(row["p100"]),
        )
        for row in csv.DictReader(open(path, encoding="utf-8"))
        if row["prob_source"] == "combined"
    ]


def cmd_positions(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    positions = load_positions(out / POSITIONS_FILENAME)
    print(portfolio_table(positions))
    if args.with_tv:
        combined = _load_combined_settlement_from_csv(out / "settlement_results_combined.csv")
        if combined:
            print(portfolio_vs_model_table(positions, combined))


def cmd_trades(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    positions_path = out / POSITIONS_FILENAME
    log_path = out / TRADES_LOG_FILENAME
    season = args.season or date.today().year
    valid_teams = _valid_team_names(season=season)
    positions = load_positions(positions_path)

    week_date = args.week or next_session_datetime().date().isoformat()
    print(f"Weekly trades — session week ending {week_date}")
    print("Enter trades one at a time. Blank team name when finished.")
    if positions:
        print()
        print(portfolio_table(positions))
        print()

    while True:
        try:
            raw_team = input("Team name (blank to finish): ").strip()
        except EOFError:
            print()
            break
        if not raw_team:
            break

        team = _resolve_team_name(raw_team, valid_teams)
        if team is None:
            print(f"  Unknown team '{raw_team}'. Examples: Cubs, Yankees, Dodgers")
            continue

        try:
            raw_qty = input("Quantity (+ buy / - sell, e.g. +2 or -1): ").strip()
            qty = float(raw_qty)
            if abs(qty - round(qty)) < 1e-9:
                qty = float(int(round(qty)))
        except ValueError:
            print("  Invalid quantity.")
            continue

        try:
            price = float(input("Price: ").strip())
        except ValueError:
            print("  Invalid price.")
            continue

        current = positions.get(team, Position(team=team, net_position=0.0, avg_price=0.0, week_updated=""))
        new_pos, new_avg = _apply_trade(current.net_position, current.avg_price, qty, price)

        if abs(new_pos) < 1e-9:
            positions.pop(team, None)
        else:
            positions[team] = Position(
                team=team,
                net_position=new_pos,
                avg_price=new_avg,
                week_updated=week_date,
            )

        append_trade_log(
            log_path,
            week_date=week_date,
            team=team,
            quantity=qty,
            price=price,
            net_position_after=new_pos,
            avg_price_after=new_avg,
        )

        if abs(new_pos) < 1e-9:
            print(f"  {team}: closed position (trade {qty:+.0f} @ {price:.2f})")
        else:
            print(
                f"  {team}: trade {qty:+.0f} @ {price:.2f} → "
                f"net {new_pos:+.0f} @ avg {new_avg:.2f}"
            )
        print()

    save_positions(positions_path, positions)
    print(f"Saved positions to {positions_path}")
    print(f"Appended trades to {log_path}")
    print()
    print(portfolio_table(positions))

    settlement_path = out / "settlement_results_combined.csv"
    combined = _load_combined_settlement_from_csv(settlement_path)
    if combined:
        print(portfolio_vs_model_table(positions, combined))


# ============================================================================
# CLI
# ============================================================================

def run_pipeline(
    *,
    season: int | None = None,
    simulations: int = DEFAULT_SIMULATIONS,
    output_dir: str = ".",
    seed: int = 42,
    skip_fetch: bool = False,
    combined_input: str | None = None,
) -> dict[ProbSource, list[SettlementResult]]:
    """Run the full model pipeline and write intermediate CSVs."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    start_date = date.today()
    end_date = through_august_9(year=start_date.year)
    if season is None:
        season = start_date.year

    combined_path = out / "combined_probs.csv"
    settlement_path = out / "settlement_results.csv"

    if combined_input:
        combined_probs = load_combined_win_probabilities_csv(combined_input)
        print(f"Loaded {len(combined_probs)} games from {combined_input}")
    elif skip_fetch and combined_path.exists():
        combined_probs = load_combined_win_probabilities_csv(str(combined_path))
        print(f"Loaded {len(combined_probs)} games from {combined_path}")
    else:
        print("Fetching ESPN predictor probabilities...")
        espn_probs = fetch_predictor_probabilities_between(
            start_date=start_date, end_date=end_date, unplayed_only=True,
        )
        save_predictor_probabilities_csv(espn_probs, str(out / "predictor_probs.csv"))
        print(f"  Saved {len(espn_probs)} ESPN probabilities")

        print("Computing team features...")
        features = compute_team_features(season=season)
        save_team_features_csv(features, str(out / "team_features.csv"))
        print(f"  Saved features for {len(features)} teams")

        print("Computing model game probabilities...")
        model_probs = fetch_model_win_probabilities(
            start_date=start_date, end_date=end_date, season=season,
        )
        save_model_win_probabilities_csv(model_probs, str(out / "model_probs.csv"))
        print(f"  Saved {len(model_probs)} model probabilities")

        print("Blending ESPN + model probabilities...")
        combined_probs = fetch_combined_win_probabilities(
            start_date=start_date, end_date=end_date, season=season,
        )
        save_combined_win_probabilities_csv(combined_probs, str(combined_path))
        print(f"  Saved {len(combined_probs)} combined probabilities")

    print(f"Running {simulations:,} Monte Carlo simulations (ESPN, model, combined)...")
    results_by_source = run_all_simulations(
        season=season,
        simulations=simulations,
        seed=seed,
        combined_probs=combined_probs,
    )
    save_all_settlement_results(
        results_by_source,
        combined_path=str(settlement_path),
        output_dir=out,
    )
    print(f"Saved settlement results to {settlement_path}")
    print(f"  Also wrote settlement_results_espn.csv, settlement_results_model.csv, settlement_results_combined.csv")
    return results_by_source


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MLB mock trading model — standings simulation through August 9.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run full pipeline")
    run_parser.add_argument("--season", type=int, default=date.today().year)
    run_parser.add_argument("--simulations", type=int, default=DEFAULT_SIMULATIONS)
    run_parser.add_argument("--output-dir", default=".", help="Directory for CSV outputs")
    run_parser.add_argument("--seed", type=int, default=42)
    run_parser.add_argument(
        "--probs-input",
        help="Skip blend step; load existing combined_probs.csv",
    )
    run_parser.add_argument(
        "--skip-fetch",
        action="store_true",
        help="Reuse combined_probs.csv in output-dir if present",
    )

    run_all_parser = subparsers.add_parser(
        "run-all",
        help="Settlement + one-week forecast + spreads/baskets",
    )
    run_all_parser.add_argument("--season", type=int, default=date.today().year)
    run_all_parser.add_argument("--simulations", type=int, default=DEFAULT_SIMULATIONS)
    run_all_parser.add_argument("--output-dir", default=".")
    run_all_parser.add_argument("--seed", type=int, default=42)
    run_all_parser.add_argument("--probs-input", default=None)
    run_all_parser.add_argument("--skip-fetch", action="store_true")
    run_all_parser.add_argument("--outer", type=int, default=DEFAULT_ONE_WEEK_OUTER)
    run_all_parser.add_argument("--inner", type=int, default=DEFAULT_ONE_WEEK_INNER)

    one_week_parser = subparsers.add_parser(
        "one-week",
        help="One-week TV forecast (ESPN week + combined remainder)",
    )
    one_week_parser.add_argument("--output-dir", default=".")
    one_week_parser.add_argument("--output", default="one_week_tv.csv")
    one_week_parser.add_argument("--probs-input", default=None)
    one_week_parser.add_argument("--skip-fetch", action="store_true")
    one_week_parser.add_argument("--season", type=int, default=None)
    one_week_parser.add_argument("--settlement-sims", type=int, default=DEFAULT_SIMULATIONS)
    one_week_parser.add_argument("--outer", type=int, default=DEFAULT_ONE_WEEK_OUTER)
    one_week_parser.add_argument("--inner", type=int, default=DEFAULT_ONE_WEEK_INNER)
    one_week_parser.add_argument("--seed", type=int, default=42)
    one_week_parser.add_argument(
        "--boundary-only",
        action="store_true",
        help="Print only teams near a settlement boundary (25/50/75/100)",
    )

    spreads_parser = subparsers.add_parser(
        "spreads",
        help="Bottom/top baskets + middle spreads (needs combined_probs.csv)",
    )
    spreads_parser.add_argument("--output-dir", default=".")
    spreads_parser.add_argument("--output", default="spreads_forecast.csv")
    spreads_parser.add_argument("--probs-input", default=None)
    spreads_parser.add_argument("--one-week-input", default="one_week_tv.csv")
    spreads_parser.add_argument("--skip-fetch", action="store_true")
    spreads_parser.add_argument("--season", type=int, default=None)
    spreads_parser.add_argument("--simulations", type=int, default=DEFAULT_SIMULATIONS)
    spreads_parser.add_argument("--one-week-outer", type=int, default=DEFAULT_ONE_WEEK_OUTER)
    spreads_parser.add_argument("--one-week-inner", type=int, default=DEFAULT_ONE_WEEK_INNER)
    spreads_parser.add_argument("--seed", type=int, default=42)
    spreads_parser.add_argument(
        "--resim-settlement",
        action="store_true",
        help="Re-run combined settlement when generating one_week_tv.csv inline",
    )

    trades_parser = subparsers.add_parser(
        "trades",
        help="Enter weekly trades interactively (saved to positions.csv)",
    )
    trades_parser.add_argument("--output-dir", default=".", help="Directory for CSV outputs")
    trades_parser.add_argument("--season", type=int, default=None)
    trades_parser.add_argument(
        "--week",
        default=None,
        help="Session week date (ISO); defaults to next Monday 4pm ET session",
    )

    positions_parser = subparsers.add_parser(
        "positions",
        help="Show saved portfolio positions from positions.csv",
    )
    positions_parser.add_argument("--output-dir", default=".")
    positions_parser.add_argument(
        "--with-tv",
        action="store_true",
        help="Include combined model TV and mark-to-market PnL",
    )

    standings_parser = subparsers.add_parser("standings", help="Print current standings")
    standings_parser.add_argument("--season", type=int, default=date.today().year)
    standings_parser.add_argument("--league", choices=["AL", "NL", "both"], default="both")

    espn_parser = subparsers.add_parser("espn", help="Fetch ESPN predictor probabilities")
    espn_parser.add_argument("--output", default="predictor_probs.csv")
    espn_parser.add_argument("--rpi", action="store_true", help="Fetch RPI standings instead")
    espn_parser.add_argument("--through", type=date.fromisoformat, default=None)

    features_parser = subparsers.add_parser("features", help="Compute team feature z-scores")
    features_parser.add_argument("--season", type=int, default=date.today().year)
    features_parser.add_argument("--output", default="team_features.csv")

    model_parser = subparsers.add_parser("model-probs", help="Compute model win probabilities")
    model_parser.add_argument("--season", type=int, default=date.today().year)
    model_parser.add_argument("--through", type=date.fromisoformat, default=None)
    model_parser.add_argument("--output", default="model_probs.csv")

    combine_parser = subparsers.add_parser("combine", help="Blend ESPN + model probabilities")
    combine_parser.add_argument("--season", type=int, default=date.today().year)
    combine_parser.add_argument("--through", type=date.fromisoformat, default=None)
    combine_parser.add_argument("--output", default="combined_probs.csv")

    sim_parser = subparsers.add_parser("simulate", help="Monte Carlo settlement simulation")
    sim_parser.add_argument("--season", type=int, default=date.today().year)
    sim_parser.add_argument("--simulations", type=int, default=DEFAULT_SIMULATIONS)
    sim_parser.add_argument("--output", default="settlement_results.csv")
    sim_parser.add_argument("--probs-input", default=None)
    sim_parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.command == "run":
        results_by_source = run_pipeline(
            season=args.season,
            simulations=args.simulations,
            output_dir=args.output_dir,
            seed=args.seed,
            skip_fetch=args.skip_fetch,
            combined_input=args.probs_input,
        )
        print()
        print(all_settlement_tables(results_by_source))
        _print_portfolio_if_exists(Path(args.output_dir), results_by_source.get("combined"))
        return

    if args.command == "run-all":
        results_by_source = run_pipeline(
            season=args.season,
            simulations=args.simulations,
            output_dir=args.output_dir,
            seed=args.seed,
            skip_fetch=args.skip_fetch,
            combined_input=args.probs_input,
        )
        print()
        print(all_settlement_tables(results_by_source))
        args.probs_input = args.probs_input or str(Path(args.output_dir) / "combined_probs.csv")
        args.settlement_sims = args.simulations
        args.output = "one_week_tv.csv"
        cmd_one_week(args)
        print()
        args.output = "spreads_forecast.csv"
        args.one_week_input = "one_week_tv.csv"
        args.combined_settlement = results_by_source["combined"]
        cmd_spreads(args)
        return

    if args.command == "one-week":
        if args.skip_fetch and not args.probs_input:
            args.probs_input = str(Path(args.output_dir) / "combined_probs.csv")
        cmd_one_week(args)
        return

    if args.command == "spreads":
        if args.skip_fetch and not args.probs_input:
            args.probs_input = str(Path(args.output_dir) / "combined_probs.csv")
        cmd_spreads(args)
        return

    if args.command == "trades":
        cmd_trades(args)
        return

    if args.command == "positions":
        cmd_positions(args)
        return

    if args.command == "standings":
        print(standings_table(season=args.season, league=args.league))
        return

    if args.command == "espn":
        if args.rpi:
            standings = fetch_rpi_standings()
            print(rpi_table(standings))
            save_rpi_standings_csv(standings, args.output)
        else:
            start = date.today()
            end = args.through or through_august_9(year=start.year)
            probs = fetch_predictor_probabilities_between(start_date=start, end_date=end)
            print(predictor_table(probs[:20]))
            save_predictor_probabilities_csv(probs, args.output)
        print(f"Saved to {args.output}")
        return

    if args.command == "features":
        features = compute_team_features(season=args.season)
        print(team_features_table(features))
        save_team_features_csv(features, args.output)
        print(f"Saved to {args.output}")
        return

    if args.command == "model-probs":
        start = date.today()
        end = args.through or through_august_9(year=start.year)
        probs = fetch_model_win_probabilities(start_date=start, end_date=end, season=args.season)
        print(model_probability_table(probs[:25]))
        save_model_win_probabilities_csv(probs, args.output)
        print(f"Saved to {args.output}")
        return

    if args.command == "combine":
        start = date.today()
        end = args.through or through_august_9(year=start.year)
        probs = fetch_combined_win_probabilities(start_date=start, end_date=end, season=args.season)
        print(combined_probability_table(probs[:25]))
        save_combined_win_probabilities_csv(probs, args.output)
        print(f"Saved to {args.output}")
        return

    if args.command == "simulate":
        combined = None
        if args.probs_input:
            combined = load_combined_win_probabilities_csv(args.probs_input)
        results_by_source = run_all_simulations(
            season=args.season,
            simulations=args.simulations,
            seed=args.seed,
            combined_probs=combined,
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
        return


if __name__ == "__main__":
    main()
