"""Fetch ESPN MLB data: predictor win probabilities and RPI standings."""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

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


def _get_json(url: str) -> dict:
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
        return _get_json(url)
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
    payload = _get_json(f"{ESPN_SITE}/scoreboard{query}")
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
        payload = _get_json(f"{ESPN_SITE}/scoreboard?{urlencode(params)}")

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


if __name__ == "__main__":
    main()
