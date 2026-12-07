import pytest

from nflmodel import season


def game(week, day, score, *, home="SEA", away="DAL", year=2026, kind="REG"):
    return {
        "season": year, "week": week, "game_type": kind, "gameday": day,
        "home_score": score, "home_team": home, "away_team": away,
    }


@pytest.mark.parametrize("last_day", ["2026-12-06", "2026-12-07", "2026-12-08"])
def test_last_unplayed_game_keeps_its_week_on_the_board(last_day):
    # Includes SNF-only weeks and a game postponed past Monday.
    schedule = [
        game(13, "2026-12-03", 20),
        game(13, "2026-12-06", 17),
        game(13, last_day, None),
        game(14, "2026-12-10", None, home="NE", away="MIN"),
    ]
    week = season.current_week(schedule, 2026)
    assert week == 13
    assert any(row["week"] == week and row["home_team"] == "SEA"
               and row["away_team"] == "DAL" and row["home_score"] is None
               for row in schedule)


@pytest.mark.parametrize("first_monday_score", [None, 24])
def test_monday_doubleheader_waits_for_both_games(first_monday_score):
    schedule = [
        game(3, "2026-09-27", 17),
        game(3, "2026-09-28", first_monday_score),
        game(3, "2026-09-28", None),
        game(4, "2026-10-01", None),
    ]
    assert season.current_week(schedule, 2026) == 3


def test_board_advances_after_monday_final_including_a_shutout():
    schedule = [
        game(13, "2026-12-06", 17),
        game(13, "2026-12-07", None),
        game(14, "2026-12-10", None),
    ]
    assert season.current_week(schedule, 2026) == 13
    schedule[1]["home_score"] = 0
    assert season.current_week(schedule, 2026) == 14


def test_unstarted_week_is_not_skipped():
    schedule = [
        game(3, "2026-09-27", 20),
        game(4, "2026-10-01", None),
        game(4, "2026-10-04", None),
        game(5, "2026-10-08", None),
    ]
    assert season.current_week(schedule, 2026) == 4


def test_only_the_requested_regular_season_controls_the_week():
    schedule = [
        game(1, "2025-09-07", None, year=2025),
        game(1, "2026-08-09", None, kind="PRE"),
        game(13, "2026-12-07", 20),
        game(14, "2026-12-10", None),
    ]
    assert season.current_week(schedule, 2026) == 14


def test_completed_season_keeps_the_last_regular_season_week():
    schedule = [game(17, "2026-12-27", 20), game(18, "2027-01-03", 17)]
    assert season.current_week(schedule, 2026) == 18
    assert season.current_week([], 2026) == 1
