"""The override layer must bind to real metrics, stay scoped to its own game,
and leave the fitted number recoverable."""

from types import SimpleNamespace

import pytest

from nflmodel import forecast, matchup_overrides, player_props, season

KC_LAR = (2026, 13, "LA", "KC")


def test_lookup_finds_the_overridden_game():
    record = matchup_overrides.lookup(*KC_LAR)
    assert record is not None
    assert record.home == "LA" and record.away == "KC"
    assert matchup_overrides.is_overridden(*KC_LAR)


def test_other_games_are_untouched():
    assert matchup_overrides.lookup(2026, 13, "BUF", "NE") is None
    assert not matchup_overrides.is_overridden(2026, 12, "LA", "KC")
    # Right teams, wrong week, and the reversed fixture, must both miss.
    assert not matchup_overrides.is_overridden(2026, 14, "LA", "KC")
    assert not matchup_overrides.is_overridden(2026, 13, "KC", "LA")


def test_every_overridden_metric_key_is_one_the_projector_emits():
    """The failure this guards against is silent: a renamed or misspelled metric
    key would leave the override a no-op while still reporting success."""
    emitted = {
        "pass_attempts", "completions", "passing_yards", "passing_tds",
        "interceptions", "rush_attempts", "rushing_yards",
        "targets", "receptions", "receiving_yards", "carries",
    }
    record = matchup_overrides.lookup(*KC_LAR)
    for player, metrics in record.player_multipliers.items():
        unknown = set(metrics) - emitted
        assert not unknown, f"{player} carries unknown metric keys: {unknown}"


def test_multipliers_are_sane_magnitudes():
    record = matchup_overrides.lookup(*KC_LAR)
    for player, metrics in record.player_multipliers.items():
        for key, factor in metrics.items():
            assert 0.5 <= factor <= 2.0, f"{player}.{key} = {factor} is out of range"


def test_name_matching_tolerates_suffixes():
    record = matchup_overrides.lookup(*KC_LAR)
    assert matchup_overrides.multipliers_for(record, "Kenneth Walker III")
    assert matchup_overrides.multipliers_for(record, "kenneth walker")
    assert not matchup_overrides.multipliers_for(record, "Isiah Pacheco")


def test_apply_to_metrics_scales_only_known_keys():
    record = matchup_overrides.lookup(*KC_LAR)
    metrics = {"rushing_yards": 100.0, "targets": 10.0, "fumbles": 1.0}
    out, applied = matchup_overrides.apply_to_metrics(record, "Kenneth Walker", metrics)
    assert out["rushing_yards"] == pytest.approx(94.0)
    assert out["targets"] == pytest.approx(11.2)
    # Not in the override, so untouched; and never invented.
    assert out["fumbles"] == 1.0
    assert "receiving_yards" not in out
    assert set(applied) == {"rushing_yards", "targets"}


def test_apply_to_metrics_is_a_noop_without_a_record():
    out, applied = matchup_overrides.apply_to_metrics(None, "Anyone", {"targets": 5.0})
    assert out == {"targets": 5.0}
    assert applied == {}


def _projection(**kw):
    base = dict(
        home="LA", away="KC", neutral=False, season=2026, week=13,
        model_margin=2.0, projected_total=43.0,
    )
    base.update(kw)
    return forecast.GameProjection(**base)


def test_game_override_shifts_margin_and_keeps_the_fit_recoverable():
    out = season._apply_override(_projection())
    record = matchup_overrides.lookup(*KC_LAR)
    assert out.override_margin == record.margin_shift
    assert out.model_margin == pytest.approx(2.0 + record.margin_shift)
    assert out.projected_total == pytest.approx(43.0 + record.total_shift)
    # Subtracting the stamp returns exactly what the matrix produced.
    assert out.model_margin - out.override_margin == pytest.approx(2.0)
    assert out.projected_total - out.override_total == pytest.approx(43.0)


def test_scoreline_still_reconciles_after_the_shift():
    out = season._apply_override(_projection())
    assert out.projected_home_score + out.projected_away_score == pytest.approx(
        out.projected_total)
    assert out.projected_home_score - out.projected_away_score == pytest.approx(
        out.model_margin)


def test_game_override_leaves_other_games_alone():
    other = _projection(home="BUF", away="NE")
    out = season._apply_override(other)
    assert out is other
    assert out.override_margin == 0.0


def _player(**kw):
    base = dict(
        season=2026, week=13, game_id="g", kickoff="", kickoff_utc="",
        team="KC", opponent="LA", home=False,
        player_id="p", player_name="Kenneth Walker III", position="RB",
        depth_rank=1, depth_slot="RB1", roster_status="ACT", injury_status=None,
        headshot_url="", history_games=10, last_team=None,
        role_continuity="same", persistence_weight=1.0, role_reason="",
        confidence="high", team_environment_source="model",
        implied_team_points=22.0,
        metrics={"rushing_yards": 100.0, "targets": 10.0, "receptions": 7.0,
                 "receiving_yards": 60.0},
    )
    base.update(kw)
    return player_props.PlayerProjection(**base)


def test_player_override_applies_and_stamps_provenance():
    out = season._apply_player_overrides([_player()])[0]
    assert out.metrics["rushing_yards"] == pytest.approx(94.0)
    assert out.metrics["receiving_yards"] == pytest.approx(67.2)
    stamp = out.scheme_context["matchup_override"]
    assert stamp["fitted"] is False
    assert stamp["authority"] == matchup_overrides.OVERRIDE_AUTHORITY
    assert "rushing_yards" in stamp["multipliers"]


def test_player_override_skips_players_not_named():
    row = _player(player_name="Isiah Pacheco")
    out = season._apply_player_overrides([row])[0]
    assert out is row
    assert "matchup_override" not in out.scheme_context


def test_player_override_resolves_home_and_away_the_same_way():
    """A Rams player is the home side of the same fixture and must still match."""
    row = _player(team="LA", opponent="KC", home=True, player_name="Blake Corum",
                  metrics={"carries": 20.0, "rushing_yards": 90.0})
    out = season._apply_player_overrides([row])[0]
    # Derived from the record, so retuning a multiplier does not break the test;
    # what is under test is that the home side resolves to the same fixture.
    factor = matchup_overrides.lookup(*KC_LAR).player_multipliers["blake corum"]["carries"]
    assert out.metrics["carries"] == pytest.approx(20.0 * factor)
    assert "matchup_override" in out.scheme_context


def _reconciles(component: dict, value: float) -> bool:
    """The rule scripts/audit_consistency.py applies to every published metric."""
    total = component.get("structural_mean", 0)
    if "opportunity_effect" in component:
        total += component["opportunity_effect"] + component["rate_effect"]
    else:
        total += component.get("adjustment", 0)
    return abs(total - value) <= 0.015


def test_overridden_metrics_still_reconcile_with_their_decomposition():
    """Regression: scaling a metric without its decomposition broke the
    post-build consistency audit with 29 failures and blocked the deploy."""
    components = {
        "targets": {"structural_mean": 6.0, "opportunity_effect": 2.0, "rate_effect": 2.0},
        "receiving_yards": {"structural_mean": 40.0, "adjustment": 20.0},
    }
    row = _player(
        metrics={"targets": 10.0, "receiving_yards": 60.0},
        forecast_components=components,
    )
    out = season._apply_player_overrides([row])[0]
    for metric, value in out.metrics.items():
        part = out.forecast_components.get(metric)
        if part:
            assert _reconciles(part, value), f"{metric} no longer reconciles"


def test_decomposition_scaling_preserves_the_opportunity_rate_split():
    components = {
        "targets": {"structural_mean": 6.0, "opportunity_effect": 2.0, "rate_effect": 2.0},
    }
    row = _player(metrics={"targets": 10.0}, forecast_components=components)
    out = season._apply_player_overrides([row])[0]
    part = out.forecast_components["targets"]
    # 1.12 on Walker's targets, applied uniformly across the breakdown.
    assert part["structural_mean"] == pytest.approx(6.0 * 1.12)
    assert part["opportunity_effect"] == pytest.approx(2.0 * 1.12)
    assert part["rate_effect"] == pytest.approx(2.0 * 1.12)
    assert part["matchup_override_factor"] == pytest.approx(1.12)


def test_components_untouched_for_metrics_that_were_not_overridden():
    components = {"interceptions": {"structural_mean": 0.5, "adjustment": 0.1}}
    row = _player(player_name="Isiah Pacheco",
                  metrics={"interceptions": 0.6}, forecast_components=components)
    out = season._apply_player_overrides([row])[0]
    assert out.forecast_components["interceptions"] == components["interceptions"]


def test_describe_marks_the_record_as_unfitted():
    record = matchup_overrides.lookup(*KC_LAR)
    described = matchup_overrides.describe(record)
    assert described["fitted"] is False
    assert described["authority"] == matchup_overrides.OVERRIDE_AUTHORITY
    assert described["evidence"] == matchup_overrides.EVIDENCE


def test_export_publishes_the_override_stamp():
    """The first deploy applied the override but published no sign of it, so the
    live board could not be told apart from a purely fitted one."""
    from nflmodel import export

    out = export._projection(season._apply_override(_projection()))
    assert out["override_margin"] == pytest.approx(0.75)
    assert out["override_total"] == pytest.approx(-0.75)
    # And the fitted number stays recoverable from what is published.
    assert out["model_margin"] - out["override_margin"] == pytest.approx(2.0)


def test_breakdown_shelf_shows_the_override_and_still_adds_up(monkeypatch):
    """The card explains its margin as a sum of tiles. A hand-entered shift sits
    inside the published margin but is not a matrix term, so without its own tile
    the shelf silently stops reconciling with the number above it."""
    from nflmodel import board_nfl

    monkeypatch.setattr(board_nfl.matrix, "margin_contributions",
                        lambda home, away: {"epa": 2.0})
    form = SimpleNamespace(off_epa=0.1, def_epa=0.0)
    p = _projection(home_form=form, away_form=form, neutral=True)
    group = board_nfl._breakdown_group(season._apply_override(p))
    labels = {t.label for t in group.tiles}
    assert "Matchup override" in labels
    tile = next(t for t in group.tiles if t.label == "Matchup override")
    assert "0.75" in tile.value and tile.value.startswith("LA")
    assert tile.tone == "warnc"
    assert "not fitted" in tile.state


def test_breakdown_shelf_has_no_override_tile_for_a_normal_game(monkeypatch):
    from nflmodel import board_nfl

    monkeypatch.setattr(board_nfl.matrix, "margin_contributions",
                        lambda home, away: {"epa": 2.0})
    form = SimpleNamespace(off_epa=0.1, def_epa=0.0)
    p = _projection(home="BUF", away="NE", home_form=form, away_form=form,
                    neutral=True)
    group = board_nfl._breakdown_group(season._apply_override(p))
    assert "Matchup override" not in {t.label for t in group.tiles}


def test_player_detail_explains_the_override(monkeypatch):
    """Three deploys in a row applied an override that nothing on the page
    mentioned. The player rows are the last surface where that was still true."""
    from nflmodel import site

    row = season._apply_player_overrides([_player()])[0]
    html = site._player_intelligence(row)
    assert "Matchup override applied" in html
    assert "rushing yards" in html and "0.94" in html
    assert "not fitted" in html


def test_player_detail_says_nothing_for_a_normal_player():
    from nflmodel import site

    html = site._player_intelligence(_player(player_name="Isiah Pacheco"))
    assert "Matchup override" not in html


def test_headline_tiles_name_the_override():
    """The breakdown shelf sits far below the fold. The spread and total tiles
    are what a reader actually sees, so the override has to be legible there."""
    from nflmodel import board_nfl

    p = season._apply_override(_projection())
    spread = board_nfl._spread_tile(p)
    total = board_nfl._total_tile(p)
    assert "override +0.75" in spread.state
    assert "override -0.75" in total.state
    assert "not fitted output" in spread.note
    assert "not fitted output" in total.note


def test_headline_tiles_stay_clean_for_a_normal_game():
    from nflmodel import board_nfl

    p = season._apply_override(_projection(home="BUF", away="NE"))
    assert "override" not in board_nfl._spread_tile(p).state
    assert "override" not in board_nfl._total_tile(p).state


def test_export_stamps_zero_for_a_normal_game():
    from nflmodel import export

    out = export._projection(_projection(home="BUF", away="NE"))
    assert out["override_margin"] == 0
    assert out["override_total"] == 0
