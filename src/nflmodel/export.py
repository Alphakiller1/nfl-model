"""The JSON contract downstream systems read.

`profit-priority` and the content engine consume this rather than scraping the
dashboard, so the shape is a promise. Two rules follow from that:

* **The authority travels with the numbers.** Every payload carries the level,
  the unmet gates and the evidence pointer, and every game carries the action its
  authority permits. A consumer that reads a margin without reading the
  permission has to do so deliberately.
* **Absences are explicit.** A game the model cannot rate is emitted with null
  fields and a reason, never dropped. A silently shorter list is
  indistinguishable from a shorter slate.

`schema` is versioned; add fields freely, rename or remove them only with a
version bump.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from . import authority as auth
from . import (
    best_bets,
    forecast,
    matrix,
    prop_distributions,
    prop_intelligence,
    ratings,
    recommendations,
    scheme,
    teams,
)
from . import divisions as divisions_mod

SCHEMA = "nfl-model/board/4"


def _round(value, places: int = 3):
    return None if value is None else round(float(value), places)


def _form(form) -> dict | None:
    if form is None:
        return None
    out = {field: _round(getattr(form, field), 5) for field in matrix.TeamForm.FIELDS}
    out["plays"] = _round(form.plays, 2)
    out["offense_index"] = _round(matrix.offense_index(form))
    out["defense_index"] = _round(matrix.defense_index(form))
    out["efficiency_rating"] = _round(matrix.efficiency_rating(form))
    return out


def _projection(p: forecast.GameProjection) -> dict:
    return {
        "away": p.away,
        "home": p.home,
        "kickoff": p.kickoff,
        "kickoff_utc": p.kickoff_utc,
        "neutral": p.neutral,
        "rating_margin": _round(p.rating_margin, 2),
        "efficiency_margin": _round(p.efficiency_margin, 2),
        "availability_margin": _round(p.availability_margin, 2),
        "availability_total": _round(p.availability_total, 2),
        # Hand-entered adjustment, already inside model_margin/projected_total.
        # Published so a reader can tell an overridden game from a fitted one
        # and recover the fitted number by subtraction.
        "override_margin": _round(p.override_margin, 2),
        "override_total": _round(p.override_total, 2),
        "qb_out": list(p.qb_out),
        "model_margin": _round(p.model_margin, 2),
        "market_margin": _round(p.market_margin, 2),
        "anchor_margin": _round(p.anchor_margin, 2),
        "published_margin": _round(p.margin, 2),
        "market_gap": _round(p.market_gap, 2),
        # Always null while the model does not beat the closing line. Present as a
        # key so a consumer can check for it rather than infer it from absence.
        "edge_points": _round(p.edge_points, 2),
        "edge_withheld_reason": p.edge_withheld_reason,
        # Both probabilities travel. `win_probability` is the published price
        # (the market at lambda 0); `model_win_probability` is the model's own
        # view, and it is the one that agrees with `model_margin`.
        "win_probability": _round(p.win_probability, 4),
        "model_win_probability": _round(p.model_win_probability, 4),
        "projected_total": _round(p.projected_total, 2),
        "market_total": _round(p.market_total, 2),
        "book": {
            "key": p.book_key,
            "name": p.book_name,
            "margin": _round(p.book_margin, 2),
            "spread": _round(-p.book_margin, 2) if p.book_margin is not None else None,
            "total": _round(p.book_total, 2),
            "home_moneyline": _round(p.home_moneyline, 0),
            "away_moneyline": _round(p.away_moneyline, 0),
            "last_update": p.book_last_update,
            "commence_time": p.book_commence_time,
        } if p.book_name else None,
        "projected_home_score": _round(p.projected_home_score, 1),
        "projected_away_score": _round(p.projected_away_score, 1),
        "total_modelled": p.total_modelled,
        "home_moneyline": _round(p.home_moneyline, 0),
        "away_moneyline": _round(p.away_moneyline, 0),
        "market_fair_home": _round(p.market_fair_home, 4),
        "action": p.action,
        "authority": p.authority,
    }


def _player_projection(p) -> dict:
    """Stable contract for a projection that carries no sportsbook price."""
    return {
        "season": p.season,
        "week": p.week,
        "game_id": p.game_id,
        "kickoff": p.kickoff,
        "kickoff_utc": p.kickoff_utc,
        "team": p.team,
        "opponent": p.opponent,
        "home": p.home,
        "player_id": p.player_id,
        "player_name": p.player_name,
        "position": p.position,
        "depth_rank": p.depth_rank,
        "depth_slot": p.depth_slot,
        "roster_status": p.roster_status,
        "injury_status": p.injury_status,
        "headshot_url": p.headshot_url,
        "history_games": p.history_games,
        "last_team": p.last_team,
        "role_continuity": p.role_continuity,
        "persistence_weight": _round(p.persistence_weight, 3),
        "role_reason": p.role_reason,
        "confidence": p.confidence,
        "team_environment_source": p.team_environment_source,
        "implied_team_points": _round(p.implied_team_points, 2),
        "scheme_context": p.scheme_context,
        "current_role_weight": _round(getattr(p, "current_role_weight", 0), 3),
        "intelligence": getattr(p, "intelligence", {}),
        "predictability": getattr(p, "predictability", {}),
        "forecast_components": getattr(p, "forecast_components", {}),
        "metrics": {key: _round(value, 2) for key, value in p.metrics.items()},
        # Mean, 10th-90th band and a pmf or quantile ladder per stat, so a
        # reader can price any line (prop_distributions; fitted 2023-2025).
        "stats": prop_distributions.stats(p.metrics, position=p.position,
                                          evidence=getattr(p, "intelligence", {})),
        "model_version": p.model_version,
        "sportsbook_line": None,
        "edge": None,
        "authority": p.authority,
        "action": p.action,
    }


def payload(slate, outlooks: list | None = None, prop_slips: dict | None = None) -> dict:
    """The whole week: authority, ratings, units, games and season outlook."""
    authority = slate.authority
    ranked = ratings.rank_table(slate.table)
    outlook_by_team = {o.team: o for o in (outlooks or [])}

    team_rows = []
    for rank, team, rating in ranked:
        form = slate.forms.get(team)
        meta = teams.get(team)
        outlook = outlook_by_team.get(team)
        team_rows.append({
            "rank": rank,
            "team": team,
            "name": meta.name,
            "conference": meta.conference,
            "division": meta.division,
            "rating": _round(rating, 2),
            "form": _form(form),
            # The model's form above blends prior seasons with this one; this is
            # the current season alone and the share of it inside the blend.
            "form_current": _form(getattr(slate, "current_forms", {}).get(team)),
            "form_live_share": _round(getattr(slate, "live_share", {}).get(team), 3),
            "projected_wins": _round(getattr(outlook, "projected_wins", None), 2),
            "win_division": _round(getattr(outlook, "win_division", None), 4),
            "make_playoffs": _round(getattr(outlook, "make_playoffs", None), 4),
            "top_seed": _round(getattr(outlook, "top_seed", None), 4),
        })

    champions = {
        name: {"team": o.team, "probability": _round(o.win_division, 4)}
        for name, o in divisions_mod.projected_champions(outlooks or []).items()
    }

    return {
        "schema": SCHEMA,
        "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "season": slate.season,
        "week": slate.week,
        "authority": authority.level.value,
        "may_bet": authority.may_bet,
        "unmet_gates": list(authority.unmet_gates),
        "gates_total": len(auth.REQUIRED_GATES),
        "evidence": authority.evidence,
        "spread_lambda": forecast.SPREAD_LAMBDA,
        "moneyline_lambda": forecast.DEFAULT_LAMBDA,
        "note": (
            "At spread_lambda = 0 the published margin equals the exact live "
            "sportsbook anchor when present, otherwise the nflverse benchmark. "
            "model_margin is independent; market_gap is not an edge."
        ),
        "constants": {
            "home_field_rating_path": ratings.HOME_FIELD_POINTS,
            "home_field_efficiency_path": matrix.COEFFICIENTS["home_field"],
            "margin_residual_sd": ratings.MARGIN_SD,
            "blowout_cap": ratings.BLOWOUT_CAP,
            "matrix_lineage": matrix.LINEAGE_VERSION,
            "matrix_status": matrix.STATUS,
            "validation_protocol": matrix.VALIDATION_PROTOCOL,
            "time_forward_performance": matrix.PERFORMANCE,
        },
        "teams": team_rows,
        "games": [_projection(p) for p in slate.projections],
        "player_model": slate.player_status,
        "player_projections": [_player_projection(p) for p in slate.player_projections],
        "player_prop_comparisons": prop_intelligence.quote_comparisons(slate),
        "scheme_model": slate.scheme_status,
        "scheme_profiles": [
            scheme.profile_payload(profile)
            for _, profile in sorted(slate.scheme_profiles.items())
        ],
        "scheme_matchups": [
            scheme.matchup_payload(matchup)
            for _, matchup in sorted(slate.scheme_matchups.items())
        ],
        "weekly_report": recommendations.build_report(slate),
        "best_bets": [pick.to_json() for pick in best_bets.build(slate)],
        # The weekly pick'em slip plan (slips.py): rule-filtered legs, the
        # format that best clears the payout target, and its estimates.
        "prop_slips": prop_slips,
        "division_winners": champions,
        "simulations": divisions_mod.SIMULATIONS if outlooks else 0,
        "sources": {
            "nflverse": slate.source_status,
            "odds": slate.odds_status,
            "issues": slate.issues,
        },
    }


def write(slate, destination: str | Path, outlooks: list | None = None,
          prop_slips: dict | None = None) -> Path:
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload(slate, outlooks, prop_slips), indent=2) + "\n",
                    encoding="utf-8")
    return path
