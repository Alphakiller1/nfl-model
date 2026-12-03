"""Hand-entered, per-game matchup overrides. ASSERTED, not fitted.

Everything else in this package is measured: `matrix.py` carries coefficients
selected leave-one-season-out, `availability.py` carries a time-forward fit for
the one injury effect that survived testing, and both modules document at length
why hand-assigned weights were *removed* from the inherited scaffold. This module
is the deliberate exception, and it is quarantined here so that exception stays
visible instead of leaking into the fit.

What lives here
---------------
A single dated record per game, carrying two kinds of adjustment:

* `margin_shift` / `total_shift` -- points added to the model's margin (positive
  favours the HOME team) and to the model total, after the matrix has spoken.
* `player_multipliers` -- multiplicative scalars applied to named players'
  projected metrics for that game only.

What this is NOT
----------------
It is not a fit. No coefficient here was estimated from data, none is
reproducible by any script in `scripts/`, and none should ever be promoted into
`matrix.COEFFICIENTS` or `player_props.RATE_PRIORS`. The magnitudes are
judgement applied to third-party analysis. They are the kind of number
`matrix.py` calls "decorative", and they are shipped only because they were
explicitly requested for one game.

Consequences you should expect
------------------------------
* Any backtest that includes an overridden game is contaminated. `is_overridden`
  exists so evaluation code can exclude those games.
* Overrides are keyed to one season/week/matchup and expire on their own. They
  do not generalise and must not be carried forward.
* `EVIDENCE` points at the provenance record. Read it before trusting a number.

Removal
-------
Delete the entry from `OVERRIDES`. Nothing else depends on it; the call sites in
`season.py` are no-ops when no record matches.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import teams

EVIDENCE = "reports/matchup_overrides.json"

#: Bumped whenever a record changes, so exports can be told apart.
OVERRIDE_VERSION = "nfl-matchup-overrides/2026.12-kc-lar"

#: Every override carries the authority string of hand-entered input. The board
#: and export layers surface this so an overridden number is never mistaken for
#: a fitted one.
OVERRIDE_AUTHORITY = "ASSERTED_MANUAL_OVERRIDE"


@dataclass(frozen=True)
class MatchupOverride:
    """One game's hand-entered adjustments."""

    season: int
    week: int
    home: str
    away: str
    #: Points added to the model margin. Positive favours the home team.
    margin_shift: float = 0.0
    #: Points added to the model total.
    total_shift: float = 0.0
    #: {player name (lowercased): {metric key: multiplier}}
    player_multipliers: dict[str, dict[str, float]] = field(default_factory=dict)
    #: Free text. Why these numbers, and what they came from.
    rationale: str = ""
    #: ISO date the record was entered.
    entered: str = ""
    #: Where the inputs came from, for the provenance record.
    sources: tuple[str, ...] = ()

    @property
    def key(self) -> tuple[int, int, str, str]:
        return (self.season, self.week, self.home, self.away)


# ---------------------------------------------------------------------------
# Kansas City at Los Angeles Rams -- 2026 Week 13, Thursday 3 December.
#
# Inputs are the on-screen source tables of three public analysts (Max Loeb,
# Kyle Kirms, Guy Boston Sports), captured as video frames and transcribed
# locally, plus NFL.com/Next Gen Stats and CBS reporting. The figures that drove
# each number are recorded in reports/matchup_overrides.json.
#
# The two sides of the argument, because they very nearly cancel:
#
#   Toward the Rams -- Kansas City is without three offensive line starters
#   (Smith, Moore, Simmons) with a fourth questionable (Ezeudu). The Rams are
#   1st in EPA/play allowed on third down, pressure on 54% of third-down
#   dropbacks, and opponents are 0-for-30 on third-and-10-or-longer.
#
#   Toward the Chiefs -- Kansas City is 1st in the NFL in sack rate allowed and
#   the Rams are 20th in sack rate, so the front that generates the pressure
#   does not finish it. Mahomes posts a 107.5 rating against Cover 4/6 (the
#   Rams' most-used shells) and 118.5 against man, releasing in under 2.5
#   seconds, 2nd-fastest in the league against those coverages.
#
# Net: a small shift toward the home side, materially smaller than the O-line
# headline alone would suggest, because the sack-rate ranks cut against it.
# ---------------------------------------------------------------------------
_KC_LAR = MatchupOverride(
    season=2026,
    week=13,
    home="LA",
    away="KC",
    margin_shift=0.75,
    total_shift=-0.75,
    player_multipliers={
        # Pressure without finish: more hurried throws, little sack conversion.
        # Volume held; efficiency trimmed against a top-5 deep-pass defence.
        "patrick mahomes": {"passing_yards": 0.96, "interceptions": 1.10},
        # Rams allow 0.3 yards before contact per carry (2nd-fewest since 2018)
        # but concede the 4th-most RB receiving yards; Mahomes targets the back
        # at a top-5 rate. Rushing trimmed, receiving raised.
        "kenneth walker": {
            "rushing_yards": 0.94,
            "targets": 1.12,
            "receptions": 1.12,
            "receiving_yards": 1.12,
        },
        "emmett johnson": {"targets": 1.10, "receptions": 1.10, "receiving_yards": 1.10},
        # Most-targeted Chief against man over the last three games with no
        # catch against true man in that span. Trimmed from 0.88 after the
        # tracking dashboard showed the Rams play man on only 33% of snaps
        # (24th), so that sample covers a third of the game, and the Rams are
        # merely 15th/10th against tight ends. Kelce also leads Kansas City
        # with eight red-zone targets.
        "travis kelce": {"receptions": 0.94, "receiving_yards": 0.94},
        # 1st in targets per route run (0.45) on under 20% of snaps, 6+ yards
        # per route run against middle-of-field-open, which the Rams run at a
        # top-5 rate. Gated entirely on a snap-share decision -- see the caveat
        # in the provenance record. Trimmed from 1.45: the rate rests on three
        # games and the snap call is unknowable before kickoff.
        "josh downs": {"targets": 1.35, "receptions": 1.35, "receiving_yards": 1.35},
        # Rams allow the fewest WR receptions and 2nd-fewest WR yards.
        "rashee rice": {"receiving_yards": 0.95},
        "xavier worthy": {"receiving_yards": 0.93},
        # Chiefs concede the highest in-line TE target rate in the NFL and
        # Stafford throws there at the 2nd-highest rate.
        "colby parkinson": {"targets": 1.15, "receptions": 1.15, "receiving_yards": 1.15},
        "tyler higbee": {"targets": 1.12, "receptions": 1.12, "receiving_yards": 1.12},
        # Cut hard from 1.15/1.18. Two analysts called Kansas City weak against
        # man-gap runs, but the tracking dashboard has them 6th in EPA/attempt
        # and 10th in success rate against Man/Duo -- the opposite claim. Their
        # actual weakness is outside zone (51.9% success allowed, 30th), and
        # the Rams' best run family is inside zone, where Kansas City is 17th.
        # What survives is the backfield share: Corum has out-touched and
        # out-gained Williams in each of the last two weeks.
        "blake corum": {"carries": 1.03, "rushing_yards": 1.05},
        # Softened with Corum, for the same reason.
        "kyren williams": {"carries": 0.96, "rushing_yards": 0.96},
        # Kansas City allows the fewest outside-WR yards per game (~65.6) and
        # the lowest out-wide target rate in the league.
        "konata mumpfield": {"targets": 0.88, "receptions": 0.85, "receiving_yards": 0.85},
    },
    rationale=(
        "Chiefs missing three offensive line starters into the NFL's best "
        "third-down defence (1st EPA/play, 54% pressure, opponents 0-for-30 on "
        "3rd-and-10+), partly offset by Kansas City ranking 1st in sack rate "
        "allowed against a Rams front ranked 20th in sack rate, and by Mahomes' "
        "107.5 rating versus the Cover 4/6 shells Los Angeles uses most."
    ),
    entered="2026-12-03",
    sources=(
        "Max Loeb (Loeb's Leads) - schematic and statistical breakdowns, 2026-12-02",
        "Kyle Kirms (The Sauce Network) - Week 13 Thursday breakdown, 2026-12-03",
        "Guy Boston Sports - TNF breakdown, 2026-12-02",
        "NFL.com / Next Gen Stats - Week 13 storylines",
        "CBS Sports - Rams vs Chiefs preview",
    ),
)

OVERRIDES: dict[tuple[int, int, str, str], MatchupOverride] = {
    _KC_LAR.key: _KC_LAR,
}


def _name_key(value: str) -> str:
    """Lowercase, strip suffixes, so 'Kenneth Walker III' matches 'kenneth walker'."""
    cleaned = " ".join(str(value or "").lower().replace(".", " ").split())
    for suffix in (" iii", " ii", " iv", " jr", " sr"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)].strip()
    return cleaned


def lookup(season: int, week: int, home: str, away: str) -> MatchupOverride | None:
    """The override for one game, or None when the game is not overridden."""
    key = (int(season), int(week), teams.canonical(home), teams.canonical(away))
    return OVERRIDES.get(key)


def is_overridden(season: int, week: int, home: str, away: str) -> bool:
    """True when a game carries hand-entered adjustments. Exclude these from backtests."""
    return lookup(season, week, home, away) is not None


def multipliers_for(override: MatchupOverride | None, player_name: str) -> dict[str, float]:
    """The metric multipliers for one player, or an empty mapping."""
    if override is None:
        return {}
    return override.player_multipliers.get(_name_key(player_name), {})


def apply_to_metrics(
    override: MatchupOverride | None, player_name: str, metrics: dict[str, float]
) -> tuple[dict[str, float], dict[str, float]]:
    """Scale a player's metrics. Returns (adjusted metrics, multipliers applied).

    Unknown metric keys are ignored rather than created, so a renamed metric
    downstream degrades to a no-op instead of inventing a projection.
    """
    applied = multipliers_for(override, player_name)
    if not applied:
        return dict(metrics), {}
    adjusted = dict(metrics)
    used: dict[str, float] = {}
    for key, factor in applied.items():
        if key in adjusted and isinstance(adjusted[key], (int, float)):
            adjusted[key] = float(adjusted[key]) * float(factor)
            used[key] = float(factor)
    return adjusted, used


#: Keys inside a `forecast_components` entry that carry points of the forecast.
#: `audit_consistency` requires structural_mean + opportunity_effect + rate_effect
#: (or structural_mean + adjustment) to equal the metric within 0.015, so every
#: one of them has to move with the metric or the published decomposition stops
#: reconciling. Scaling them all by the same factor keeps the identity exact and
#: leaves the opportunity/efficiency split in its original proportion.
_COMPONENT_TERMS = ("structural_mean", "opportunity_effect", "rate_effect", "adjustment")


def apply_to_components(components: dict, applied: dict[str, float]) -> dict:
    """Scale a player's forecast decomposition to match overridden metrics.

    `applied` is the mapping returned by `apply_to_metrics`. Metrics that were
    not overridden are left exactly as they were.
    """
    if not applied or not components:
        return dict(components or {})
    out = dict(components)
    for metric, factor in applied.items():
        part = out.get(metric)
        if not isinstance(part, dict):
            continue
        scaled = dict(part)
        for term in _COMPONENT_TERMS:
            value = scaled.get(term)
            if isinstance(value, (int, float)):
                scaled[term] = float(value) * float(factor)
        # Recorded so a reader of the board can see the decomposition was
        # rescaled by hand rather than produced at these values.
        scaled["matchup_override_factor"] = float(factor)
        out[metric] = scaled
    return out


def describe(override: MatchupOverride) -> dict:
    """The record as JSON, for the export contract and the provenance file."""
    return {
        "version": OVERRIDE_VERSION,
        "authority": OVERRIDE_AUTHORITY,
        "fitted": False,
        "season": override.season,
        "week": override.week,
        "home": override.home,
        "away": override.away,
        "margin_shift": override.margin_shift,
        "total_shift": override.total_shift,
        "players_adjusted": sorted(override.player_multipliers),
        "rationale": override.rationale,
        "entered": override.entered,
        "sources": list(override.sources),
        "evidence": EVIDENCE,
    }
