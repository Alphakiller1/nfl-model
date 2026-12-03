"""Self-contained static dashboard for GitHub Pages -- Chase Analytics design contract.

Visual identity uses the shared `static/chase_tokens.css` (byte-identical across
sports) plus sport-specific `static/board.css`. The slate is rendered through the
board kernel. `tests/test_board_contract.py` pins local files and the token seed.
Everything
this module adds -- ratings, unit rankings, division outlooks, methodology -- is
built from tokens only; `_PAGE_CSS` must never introduce a colour literal of its own.

**The page leads with the authority gate rather than the numbers.** This model does
not beat the closing line, and a dashboard that showed prices first and permissions
in a footnote would misrepresent exactly the thing the gate exists to prevent.
`tests/test_site.py` asserts the ordering, because the temptation to move the
pretty section up is permanent.

The sections after the board answer questions a game card cannot: which teams are
good (`ratings`), which half of each team is doing it (`units`), and what that
implies over a whole schedule (`divisions`). All three read the same
`season.Slate`, so the board, the rankings and the division odds cannot disagree.
"""
from __future__ import annotations

import gzip
import html
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from . import authority as auth
from . import (
    availability,
    forecast,
    matrix,
    player_props,
    ratings,
    recommendations,
    teams,
    totals,
)
from . import divisions as divisions_mod
from . import season as season_mod
from .board import BOARD_JS, board_html
from .board_nfl import build_board

_STATIC = Path(__file__).resolve().parent / "static"

_FONT_IMPORT = (
    "@import url('https://fonts.googleapis.com/css2?"
    "family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;0,9..40,800&"
    "family=Oswald:ital,wght@0,600;0,700;0,900;1,600;1,700;1,900&"
    "family=Roboto+Condensed:wght@400;500;600;700;800&display=swap');"
)

e = html.escape

# Strict expanding-season audit: every scored season uses coefficients fit only
# on earlier seasons.  The older 2,383-game leave-one-season-out fit remains the
# coefficient-selection record, not the headline historical simulation.
EVIDENCE = {
    "games": 1615,
    "seasons": "2020-2025",
    "margin_model": 10.2274,
    "margin_market": 9.7644,
    "margin_ratings_only": 10.3374,
    "ats": (784, 798, 33),
    "ats_rate": 0.4956,
    "ats_ci": (0.4709, 0.5202),
    "underdog_share": 0.7232,
    "total_model": 10.6598,
    "total_market": 10.2833,
    "total_league_mean": 10.9702,
    "ou_rate": 0.4966,
    "margin_slope": 1.034,
    "total_slope": 0.963,
}


def brand_css() -> str:
    """Fonts + chase_tokens.css + the board kernel -- the shared Chase identity."""
    v1 = _STATIC / "chase-tokens-v1.css"
    tokens = (v1.read_text(encoding="utf-8") + "\n") if v1.is_file() else ""
    tokens += (_STATIC / "chase_tokens.css").read_text(encoding="utf-8")
    board = (_STATIC / "board.css").read_text(encoding="utf-8")
    return _FONT_IMPORT + tokens + board


def _fmt(value, places: int = 1, sign: bool = True) -> str:
    if value is None:
        return "&ndash;"
    if sign:
        return season_mod.signed(value, places)
    return f"{value:.{places}f}"


def _handicap(margin, home: str, away: str) -> str:
    """A margin as a bettor reads it: the favourite and its number."""
    if margin is None:
        return "&ndash;"
    if abs(margin) < 0.05:
        return "PK"
    favourite = home if margin > 0 else away
    return f"{e(favourite)} {-abs(margin):.1f}"


def _logo(abbr: str, size: int = 22) -> str:
    team = teams.get(abbr)
    return (f'<img class="tlogo" src="{e(team.logo)}" alt="" loading="lazy" '
            f'width="{size}" height="{size}">')


# ── metric grading ───────────────────────────────────────────────────────────
# The Chase 7-step gradient, applied by league percentile rather than by an
# absolute threshold. An absolute cut ("EPA over 0.10 is elite") ages badly as
# the league's scoring environment moves; a percentile is stable by construction
# and is what the tokens were designed for.
_GRADE_STEPS = (
    (0.857, "metric-elite"), (0.714, "metric-strong"), (0.571, "metric-above"),
    (0.429, "metric-neutral"), (0.286, "metric-below"), (0.143, "metric-weak"),
)


def _grade(value: float, population: list[float], *, higher_is_better: bool) -> str:
    if not population:
        return "metric-neutral"
    below = sum(1 for other in population if other < value)
    percentile = below / len(population)
    if not higher_is_better:
        percentile = 1.0 - percentile
    for threshold, name in _GRADE_STEPS:
        if percentile >= threshold:
            return name
    return "metric-very-weak"


def _chip(value: float | None, population: list[float], *, higher_is_better: bool,
          places: int = 3, percent: bool = False) -> str:
    if value is None:
        return '<td class="num dim">&ndash;</td>'
    grade = _grade(value, population, higher_is_better=higher_is_better)
    shown = f"{value * 100:.1f}%" if percent else f"{value:.{places}f}"
    return f'<td class="num"><span style="color:var(--{grade})">{shown}</span></td>'


# ── fragments ────────────────────────────────────────────────────────────────
def _nav(slate) -> str:
    return f"""
<header class="chase-header">
  <nav class="chase-nav wrap">
    <a href="https://chase-analytics.com" class="chase-logo" title="Chase Analytics">
      <svg viewBox="0 0 36 36" width="30" height="30" aria-hidden="true">
      <path d="M18 5 C21 13 24 20 33 31 L3 31 C12 20 15 13 18 5 Z" fill="#7C4DFF"/></svg>
      <span class="chase-wordmark">CHASE&nbsp;<em>ANALYTICS</em></span>
    </a>
    <div class="nav-links">
      <a class="nav-link" href="#authority">Authority</a>
      <a class="nav-link" href="#board">Board</a>
      <a class="nav-link" href="#best-bets">Best Bets</a>
      <a class="nav-link" href="#sharp">Sharp Money</a>
      <a class="nav-link" href="#players">Players</a>
      <a class="nav-link" href="#scheme">Scheme</a>
      <a class="nav-link" href="#disagreements">Gaps</a>
      <a class="nav-link" href="#ratings">Power Ratings</a>
      <a class="nav-link" href="#units">Offense &amp; Defense</a>
      <a class="nav-link" href="#divisions">Divisions</a>
      <a class="nav-link" href="#seeds">Playoffs</a>
      <a class="nav-link" href="#methodology">Method</a>
    </div>
    <div class="chase-status"><span class="product-tag">NFL MODEL</span>
    <span class="pill dim">{slate.season} &middot; WK {slate.week}</span></div>
  </nav>
</header>"""


def _hero(slate, built_at: str) -> str:
    regime = ("in-season form" if slate.in_season
              else "preseason prior &mdash; no 2026 games played yet")
    return f"""
<header class="hero">
  <div class="wrap">
    <div class="hero-eyebrow">Chase Analytics Model Lab</div>
    <h1 class="hero-title">The NFL slate,<br>modelled and gated.</h1>
    <p class="hero-sub">Opponent-adjusted power ratings, projected scores and totals for
    every game, offensive and defensive unit rankings, and a simulated race for all eight
    divisions &mdash; behind an explicit gate on what the numbers are allowed to be used for.
    This model does not beat the closing market, and says so here rather than hiding it.</p>
    <div class="hero-meta">
      <span class="pill warn">{e(slate.authority.level.value)}</span>
      <span class="pill">{len(slate.games)} games</span>
      <span class="pill">{slate.rated_teams} teams rated</span>
      <span class="pill">{regime}</span>
      <span class="pill dim">built {e(built_at)}</span>
    </div>
  </div>
</header>"""


def _age_label(seconds) -> str:
    if seconds is None:
        return "unknown age"
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s old"
    if seconds < 3600:
        return f"{seconds // 60}m old"
    return f"{seconds / 3600:.1f}h old"


def _health_block(health: dict | None, record: dict | None) -> str:
    if not health:
        return ""
    odds = health.get("odds") or {}
    sources = health.get("nflverse") or []
    issues = health.get("issues") or []
    state = health.get("state", "unknown")
    tone = "ops-ok" if state == "fresh" else "ops-warn"
    state_label = "All publication checks passed" if state == "fresh" else "Data degraded"
    matched = int(odds.get("slate_complete") or 0)
    slate_games = int(odds.get("slate_games") or 0)
    ages = [row.get("age_seconds") for row in sources if row.get("age_seconds") is not None]
    oldest = max(ages) if ages else None
    remaining = odds.get("remaining")
    age = _age_label(odds.get("age_seconds"))
    quota = f"{remaining} credits remain · snapshot {age}"
    if remaining is None:
        quota = f"quota unavailable · snapshot {age}"
    graded = int((record or {}).get("games_graded") or 0)
    pending = int((record or {}).get("pending_snapshots") or 0)
    player_record = (record or {}).get("players") or {}
    players_graded = int(player_record.get("players_graded") or 0)
    players_pending = int(player_record.get("pending_player_snapshots") or 0)
    issue_html = "".join(f"<li>{e(str(issue))}</li>" for issue in issues)
    issue_block = f'<ul class="ops-issues">{issue_html}</ul>' if issue_html else ""
    return f"""
<section class="ops {tone}" aria-label="Production data health">
  <div class="ops-title"><strong>{e(state_label)}</strong>
    <span>verified {e(str(health.get('generated_at', '')))}</span></div>
  <div class="ops-grid">
    <div><span class="ops-k">nflverse inputs</span><strong>{len(sources)} sources</strong>
      <small>oldest snapshot {_age_label(oldest)}</small></div>
    <div><span class="ops-k">DraftKings lines</span>
      <strong>{matched}/{slate_games} complete</strong>
      <small>{e(quota)}</small></div>
    <div><span class="ops-k">Model protocol</span><strong>time-forward audited</strong>
      <small>independent projection remains research-only</small></div>
    <div><span class="ops-k">2026 shadow record</span><strong>{graded} graded</strong>
      <small>{pending} team-game snapshot(s) pending</small></div>
    <div><span class="ops-k">Player shadow record</span>
      <strong>{players_graded} graded</strong>
      <small>{players_pending} role-aware snapshot(s) pending</small></div>
  </div>
  {issue_block}
</section>"""


def _tiles() -> str:
    wins, losses, pushes = EVIDENCE["ats"]
    low, high = EVIDENCE["ats_ci"]
    data = [
        (f"{EVIDENCE['margin_model']:.4f}", "Model margin MAE",
         f"points per game, {EVIDENCE['seasons']} time-forward"),
        (f"{EVIDENCE['margin_market']:.4f}", "Market margin MAE",
         "closing benchmark on the same games"),
        (f"{EVIDENCE['ats_rate']:.2%}", "ATS on disagreements",
         f"{wins}-{losses}-{pushes} &middot; 95% CI [{low:.1%}, {high:.1%}] "
         f"&middot; breakeven 52.38%"),
        (f"{EVIDENCE['games']:,}", "Games evaluated",
         "expanding seasons, point-in-time"),
    ]
    return '<div class="tiles">' + "".join(
        f'<div class="tile"><span class="tile-v">{value}</span>'
        f'<span class="tile-l">{label}</span><span class="tile-n">{note}</span></div>'
        for value, label, note in data
    ) + "</div>"


def _authority_section(authority) -> str:
    satisfied = [g for g in auth.REQUIRED_GATES if g not in authority.unmet_gates]
    rows = "".join(
        f'<tr><td class="gate-ok">&#10003;</td><td>{e(gate.replace("_", " "))}</td></tr>'
        for gate in satisfied
    ) + "".join(
        f'<tr><td class="gate-no">&#9675;</td><td>{e(gate.replace("_", " "))}</td></tr>'
        for gate in authority.unmet_gates
    )
    return f"""
<section id="authority">
  <div class="sec-head">
    <span class="kicker">Authority &middot; 01</span>
    <h2>What these numbers may be used for</h2>
    <p class="blurb">A probability and a permission are different things, and conflating
    them is how an unpromoted model becomes a bet. Measured out of sample this model is
    <b>0.46 points worse</b> than the closing spread and covers <b>49.56%</b> of its own
    disagreements &mdash; an interval that contains 50% and sits entirely below the 52.38%
    breakeven. It is therefore <b>{e(authority.level.value)}</b> and may never emit a bet.</p>
  </div>
  <div class="gate-grid">
    <div class="gate-card"><span class="gate-k">Authority</span>
      <span class="gate-v">{e(authority.level.value)}</span></div>
    <div class="gate-card"><span class="gate-k">May bet</span>
      <span class="gate-v">{"yes" if authority.may_bet else "no"}</span></div>
    <div class="gate-card"><span class="gate-k">Gates met</span>
      <span class="gate-v">{len(satisfied)} / {len(auth.REQUIRED_GATES)}</span></div>
    <div class="gate-card"><span class="gate-k">Spread &lambda;</span>
      <span class="gate-v">{forecast.SPREAD_LAMBDA:.3f}</span></div>
  </div>
  {_tiles()}
  <div class="tablewrap"><table class="gates">
    <thead><tr><th></th><th>Production gate</th></tr></thead>
    <tbody>{rows}</tbody></table></div>
  <p class="note">{e(authority.evidence)}</p>
</section>"""


def _board_section(slate) -> str:
    rows_by_key = {f"{teams.canonical(r['away_team'])}@{teams.canonical(r['home_team'])}": r
                   for r in slate.games}
    board = build_board(slate, rows_by_key=rows_by_key)
    priced = sum(1 for p in slate.projections if p.market_margin is not None)
    return f"""
<section id="board">
  <div class="sec-head">
    <span class="kicker">Slate &middot; 02</span>
    <h2>Week {slate.week} board</h2>
    <p class="blurb">Projected scores are the <b>model&rsquo;s</b>, built from its own margin
    and total &mdash; not from the published margin, which at &lambda;&nbsp;=&nbsp;0 is just the
    market wearing the model&rsquo;s label. Each card shows the market number beside it so the
    disagreement is visible; that disagreement is reported as a <b>gap</b>, never an edge.
    The <b>Picks</b> counter counts {board.picks} verified sportsbook market prices across
    {priced} of {len(slate.games)} games &mdash; it is not a count of recommendations, and
    this authority permits none.</p>
  </div>
  {board_html(board)}
</section>"""


_FAMILY = {"spread": "Spreads", "total": "Totals", "prop": "Player props"}


GATE_MIN_PICKS = 200
BREAKEVEN = 0.5238


def _gate_line(record: dict) -> str:
    """Progress toward the evidence bar for calling these picks an edge."""
    wins = sum((record.get(f) or {}).get("win", 0) for f in ("spread", "total"))
    losses = sum((record.get(f) or {}).get("loss", 0) for f in ("spread", "total"))
    n = wins + losses
    if not n:
        return (f"Evidence bar: {GATE_MIN_PICKS} graded spread/total picks with a 95% "
                f"win-rate interval above {BREAKEVEN:.1%}. None graded yet.")
    rate, z = wins / n, 1.96
    lower = ((rate + z * z / (2 * n) - z * ((rate * (1 - rate) + z * z / (4 * n)) / n) ** 0.5)
             / (1 + z * z / n))
    met = n >= GATE_MIN_PICKS and lower > BREAKEVEN
    return (f"Evidence bar: {n} of {GATE_MIN_PICKS} graded picks, win rate {rate:.1%} "
            f"(95% lower bound {lower:.1%} vs {BREAKEVEN:.1%} breakeven) - "
            + ("met." if met else "not met; these stay research picks."))


def _picks_block(picks: list, record: dict) -> str:
    """Graded picks, each with the angle that produced it, and their season record."""
    bits = []
    for family in ("spread", "total", "prop"):
        r = record.get(family)
        if r and (r["win"] + r["loss"] + r["push"]):
            clv = f", mean CLV {r['mean_clv']:+.2f}" if r.get("mean_clv") is not None else ""
            bits.append(f"{_FAMILY[family]} {r['win']}-{r['loss']}-{r['push']} "
                        f"({r.get('units', 0.0):+.1f}u{clv})")
    line = " · ".join(bits) if bits else "no best bets graded yet this season"
    groups = []
    for family in ("spread", "total", "prop"):
        rows = [p for p in picks if p.family == family]
        if not rows:
            continue
        cards = "".join(
            f'''<article class="bb"><div class="bb-head">
<span class="bb-pick">{e(p.selection)}</span>
<span class="bb-price">{p.price:+d}</span></div>
<div class="bb-meta">{e(p.away)} @ {e(p.home)} · model {p.model_number:g} vs book {p.book_number:g}
 · gap {(f"{p.edge:.1f} pts" if family != "prop" else f"+{p.edge:.0%} vs book")}
 · model view {p.probability:.0%}</div>
<p class="bb-angle"><b>The angle:</b> {e(p.angle)}</p></article>'''
            for p in rows)
        groups.append(f'<h3 class="bb-family">{_FAMILY[family]}</h3>'
                      f'<div class="bb-list">{cards}</div>')
    body = "".join(groups) or (
        '<p class="dim">No pick clears its market&rsquo;s measured skill this week.</p>')
    return (f'<div class="bb-wrap"><p class="blurb"><b>Season record of these picks:</b> '
            f'{e(line)}. Every probability is priced on its market&rsquo;s measured skill '
            "against the closing line (calibration.py): spreads and totals have shown none, so "
            "they publish no picks however large the gap; props publish with their record. "
            f"{e(_gate_line(record))}</p>{body}</div>")


def _slips_section(plan: dict | None, record: dict) -> str:
    """The weekly pick'em slips, the rules behind them, and their graded record."""
    if not plan or not plan.get("slips"):
        return ""
    est = plan.get("estimates") or {}
    legs = record.get("legs") or {}
    season_line = (f"{record.get('graded_weeks', 0)} graded weeks, legs {legs.get('win', 0)}-"
                   f"{legs.get('loss', 0)}, paid ${record.get('paid', 0):,.0f} on "
                   f"${record.get('staked', 0):,.0f}" if record.get("graded_weeks") else
                   "first week on the ledger")
    rows = []
    for n, slip in enumerate(plan["slips"], start=1):
        picks = "".join(
            f'<li><b>{e(leg["label"])}</b> <span class="dim">{e(leg["team"])} '
            f'{e(leg["position"])} &middot; proj {leg["projection"]:g} &middot; '
            f'{leg["probability"]:.0%} &middot; market {leg["market_record"][0]}-'
            f'{leg["market_record"][1] - leg["market_record"][0]}</span></li>'
            for leg in slip["legs"])
        rows.append(f'<article class="bb"><div class="bb-head"><span class="bb-pick">'
                    f'Slip {n}</span><span class="bb-price">${slip["stake"]:g} '
                    f'{e(plan["format"])}</span></div><ul class="slip-legs">{picks}</ul></article>')
    excluded = ", ".join(f"{k} {v}" for k, v in sorted((plan.get("excluded") or {}).items(),
                                                          key=lambda kv: -kv[1]))
    return f"""
<section id="prop-slips">
  <div class="sec-head">
    <span class="kicker">Weekly report &middot; 03b</span>
    <h2>Pick&rsquo;em slips</h2>
    <p class="blurb">{plan["entries"]} &times; ${plan["stake"]:g} {e(plan["format"])}, chosen to
    clear a ${plan["target"]:g} payout: estimated {est.get("p_payout_above_target", 0):.0%}
    to clear it, {est.get("p_zero", 0):.0%} to pay nothing, ${est.get("expected_payout", 0):,.0f}
    expected. Legs come only from markets with a record, starters with two games of history,
    no role expansion, no line moved against the pick, no recent form against it.
    Season: {e(season_line)}.</p>
    <p class="dim">Dropped this week: {e(excluded)}. {e(plan.get("note", ""))}</p>
  </div>
  <div class="bb-list">{"".join(rows)}</div>
</section>"""


def _sharp_section(spots: list, record: dict, week: int) -> str:
    """Where the money runs ahead of the tickets, and how the line has moved."""
    bits = []
    for family, label in (("spread", "Spreads"), ("total", "Totals")):
        r = record.get(family)
        if r and (r["win"] + r["loss"] + r["push"]):
            clv = f", mean CLV {r['mean_clv']:+.2f}" if r.get("mean_clv") is not None else ""
            bits.append(f"{label} {r['win']}-{r['loss']}-{r['push']} ({r['units']:+.1f}u{clv})")
    line = " · ".join(bits) if bits else "no sharp spots graded yet this season"
    cards = []
    for s in spots:
        moved = ("&ndash;" if s.open_line is None else
                 f"{s.open_line:+g} &rarr; {s.line:+g}" if s.family == "spread" else
                 f"{s.open_line:g} &rarr; {s.line:g}")
        flags = []
        if s.reverse:
            flags.append("reverse line move")
        if s.model_agrees is not None:
            flags.append("model agrees" if s.model_agrees else "model disagrees")
        cards.append(
            f'''<article class="bb"><div class="bb-head">
<span class="bb-pick">{e(s.selection)}</span>
<span class="bb-price">concentration {s.concentration:.0f}</span></div>
<div class="bb-meta">{e(s.away)} @ {e(s.home)} · {s.handle_pct:.0f}% of money / {s.bets_pct:.0f}%
 of bets · line {moved}{" · " + e(", ".join(flags)) if flags else ""}</div>
<p class="bb-angle">{e(s.note)}</p></article>''')
    body = "".join(cards) or (
        '<p class="dim">No game has money running 10+ points ahead of its tickets yet.</p>')
    return f"""
<section id="sharp">
  <div class="sec-head">
    <span class="kicker">Market &middot; 03b</span>
    <h2>Week {week} sharp money &amp; line moves</h2>
    <p class="blurb">DraftKings&rsquo; public splits: where the share of money runs well ahead
    of the share of bets, ranked with how far the line has moved toward that side since the
    ledger first logged it. <b>Season record of these spots:</b> {e(line)}. Market
    observations, not model picks.</p>
  </div>
  <div class="bb-list">{body}</div>
</section>"""


def _best_bets_section(slate, picks: list | None = None, record: dict | None = None) -> str:
    report = recommendations.build_report(slate, limit=10)

    def game_rows(rows: list[dict], *, total: bool = False) -> str:
        output = []
        for rank, row in enumerate(rows[:5], start=1):
            market = row["market"] if total else e(str(row["market"]))
            season = row.get("season_only")
            flag = (' <span class="pill warn">signals disagree</span>'
                    if row.get("conflicts") else "")
            output.append(
                f'<tr><td class="rank">{rank}</td><td><b>{e(row["selection"])}</b> '
                f'<span class="dim">{e(row["game"])}</span>{flag}</td>'
                f'<td class="num">{market}</td><td class="num">{e(str(row["model"]))}</td>'
                f'<td class="num">{"&ndash;" if season is None else e(str(season))}</td>'
                f'<td class="num score">{row["gap"]:.1f}</td>'
                f'<td class="report-reason">{e(row["reason"])}</td></tr>'
            )
        return "".join(output)

    matchup_rows = []
    for rank, row in enumerate(report["best_team_matchups"][:8], start=1):
        matchup_rows.append(
            f'<tr><td class="rank">{rank}</td><td><b>{e(row["team"])}</b> vs '
            f'{e(row["opponent"])}</td><td class="num">{row["pass_attempt_delta"]:+.1f}</td>'
            f'<td class="num">{row["carry_delta"]:+.1f}</td>'
            f'<td class="num">{row["pass_efficiency_delta"]:+.3f}</td>'
            f'<td class="num">{row["rush_efficiency_delta"]:+.3f}</td>'
            f'<td class="report-reason">{e(row["reason"])}</td></tr>'
        )

    return f"""
<section id="best-bets">
  <div class="sec-head">
    <span class="kicker">Weekly report &middot; 03</span>
    <h2>Best bets, props &amp; matchup advantages</h2>
    <p class="blurb"><b>{e(report['label'])}</b>. This section ranks the model&rsquo;s strongest
    disagreements and scheme advantages; it does not override the {e(report['authority'])}
    authority gate. {e(report['method'])}</p>
    <div class="prop-meta"><span class="pill warn">may bet: {str(report['may_bet']).lower()}</span>
    </div>
  </div>
  {_picks_block(picks or [], (record or {}).get("best_bets") or {})}
  <details class="prop-group" open><summary>Spread gaps (not picks: the spread model
    has shown no skill against the close)
    <span>{len(report['top_spreads'])} ranked</span></summary><div class="tablewrap">
    <table class="pr prop-table"><thead><tr><th>#</th><th>Gap / game</th>
    <th class="num">Market</th><th class="num">Model</th><th class="num">2026 only</th>
    <th class="num">Gap</th><th>What produces the gap, and what points the other way</th>
    </tr></thead>
    <tbody>{game_rows(report['top_spreads'])}</tbody>
    </table></div></details>
  <details class="prop-group" open><summary>Total gaps (not picks: the total model
    has shown no skill against the close)
    <span>{len(report['top_totals'])} ranked</span></summary><div class="tablewrap">
    <table class="pr prop-table"><thead><tr><th>#</th><th>Gap / game</th>
    <th class="num">Market</th><th class="num">Model</th><th class="num">2026 only</th>
    <th class="num">Gap</th><th>What produces the gap, and what points the other way</th>
    </tr></thead><tbody>
    {game_rows(report['top_totals'], total=True)}</tbody>
    </table></div></details>
  <details class="prop-group"><summary>Best team scheme matchups
    <span>{len(report['best_team_matchups'])} ranked</span></summary><div class="tablewrap">
    <table class="pr prop-table"><thead><tr><th>#</th><th>Offense</th>
    <th class="num">Pass att Δ</th><th class="num">Carry Δ</th>
    <th class="num">Pass eff Δ</th><th class="num">Rush eff Δ</th><th>Explanation</th></tr></thead>
    <tbody>{''.join(matchup_rows)}</tbody></table></div></details>
</section>"""


def _prop_value(player, key: str, *, places: int = 1, percent: bool = False) -> str:
    value = player.metrics.get(key)
    if value is None:
        return '<td class="num dim">&ndash;</td>'
    shown = f"{value * 100:.0f}%" if percent else f"{value:.{places}f}"
    from . import prop_distributions

    dist = prop_distributions.for_player(player, key)
    band = (f'<small class="dim">{dist["p10"]:g}&ndash;{dist["p90"]:g}</small>'
            if dist and not percent else "")
    return f'<td class="num">{shown}{band}</td>'


def _player_intelligence(player) -> str:
    info = getattr(player, "intelligence", {})
    override = (getattr(player, "scheme_context", None) or {}).get("matchup_override") or {}
    if not info and not override.get("multipliers"):
        return ""
    info = info or {}
    lines = [f"Current team stint: {info.get('current_stint_games', 0)} games; "
             f"opportunity variation over {info.get('stability_window_games', 0)} appearances: "
             f"{info.get('recent_opportunity_cv', 0):.0%}."]
    for key in ("passing_yards", "rushing_yards", "receiving_yards", "targets", "carries"):
        trend = info.get("regression_progression", {}).get(key)
        if trend:
            lines.append(f"{key.replace('_', ' ')}: {trend['label']}; recent "
                         f"{trend['recent_mean']:g}, forecast {trend['forecast_mean']:g}.")
    if info.get("expected_completion_rate") is not None:
        lines.append(f"Observed conversion {info['observed_completion_rate']:.1%}; "
                     f"opportunity-based expectation {info['expected_completion_rate']:.1%}. "
                     "The difference can include repeatable player skill.")
    parts = getattr(player, "forecast_components", {})
    changes = []
    for key, component in parts.items():
        delta = component["final_mean"] - component["structural_mean"]
        if abs(delta) >= (0.1 if key == "anytime_td_probability" else 0.5):
            changes.append(f"{key.replace('_', ' ')}: {delta:+.1f} fitted adjustment")
    if changes:
        lines.append("; ".join(changes[:3]) + ".")
    if override.get("multipliers"):
        applied = ", ".join(f"{k.replace('_', ' ')} ×{v:.2f}"
                            for k, v in sorted(override["multipliers"].items()))
        lines.append(
            f"Matchup override applied ({applied}). These are hand-entered for this "
            "game from outside analysis, not fitted and not reproducible by any script "
            "here. Divide by the factor to recover the model's own projection.")
    lines.extend(info.get("warnings", []))
    content = "".join(f"<p>{e(line)}</p>" for line in lines)
    return ('<details class="prop-intelligence"><summary>Role, regression &amp; process</summary>'
            f'{content}</details>')


def _player_line_comparisons(slate) -> str:
    from . import prop_intelligence

    comparisons = prop_intelligence.quote_comparisons(slate)
    if not comparisons:
        return ""
    rows = []
    for row in comparisons:
        band = (f"{row['p10']:g}&ndash;{row['p90']:g}" if row["p10"] is not None else "&ndash;")
        median = f"{row['model_median']:g}" if row["model_median"] is not None else "&ndash;"
        over = row.get("over_price")
        under = row.get("under_price")
        prices = (f"{over:+g} / {under:+g}" if over is not None and under is not None
                  else "not supplied")
        stability = row["predictability"].get("label", "limited evidence")
        rows.append(
            f'<tr><td>{e(row["player"])}</td><td>{e(row["team"])} vs {e(row["opponent"])}</td>'
            f'<td>{e(row["market"])}</td><td class="num">{row["line"]:g}</td>'
            f'<td class="num">{row["model_mean"]:g}</td><td class="num">{median}</td>'
            f'<td class="num">{band}</td><td>{e(stability)}</td>'
            f'<td>{e(str(row["book"]))}<small>{e(prices)}</small></td></tr>'
        )
    return (
        '<details class="prop-group"><summary>Posted prop lines &amp; projection ranges '
        f'<span>{len(rows)} comparisons</span></summary>'
        '<p class="blurb">Every matched posted line, ordered by modelled predictability. '
        'Means and medians differ for skewed outcomes. V3 has its own outcome validation; '
        'quote-specific betting calibration is pending. Missing prices remain unavailable.</p>'
        '<div class="tablewrap"><table class="pr prop-table"><thead><tr>'
        '<th>Player</th><th>Game</th><th>Stat</th><th>Line</th><th>Mean</th>'
        '<th>Median</th><th>10&ndash;90%</th><th>Predictability</th><th>Book / O-U prices</th>'
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div></details>'
    )


def _player_identity(player) -> str:
    detail = f"{player.team} {player.position}{player.depth_rank}"
    if player.injury_status:
        detail += f" · {player.injury_status}"
    return (
        '<td class="team prop-player"><span class="tname">'
        f'{_logo(player.team, 20)}<b>{e(player.player_name)}</b>'
        f'<span class="dim">{e(detail)}</span></span></td>'
    )


def _player_section(slate) -> str:
    status = slate.player_status or {}
    if not slate.player_projections:
        content = '<div class="empty">No active player projections are available.</div>'
    else:
        configs = {
            "QB": (
                ("Att", "Comp", "Pass yd", "Pass TD", "INT", "Rush yd"),
                ("pass_attempts", "completions", "passing_yards", "passing_tds",
                 "interceptions", "rushing_yards"),
            ),
            "RB": (
                ("Car", "Rush yd", "Tgt", "Rec", "Rec yd", "TD"),
                ("carries", "rushing_yards", "targets", "receptions",
                 "receiving_yards", "anytime_td_probability"),
            ),
            "WR": (
                ("Tgt", "Rec", "Rec yd", "TD"),
                ("targets", "receptions", "receiving_yards",
                 "anytime_td_probability"),
            ),
            "TE": (
                ("Tgt", "Rec", "Rec yd", "TD"),
                ("targets", "receptions", "receiving_yards",
                 "anytime_td_probability"),
            ),
            "K": (
                ("FG att", "FG made", "PAT", "Kick pts"),
                ("fg_attempts", "fg_made", "pat_made", "kicking_points"),
            ),
        }
        blocks = []
        for position, (labels, fields) in configs.items():
            players = [p for p in slate.player_projections if p.position == position]
            rows = []
            for player in players:
                role_title = e(player.role_reason, quote=True)
                role = (
                    f'<td title="{role_title}"><span class="prop-role">'
                    f'{e(player.role_continuity)}</span>'
                    f'<small>{player.history_games} hist g</small>'
                    f'{_player_intelligence(player)}</td>'
                )
                cells = "".join(
                    _prop_value(player, field, percent=field == "anytime_td_probability")
                    for field in fields
                )
                scheme = player.scheme_context or {}
                # A hand-entered override writes into scheme_context too, so the
                # presence of the dict no longer implies a scheme read -- without
                # this check an overridden player with no scheme data rendered a
                # fabricated "0% M / 0% Z".
                has_scheme = any(
                    key in scheme for key in
                    ("expected_man_rate", "expected_zone_rate",
                     "target_multiplier", "pass_attempt_delta"))
                if has_scheme:
                    man = float(scheme.get("expected_man_rate") or 0.0)
                    zone = float(scheme.get("expected_zone_rate") or 0.0)
                    if position in {"RB", "WR", "TE"}:
                        response = f"target ×{float(scheme.get('target_multiplier') or 1):.2f}"
                    elif position == "QB":
                        response = f"att {float(scheme.get('pass_attempt_delta') or 0):+.1f}"
                    else:
                        response = "context only"
                    scheme_cell = (
                        f'<td><span class="prop-role">{man:.0%} M / {zone:.0%} Z</span>'
                        f'<small class="dim">{e(response)}</small></td>'
                    )
                else:
                    scheme_cell = '<td class="dim">unavailable</td>'
                # Every projection on this row has already been scaled. Saying so
                # on the row is the difference between a number that quietly moved
                # and one a reader can audit.
                override = scheme.get("matchup_override") or {}
                if override.get("multipliers"):
                    shown = ", ".join(
                        f"{key.replace('_', ' ')} ×{factor:.2f}"
                        for key, factor in sorted(override["multipliers"].items()))
                    scheme_cell = scheme_cell[:-len("</td>")] + (
                        f'<small class="prop-override">override {e(shown)}</small></td>')
                primary = {"QB": "pass_attempts", "RB": "carries", "WR": "targets",
                           "TE": "targets", "K": "fg_attempts"}[position]
                predictability = getattr(player, "predictability", {}).get(primary, {})
                stability = predictability.get("label", player.confidence)
                rows.append(
                    f'<tr>{_player_identity(player)}'
                    f'<td>{e(player.opponent)} {"home" if player.home else "away"}</td>'
                    f'{role}{scheme_cell}{cells}<td><span class="conf-{e(player.confidence)}">'
                    f'{e(stability)}</span></td></tr>'
                )
            headers = "".join(f'<th class="num">{e(label)}</th>' for label in labels)
            open_attr = " open" if position == "QB" else ""
            blocks.append(
                f'<details class="prop-group"{open_attr}><summary>{position} projections '
                f'<span>{len(players)} players</span></summary><div class="tablewrap">'
                f'<table class="pr prop-table"><thead><tr><th>Player</th><th>Game</th>'
                f'<th>Role evidence</th><th>Scheme</th>{headers}'
                f'<th>Predictability</th></tr></thead>'
                f'<tbody>{"".join(rows)}</tbody></table></div></details>'
            )
        content = "".join(blocks)
    depth_as_of = status.get("depth_chart_as_of") or "unavailable"
    injury = status.get("injury_report") or "unavailable"
    return f"""
<section id="players">
  <div class="sec-head">
    <span class="kicker">Players &middot; 03</span>
    <h2>Offensive player &amp; kicker projections</h2>
    <p class="blurb">Next-game centres for <b>QB, RB, WR, TE and K</b>. The current active
    roster and each club's pre-kickoff depth chart set the role. Usage comes from the current
    team stint; player skill can transfer. Opportunity, sustainable conversion, scoring-area
    work and individual schematic response are measured separately. Corrections must improve
    later-game forecasts before they change the number. The smaller figures beneath each mean
    are its empirical <b>10th&ndash;90th percentile range</b>; predictability reflects that range
    and recent role stability. Expand a player's process notes for regression/progression
    evidence. Team opportunity pools remain reconciled. Game lines condition game script;
    player-prop lines do not set the projections. These are <b>not sportsbook player lines</b>.</p>
    <div class="prop-meta">
      <span class="pill">{int(status.get('players_projected') or 0)} players</span>
      <span class="pill">{int(status.get('teams_covered') or 0)}/32 teams</span>
      <span class="pill">roster week {int(status.get('active_roster_week') or 0)}</span>
      <span class="pill dim">depth {e(str(depth_as_of))}</span>
      <span class="pill dim">injuries: {e(str(injury))}</span>
    </div>
  </div>
  {content}
  {_player_line_comparisons(slate)}
</section>"""


def _scheme_section(slate) -> str:
    status = slate.scheme_status or {}
    profiles = slate.scheme_profiles or {}
    matchups = slate.scheme_matchups or {}
    if not profiles:
        return """
<section id="scheme"><div class="sec-head"><span class="kicker">Scheme matrix</span>
<h2>Scheme data unavailable</h2></div></section>"""

    matchup_rows = []
    for (team, opponent), matchup in sorted(matchups.items()):
        top_coverage = max(
            matchup.expected_coverages,
            key=matchup.expected_coverages.get,
            default="unavailable",
        ).replace("_", " ")
        multipliers = matchup.target_multipliers
        matchup_rows.append(
            f'<tr><td class="team"><span class="tname">{_logo(team)}<b>{e(team)}</b>'
            f'<span class="dim">vs {e(opponent)}</span></span></td>'
            f'<td class="num">{matchup.neutral_pass_rate:.1%}</td>'
            f'<td class="num">{matchup.expected_man_rate:.1%}</td>'
            f'<td class="num">{matchup.expected_zone_rate:.1%}</td>'
            f'<td>{e(top_coverage)}</td>'
            f'<td class="num">{matchup.expected_motion_rate:.1%}</td>'
            f'<td class="num">{matchup.expected_play_action_rate:.1%}</td>'
            f'<td class="num">{matchup.expected_blitz_rate:.1%}</td>'
            f'<td class="num">{matchup.expected_pressure_rate:.1%}</td>'
            f'<td class="num">{multipliers.get("RB", 1.0):.2f}×</td>'
            f'<td class="num">{multipliers.get("WR", 1.0):.2f}×</td>'
            f'<td class="num">{multipliers.get("TE", 1.0):.2f}×</td>'
            f'<td class="num">{matchup.pass_attempt_delta:+.1f}</td>'
            f'<td class="num">{matchup.pass_efficiency_delta:+.2f}</td>'
            f'<td><span class="conf-{e(matchup.confidence)}">'
            f'{e(matchup.confidence)}</span></td></tr>'
        )

    offense_rows = []
    defense_rows = []
    for team, profile in sorted(profiles.items()):
        offense = profile.offense
        defense = profile.defense
        offense_rows.append(
            f'<tr><td class="team"><span class="tname">{_logo(team)}<b>{e(team)}</b>'
            f'<span class="dim">{e(profile.staff_continuity)}</span></span></td>'
            f'<td class="num">{offense.get("neutral_pass_rate", 0):.1%}</td>'
            f'<td class="num">{offense.get("personnel_11_rate", 0):.1%}</td>'
            f'<td class="num">{offense.get("personnel_12_rate", 0):.1%}</td>'
            f'<td class="num">{offense.get("personnel_21_rate", 0):.1%}</td>'
            f'<td class="num">{offense.get("formation_shotgun_rate", 0):.1%}</td>'
            f'<td class="num">{offense.get("formation_under_center_rate", 0):.1%}</td>'
            f'<td class="num">{offense.get("motion_rate", 0):.1%}</td>'
            f'<td class="num">{offense.get("play_action_rate", 0):.1%}</td>'
            f'<td class="num">{offense.get("rpo_rate", 0):.1%}</td>'
            f'<td class="num">{offense.get("pass_epa_man", 0):+.2f}</td>'
            f'<td class="num">{offense.get("pass_epa_zone", 0):+.2f}</td>'
            f'<td class="num">{offense.get("run_gap_guard_rate", 0):.0%}/'
            f'{offense.get("run_gap_tackle_rate", 0):.0%}/'
            f'{offense.get("run_gap_end_rate", 0):.0%}</td></tr>'
        )
        coverage_keys = (
            "cover_0", "cover_1", "cover_2", "cover_3", "cover_4", "cover_6",
            "cover_2_man",
        )
        top = max(
            coverage_keys,
            key=lambda key: defense.get(key + "_rate", 0.0),
        )
        defense_rows.append(
            f'<tr><td class="team"><span class="tname">{_logo(team)}<b>{e(team)}</b>'
            f'<span class="dim">{profile.coverage_samples} coverage plays</span></span></td>'
            f'<td class="num">{defense.get("man_rate", 0):.1%}</td>'
            f'<td class="num">{defense.get("zone_rate", 0):.1%}</td>'
            f'<td>{e(top.replace("_", " "))} '
            f'<span class="dim">{defense.get(top + "_rate", 0):.0%}</span></td>'
            f'<td class="num">{defense.get("blitz_rate", 0):.1%}</td>'
            f'<td class="num">{defense.get("pressure_rate", 0):.1%}</td>'
            f'<td class="num">{defense.get("avg_box", 0):.2f}</td>'
            f'<td class="num">{defense.get("personnel_base_rate", 0):.1%}</td>'
            f'<td class="num">{defense.get("personnel_nickel_rate", 0):.1%}</td>'
            f'<td class="num">{defense.get("personnel_dime_rate", 0):.1%}</td>'
            f'<td class="num">{defense.get("pass_epa_man", 0):+.2f}</td>'
            f'<td class="num">{defense.get("pass_epa_zone", 0):+.2f}</td></tr>'
        )

    pbp_seasons = ", ".join(str(value) for value in status.get("pbp_source_seasons", []))
    participation_seasons = ", ".join(
        str(value) for value in status.get("participation_source_seasons", [])
    )
    charting_seasons = ", ".join(
        str(value) for value in status.get("charting_source_seasons", [])
    )
    observed = len(status.get("observed") or [])
    proxies = len(status.get("proxies") or [])
    return f"""
<section id="scheme">
  <div class="sec-head">
    <span class="kicker">Scheme intelligence &middot; 04</span>
    <h2>Tendencies, coverage response &amp; personnel</h2>
    <p class="blurb">A point-in-time matchup layer built from play-level distributions,
    not fixed team labels. Rates decay with age, shrink toward the league mean, and are
    discounted after a head-coach change. Offensive EPA versus man and zone is matched to
    the opponent&rsquo;s coverage mix; position target response then changes <b>allocation
    inside the same reconciled team target pool</b>. Adjustments are bounded and feed the
    player projections only&mdash;the audited spread model remains untouched.</p>
    <div class="prop-meta">
      <span class="pill">{len(profiles)}/32 profiles</span>
      <span class="pill">PBP {e(pbp_seasons or 'unavailable')}</span>
      <span class="pill">coverage/personnel {e(participation_seasons or 'unavailable')}</span>
      <span class="pill">FTN concepts {e(charting_seasons or 'unavailable')}</span>
      <span class="pill">{observed} observed families</span>
      <span class="pill">{proxies} labelled proxies</span>
      <span class="pill warn">blocking family unavailable</span>
    </div>
    <p class="scheme-boundary"><b>Data boundary:</b> formation, personnel, box count,
    man/zone, coverage family, pressure, motion, play action, RPO and screens are directly
    charted. Run direction and guard/tackle/end are run-point proxies. The public source has
    no zone/gap/power/man offensive-line blocking field, so the model does not invent one.
    Participation coverage/personnel is an offseason release and its source season is shown.</p>
  </div>
  <details class="prop-group" open><summary>This week&rsquo;s response matrix
    <span>{len(matchups)} team matchups</span></summary><div class="tablewrap">
    <table class="pr prop-table"><thead><tr><th>Offense</th><th class="num">Neutral pass</th>
    <th class="num">Man</th><th class="num">Zone</th><th>Top family</th>
    <th class="num">Motion</th><th class="num">Play act</th>
    <th class="num">Blitz</th><th class="num">Pressure</th>
    <th class="num">RB tgt</th><th class="num">WR tgt</th><th class="num">TE tgt</th>
    <th class="num">Pass att Δ</th><th class="num">Pass eff Δ</th><th>Confidence</th>
    </tr></thead><tbody>{''.join(matchup_rows)}</tbody></table></div></details>
  <details class="prop-group"><summary>Offensive tendency profiles
    <span>{len(offense_rows)} teams</span></summary><div class="tablewrap">
    <table class="pr prop-table"><thead><tr><th>Team / continuity</th>
    <th class="num">Ntrl pass</th><th class="num">11</th><th class="num">12</th>
    <th class="num">21</th><th class="num">Gun</th><th class="num">Under ctr</th>
    <th class="num">Motion</th><th class="num">Play act</th><th class="num">RPO</th>
    <th class="num">EPA man</th><th class="num">EPA zone</th>
    <th class="num">Run G/T/E</th></tr></thead>
    <tbody>{''.join(offense_rows)}</tbody></table></div></details>
  <details class="prop-group"><summary>Defensive tendency &amp; response profiles
    <span>{len(defense_rows)} teams</span></summary><div class="tablewrap">
    <table class="pr prop-table"><thead><tr><th>Team / sample</th>
    <th class="num">Man</th><th class="num">Zone</th><th>Top coverage</th>
    <th class="num">Blitz</th><th class="num">Pressure</th><th class="num">Avg box</th>
    <th class="num">Base</th><th class="num">Nickel</th><th class="num">Dime</th>
    <th class="num">EPA man</th><th class="num">EPA zone</th></tr></thead>
    <tbody>{''.join(defense_rows)}</tbody></table></div></details>
</section>"""


def _ratings_section(slate, outlooks) -> str:
    wins_by_team = {o.team: o.projected_wins for o in outlooks}
    table = ratings.rank_table(slate.table)
    span = max((abs(value) for _, _, value in table), default=1.0) or 1.0
    rows = []
    for rank, team, value in table:
        form = slate.forms.get(team)
        offense = matrix.offense_index(form) if form else None
        defense = matrix.defense_index(form) if form else None
        efficiency = matrix.efficiency_rating(form) if form else None
        meta = teams.get(team)
        width = min(abs(value) / span, 1.0) * 50.0
        offset = 50.0 if value >= 0 else 50.0 - width
        tone = "rb-pos" if value >= 0 else "rb-neg"
        projected = wins_by_team.get(team)
        rows.append(
            f'<tr><td class="rank">{rank}</td>'
            f'<td class="team"><span class="tname">{_logo(team)}'
            f'<b>{e(team)}</b><span class="dim">{e(meta.short)}</span></span></td>'
            f'<td class="dim">{e(meta.division)}</td>'
            f'<td class="num score">{value:+.2f}</td>'
            f'<td class="num">{_fmt(offense, 2)}</td>'
            f'<td class="num">{_fmt(defense, 2)}</td>'
            f'<td class="num eff">{_fmt(efficiency, 2)}</td>'
            f'<td class="num">{f"{projected:.1f}" if projected is not None else "&ndash;"}</td>'
            f'<td class="ratingbar"><div class="rb-track"><span class="rb-zero"></span>'
            f'<i class="{tone}" style="left:{offset:.1f}%;width:{width:.1f}%"></i>'
            f"</div></td></tr>")
    return f"""
<section id="ratings">
  <div class="sec-head">
    <span class="kicker">Ratings &middot; 04</span>
    <h2>Power ratings</h2>
    <p class="blurb">Two independent estimates of team strength, side by side. <b>Rating</b>
    is the opponent-adjusted scoring-margin solve: points relative to an average team on a
    neutral field, so the projected neutral margin is the difference of two ratings and the
    host adds {ratings.HOME_FIELD_POINTS:.2f}. <b>Off</b> and <b>Def</b> come from the separate
    matchup model, and <b>Eff</b> is exactly their sum. The two columns are <i>not</i> meant to
    be equal &mdash; the published margin is the 50/50 blend of them, and a team where they
    disagree sharply is a team whose record and whose per-play efficiency tell different
    stories, which is worth seeing rather than averaging away. <b>Proj W</b> is the mean of
    {divisions_mod.SIMULATIONS:,} simulated seasons over the real 2026 fixture list, not a
    league-average schedule.</p>
  </div>
  <div class="tablewrap"><table class="pr">
    <thead><tr><th>#</th><th>Team</th><th>Division</th><th class="num">Rating</th>
    <th class="num">Off</th><th class="num">Def</th><th class="num">Eff</th>
    <th class="num">Proj W</th><th>vs average</th></tr></thead>
    <tbody>{''.join(rows)}</tbody></table></div>
</section>"""


def _unit_table(slate, *, offense: bool) -> str:
    """One ranked unit table -- offence or defence -- with graded component rates."""
    prefix = "off" if offense else "def"
    index_of = matrix.offense_index if offense else matrix.defense_index
    entries = []
    for team, form in slate.forms.items():
        value = index_of(form)
        if value is not None:
            entries.append((value, team, form))
    entries.sort(reverse=True)

    populations = {
        stat: [getattr(form, f"{prefix}_{stat}") for _, _, form in entries]
        for stat in matrix.STATS
    }
    # Direction, per unit. An offence wants a high EPA and a low sack rate; a
    # defence wants the mirror, because `def_*` records what the OPPONENT did.
    better_high = {
        "epa": offense, "first_down": offense, "explosive": offense,
        "sack": not offense, "turnover": not offense,
    }
    rows = []
    for rank, (value, team, form) in enumerate(entries, start=1):
        cells = "".join(
            _chip(getattr(form, f"{prefix}_{stat}"), populations[stat],
                  higher_is_better=better_high[stat],
                  places=3, percent=stat != "epa")
            for stat in matrix.STATS
        )
        rows.append(
            f'<tr><td class="rank">{rank}</td>'
            f'<td class="team"><span class="tname">{_logo(team, 20)}<b>{e(team)}</b></span></td>'
            f'<td class="num score">{value:+.2f}</td>{cells}</tr>')
    title = "Offense" if offense else "Defense"
    # Headers are abbreviated because these two tables sit side by side; the full
    # meaning is in the section blurb and in each column's own sign convention.
    head = "EPA/pl" if offense else "EPA/pl a"
    first = "1st dn" if offense else "1st dn a"
    explosive = "Expl" if offense else "Expl a"
    sack = "Sack%" if offense else "Sack%"
    turnover = "Give%" if offense else "Take%"
    return f"""<div class="unit">
<div class="unit-h">{title} power ranking</div>
<div class="tablewrap"><table class="pr unit-tbl">
<thead><tr><th>#</th><th>Team</th><th class="num">Pts</th><th class="num">{head}</th>
<th class="num">{first}</th><th class="num">{explosive}</th><th class="num">{sack}</th>
<th class="num">{turnover}</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div></div>"""


def _units_section(slate) -> str:
    return f"""
<section id="units">
  <div class="sec-head">
    <span class="kicker">Units &middot; 05</span>
    <h2>Offensive &amp; defensive power rankings</h2>
    <p class="blurb"><b>Pts</b> is points per game above an average unit, on the same scale as
    the overall rating &mdash; an offence at +3.1 and a defence at +1.4 add to a +4.5 team, and
    they add exactly, because both come from the one matchup fit rather than from three models
    that disagree at the edges. Component rates are opponent-adjusted and coloured by league
    percentile. A defensive row records what <em>opponents</em> did, so a low EPA allowed and a
    high sack rate are both good defence; the colouring already accounts for that.</p>
  </div>
  <div class="units">{_unit_table(slate, offense=True)}{_unit_table(slate, offense=False)}</div>
</section>"""


def _division_card(name: str, members) -> str:
    rows = []
    for outlook in members:
        # Abbreviation only. The full nickname is the widest cell in the card and
        # it is what pushed the division grid past the viewport; the logo beside
        # the abbreviation already identifies the team.
        rows.append(
            f'<tr><td class="team"><span class="tname">{_logo(outlook.team, 20)}'
            f'<b>{e(outlook.team)}</b></span></td>'
            f'<td class="num">{outlook.projected_wins:.1f}&#8209;'
            f'{outlook.projected_losses:.1f}</td>'
            f'<td class="oddsbar"><div class="ob-track">'
            f'<i style="width:{outlook.win_division * 100:.1f}%"></i></div></td>'
            f'<td class="num score">{outlook.win_division:.0%}</td>'
            f'<td class="num dim">{outlook.make_playoffs:.0%}</td></tr>')
    champion = max(members, key=lambda o: o.win_division) if members else None
    crown = (f'<span class="dv-pick">{_logo(champion.team, 18)}'
             f'{e(champion.team)} &middot; {champion.win_division:.0%}</span>'
             if champion else "")
    return (f'<div class="dv"><div class="dv-h">{e(name)}{crown}</div>'
            f'<div class="dv-wrap"><table class="dv-tbl">'
            f'<thead><tr><th>Team</th><th class="num">Rec</th><th></th>'
            f'<th class="num">Div</th><th class="num">PO</th>'
            f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div></div>')


def _divisions_section(outlooks) -> str:
    grouped = divisions_mod.by_division(outlooks)
    cards = "".join(_division_card(name, members) for name, members in grouped.items()
                    if members)
    if not cards:
        cards = ('<div class="empty">No simulated season available &mdash; the schedule '
                 "feed returned no rateable games.</div>")
    return f"""
<section id="divisions">
  <div class="sec-head">
    <span class="kicker">Season &middot; 06</span>
    <h2>Projected division winners</h2>
    <p class="blurb">Every regular-season game on the real 2026 fixture list, replayed
    {divisions_mod.SIMULATIONS:,} times from the same margins the board publishes. Division
    ties are broken by head-to-head, then division record, then conference record, then a coin
    flip &mdash; the later NFL tiebreakers are not implemented, and ordering by power rating
    instead would quietly hand every tie to the favourite. Ratings do not change during a
    simulated season, nobody gets injured, and draws are independent, so these tails are
    thinner than reality&rsquo;s.</p>
    <p class="note"><b>Rec</b> is the mean simulated record, <b>Div</b> the chance of
    winning the division, <b>PO</b> the chance of reaching the playoffs. The bar is
    <b>Div</b> drawn to scale. Division chances sum to 100% within each division and
    playoff chances to seven per conference, by construction.</p>
  </div>
  <div class="dvs">{cards}</div>
</section>"""


def _disagreements_section(slate) -> str:
    """Every priced game ranked by how far the model sits from the closing line.

    The single most useful view on the page, and the one it was missing. A reader
    scanning sixteen cards cannot see which games the model actually has an
    opinion about; a ranked table answers that in one look.

    It ranks *disagreement*, not confidence. The model is 0.46 points worse than
    this line out of sample, so a wide gap is at least as likely to be the model
    missing something as the market being wrong -- which is why the column is
    headed Gap and the blurb says so rather than leaving it implied.
    """
    priced = [p for p in slate.projections if p.market_gap is not None]
    priced.sort(key=lambda p: -abs(p.market_gap))
    if not priced:
        return ""
    rows = []
    for rank, p in enumerate(priced, start=1):
        side = p.home if p.market_gap > 0 else p.away
        day = p.kickoff.split(" · ")[0] if p.kickoff else ""
        market_total = (f"{p.comparison_total:.1f}" if p.comparison_total is not None
                        else "&ndash;")
        rows.append(
            f'<tr><td class="rank">{rank}</td>'
            f'<td class="team"><span class="tname">{_logo(p.away, 20)}<b>{e(p.away)}</b>'
            f'<span class="dim">at</span>{_logo(p.home, 20)}<b>{e(p.home)}</b></span></td>'
            f'<td class="dim">{e(day)}</td>'
            f'<td class="num">{_handicap(p.model_margin, p.home, p.away)}</td>'
            f'<td class="num dim">{_handicap(p.comparison_margin, p.home, p.away)}</td>'
            f'<td class="num score">{e(side)} {abs(p.market_gap):.1f}</td>'
            f'<td class="num">{p.projected_total:.1f}</td>'
            f'<td class="num dim">{market_total}</td>'
            f'<td class="num">{_fmt(p.total_gap)}</td></tr>')
    widest = priced[0]
    lean = widest.home if widest.market_gap > 0 else widest.away
    return f"""
<section id="disagreements">
  <div class="sec-head">
    <span class="kicker">Disagreement &middot; 03</span>
    <h2>Where the model differs from the market</h2>
    <p class="blurb">All {len(priced)} priced games, widest disagreement first. The biggest is
    <b>{e(widest.away)} at {e(widest.home)}</b>, where the model is
    <b>{abs(widest.market_gap):.1f} points</b> on {e(lean)}. Read this as a map of where the
    model has an opinion, <b>not</b> as a card: measured time-forward it is 0.46 points worse
    than this line and covers 49.56% of exactly these disagreements, so a wide gap is at least
    as likely to be the model missing an injury as the market being wrong.</p>
  </div>
  <div class="tablewrap"><table class="pr">
    <thead><tr><th>#</th><th>Matchup</th><th>Day</th><th class="num">Model</th>
    <th class="num">DraftKings / benchmark</th><th class="num">Gap</th>
    <th class="num">Total</th><th class="num">DK / benchmark</th>
    <th class="num">Diff</th></tr></thead>
    <tbody>{"".join(rows)}</tbody></table></div>
</section>"""


def _seeds_section(outlooks) -> str:
    """The playoff field: seven per conference, ordered by how often each makes it."""
    if not outlooks:
        return ""
    blocks = []
    for conference in ("AFC", "NFC"):
        members = sorted((o for o in outlooks if o.conference == conference),
                         key=lambda o: -o.make_playoffs)
        if not members:
            continue
        rows = []
        for seed, outlook in enumerate(members, start=1):
            # The cut line is drawn where the field actually ends, so a reader
            # sees who is in and who is on the bubble without counting rows.
            cut = ' class="seed-cut"' if seed == divisions_mod.PLAYOFF_SPOTS + 1 else ""
            rows.append(
                f'<tr{cut}><td class="rank">{seed}</td>'
                f'<td class="team"><span class="tname">{_logo(outlook.team, 20)}'
                f'<b>{e(outlook.team)}</b></span></td>'
                f'<td class="dim">{e(outlook.division.split()[1])}</td>'
                f'<td class="num">{outlook.projected_wins:.1f}</td>'
                f'<td class="oddsbar"><div class="ob-track">'
                f'<i style="width:{outlook.make_playoffs * 100:.1f}%"></i></div></td>'
                f'<td class="num score">{outlook.make_playoffs:.0%}</td>'
                f'<td class="num dim">{outlook.win_division:.0%}</td>'
                f'<td class="num dim">{outlook.top_seed:.0%}</td></tr>')
        blocks.append(
            f'<div class="unit"><div class="unit-h">{conference} playoff field</div>'
            f'<div class="tablewrap"><table class="pr unit-tbl">'
            f'<thead><tr><th>#</th><th>Team</th><th>Div</th><th class="num">W</th>'
            f'<th>Playoff odds</th><th class="num">PO</th><th class="num">Div</th>'
            f'<th class="num">1st</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div></div>')
    return f"""
<section id="seeds">
  <div class="sec-head">
    <span class="kicker">Playoffs &middot; 07</span>
    <h2>Projected playoff field</h2>
    <p class="blurb">Seven teams per conference &mdash; four division winners and three wild
    cards &mdash; ordered by how often each reaches the field across
    {divisions_mod.SIMULATIONS:,} simulated seasons. The rule under the seventh row is the cut
    line. <b>PO</b> is the chance of reaching the playoffs, <b>Div</b> of winning the division,
    <b>1st</b> of taking the conference&rsquo;s top seed. Each conference&rsquo;s PO column
    sums to seven by construction.</p>
  </div>
  <div class="units">{"".join(blocks)}</div>
</section>"""


def _method_section() -> str:
    coefficients = "".join(
        f"<tr><td>{e(matrix.FEATURE_LABELS.get(k, k).replace('_', ' '))}</td>"
        f'<td class="num">{v:+.3f}</td></tr>'
        for k, v in matrix.COEFFICIENTS.items() if k in matrix.STATS)
    offense = "".join(f"<tr><td>{e(k.replace('_', ' '))}</td>"
                      f'<td class="num">{v:.4f}</td></tr>'
                      for k, v in matrix.OFFENSE_WEIGHTS.items())
    defense = "".join(f"<tr><td>{e(k.replace('_', ' '))}</td>"
                      f'<td class="num">{v:.4f}</td></tr>'
                      for k, v in matrix.DEFENSE_WEIGHTS.items())
    return f"""
<section id="methodology">
  <div class="sec-head">
    <span class="kicker">Method &middot; 08</span>
    <h2>How the numbers are built</h2>
    <p class="blurb">Performance below was remeasured on {EVIDENCE['games']:,} games.
    Coefficients are expanding-season; the frozen specification and hyperparameters were selected
    in the legacy LOSO study, so this is retrospective rather than a locked prospective trial.
    Reproduce with <code>python scripts/fit_matrix.py</code> and
    <code>python scripts/audit_regimes.py</code>.</p>
  </div>
  <div class="mth">
    <div class="mth-card"><div class="mth-h">The matchup model</div>
      <p>One fit produces everything: margin, total, scoreline and both unit rankings.
      It predicts the points <em>one</em> team scores, from that team&rsquo;s offence and its
      opponent&rsquo;s defence.</p>
      <pre><code>points(A vs B) = intercept
   + &Sigma; g&#8339; &middot; ( off&#8339;(A) + def&#8339;(B) )
   + home_field</code></pre>
      <p>Offence and defence share a coefficient because they measure the same per-play
      quantity from opposite sides. Given them free coefficients instead and
      <code>def_epa</code> fits <b>positive</b> &mdash; allowing more EPA per play
      &ldquo;improves&rdquo; the margin &mdash; because EPA and first-down rate correlate at
      r&nbsp;=&nbsp;0.83 and the pair splits the effect with opposite signs. The symmetric form
      costs 0.016 points of MAE and every sign it produces is the one football says it should
      be.</p>
      <table class="mth-tbl">{coefficients}
      <tr><td>Home field (fitted)</td>
      <td class="num">{matrix.COEFFICIENTS['home_field']:+.2f}</td></tr></table></div>

    <div class="mth-card"><div class="mth-h">Offense weights</div>
      <p>Standardised importance &mdash; |coefficient| &times; the spread of that rate across
      teams &mdash; normalised within the group.</p>
      <table class="mth-tbl">{offense}</table></div>

    <div class="mth-card"><div class="mth-h">Defense weights</div>
      <p>Not the offence table relabelled. The coefficients are shared; the spreads are not.
      Takeaways separate defences (0.222) more than giveaways separate offences (0.182), and
      EPA separates offences more than defences &mdash; the fitted version of an old scouting
      claim.</p>
      <table class="mth-tbl">{defense}</table></div>

    <div class="mth-card"><div class="mth-h">Power ratings</div>
      <p>Opponent-adjusted scoring margin, solved iteratively, home field removed before
      rating so a soft home schedule earns nothing.</p>
      <p>Margins pass through <code>cap &middot; tanh(margin / cap)</code>, but the cap barely
      matters here: 7.0% of NFL games are decided by 28+ against 36% in FBS, and the sweep moves
      MAE by 0.004 points from cap 17 to no cap at all. It is kept to bound a freak result, not
      because it contributes.</p>
      <table class="mth-tbl">
      <tr><td>Home field, rating path</td>
      <td class="num">{ratings.HOME_FIELD_POINTS:.2f}</td></tr>
      <tr><td>Blowout cap</td><td class="num">{ratings.BLOWOUT_CAP:.0f}</td></tr>
      <tr><td>Recency half-life</td>
      <td class="num">{ratings.RECENCY_HALFLIFE_WEEKS:.0f} wks</td></tr>
      <tr><td>Margin residual SD</td><td class="num">{ratings.MARGIN_SD:.2f}</td></tr></table>
      <p class="fine">Measured mean home margin is +2.06 (2021&ndash;2025). The rating path
      publishes 1.20 because the published margin is a 50/50 blend with the efficiency path,
      which carries its own fitted +1.74 &mdash; an effective
      <b>{(ratings.HOME_FIELD_POINTS + matrix.COEFFICIENTS['home_field']) / 2:.2f}</b>. Using
      the measured 2.06 here would double-count.</p></div>

    <div class="mth-card"><div class="mth-h">Totals &amp; scorelines</div>
      <p>The raw model total is over-dispersed &mdash; regressing actual on predicted gives a
      slope near 0.63 &mdash; so it is shrunk {1 - totals.TOTAL_SHRINK:.0%} toward the league
      mean, which lifts the slope to {EVIDENCE['total_slope']:.2f}.</p>
      <table class="mth-tbl">
      <tr><td>Past-only mean MAE</td><td class="num">{EVIDENCE['total_league_mean']:.4f}</td></tr>
      <tr><td>Model total</td><td class="num">{EVIDENCE['total_model']:.4f}</td></tr>
      <tr><td>Market total</td><td class="num">{EVIDENCE['total_market']:.4f}</td></tr>
      <tr><td>O/U on disagreements</td><td class="num">{EVIDENCE['ou_rate']:.2%}</td></tr>
      <tr><td>Total residual SD</td><td class="num">{totals.TOTAL_SD:.2f}</td></tr></table>
      <p class="fine">Scores are algebra: home = (total + margin) / 2. They inherit the error
      of <em>both</em> models, so read a scoreline as a centre of mass. A total marked
      <b>*</b> is the league mean, not a modelled figure.</p></div>

    <div class="mth-card"><div class="mth-h">Point-in-time</div>
      <p>A game in week <em>W</em> is forecast only from completed games before <em>W</em>,
      blended with earlier seasons on a shrinkage of
      {int(__import__("nflmodel.preseason", fromlist=["x"]).BLEND_K)} games. Coefficients are
      selected leave-one-season-out, so no scored season enters its own coefficient fit.
      The headline audit refits coefficients on earlier seasons and predicts the next,
      expanding from 2020 through 2025. It freezes the LOSO-selected 2026 hyperparameters;
      prospective proof comes from the shadow ledger. Both protocols are preserved.</p></div>

    <div class="mth-card"><div class="mth-h">Player projection layer</div>
      <p>QB, RB, WR, TE and kicker roles come from the active weekly roster and the latest
      depth chart dated before kickoff. A current depth change is treated as a mechanism;
      usage is estimated within the current team stint, and skill rates may transfer.
      Current opportunity stability, completion expectation, scoring-area work and individual
      schematic responses are separated from noisy outcomes. Only correction families that
      passed later-game selection change the mean. Receiver targets and backfield carries
      remain normalized to team opportunity pools.</p>
      <p class="fine">Player efficiency uses a {player_props.HALF_LIFE_WEEKS:.0f}-week
      half-life, Bayesian rate priors and opponent
      adjustments. DraftKings game lines condition team volume and scoring environment only;
      player-prop lines do not enter the forecast. Outcome ranges are fitted by position,
      statistic and role stability. The new model does not inherit the previous projection
      version's betting calibration.</p></div>

    <div class="mth-card"><div class="mth-h">Where this is weakest</div>
      <p>The model is 0.46 points behind the closing line in the strict time-forward audit,
      and the gap is
      <em>widest</em> late (weeks 10&ndash;18: +0.55) rather than early (weeks 1&ndash;4:
      +0.39). That is the opposite of the college case, and the reason is availability: by
      November the market is pricing injuries and roster news, while in September there is
      less of it to know. The model now reads one piece of it: a usual starting quarterback
      listed Out or Doubtful, or moved to a reserve list, costs his team
      {availability.QB_OUT_POINTS:.1f} points (fitted time-forward; on those games the
      model's error falls from 10.86 to 10.36 against the market's 9.92). Every other
      position is still unmodelled.</p>
      <p>Three families the inherited research prior asserted &mdash; early-down pass
      efficiency, red-zone conversion and special-teams field position &mdash; are not
      derivable from the weekly team box score and are <b>not</b> in the model. They were
      dropped rather than shipped as decorative weights.</p></div>
  </div>
</section>"""


def _footer(built_at: str) -> str:
    return f"""
<footer>
  <div class="wrap">
    <p><b>Chase Analytics &mdash; NFL Model</b> is analysis infrastructure, not betting advice.
    The model does not beat the closing market, its authority is RESEARCH_ONLY, and nothing
    here is a recommendation to wager. If gambling stops being fun, call 1-800-GAMBLER.</p>
    <p class="foot-links">
      <a href="https://github.com/Alphakiller1/nfl-model">Source</a><span>&middot;</span>
      <a href="https://alphakiller1.github.io/mlb-model/">MLB Model</a><span>&middot;</span>
      <a href="https://alphakiller1.github.io/wnba-edge-model/">WNBA Model</a><span>&middot;</span>
      <a href="https://alphakiller1.github.io/cfb-model/">CFB Model</a><span>&middot;</span>
      <a href="https://chase-analytics.com/">chase-analytics.com</a>
    </p>
    <p class="dim">Generated {e(built_at)} &middot; data from nflverse &middot;
    ratings, projections and division odds all derived from one fit.</p>
  </div>
</footer>"""


_AUTO_REFRESH_JS = r"""
(() => {
  const builtAt = __BUILT_AT__;
  const stateKey = 'nfl-dashboard-view:' + location.pathname;
  const detailsKey = el => (el.querySelector('summary')?.textContent || '').trim();
  try {
    const saved = JSON.parse(sessionStorage.getItem(stateKey) || 'null');
    if (saved) {
      const open = new Set(saved.open || []);
      document.querySelectorAll('details').forEach(el => {
        if (open.has(detailsKey(el))) el.open = true;
      });
      requestAnimationFrame(() => scrollTo(0, saved.y || 0));
      sessionStorage.removeItem(stateKey);
    }
  } catch (_) {}
  let checking = false;
  let lastCheck = 0;
  async function check() {
    if (checking || document.hidden || Date.now() - lastCheck < 10000) return;
    checking = true;
    lastCheck = Date.now();
    try {
      const url = new URL('./build.json', location.href);
      url.searchParams.set('freshness', String(Date.now()));
      const response = await fetch(url, {
        cache: 'no-store', credentials: 'omit', signal: AbortSignal.timeout(20000)
      });
      if (!response.ok) return;
      const latest = (await response.json()).generated_at;
      // Both stamps use the producer's sortable YYYY-MM-DD HH:MM UTC format.
      // Tracking-only collections retain this stamp and never trigger a reload.
      if (typeof latest === 'string' && latest > builtAt) {
        try {
          sessionStorage.setItem(stateKey, JSON.stringify({
            y: scrollY,
            open: [...document.querySelectorAll('details[open]')].map(detailsKey)
          }));
        } catch (_) {}
        location.reload();
      }
    } catch (_) {
      // A temporary network failure leaves the current dashboard available.
    } finally {
      checking = false;
    }
  }
  setInterval(check, 300000);
  addEventListener('focus', check);
  document.addEventListener('visibilitychange', check);
})();
"""


# ── page ─────────────────────────────────────────────────────────────────────
def render(slate, outlooks, *, health: dict | None = None,
           record: dict | None = None, generated_at: datetime | None = None,
           picks: list | None = None, spots: list | None = None,
           slip_plan: dict | None = None) -> str:
    moment = generated_at or datetime.now(UTC)
    built_at = moment.strftime("%b %d %Y · %H:%M UTC")
    refresh_js = _AUTO_REFRESH_JS.replace(
        "__BUILT_AT__", json.dumps(moment.strftime("%Y-%m-%d %H:%M UTC")))
    body = (f"{_nav(slate)}<div class=\"wrap\">{_health_block(health, record)}</div>"
            f"{_hero(slate, built_at)}"
            f'<main class="wrap">'
            f"{_authority_section(slate.authority)}"
            f"{_board_section(slate)}"
            f"{_best_bets_section(slate, picks, record)}"
            f"{_slips_section(slip_plan, (record or {}).get('prop_slips') or {})}"
            f"{_sharp_section(spots or [], (record or {}).get('sharp_spots') or {}, slate.week)}"
            f"{_player_section(slate)}"
            f"{_scheme_section(slate)}"
            f"{_disagreements_section(slate)}"
            f"{_ratings_section(slate, outlooks)}"
            f"{_units_section(slate)}"
            f"{_divisions_section(outlooks)}"
            f"{_seeds_section(outlooks)}"
            f"{_method_section()}"
            f"</main>{_footer(built_at)}")
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>NFL Model — Chase Analytics</title>\n"
        '<meta name="description" content="NFL research dashboard: opponent-adjusted power '
        'ratings, projected scores and totals, offensive and defensive unit rankings, '
        'simulated division races, and an explicit authority gate.">\n'
        f"<style>{brand_css()}{_PAGE_CSS}</style>\n</head>\n<body>\n{body}\n"
        f"<script>{BOARD_JS}</script>\n<script>{refresh_js}</script>\n</body>\n</html>\n"
    )


def build_site(out: Path, season: int | None = None, week: int | None = None,
               simulations: int = divisions_mod.SIMULATIONS) -> Path:
    """Build one atomic, evidenced publication bundle."""
    from . import best_bets, export, ledger, sharp, slips
    from .sources import dk_splits

    generated_at = datetime.now(UTC).replace(microsecond=0)
    slate = season_mod.assemble(season, week)
    games = divisions_mod.build_games(
        [row for row in slate.schedule if row["season"] == slate.season],
        slate.table,
        margin_of=season_mod.margin_for(slate.table, slate.forms),
    )
    outlooks = divisions_mod.simulate(games, slate.table, simulations=simulations)

    issues = list(slate.issues)
    for projection in slate.projections:
        kickoff = projection.kickoff_utc
        commence = projection.book_commence_time
        if not kickoff or not commence:
            continue
        try:
            left = datetime.fromisoformat(kickoff.replace("Z", "+00:00"))
            right = datetime.fromisoformat(commence.replace("Z", "+00:00"))
        except ValueError:
            issues.append(
                f"Unparseable kickoff timestamp for {projection.away} at {projection.home}"
            )
            continue
        if abs((left - right).total_seconds()) > 6 * 60 * 60:
            issues.append(f"Kickoff mismatch for {projection.away} at {projection.home}")

    try:
        picks = best_bets.build(slate)
    except Exception as exc:
        picks = []
        issues.append(f"Best bets failed: {type(exc).__name__}: {exc}")
    try:
        slip_plan = slips.plan(slate, now=generated_at).to_json()
    except Exception as exc:
        slip_plan = None
        issues.append(f"Prop slips failed: {type(exc).__name__}: {exc}")
    try:
        splits = dk_splits.fetch("nfl")
        history = ledger._load(ledger.DEFAULT_PATH).get("snapshots", [])
        spots = sharp.build(slate.projections, splits, history,
                            season=slate.season, week=slate.week)
    except Exception as exc:
        spots = []
        issues.append(f"Sharp money failed: {type(exc).__name__}: {exc}")
    ledger_payload: dict | None = None
    try:
        ledger_payload = ledger.update(
            season=slate.season,
            projections=slate.projections,
            player_projections=slate.player_projections,
            player_results=slate.player_results,
            prop_quotes=slate.player_prop_quotes,
            schedule=slate.schedule,
            best_bets=[pick.to_json() for pick in picks],
            sharp_spots=[spot.to_json() for spot in spots],
            prop_slips=slip_plan,
            recorded_at=generated_at,
        )
        record = ledger_payload.get("summary", {})
    except Exception as exc:
        record = {}
        issues.append(f"Shadow ledger unavailable: {type(exc).__name__}: {exc}")

    odds = dict(slate.odds_status)
    source_rows = slate.source_status
    health = {
        "state": "fresh" if not issues else "degraded",
        "generated_at": generated_at.strftime("%Y-%m-%d %H:%M UTC"),
        "season": slate.season,
        "week": slate.week,
        "nflverse": source_rows,
        "odds": odds,
        "players": slate.player_status,
        "scheme": slate.scheme_status,
        "splits": dk_splits.status(),
        "sharp_spots": len(spots),
        "issues": list(dict.fromkeys(issues)),
    }
    if os.getenv("NFL_REQUIRE_LIVE_ODDS", "").lower() in {"1", "true", "yes"}:
        if odds.get("state") not in {"fresh", "cached"} or (
            slate.games and int(odds.get("slate_complete") or 0) == 0
        ):
            # Say which half failed and what the feed reported. The bare message
            # cost three deploy cycles and two wrong diagnoses on 2026-11-26:
            # the same text covers "the odds feed errored", "the quota floor
            # stopped it" and "lines arrived but matched no game", and those
            # have nothing to do with each other. The status is right here.
            raise RuntimeError(
                "production build requires verified live DraftKings lines: "
                f"state={odds.get('state')!r} "
                f"slate_complete={odds.get('slate_complete')!r}/{odds.get('slate_games')!r} "
                f"matched={odds.get('matched')!r} events={odds.get('events')!r} "
                f"remaining={odds.get('remaining')!r} error={odds.get('error')!r} "
                f"issues={list(slate.issues)[:4]!r}")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        render(slate, outlooks, health=health, record=record, generated_at=generated_at,
               picks=picks, spots=spots, slip_plan=slip_plan),
        encoding="utf-8",
    )
    export.write(slate, out.parent / "board.json", outlooks, prop_slips=slip_plan)
    (out.parent / "weekly-props.json").unlink(missing_ok=True)
    (out.parent / "build.json").write_text(
        json.dumps(health, indent=2) + "\n", encoding="utf-8"
    )
    (out.parent / "sharp.json").write_text(
        json.dumps([spot.to_json() for spot in spots], indent=2) + "\n", encoding="utf-8"
    )
    (out.parent / "record.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    if ledger_payload is not None:
        # The published copy is the durable one: CI restores from it when the
        # Actions cache has been evicted, so the record never silently restarts.
        (out.parent / "plays.json").write_text(
            json.dumps(ledger.plays(ledger_payload, season=slate.season), indent=2) + "\n",
            encoding="utf-8",
        )
        (out.parent / "ledger.json.gz").write_bytes(
            gzip.compress(json.dumps(ledger_payload).encode("utf-8"), mtime=0)
        )
    return out


# Page chrome only. Every colour and typeface comes from chase_tokens.css above;
# this block must never introduce a literal of its own.
_PAGE_CSS = """
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
html{scroll-behavior:smooth;scroll-padding-top:76px}
body{background:var(--bg);color:var(--text);font:15px/1.55 var(--font-primary);
background-image:radial-gradient(1100px 480px at 78% -12%,rgba(124,77,255,.16),transparent 62%),
radial-gradient(900px 420px at 8% 4%,rgba(91,43,224,.10),transparent 55%)}
a{color:var(--v-light);text-decoration:none}a:hover{text-decoration:underline}
.wrap{max-width:1240px;margin:0 auto;padding:0 24px}
.chase-header{position:sticky;top:0;z-index:50;background:rgba(8,9,15,.86);
backdrop-filter:blur(14px);border-bottom:1px solid var(--border-soft)}
.chase-nav{display:flex;align-items:center;gap:22px;height:64px}
.chase-logo{display:flex;align-items:center;gap:10px;min-width:0;overflow:hidden}
.chase-wordmark{font-family:var(--font-wordmark);font-weight:700;font-size:19px;
letter-spacing:.04em;color:var(--text);font-style:italic;white-space:nowrap}
.chase-wordmark em{font-style:italic;background:var(--v-grad);-webkit-background-clip:text;
background-clip:text;color:transparent}
.nav-links{display:flex;gap:2px;flex:1;justify-content:center;flex-wrap:wrap}
.nav-link{padding:7px 11px;border-radius:9px;color:var(--text-2);font-size:13px;font-weight:600}
.nav-link:hover{color:var(--text);background:var(--ca-brand-dim);text-decoration:none}
.chase-status{display:flex;gap:7px;align-items:center}
.product-tag{font-family:var(--font-display);font-weight:700;font-size:11px;
letter-spacing:.14em;color:var(--v-light);border:1px solid var(--ca-brand-border);
border-radius:999px;padding:5px 11px;white-space:nowrap}
.ops{margin-top:18px;padding:14px 16px;background:var(--ca-panel-glass);
border:1px solid var(--border-soft);border-radius:var(--ca-card-radius)}
.ops.ops-ok{border-color:var(--ca-green)}
.ops.ops-warn{border-color:var(--gold)}
.ops-title{display:flex;align-items:center;justify-content:space-between;gap:12px;
font-family:var(--font-display);font-size:var(--mm-text-xs);text-transform:uppercase;
letter-spacing:.08em}
.ops-title strong{color:var(--text)}.ops-title span{color:var(--text-3)}
.ops-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;
margin-top:12px}
.ops-grid>div{display:flex;flex-direction:column;gap:2px;min-width:0}
.ops-grid strong{font-family:var(--font-display);font-size:var(--mm-text-md);color:var(--text)}
.ops-grid small{color:var(--text-3)}
.ops-k{font-family:var(--font-display);font-size:var(--mm-text-2xs);font-weight:700;
text-transform:uppercase;letter-spacing:.09em;color:var(--text-3)}
.ops-issues{margin:12px 0 0 18px;color:var(--gold);font-size:var(--mm-text-xs)}
.hero{padding:60px 0 38px;border-bottom:1px solid var(--border-soft)}
/* Display type is the shared identity across the lab: the same clamp, weight,
   uppercase and 125% stretch that mlb-model, wnba-edge-model and cfb-model use.
   This page previously ran a 36px sentence-case title and read like a different
   product sitting next to them. */
.hero-title,.sec-title,.tile-v,.gate-v,.pr .score{font-stretch:125%}
.hero-eyebrow{display:inline-flex;align-items:center;gap:9px;color:var(--gold);
font-family:var(--font-display);font-weight:700;font-size:12px;letter-spacing:.2em;
border:1px solid var(--border-2);border-radius:999px;padding:7px 15px;
background:rgba(14,16,24,.6);text-transform:uppercase}
.hero-eyebrow::before{content:"";width:7px;height:7px;border-radius:50%;
background:var(--v-mid);box-shadow:0 0 10px var(--ca-purple-glow)}
.hero-title{font-family:var(--font-display);font-weight:800;
font-size:clamp(38px,6vw,64px);line-height:1.02;letter-spacing:-.015em;
text-transform:uppercase;margin:22px 0 14px;max-width:900px}
.hero-sub{color:var(--text-2);max-width:680px;font-size:16px}
.hero-meta{display:flex;gap:8px;margin-top:18px;flex-wrap:wrap}
.pill{border:1px solid var(--border-soft);border-radius:999px;padding:4px 13px;
font-size:var(--mm-text-xs);background:var(--bg-3);color:var(--text-2);white-space:nowrap}
.pill.warn{color:var(--gold);border-color:var(--ca-brand-border)}
.pill.dim{color:var(--text-3)}
main{padding:14px 0 40px}
section{margin-top:46px;scroll-margin-top:80px}
.sec-head{margin-bottom:18px}
.kicker{color:var(--gold);font-family:var(--font-display);font-weight:700;font-size:12px;
letter-spacing:.2em;text-transform:uppercase}
h2{font-family:var(--font-display);font-weight:800;font-size:clamp(26px,3.4vw,36px);
text-transform:uppercase;letter-spacing:-.01em;line-height:1.05;margin:8px 0 10px}
.blurb{color:var(--text-2);max-width:880px;margin-top:8px;font-size:var(--mm-text-base)}
.blurb b{color:var(--text)}
.note{color:var(--text-3);font-size:var(--mm-text-xs);margin-top:11px;max-width:900px}
.fine{color:var(--text-3);font-size:var(--mm-text-xs);margin-top:10px}
.dim{color:var(--text-3)}
/* Every grid child carries min-width:0. A grid item defaults to min-width:auto,
   which is its content's min-content size, so one wide table stretched the whole
   page and clipped body copy off the right edge at 430px. */
.tiles,.gate-grid,.units,.dvs,.mth{min-width:0}
.tiles>*,.gate-grid>*,.units>*,.dvs>*,.mth>*{min-width:0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px;
margin:14px 0}
.tile{background:var(--ca-panel-glass);border:1px solid var(--border-soft);
border-radius:var(--ca-card-radius);padding:17px 16px;display:flex;flex-direction:column;
gap:6px}
.tile-v{display:block;font-family:var(--font-display);font-weight:800;font-size:34px;
line-height:1;letter-spacing:-.01em;color:var(--v-light);font-variant-numeric:tabular-nums}
.tile-l{font-family:var(--font-display);font-size:var(--mm-text-2xs);font-weight:600;
letter-spacing:var(--ca-editorial-caps);text-transform:uppercase;color:var(--text-2)}
.tile-n{color:var(--text-3);font-size:var(--mm-text-2xs);line-height:1.4}
/* 170px, not 150: the longest value these cards ever hold is "RESEARCH_ONLY",
   which needs 160px at this type size and was clipped in both the four- and
   three-column layouts. The minimum is set by the content, not by eye. */
.gate-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));
gap:10px;margin:14px 0}
.gate-card{background:var(--ca-panel-glass);border:1px solid var(--border-soft);
border-radius:var(--ca-card-radius);padding:14px;display:flex;flex-direction:column;gap:3px}
.gate-k{font-family:var(--font-display);font-size:var(--mm-text-2xs);font-weight:600;
letter-spacing:var(--ca-editorial-caps);text-transform:uppercase;color:var(--text-3)}
.gate-v{font-family:var(--font-display);font-size:var(--mm-text-xl);font-weight:800;
color:var(--text);font-variant-numeric:tabular-nums}
.tablewrap{overflow-x:auto;border:1px solid var(--border-soft);
border-radius:var(--ca-card-radius);background:var(--bg-2)}
table{width:100%;border-collapse:collapse;font-size:var(--mm-text-sm)}
th,td{padding:8px 12px;text-align:left;border-bottom:1px solid var(--border-soft);
white-space:nowrap}
th{font-family:var(--font-display);font-size:var(--mm-text-2xs);color:var(--text-3);
text-transform:uppercase;letter-spacing:.08em;position:sticky;top:0;background:var(--bg-2)}
tbody tr:last-child td{border-bottom:none}
tbody tr:hover{background:rgba(124,77,255,.05)}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
/* Gate names are prose, not figures. The global nowrap clipped the longest of
   them inside its scroll container, which reads as truncated data. */
.gates td{white-space:normal}
.gate-ok{color:var(--ca-green);width:28px}
.gate-no{color:var(--text-4);width:28px}
.empty{padding:16px;border:1px dashed var(--border-2);border-radius:var(--ca-card-radius);
color:var(--text-3);font-size:var(--mm-text-sm)}
/* Power ratings & unit tables */
.tlogo{vertical-align:middle;border-radius:4px}
.tname{display:inline-flex;align-items:center;gap:8px}
.tname b{font-family:var(--font-display);font-weight:700;letter-spacing:.03em}
.tname .dim{font-size:var(--mm-text-xs)}
.pr .rank{color:var(--text-4);width:34px;font-variant-numeric:tabular-nums}
.pr .score{font-family:var(--font-display);font-weight:800;color:var(--v-light)}
.pr .ratingbar{width:20%;min-width:120px}
.pr .eff{color:var(--text-2)}
.prop-meta{display:flex;flex-wrap:wrap;gap:7px;margin-top:14px}
.prop-group{margin-top:12px;border:1px solid var(--border-soft);
border-radius:var(--ca-card-radius);background:var(--ca-panel-glass);overflow:hidden}
.prop-group summary{cursor:pointer;list-style:none;padding:13px 15px;
font-family:var(--font-display);font-size:var(--mm-text-md);font-weight:700;
text-transform:uppercase;letter-spacing:.06em;color:var(--text)}
.prop-group summary::-webkit-details-marker{display:none}
.prop-group summary::before{content:"+";display:inline-block;width:20px;color:var(--v-light)}
.prop-group[open] summary::before{content:"−"}
.prop-group summary span{margin-left:8px;color:var(--text-3);font-size:var(--mm-text-xs);
font-weight:500;text-transform:none;letter-spacing:0}
.prop-group .tablewrap{border:0;border-top:1px solid var(--border-soft);border-radius:0}
.prop-table th,.prop-table td{padding:7px 10px;font-size:var(--mm-text-xs)}
.prop-table .report-reason{white-space:normal;min-width:360px;color:var(--text-2);line-height:1.45}
.prop-player{min-width:205px}.prop-player .tname{gap:7px}
.prop-role{display:block;color:var(--text-2)}
.prop-role+small{display:block;color:var(--text-4)}
.prop-override{display:block;margin-top:2px;color:var(--warn);font-weight:600}
.prop-table td.num small{display:block;font-size:var(--mm-text-xs);color:var(--text-4)}
.prop-intelligence{margin-top:6px;min-width:13rem;max-width:26rem;white-space:normal}
.prop-intelligence summary{cursor:pointer;color:var(--text-3);white-space:normal}
.prop-intelligence p{margin:7px 0;line-height:1.45;white-space:normal;color:var(--text-2)}
.scheme-boundary{margin:16px 0 0;padding:13px 15px;border-left:3px solid var(--warn);
background:color-mix(in srgb,var(--warn) 7%,transparent);color:var(--text-2);
font-size:var(--mm-text-sm);line-height:1.65}
.conf-high,.conf-medium,.conf-low{font-family:var(--font-display);font-weight:700;
text-transform:uppercase;font-size:var(--mm-text-2xs)}
.conf-high{color:var(--ca-green)}.conf-medium{color:var(--gold)}
.conf-low{color:var(--text-3)}
.rb-track{position:relative;height:8px;border-radius:99px;background:var(--bg-4)}
.rb-zero{position:absolute;left:50%;top:-2px;bottom:-2px;width:1px;background:var(--border-2)}
.rb-track i{position:absolute;top:0;bottom:0;border-radius:99px}
.rb-pos{background:var(--v-grad)}
.rb-neg{background:var(--ca-red);opacity:.72}
.units{display:grid;grid-template-columns:1fr;gap:16px}
@media(min-width:1080px){.units{grid-template-columns:1fr 1fr}}
.unit-h{font-family:var(--font-display);font-size:var(--mm-text-md);font-weight:700;
margin-bottom:9px;color:var(--text)}
.unit-tbl th,.unit-tbl td{padding:6px 9px;font-size:var(--mm-text-xs)}
/* Division outlook cards */
.dvs{display:grid;grid-template-columns:repeat(auto-fit,minmax(272px,1fr));gap:14px}
.dv{background:var(--ca-panel-glass);border:1px solid var(--border-soft);
border-radius:var(--ca-card-radius);padding:14px 15px 6px;box-shadow:var(--ca-card-shadow)}
.dv-h{display:flex;align-items:center;justify-content:space-between;gap:10px;
font-family:var(--font-display);font-weight:700;font-size:var(--mm-text-md);
letter-spacing:.03em;padding-bottom:9px;border-bottom:1px solid var(--border-soft)}
.dv-pick{display:inline-flex;align-items:center;gap:6px;font-size:var(--mm-text-2xs);
font-weight:600;color:var(--v-light);border:1px solid var(--ca-brand-border);
border-radius:999px;padding:3px 9px;letter-spacing:.02em}
.dv-wrap{overflow-x:auto}
.dv-tbl{font-size:var(--mm-text-xs);width:100%}
.dv-tbl th{background:transparent;position:static;padding:7px 4px;
white-space:normal}
.dv-tbl td{padding:7px 4px;border-bottom:1px solid var(--border-soft)}
.dv-tbl .score{font-family:var(--font-display);font-weight:800;color:var(--v-light)}
.oddsbar{width:30%;min-width:44px}
.seed-cut td{border-top:2px solid var(--ca-brand-border)}
.ob-track{position:relative;height:6px;border-radius:99px;background:var(--bg-4)}
.ob-track i{position:absolute;left:0;top:0;bottom:0;border-radius:99px;background:var(--v-grad)}
/* Methodology grid */
/* The kernel dims every unpriced tile to opacity .5 so a projection can never
   read as a pick. On an explanatory shelf that is the whole shelf, and the
   result is a legibility problem rather than a signal. A non-market group is
   exactly the one the kernel renders WITHOUT a market count, so it can be
   selected precisely without touching the vendored stylesheet. */
.bd-group:not(:has(.bd-group__count)) .bd-tile.is-idle{opacity:.88}
.bd-group:not(:has(.bd-group__count)) .bd-tile.is-idle .bd-tile__value{color:var(--text-2)}
.mth{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:14px}
.mth-card{background:var(--ca-panel-glass);border:1px solid var(--border-soft);
border-radius:var(--ca-card-radius);padding:16px;font-size:var(--mm-text-sm);
color:var(--text-2)}
.mth-h{font-family:var(--font-display);font-size:var(--mm-text-md);font-weight:700;
color:var(--text);margin-bottom:8px}
.mth-card p+p{margin-top:9px}
.mth-card b{color:var(--text)}
.mth-tbl{margin-top:10px;font-size:var(--mm-text-xs)}
.mth-tbl td{padding:5px 0;border-bottom:1px solid var(--border-soft);white-space:normal}
.mth-tbl tr:last-child td{border-bottom:none}
pre{overflow-x:auto;margin:10px 0;padding:11px 13px;background:var(--bg-3);
border:1px solid var(--border-soft);border-radius:9px}
code{font-family:var(--font-display);font-size:var(--mm-text-xs);color:var(--v-light)}
footer{border-top:1px solid var(--border-soft);margin-top:52px;padding:24px 0 44px;
font-size:var(--mm-text-xs);color:var(--text-3)}
footer b{color:var(--text-2)}
.foot-links{margin-top:9px;display:flex;gap:9px;flex-wrap:wrap}
@media(max-width:820px){.nav-links{display:none}}
/* At 375px the product tag and the season pill together pushed the document 49px
   wider than the viewport and clipped every paragraph on the page. The wordmark
   is also allowed to clip inside its own box rather than push the row, so a font
   fallback that renders wider cannot bring the overflow back. */
@media(max-width:640px){
.wrap{padding:0 16px}
.chase-nav{gap:8px}
.chase-wordmark{font-size:14px}
.product-tag{font-size:9px;padding:4px 7px;letter-spacing:.08em}
.chase-status{gap:5px}
.chase-status .pill{font-size:10px;padding:3px 8px}
.tile-v{font-size:var(--mm-text-xl)}
}
.bb-wrap{margin:14px 0 18px}.bb-family{font-size:13px;letter-spacing:.12em;
text-transform:uppercase;color:var(--text-2);margin:16px 0 8px}
.bb-list{display:grid;gap:10px}.bb{border:1px solid var(--border-soft);
border-radius:var(--ca-card-radius);padding:12px 16px}
.bb-head{display:flex;justify-content:space-between;gap:10px;align-items:baseline}
.bb-pick{font-weight:700;color:var(--text)}.bb-price{color:var(--text-3);font-size:12px}
.bb-meta{color:var(--text-3);font-size:11.5px;margin-top:3px}
.bb-angle{margin-top:8px;font-size:12.5px;color:var(--text-2);line-height:1.5}
"""
