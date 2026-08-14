"""The investor views, the shared chrome, and the four-stage journey.

Design brief: an everyday investor should be able to build an illustrative plan
they can understand and explain. The app is therefore organised as a journey
rather than as an interactive report.

Three rules shape every screen:

1. **Progressive disclosure.** The plain-English answer comes first, the
   supporting evidence second, and the equations and research detail live inside
   collapsed expanders. Nothing was deleted - the technical layer moved down.
2. **One decision per screen.** Each view ends with a single dominant button
   naming the next task, so the user never has to read a research report before
   acting.
3. **Simplification never removes risk information.** The historical sample,
   the before-costs status, the two annualisation calendars, and the
   non-investable status of the FinVADER scenario stay reachable from every
   screen that could mislead without them.

Routing is unchanged: the URL owns the view on first load (`?view=compare`,
`?fund=`), session state owns it afterwards, so every shared link still opens
the screen it always did.
"""
from __future__ import annotations

import json
import re

import pandas as pd
import streamlit as st

from src import app_charts as ch
from src import app_logic as logic
from src.app_data import (
    ADVANCED_METHOD,
    ALIGNED_HEADLINES,
    ALLOCATION_TOLERANCE,
    BASE_FUND,
    BASELINE_MODEL,
    BASELINE_MODEL_ROLE,
    CALENDAR_AWARE_APPLIED_TO_PROJECT_B,
    CALENDAR_AWARE_FACTOR_FORMULA,
    CLEANED_HEADLINES,
    CRYPTO_LABEL,
    DECLARED_TILT_STRENGTH,
    EXPECTED_FUNDS,
    FAMILIES,
    FUSED_FUND,
    HOLDING_PRESENTATION_TOLERANCE,
    METHOD_ORDER,
    MODEL_ACCURACY_IS_TESTABLE,
    PRODUCT_NAME,
    PRODUCT_SLUG,
    PRODUCT_TAGLINE,
    RESEARCH_MODEL,
    RESEARCH_MODEL_ROLE,
    RETURN_ONLY_FUNDS,
    ROLLING_WINDOW,
    UNASSIGNABLE_HEADLINES,
    AppArtifacts,
)

# Route keys are frozen: shared links depend on them.
VIEWS = {
    "overview": "Start here",
    "compare": "Choose a fund",
    "factsheet": "Fund details",
    "allocate": "Build my plan",
    "sentiment": "Market mood",
    "method": "How it works",
    "advanced": "Advanced fund explorer",
    "rewards": "Responsible Rewards",
}
DEFAULT_VIEW = "overview"

# The four stages the user actually sees. `compare` owns `factsheet`, and
# `sentiment` owns `method`, so six routes present as four steps.
JOURNEY = (
    ("overview", "1", "Start here", "🏁"),
    ("compare", "2", "Choose a fund", "🔍"),
    ("allocate", "3", "Build my plan", "🧩"),
    ("sentiment", "4", "Learn", "💡"),
)
# Secondary destinations, deliberately smaller than the four stages above.
SECONDARY = (
    ("factsheet", "Fund details"),
    ("advanced", "Advanced fund explorer"),
    ("rewards", "Responsible Rewards"),
    ("method", "How it works"),
)
# Which stage button lights up when a secondary route is open.
# The advanced explorer is another way to CHOOSE a fund, so it lights stage 2
# rather than adding a fifth numbered stage.
STAGE_OF = {"overview": "overview", "compare": "compare", "factsheet": "compare",
            "advanced": "compare", "allocate": "allocate",
            "sentiment": "sentiment", "method": "sentiment", "rewards": "sentiment"}

PROMISE = "Build an investment plan you can understand and explain."

# Responsible Rewards keeps its progress in session state only: nothing is stored,
# nothing is sent anywhere, and a browser refresh starts the demo again.
REWARDS_STATE = "rewards_activity"
REWARDS_QUIZ = "rewards_quiz_passed"
BRIEFING_DATE_WIDGET = "briefing_date_choice"


def observe(key: str) -> None:
    """Record that the app actually saw this step happen.

    Only the views that own an activity call this, and only once the activity has
    really occurred - a button that says "I did it" would prove nothing.
    """
    if key not in logic.REWARD_KEYS:
        return
    done = set(st.session_state.get(REWARDS_STATE, ()))
    if key not in done:
        done.add(key)
        st.session_state[REWARDS_STATE] = sorted(done)


def pass_check(key: str) -> None:
    """Record a knowledge check answered correctly. Passing twice pays once."""
    if key not in logic.REWARD_KEYS:
        return
    passed = set(st.session_state.get(REWARDS_QUIZ, ()))
    if key not in passed:
        passed.add(key)
        st.session_state[REWARDS_QUIZ] = sorted(passed)


def rewards_done() -> list:
    """The milestones that cleared both gates."""
    return logic.earned_milestones(st.session_state.get(REWARDS_STATE, ()),
                                   st.session_state.get(REWARDS_QUIZ, ()))


def reset_rewards() -> None:
    """Clear activities, checks, answers and every quiz widget together."""
    for key in (REWARDS_STATE, REWARDS_QUIZ):
        st.session_state.pop(key, None)
    for item in logic.REWARD_CHALLENGES:
        st.session_state.pop(f"quiz_{item['key']}", None)
        st.session_state.pop(f"quiz_answered_{item['key']}", None)


def submit_check(key: str) -> None:
    """Mark the check answered, and record a pass only when the answer is right."""
    st.session_state[f"quiz_answered_{key}"] = True
    if logic.is_correct(key, st.session_state.get(f"quiz_{key}")):
        pass_check(key)

# Above this many sectors the faint daily series stops helping and starts
# burying the rolling lines it is meant to sit under.
DAILY_UNDERLAY_MAX_SECTORS = 4

# The compact standing line. The full paragraph lives on "How it works" and in
# the expander every page can open, rather than being repeated in the sidebar.
STANDING_NOTE = "Educational tool · historical backtest · not financial advice"
NOT_ADVICE = (
    "Educational tool, not financial advice. Every figure is historical "
    "out-of-sample backtest evidence before transaction costs; nothing here is a "
    "forecast, an offer, or a recommendation, and no money is invested."
)


# ---------------------------------------------------------------------------
# Chrome
# ---------------------------------------------------------------------------

def inject_styles() -> None:
    """A warm, rounded, low-contrast-background skin.

    Cream page, white cards, and mint / lavender / peach accents. The accent
    colours appear as pale card fills with a much darker ink for any text on
    top, so contrast stays readable rather than pastel-on-pastel. No web fonts,
    no external images, no animation.
    """
    st.markdown(
        f"""
        <style>
          :root {{
            --lt-cream: #FDFBF7;      /* page */
            --lt-surface: #FFFFFF;    /* cards */
            --lt-ink: {ch.NAVY};
            --lt-slate: {ch.SLATE};
            /* Darker than the chart palette's soft slate: at 0.82rem on cream that
               tone only reaches 3.4:1, below the 4.5:1 AA floor. This is 5.0:1. */
            --lt-soft: #616F77;
            --lt-line: #EAE4DA;
            --lt-mint-bg: #E8F5EE;   --lt-mint-ink: #0B6B4A;
            --lt-lav-bg:  #EFEAF9;   --lt-lav-ink:  #4C2F78;
            --lt-peach-bg:#FCEDE1;   --lt-peach-ink:#8A4212;
            --lt-shadow: 0 1px 2px rgba(31,42,55,0.04), 0 4px 14px rgba(31,42,55,0.05);
            --lt-radius: 14px;
          }}
          .stApp, .stApp > div, body {{ background: var(--lt-cream); }}
          .block-container {{ padding-top: 2.6rem; padding-bottom: 4rem; max-width: 1120px; }}
          /* Scoped to .stApp so these beat Streamlit's own heading rules, which
             are more specific than a bare element selector. */
          .stApp h1, .stApp h2, .stApp h3 {{ color: var(--lt-ink);
                                             letter-spacing: -0.015em; }}
          .stApp h1 {{ font-size: 2.05rem; font-weight: 700; line-height: 1.2;
                       padding: 0; }}
          .stApp h2 {{ font-size: 1.3rem; font-weight: 650; margin-top: 1.6rem;
                       padding: 0; }}
          .stApp h3 {{ font-size: 1.04rem; font-weight: 620; padding: 0; }}

          .lt-hero {{ color: var(--lt-slate); font-size: 1.12rem; line-height: 1.6;
                      max-width: 44rem; margin: 0.2rem 0 0.4rem 0; }}
          .lt-lede {{ color: var(--lt-slate); font-size: 1.0rem; line-height: 1.6;
                      max-width: 50rem; }}
          .lt-note {{ color: var(--lt-soft); font-size: 0.82rem; line-height: 1.55;
                      margin-top: 0.4rem; }}
          .lt-eyebrow {{ color: var(--lt-mint-ink); font-size: 0.74rem; font-weight: 700;
                         letter-spacing: 0.1em; text-transform: uppercase; }}

          /* Cards: rounded, white, one soft shadow. Never more than two sentences. */
          .lt-card {{ background: var(--lt-surface); border: 1px solid var(--lt-line);
                      border-radius: var(--lt-radius); padding: 1.05rem 1.2rem;
                      margin-bottom: 0.75rem; box-shadow: var(--lt-shadow); }}
          .lt-card h4 {{ margin: 0 0 0.35rem 0; font-size: 0.96rem; color: var(--lt-ink);
                         font-weight: 650; }}
          .lt-card p {{ margin: 0; color: var(--lt-slate); font-size: 0.92rem;
                        line-height: 1.55; }}
          .lt-card.mint  {{ background: var(--lt-mint-bg);  border-color: #CFE8DC; }}
          .lt-card.lav   {{ background: var(--lt-lav-bg);   border-color: #DCD2F0; }}
          .lt-card.peach {{ background: var(--lt-peach-bg); border-color: #F2D8C3; }}
          /* Equal-height preference cards, so the three buttons under them line
             up even when one label wraps to two lines. */
          .lt-card.pref {{ min-height: 8.4rem; }}
          .lt-card.mint h4  {{ color: var(--lt-mint-ink); }}
          .lt-card.lav h4   {{ color: var(--lt-lav-ink); }}
          .lt-card.peach h4 {{ color: var(--lt-peach-ink); }}

          .lt-answer {{ background: var(--lt-surface); border: 1px solid var(--lt-line);
                        border-radius: var(--lt-radius); box-shadow: var(--lt-shadow);
                        padding: 1.3rem 1.45rem; margin: 0.4rem 0 1rem 0; }}
          .lt-answer .lt-big {{ font-size: 1.55rem; font-weight: 700; color: var(--lt-ink);
                                line-height: 1.25; }}
          .lt-answer .lt-sub {{ color: var(--lt-slate); font-size: 0.94rem;
                                margin-top: 0.3rem; }}

          .lt-pill {{ display: inline-block; padding: 0.16rem 0.62rem; border-radius: 999px;
                      font-size: 0.74rem; font-weight: 640; margin: 0 0.3rem 0.3rem 0;
                      background: var(--lt-mint-bg); color: var(--lt-mint-ink); }}
          .lt-pill.lav   {{ background: var(--lt-lav-bg);   color: var(--lt-lav-ink); }}
          .lt-pill.peach {{ background: var(--lt-peach-bg); color: var(--lt-peach-ink); }}

          .lt-step {{ color: var(--lt-soft); font-size: 0.78rem; font-weight: 650;
                      letter-spacing: 0.05em; text-transform: uppercase; }}

          div[data-testid="stMetric"] {{
            background: var(--lt-surface); border: 1px solid var(--lt-line);
            border-radius: var(--lt-radius); padding: 0.9rem 1rem; height: 100%;
            box-shadow: var(--lt-shadow);
          }}
          div[data-testid="stMetricLabel"] p {{
            font-size: 0.79rem; color: var(--lt-slate); font-weight: 600;
            white-space: normal; overflow-wrap: anywhere; line-height: 1.32;
          }}
          div[data-testid="stMetricValue"], div[data-testid="stMetricValue"] * {{
            font-size: 1.3rem; color: var(--lt-ink); font-weight: 660;
            white-space: normal !important; overflow: visible !important;
            text-overflow: clip !important; overflow-wrap: anywhere; line-height: 1.3;
            max-width: 100%;
          }}

          div[data-testid="stDataFrame"] {{ border: 1px solid var(--lt-line);
                                            border-radius: 10px; }}
          div[data-testid="stExpander"] {{ border: 1px solid var(--lt-line);
                                           border-radius: 12px; background: var(--lt-surface);
                                           margin-bottom: 0.5rem; }}
          div[data-testid="stExpander"] summary {{ font-weight: 620; color: var(--lt-ink); }}

          /* One dominant action per screen: the primary button is the only
             filled control on the page. */
          div[data-testid="stButton"] button {{ border-radius: 10px; font-weight: 620;
                                                border: 1px solid var(--lt-line); }}
          div[data-testid="stButton"] button[kind="primary"] {{
            background: var(--lt-mint-ink); border-color: var(--lt-mint-ink);
            color: #FFFFFF; padding: 0.55rem 1.1rem;
          }}
          div[data-testid="stButton"] button[kind="primary"]:hover {{
            background: #095239; border-color: #095239; color: #FFFFFF;
          }}
          section[data-testid="stSidebar"] {{ background: #F7F4EE;
                                              border-right: 1px solid var(--lt-line); }}
          section[data-testid="stSidebar"] div[data-testid="stButton"] button {{
            text-align: left; justify-content: flex-start; padding: 0.42rem 0.7rem;
          }}
          hr {{ border-color: var(--lt-line); }}

          /* The ranking has two presentations and shows one at a time. The nine
             columns of the desktop table cannot fit a phone without horizontal
             scrolling, so below 640px a compact one-row-per-fund list replaces
             it and the other measures move into "See all metrics". Both are in
             the page; the keyed container class decides which one is seen. */
          .lt-rank {{ list-style: none; margin: 0.2rem 0 0.7rem 0; padding: 0; }}
          .lt-rank-row {{ display: flex; align-items: center; gap: 0.7rem;
                          background: var(--lt-surface); border: 1px solid var(--lt-line);
                          border-radius: 12px; padding: 0.6rem 0.75rem;
                          margin-bottom: 0.45rem; box-shadow: var(--lt-shadow); }}
          .lt-rank-num {{ flex: 0 0 1.6rem; text-align: center; font-weight: 700;
                          font-size: 1.02rem; color: var(--lt-mint-ink); }}
          .lt-rank-body {{ flex: 1 1 auto; min-width: 0; }}
          .lt-rank-name {{ display: block; color: var(--lt-ink); font-weight: 640;
                           font-size: 0.9rem; line-height: 1.3; }}
          .lt-rank-tags {{ display: block; color: var(--lt-soft); font-size: 0.76rem;
                           margin-top: 0.1rem; }}
          .lt-rank-metric {{ flex: 0 0 auto; text-align: right; }}
          .lt-rank-metric b {{ display: block; color: var(--lt-ink);
                               font-size: 0.95rem; line-height: 1.25; }}
          .lt-rank-unit {{ display: block; color: var(--lt-soft); font-size: 0.7rem; }}
          .lt-metrics-fund {{ color: var(--lt-ink); font-weight: 640; font-size: 0.85rem;
                              margin: 0.75rem 0 0.15rem 0; }}
          .lt-metrics-list {{ margin: 0; padding: 0; }}
          .lt-metrics-list > div {{ display: flex; justify-content: space-between;
                                    gap: 0.8rem; padding: 0.2rem 0;
                                    border-bottom: 1px solid var(--lt-line); }}
          .lt-metrics-list dt {{ margin: 0; color: var(--lt-soft); font-size: 0.78rem; }}
          .lt-metrics-list dd {{ margin: 0; color: var(--lt-ink); font-size: 0.78rem;
                                 font-variant-numeric: tabular-nums; white-space: nowrap; }}
          .st-key-{RANK_MOBILE_KEY} {{ display: none; }}

          @media (max-width: 640px) {{
            .st-key-{RANK_DESKTOP_KEY} {{ display: none; }}
            .st-key-{RANK_MOBILE_KEY} {{ display: block; }}
            .block-container {{ padding-top: 1.2rem; padding-left: 0.9rem;
                                padding-right: 0.9rem; }}
            .stApp h1 {{ font-size: 1.5rem; line-height: 1.25; }}
            .stApp h2 {{ font-size: 1.12rem; margin-top: 1.2rem; }}
            .lt-hero {{ font-size: 0.98rem; }}
            .lt-answer {{ padding: 1rem 1.05rem; }}
            .lt-answer .lt-big {{ font-size: 1.14rem; }}
            .lt-card {{ padding: 0.85rem 0.95rem; }}
            /* Cards stack on a phone, so the equal-height rule only wastes space. */
            .lt-card.pref {{ min-height: 0; }}
          }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def card(title: str, body: str, kind: str = "") -> None:
    """A rounded card. Keep `body` to at most two short sentences."""
    st.markdown(
        f'<div class="lt-card {kind}"><h4>{title}</h4><p>{body}</p></div>',
        unsafe_allow_html=True,
    )


def note(text: str) -> None:
    st.markdown(f'<p class="lt-note">{text}</p>', unsafe_allow_html=True)


def _bold(text: str) -> str:
    """Render `**x**` as HTML bold.

    The answer block is raw HTML, so markdown emphasis would otherwise print its
    asterisks. Logic helpers return markdown because they are view-agnostic; the
    conversion belongs here.
    """
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)


def answer(headline: str, sub: str = "") -> None:
    """The plain-English answer, before any evidence."""
    extra = f'<div class="lt-sub">{_bold(sub)}</div>' if sub else ""
    st.markdown(
        f'<div class="lt-answer"><div class="lt-big">{_bold(headline)}</div>{extra}</div>',
        unsafe_allow_html=True,
    )


def step_label(text: str) -> None:
    st.markdown(f'<p class="lt-step">{text}</p>', unsafe_allow_html=True)


def _percent(value: float, decimals: int = 2) -> str:
    return logic.format_percent(value, decimals)


def _date(value) -> str:
    return pd.Timestamp(value).strftime("%d %b %Y")


def _month_range(start, end) -> str:
    return (f"{pd.Timestamp(start).strftime('%b %Y')} - "
            f"{pd.Timestamp(end).strftime('%b %Y')}")


def disclosure_expander(data: AppArtifacts, key: str) -> None:
    """The compact standing line plus the full disclosures, one click away."""
    with st.expander("Read the complete disclosures", expanded=False):
        _disclosure_cards(data)
    note(STANDING_NOTE)


# ---------------------------------------------------------------------------
# Navigation state
# ---------------------------------------------------------------------------

def resolve_view() -> str:
    """URL wins on first load; session state owns every interaction after that."""
    if "view" not in st.session_state:
        requested = str(st.query_params.get("view", DEFAULT_VIEW)).lower()
        st.session_state["view"] = requested if requested in VIEWS else DEFAULT_VIEW
    return st.session_state["view"]


def resolve_fund(fund_names: list[str]) -> str:
    """Same pattern for the shareable fund selection on the fact sheet."""
    if "fund" not in st.session_state:
        requested = st.query_params.get("fund")
        st.session_state["fund"] = requested if requested in fund_names else fund_names[0]
    return st.session_state["fund"]


def resolve_preference() -> str | None:
    """The chosen preference band, or None until the user picks one.

    Choosing a band is also the observed activity behind the risk checkpoint.
    """
    chosen = st.session_state.get("pref")
    if chosen:
        observe("risk_check")
    return chosen


def resolve_lens() -> str:
    """The advanced lens, honouring both the URL and the widget.

    Two things must be true at once, and naively re-reading `?lens=` every run
    satisfies only one of them:

    * an EXTERNAL change to the URL must apply, even in a tab that already has
      the explorer open - otherwise a pasted link is silently ignored;
    * an ordinary rerun must NOT bounce the user's click back to the old lens.

    The two are told apart by remembering the value this app last wrote to the
    URL (`LENS_SYNCED`). If the parameter still matches that, the URL is merely
    an echo of our own write and the widget wins. If it differs, somebody
    changed it from outside and it is applied. An unrecognised value leaves the
    current lens alone; `sync_query_params` then rewrites the URL to the real
    one, so a bad link corrects itself instead of sticking.
    """
    raw = str(st.query_params.get("lens", "")).lower()
    requested = raw if raw in logic.ADVANCED_LENSES else None

    if LENS_WIDGET not in st.session_state:
        st.session_state[LENS_WIDGET] = requested or DEFAULT_LENS
    elif requested and raw != st.session_state.get(LENS_SYNCED):
        # Changed from outside this app since we last wrote it.
        st.session_state[LENS_WIDGET] = requested
    st.session_state[LENS_SYNCED] = raw
    return st.session_state[LENS_WIDGET]


def current_plan(fund_names: list[str]) -> list[str]:
    """The plan as it stands, cleaned. Empty when the user has not chosen one.

    Reads the multiselect first, because once the allocation page has rendered
    the widget holds the user's live edits and the hand-off key is stale.
    """
    stored = st.session_state.get(PLAN_WIDGET, st.session_state.get(PLAN_STATE))
    return logic.sanitise_plan(stored, fund_names)


def resolve_plan_widget(fund_names: list[str]) -> list[str]:
    """Seed the allocation multiselect once, then leave it alone.

    A stored plan wins. A bare `?view=allocate` link with nothing stored falls
    back to the first funds in display order - documented, and never applied on
    top of a selection the user already made.
    """
    if PLAN_WIDGET not in st.session_state:
        stored = logic.sanitise_plan(st.session_state.get(PLAN_STATE), fund_names)
        st.session_state[PLAN_WIDGET] = stored or logic.default_plan(fund_names)
    return st.session_state[PLAN_WIDGET]


def resolve_sentiment_fund(fund_names: list[str]) -> str:
    """Market mood's fund selector, honouring both the URL and the widget.

    Same ownership rule as `resolve_lens`: `?fund=` seeds the selector, the
    widget then owns ordinary reruns, and a later EXTERNAL change to the URL is
    applied because the value no longer matches what this app last wrote
    (`SENTIMENT_FUND_SYNCED`). An unrecognised fund never enters widget state;
    `sync_query_params` rewrites the URL to the selection actually on screen.
    """
    raw = str(st.query_params.get("fund", ""))
    requested = raw if raw in fund_names else None

    if SENTIMENT_FUND_WIDGET not in st.session_state:
        st.session_state[SENTIMENT_FUND_WIDGET] = requested or fund_names[0]
    elif requested and raw != st.session_state.get(SENTIMENT_FUND_SYNCED):
        st.session_state[SENTIMENT_FUND_WIDGET] = requested
    st.session_state[SENTIMENT_FUND_SYNCED] = raw
    return st.session_state[SENTIMENT_FUND_WIDGET]


def sync_query_params() -> None:
    view = st.session_state.get("view", DEFAULT_VIEW)
    st.query_params["view"] = view
    # `?fund=` is shared by the two screens that ask about one fund: the fact
    # sheet and Market mood. Every other route drops it, so a link to the
    # allocation studio or the explorer never carries a stale fund.
    if view == "factsheet" and st.session_state.get("fund"):
        st.query_params["fund"] = st.session_state["fund"]
        st.session_state.pop(SENTIMENT_FUND_SYNCED, None)
    elif view == "sentiment" and st.session_state.get(SENTIMENT_FUND_WIDGET):
        chosen = st.session_state[SENTIMENT_FUND_WIDGET]
        st.query_params["fund"] = chosen
        st.session_state[SENTIMENT_FUND_SYNCED] = chosen
    else:
        if "fund" in st.query_params:
            del st.query_params["fund"]
        st.session_state.pop(SENTIMENT_FUND_SYNCED, None)
    # `?lens=` belongs to the advanced explorer only, so it never clutters a link
    # to another screen.
    if view == "advanced" and st.session_state.get(LENS_WIDGET):
        lens = st.session_state[LENS_WIDGET]
        st.query_params["lens"] = lens
        st.session_state[LENS_SYNCED] = lens
    else:
        if "lens" in st.query_params:
            del st.query_params["lens"]
        # Leaving the route clears the memo, so returning re-reads the URL.
        st.session_state.pop(LENS_SYNCED, None)


# The plan the user is carrying between screens, and the widget that shows it.
# They are separate keys on purpose: PLAN_STATE is the hand-off written by a
# call-to-action, PLAN_WIDGET is the multiselect the user then edits freely.
PLAN_STATE = "plan_funds"
PLAN_WIDGET = "alloc_funds"
# Per-fund weight boxes. The key carries the selection they belong to, so a
# different selection gets different widgets rather than inheriting old values.
WEIGHT_PREFIX = "weight_"

# The advanced explorer's own widgets.
LENS_WIDGET = "adv_lens"
# The last `?lens=` value this app wrote. Lets `resolve_lens` tell an external
# URL edit apart from an echo of our own synchronisation.
LENS_SYNCED = "adv_lens_synced"

# Market mood's own fund selector. A separate key from the fact sheet's `fund`
# widget on purpose: the two screens ask different questions, and sharing a key
# would make a choice on one silently move the other.
SENTIMENT_FUND_WIDGET = "sentiment_fund"
SENTIMENT_FUND_SYNCED = "sentiment_fund_synced"
ADV_FAMILY_WIDGET = "adv_families"
ADV_METHOD_WIDGET = "adv_methods"
ADV_PICK_WIDGET = "adv_picked"
DEFAULT_LENS = "sharpe"
MAX_ADVANCED_PICKS = 3

# Sections whose bodies hold Plotly figures or large tables. Each is keyed so its
# open state lives in session state and its body can be skipped while closed.
LAZY_SECTIONS = {
    "briefing_transcript": "lazy_briefing_transcript",
    "advanced_chart": "lazy_advanced_chart",
    "advanced_evidence": "lazy_advanced_evidence",
    "compare_evidence": "lazy_compare_evidence",
    "factsheet_drawdown": "lazy_fs_drawdown",
    "factsheet_holdings": "lazy_fs_holdings",
    "factsheet_sentiment": "lazy_fs_sentiment",
    "sentiment_coverage": "lazy_sent_coverage",
    "sentiment_research": "lazy_sent_research",
    "method_signal": "lazy_method_signal",
}


def goto(view: str, fund: str | None = None, preference: str | None = None,
         plan: list[str] | None = None) -> None:
    """Move to another screen. Used by every call-to-action button.

    `plan` is the list of funds a CTA is handing to the allocation page. It is
    written to both keys so the next render seeds the multiselect from it;
    afterwards the widget owns its own value and is never overwritten.
    """
    if view not in VIEWS:
        raise KeyError(f"unknown view {view!r}")
    st.session_state["view"] = view
    if fund is not None:
        st.session_state["fund"] = fund
    if preference is not None:
        st.session_state["pref"] = preference
    if plan is not None:
        st.session_state[PLAN_STATE] = list(plan)
        st.session_state[PLAN_WIDGET] = list(plan)
    st.rerun()


def lazy_expander(label: str, key: str):
    """An expander whose body only renders once the user opens it.

    Streamlit evaluates an expander's body on every run regardless of whether it
    is open, so a collapsed section holding a Plotly chart still costs a full
    figure build on first paint. Keying the expander puts its open state in
    session state, and `on_change="rerun"` makes opening it trigger the rerun
    that actually builds the content.

    Returns `(container, is_open)`; callers render the expensive part only when
    `is_open` is true, and a one-line placeholder otherwise.
    """
    container = st.expander(label, expanded=False, key=key, on_change="rerun")
    return container, bool(st.session_state.get(key))


def cta(label: str, view: str, *, key: str, fund: str | None = None,
        icon: str | None = None, constrain: bool = True) -> None:
    """The single dominant next-step button for a screen.

    Constrained to a column by default so it reads as a button rather than a
    full-width banner. Callers that are already inside a column pass
    `constrain=False`, because Streamlit allows only one level of nesting.
    """
    def _button() -> None:
        if st.button(label, key=key, type="primary", icon=icon, width="stretch"):
            goto(view, fund=fund)

    if constrain:
        holder, _ = st.columns([1, 1.4])
        with holder:
            _button()
    else:
        _button()


def render_sidebar(data: AppArtifacts) -> str:
    """The four-stage journey, with fund details and method as secondary links."""
    with st.sidebar:
        st.markdown(f"### {PRODUCT_NAME}")
        st.markdown(f'<p class="lt-note">{PROMISE}</p>', unsafe_allow_html=True)
        st.divider()

        resolve_view()          # seeds session state from the URL on first load
        active_stage = STAGE_OF.get(st.session_state["view"], DEFAULT_VIEW)
        for route, number, label, icon in JOURNEY:
            is_active = route == active_stage
            if st.button(
                f"{icon}  {number}. {label}", key=f"nav_{route}",
                type="primary" if is_active else "secondary", width="stretch",
            ):
                goto(route)

        st.markdown('<p class="lt-note" style="margin-top:0.9rem">More</p>',
                    unsafe_allow_html=True)
        for route, label in SECONDARY:
            if st.button(label, key=f"nav2_{route}", type="tertiary", width="stretch"):
                goto(route)

        st.divider()
        health = data.health
        st.markdown(
            f'<p class="lt-note"><b>{health["funds"]} funds</b> · '
            f'{health["families"]} families<br>Historical evidence: '
            f'{_date(health["equity_live"][0])} - {_date(health["equity_live"][1])}</p>',
            unsafe_allow_html=True,
        )
        note(STANDING_NOTE)
    return st.session_state["view"]


# ---------------------------------------------------------------------------
# 1. Start here
# ---------------------------------------------------------------------------

def render_overview(data: AppArtifacts) -> None:
    fact_sheet, health = data.fact_sheet, data.health
    # Crypto runs a slightly different window; that difference is disclosed where it
    # matters (the mixed-family warning and the annualisation disclosure) rather than
    # in the opening line, where two near-identical ranges only add noise.
    equity_start, equity_end = health["equity_live"]

    st.markdown('<p class="lt-eyebrow">Start here</p>', unsafe_allow_html=True)
    st.title(PROMISE)
    st.markdown(
        f'<p class="lt-hero">Compare {health["funds"]} systematic funds on the same '
        "historical evidence, then build an illustrative mix and see what you would "
        "actually be holding.</p>",
        unsafe_allow_html=True,
    )
    cta("Start building my plan", "compare", key="cta_overview",
        icon=":material/arrow_forward:")

    st.markdown(
        f'<p class="lt-note">Historical evidence: '
        f'<b>{_month_range(equity_start, equity_end)}</b>. {STANDING_NOTE}.</p>',
        unsafe_allow_html=True,
    )

    st.subheader("What matters most to you?")
    columns = st.columns(3, gap="medium")
    tints = ("mint", "lav", "peach")
    for column, (key, spec), tint in zip(columns, logic.RISK_PREFERENCES.items(),
                                         tints, strict=True):
        with column:
            card(f"{spec['icon']} {spec['label']}", spec["blurb"], kind=f"pref {tint}")
            if st.button("Show me these", key=f"pref_{key}", width="stretch"):
                goto("compare", preference=key)

    with st.expander("What the evidence showed", expanded=False):
        _evidence_cards(fact_sheet)
    with st.expander("Data health", expanded=False):
        _data_health(health)
    disclosure_expander(data, key="overview")


def _evidence_cards(fact_sheet: pd.DataFrame) -> None:
    """The findings that used to open the app. Same facts, one click down."""
    best_sharpe = fact_sheet.loc[fact_sheet["sharpe_ratio"].idxmax()]
    equity = fact_sheet[fact_sheet["asset_family"] == "Equity"]
    base = equity[equity["fund_name"] == BASE_FUND].iloc[0]
    fused = equity[equity["fund_name"] == FUSED_FUND].iloc[0]

    left, right = st.columns(2, gap="large")
    with left:
        card(
            "Best return for its risk, historically",
            f"{best_sharpe['fund_name']} earned the most per unit of risk, at "
            f"{_percent(best_sharpe['annualised_return'])} a year. Crypto funds use a "
            "365-day year, so they are not directly comparable with the others.",
            kind="mint",
        )
        card(
            "Mixing crypto in changed the risk, not just the return",
            "The combined funds hold the same 50 shares plus 10 cryptocurrencies. The "
            "steadiest method barely buys any crypto even though it is allowed to.",
        )
    with right:
        card(
            "The news-tilted fund did worse",
            f"It earned {fused['sharpe_ratio']:.2f} per unit of risk against "
            f"{base['sharpe_ratio']:.2f} for the untilted version, while trading about "
            "twice as much. We publish it because a negative result is still evidence.",
            kind="lav",
        )
        card(
            "No costs are charged anywhere",
            "Every return here ignores brokerage, spreads, and taxes. A fund that trades "
            "a lot would lose the most once real costs are applied.",
            kind="peach",
        )


def _data_health(health: dict) -> None:
    columns = st.columns(4)
    columns[0].metric("Daily fund observations", f"{health['return_observations']:,}")
    columns[1].metric("Published holdings", f"{health['published_holdings']:,}")
    columns[2].metric("Sector sentiment rows", f"{health['sentiment_observations']:,}")
    columns[3].metric("Latest rebalance", _date(health["latest_rebalance"]))
    note(
        f"All {EXPECTED_FUNDS} funds are validated when the app loads: one fact-sheet row "
        f"each, unique daily observations, no published holding at or below "
        f"{HOLDING_PRESENTATION_TOLERANCE:g}, and every fund's latest allocation summing "
        f"to 100% within {health['max_allocation_error']:.1e}. Sentiment covers "
        f"{health['sectors']} sectors to {_date(health['sentiment_end'])}."
    )


# ---------------------------------------------------------------------------
# 2. Choose a fund
# ---------------------------------------------------------------------------

def render_compare(data: AppArtifacts) -> None:
    fact_sheet = data.fact_sheet
    st.markdown('<p class="lt-eyebrow">Step 2 of 4</p>', unsafe_allow_html=True)
    st.title("Choose a fund")

    preference = resolve_preference()
    bands = logic.preference_bands(fact_sheet)

    if preference:
        spec = logic.RISK_PREFERENCES[preference]
        shortlist = logic.preference_shortlist(fact_sheet, preference)
        st.markdown(
            f'<p class="lt-lede">Because you chose <b>{spec["icon"]} '
            f'{spec["label"].lower()}</b>, here are the {len(shortlist)} funds whose '
            "past ups and downs were closest to that.</p>",
            unsafe_allow_html=True,
        )
        default = list(shortlist["fund_name"])
        with st.expander("Why these funds appear", expanded=False):
            for _, row in shortlist.iterrows():
                card(row["fund_name"], row["match_reason"])
            note(logic.NOT_A_RECOMMENDATION)
        if st.button("Clear my preference", key="clear_pref", type="tertiary"):
            st.session_state.pop("pref", None)
            st.rerun()
    else:
        st.markdown(
            '<p class="lt-lede">Pick up to three funds to put side by side on the same '
            "historical evidence.</p>",
            unsafe_allow_html=True,
        )
        default = data.fund_names[:logic.MAX_COMPARE_FUNDS]

    selected = st.multiselect(
        "Funds to compare", options=data.fund_names,
        default=default[:logic.MAX_COMPARE_FUNDS],
        max_selections=logic.MAX_COMPARE_FUNDS,
        help=f"Up to {logic.MAX_COMPARE_FUNDS} at once, so the table stays readable.",
    )
    if not selected:
        st.info("Pick at least one fund to compare.")
        return

    if len(set(selected)) >= 2:
        observe("compare_funds")            # two distinct funds actually side by side

    if logic.mixes_annualisation(fact_sheet, selected):
        st.warning(
            "You are comparing crypto with equity funds. They are measured over "
            "different calendars and slightly different dates, so treat the gap between "
            "them as indicative only.",
            icon=":material/warning:",
        )

    comparison = logic.comparison_table(fact_sheet, selected)
    st.subheader("How they compared, historically")
    beginner = comparison[["fund_name", *logic.BEGINNER_METRICS]].rename(
        columns={"fund_name": "Fund", **logic.BEGINNER_METRIC_LABELS}
    )
    st.dataframe(
        beginner, width="stretch", hide_index=True,
        column_config={
            label: st.column_config.NumberColumn(format="percent")
            for label in logic.BEGINNER_METRIC_LABELS.values()
        },
    )
    note(
        "“How much it moved” is annualised volatility and “Biggest historical fall” is "
        "the maximum drawdown — the worst peak-to-trough drop in this sample. "
        "“Trading activity” is turnover: how much of the fund is bought and sold at each "
        "monthly rebalance. All figures are before costs."
    )

    if preference:
        card(
            "Why these may match what you chose",
            logic.RISK_PREFERENCES[preference]["blurb"] + " These funds sat in that part "
            "of the range historically. " + logic.NOT_A_RECOMMENDATION,
            kind="mint",
        )

    st.write("")
    left, right = st.columns(2)
    with left:
        # Carries the funds the user is actually looking at into the plan.
        if st.button("Build my plan with these", key="cta_compare_plan",
                     type="primary", icon=":material/arrow_forward:", width="stretch"):
            goto("allocate", plan=logic.sanitise_plan(selected, data.fund_names))
    with right:
        if st.button("See fund details", key="cta_compare_details", width="stretch"):
            goto("factsheet", fund=selected[0])

    if st.button("I know what I'm looking for", key="cta_compare_advanced",
                 type="tertiary"):
        goto("advanced")

    evidence, evidence_open = lazy_expander("See more evidence", LAZY_SECTIONS["compare_evidence"])
    with evidence:
        if evidence_open:
            _compare_evidence(data, comparison, selected, bands)
        else:
            st.caption("Full statistics, the risk-return map, growth, drawdown, and "
                       "turnover charts. Opens on click.")
    disclosure_expander(data, key="compare")


def _compare_evidence(data: AppArtifacts, comparison: pd.DataFrame,
                      selected: list[str], bands: pd.Series) -> None:
    """The full statistics dashboard, one click down from the choice tool."""
    display = comparison.drop(columns=["periods_per_year"]).copy()
    st.dataframe(
        logic.display_columns(display), width="stretch", hide_index=True,
        column_config={
            "Annualised return": st.column_config.NumberColumn(format="percent"),
            "Annualised volatility": st.column_config.NumberColumn(format="percent"),
            "Maximum drawdown": st.column_config.NumberColumn(format="percent"),
            "Average turnover": st.column_config.NumberColumn(format="percent"),
            "Sharpe ratio": st.column_config.NumberColumn(format="%.3f"),
            "Growth of $1": st.column_config.NumberColumn(format="$%.4f"),
            "Current holdings": st.column_config.NumberColumn(format="%d"),
        },
    )
    note(
        f"**Sharpe ratio**: {logic.SHARPE_IN_PLAIN_ENGLISH} Annualised return is "
        "geometric; Sharpe assumes a zero risk-free rate; maximum drawdown is measured "
        "against a high-water mark starting at the initial $1; turnover is one-way."
    )
    st.download_button(
        "Download this comparison (CSV)", data=logic.to_csv_bytes(comparison),
        file_name=f"{PRODUCT_SLUG}_fund_comparison.csv", mime="text/csv",
    )

    st.markdown("**Risk against return**")
    st.plotly_chart(ch.risk_return_scatter(comparison), width="stretch",
                    config={"displayModeBar": False})
    returns = logic.fund_returns(data.fund_returns, selected)
    st.markdown("**Growth of $1, and the falls along the way**")
    st.plotly_chart(ch.growth_chart(returns, selected), width="stretch",
                    config={"displayModeBar": False})
    st.plotly_chart(ch.drawdown_chart(returns, selected), width="stretch",
                    config={"displayModeBar": False})
    st.markdown("**Trading activity, before costs**")
    st.plotly_chart(ch.comparison_bar(comparison, "average_turnover",
                                      "Average one-way turnover per rebalance"),
                    width="stretch", config={"displayModeBar": False})


# ---------------------------------------------------------------------------
# 3. Fund details
# ---------------------------------------------------------------------------

def render_fact_sheet(data: AppArtifacts) -> None:
    fund_names = data.fund_names
    resolve_fund(fund_names)   # seeds session state from ?fund= on first load
    st.markdown('<p class="lt-eyebrow">Fund details</p>', unsafe_allow_html=True)
    fund = st.selectbox("Fund", fund_names, key="fund")
    row = logic.fact_sheet_row(data.fact_sheet, fund)
    st.title(fund)

    bands = logic.preference_bands(data.fact_sheet)
    band = bands.get(fund)
    preference = resolve_preference()

    # 1. What is this fund? 2. What was the ride like? 3. What is the worst case?
    family = str(row["asset_family"]).lower()
    holds = {"equity": "50 large US shares", "crypto": "10 cryptocurrencies",
             "combined": "50 large US shares plus 10 cryptocurrencies"}[family]
    st.markdown(
        f'<span class="lt-pill">{row["asset_family"]}</span>'
        f'<span class="lt-pill lav">{row["method"]}</span>'
        f'<span class="lt-pill peach">{int(row["periods_per_year"])}-day year</span>',
        unsafe_allow_html=True,
    )
    answer(
        f"It holds {holds}, rebalanced monthly.",
        f"Between {_date(row['live_start_date'])} and {_date(row['live_end_date'])} it "
        f"returned about {_percent(row['annualised_return'], 1)} a year, moved about "
        f"{_percent(row['annualised_volatility'], 1)} a year, and its worst fall was "
        f"{_percent(row['max_drawdown'], 1)}.",
    )

    top = st.columns(3)
    top[0].metric("Historical return", _percent(row["annualised_return"], 1),
                  help="Annualised, geometric, before costs.")
    top[1].metric("How much it moved", _percent(row["annualised_volatility"], 1),
                  help="Annualised volatility of daily returns.")
    top[2].metric("Biggest historical fall", _percent(row["max_drawdown"], 1),
                  help="Maximum drawdown: the worst peak-to-trough drop in this sample.")

    if row["method"] == ADVANCED_METHOD:
        _max_sharpe_fact_sheet_card(data, fund, row)
    if preference and band == preference:
        card(
            "Why this appeared in your shortlist",
            logic.match_reason(row, band) + " " + logic.NOT_A_RECOMMENDATION,
            kind="mint",
        )

    _sentiment_connection_section(data, fund, row)

    st.subheader("What $1 would have become")
    returns = logic.fund_returns(data.fund_returns, [fund])
    st.plotly_chart(ch.growth_chart(returns, [fund]), width="stretch",
                    config={"displayModeBar": False})
    note(
        f"Historical backtest from {_date(row['live_start_date'])} to "
        f"{_date(row['live_end_date'])}, before any costs. Past results do not indicate "
        "future returns."
    )

    st.write("")
    # Adds THIS fund to whatever plan the user already has, without duplicating it
    # and without inventing companions to satisfy the two-fund minimum.
    plan_now = current_plan(data.fund_names)
    holder, _ = st.columns([1, 1.4])
    with holder:
        if st.button("Add to my plan", key="cta_factsheet", type="primary",
                     icon=":material/add:", width="stretch"):
            goto("allocate", plan=logic.add_to_plan(plan_now, fund, data.fund_names))
    if fund in plan_now:
        note("This fund is already in your plan.")

    falls, falls_open = lazy_expander("See the falls along the way",
                                      LAZY_SECTIONS["factsheet_drawdown"])
    with falls:
        if falls_open:
            st.plotly_chart(ch.drawdown_chart(returns, [fund]), width="stretch",
                            config={"displayModeBar": False})
        else:
            st.caption("The drawdown chart. Opens on click.")

    holdings_box, holdings_open = lazy_expander("What it holds right now",
                                                LAZY_SECTIONS["factsheet_holdings"])
    with holdings_box:
        if holdings_open:
            _holdings_detail(data, fund, row)
        else:
            st.caption("Every current position, its sector split, and the download. "
                       "Opens on click.")

    with st.expander("All the numbers", expanded=False):
        _fact_sheet_stats(row)
    disclosure_expander(data, key="factsheet")


def _sentiment_connection_section(data: AppArtifacts, fund: str, row: pd.Series) -> None:
    """How the news index relates to THIS fund - one card, then the evidence.

    The card is always visible because the honest answer for twelve of thirteen
    funds is "it does not set the weights", and that belongs on the page rather
    than behind a click. The charts sit in a lazy expander: three Plotly figures
    are worth building only when someone asks for them.

    The class names the data uses - direct, exposure, none - never reach the
    screen, and neither does a research scenario name: naming an overlay that is
    not offered would read as a fund the investor could choose.
    """
    connection = logic.fund_sentiment_connection(data.sentiment_fund_links, fund)
    snapshot = _date(connection["as_of_date"])
    mapped = float(connection["mapped_weight_share_latest"])
    unmapped = float(connection["unmapped_weight_share_latest"])
    family = str(row["asset_family"])

    st.subheader("How market news connects to this fund")
    if connection["sets_weights"]:
        body = (
            f"This is the only published fund whose weights use the sector news score. At "
            f"each monthly rebalance the score adjusts the underlying {BASE_FUND} weights: "
            "sectors with better recent news are scaled up a little, weaker ones down, and "
            "the result is renormalised. That describes how the fund was built and what "
            f"happened in the {_date(row['live_start_date'])} to "
            f"{_date(row['live_end_date'])} backtest - it is not an expected return."
        )
    elif family == CRYPTO_LABEL:
        body = (
            "The news dataset covers the equity sectors, not cryptocurrencies, so this fund "
            "has no supported holding-level news signal. Nothing here is missing or broken: "
            "the headlines simply describe companies this fund does not hold. "
            "<b>Not covered does not mean neutral</b>, and it does not mean positive or "
            f"negative either - there is no reading to report. Snapshot: {snapshot}."
        )
    else:
        crypto_sentence = (
            f" The remaining {_percent(unmapped, 1)} sits in cryptocurrencies, which the "
            "equity-news dataset does not cover."
            if family == "Combined" and unmapped > 0 else ""
        )
        body = (
            f"{_percent(mapped, 1)} of this fund's latest target allocation sits in equity "
            f"sectors the news dataset covers.{crypto_sentence} The news score did not "
            "choose or change these weights - they come from the fund's own method. The "
            "connection only shows which parts of the fund can be discussed using sector "
            f"news. Snapshot: {snapshot}."
        )
    card(str(connection["relationship_headline"]), body, kind="mint")

    box, opened = lazy_expander("See the news connection and history",
                                LAZY_SECTIONS["factsheet_sentiment"])
    with box:
        if opened:
            _sentiment_connection_detail(data, fund, row)
        else:
            st.caption("Current news coverage, historical mood periods, and uncertainty. "
                       "Opens on click.")


def _sentiment_connection_detail(data: AppArtifacts, fund: str, row: pd.Series) -> None:
    """The three figures, each with the sentence a reader needs to read it."""
    family = str(row["asset_family"])

    st.markdown("**Current news coverage**")
    exposure = logic.latest_fund_sentiment_exposure(data.sentiment_latest_exposure, fund)
    st.plotly_chart(ch.sentiment_exposure_bar(exposure), width="stretch",
                    config={"displayModeBar": False})
    note(
        "Teal marks an equity sector the news dataset covers. Grey marks a holding it does "
        "not cover. Coverage says only that sector news can describe that holding - it does "
        "not mean sentiment selected the weight."
    )

    st.markdown("**Historical mood periods**")
    summary = logic.fund_mood_period_summary(data.sentiment_mood_summary, fund)
    st.plotly_chart(ch.mood_period_return_bar(summary), width="stretch",
                    config={"displayModeBar": False})
    alignment = (
        "Because cryptocurrencies trade at weekends, each day was matched to the most recent "
        "earlier equity trading date that had a mood reading."
        if family == CRYPTO_LABEL else
        "Each day was grouped using the market mood state on that same equity trading date."
    )
    note(
        "Daily historical returns are grouped by whether the 20-day market news tone was "
        "low, typical or high compared with everything observed <b>before</b> that date. "
        "<b>Low means low relative to prior history, not negative news</b> - the most recent "
        "reading is low and still positive. " + alignment + " The bars describe what "
        "happened in this sample; they do not predict the next period."
    )

    st.markdown("**Uncertainty check**")
    contrast = logic.fund_mood_period_contrast(data.sentiment_mood_contrast, fund)
    st.plotly_chart(ch.mood_contrast_interval_chart(contrast), width="stretch",
                    config={"displayModeBar": False})
    note(
        "The dot is the historical annualised return difference between high-mood and "
        "low-mood periods. The line is the 95% resampled interval, drawn by re-sampling the "
        "same history in blocks. The vertical line marks no historical difference, and a "
        "wider line means more uncertainty about where the difference sits. This is "
        "exploratory historical evidence about past periods - not a forecast, and not a "
        "finding that news moved these returns."
    )


def _holdings_detail(data: AppArtifacts, fund: str, row: pd.Series) -> None:
    holdings = logic.fund_holdings(data.holdings, fund)
    allocation = logic.fund_allocation(data.allocations, fund)
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.plotly_chart(ch.holdings_bar(holdings, top=15), width="stretch",
                        config={"displayModeBar": False})
        if len(holdings) > 15:
            note(f"Showing the 15 largest of {len(holdings)} positions.")
    with right:
        st.plotly_chart(ch.allocation_bar(allocation), width="stretch",
                        config={"displayModeBar": False})

    table = holdings[["holding_rank", "ticker", "sector_or_asset_class", "target_weight"]]
    st.dataframe(
        logic.display_columns(table), width="stretch", hide_index=True,
        height=min(420, 38 + 35 * min(len(table), 10)),
        column_config={
            "Target weight": st.column_config.NumberColumn(format="percent"),
            "Rank": st.column_config.NumberColumn(format="%d"),
        },
    )
    note(
        f"These are the target weights set at the last rebalance "
        f"({_date(row['latest_rebalance_date'])}), not live weights — real weights drift "
        f"with prices in between. Positions at or below "
        f"{HOLDING_PRESENTATION_TOLERANCE:g} are optimiser residue and are not published."
    )
    st.download_button(
        f"Download {fund} holdings (CSV)", data=logic.to_csv_bytes(holdings),
        file_name=f"{PRODUCT_SLUG}_holdings_{fund.lower().replace(' ', '_')}.csv",
        mime="text/csv",
    )


def _fact_sheet_stats(row: pd.Series) -> None:
    first = st.columns(4)
    first[0].metric("Sharpe ratio", f"{row['sharpe_ratio']:.3f}",
                    help=logic.SHARPE_IN_PLAIN_ENGLISH + " Zero risk-free rate assumed.")
    first[1].metric("Growth of $1", f"${row['final_growth_of_1']:.4f}")
    first[2].metric("Average turnover", _percent(row["average_turnover"]))
    first[3].metric("Maximum turnover", _percent(row["max_turnover"]))
    second = st.columns(4)
    second[0].metric("Live observations", f"{int(row['n_live_observations']):,}")
    second[1].metric("Rebalances", f"{int(row['n_rebalances'])}")
    second[2].metric("Estimation window", f"{int(row['estimation_window_days'])} days")
    second[3].metric("Current holdings", f"{int(row['number_of_current_holdings'])}")
    note(
        f"Out-of-sample from {_date(row['live_start_date'])} to "
        f"{_date(row['live_end_date'])}, annualised on "
        f"{int(row['periods_per_year'])} periods a year."
    )


# ---------------------------------------------------------------------------
# 4. Build my plan
# ---------------------------------------------------------------------------

def render_allocation(data: AppArtifacts) -> None:
    st.markdown('<p class="lt-eyebrow">Step 3 of 4</p>', unsafe_allow_html=True)
    st.title("Build my plan")
    st.markdown(
        '<p class="lt-lede">Split an illustrative amount across a few funds and see what '
        "you would actually be holding. Nothing is bought and no return is predicted.</p>",
        unsafe_allow_html=True,
    )

    step_label("Step 1 · How much are we illustrating?")
    amount = st.number_input(
        "Illustrative amount (A$)", min_value=100.0, max_value=100_000_000.0,
        value=100_000.0, step=1_000.0, format="%.2f",
        help="Only used to turn your percentages into dollar figures. No money moves.",
    )
    note("Pick any figure — it just makes the percentages easier to picture.")

    step_label(f"Step 2 · Pick {logic.MIN_ALLOCATION_FUNDS} to "
               f"{logic.MAX_ALLOCATION_FUNDS} funds")
    # Seeded once from whatever the user carried in; after that the widget owns it.
    resolve_plan_widget(data.fund_names)
    selected = st.multiselect(
        "Funds in your plan", options=data.fund_names, key=PLAN_WIDGET,
        max_selections=logic.MAX_ALLOCATION_FUNDS,
        help="One fund is a valid plan. The cap keeps the mix readable.",
    )
    note(
        f"Choose up to {logic.MAX_ALLOCATION_FUNDS} funds to keep your plan easy to "
        "understand. More funds do not always mean better diversification because some "
        "funds hold similar assets."
    )
    note("Not sure? Two or three funds from your shortlist is a simple starting point, "
         "but choosing one fund is also allowed.")

    if not selected:
        st.info(f"Pick at least {logic.MIN_ALLOCATION_FUNDS} fund to build a plan.")
        if st.button("Choose a fund", key="cta_allocate_pick"):
            goto("compare")
        return

    single_fund = len(selected) == 1
    step_label("Step 3 · Adjust the mix")
    defaults = logic.even_weights(selected)

    # Each weight box owns its value once created, so a changed fund selection
    # would otherwise inherit the previous split - three funds at 33.34/33.33/33.33
    # becoming a one-fund plan stuck at 33.34%. Deleting the keys is not enough:
    # re-creating a widget under the SAME key leaves the browser showing the old
    # number while Python uses the new one. Making the key depend on the selection
    # creates genuinely new widgets instead, so the even split reaches the screen -
    # and returning to an earlier selection restores the weights typed for it.
    signature = logic.plan_signature(selected, data.fund_names)
    if single_fund:
        # One fund takes the whole plan by construction, so there is nothing to
        # adjust - but the input stays visible so the 100% is stated, not implied.
        note("With one fund selected, it takes 100% of your plan.")
    else:
        note("We start you at an even split. Change any number and the total updates "
             "below; it has to add up to 100%.")
    weights: dict[str, float] = {}
    columns = st.columns(len(selected))
    for column, fund in zip(columns, selected, strict=True):
        with column:
            weights[fund] = st.number_input(
                fund, min_value=0.0, max_value=100.0, value=defaults[fund], step=1.0,
                format="%.2f", key=f"{WEIGHT_PREFIX}{signature}_{fund}",
                help="Percentage of your amount going to this fund.",
            )

    check = logic.validate_allocation(weights)
    if not check.valid:
        st.error(
            f"{check.message} Adjust a number above — your weights are never adjusted "
            "for you, because showing you a plan you did not choose would be worse.",
            icon=":material/error:",
        )
        return
    st.success(f"Your mix adds up to {check.total_percent:.2f}%.",
               icon=":material/check_circle:")

    dollars = logic.dollar_allocation(weights, amount)
    exposure = logic.look_through_exposure(weights, data.allocations, amount=amount)

    step_label("Step 4 · What you would be holding")
    observe("plan_exposure")               # a valid plan reached the exposure answer
    answer("Here is where your money would sit.", logic.plain_exposure_summary(exposure))
    if single_fund:
        # Informational, never blocking: the plan below is already complete.
        card(
            "One fund selected",
            "Your plan uses one fund, so there is no diversification across "
            f"{PRODUCT_NAME} funds. The fund itself may still hold many underlying "
            "assets.",
            kind="peach",
        )
    st.plotly_chart(
        ch.allocation_bar(exposure, value_column="exposure_share",
                          label_column="sector_or_asset_class"),
        width="stretch", config={"displayModeBar": False},
    )
    note(
        "If 50% of your plan is in a fund that holds 20% Healthcare, then 10% of your "
        "overall plan is exposed to Healthcare. That is all this chart does, added up "
        "across every fund you picked."
    )

    st.write("")
    # The label names where the button actually goes. The exposure answer is
    # already above it; the next screen is the news-sentiment diagnostic.
    cta("Explore market mood", "sentiment", key="cta_allocate",
        icon=":material/arrow_forward:")

    with st.expander("Show the calculation", expanded=False):
        st.markdown(
            "Each fund's own sector weights are multiplied by the share of your plan in "
            "that fund, then added up across funds. Formally:"
        )
        st.latex(
            r"\text{exposure}_{\text{sector}} = \sum_{\text{funds}} "
            r"w^{\text{investor}}_{\text{fund}} \times "
            r"w^{\text{target}}_{\text{fund},\,\text{sector}}"
        )
        total = float(exposure["exposure_share"].sum())
        note(
            f"Exposure totals {total * 100:.4f}% of your plan, reconciled to 100% within "
            f"{ALLOCATION_TOLERANCE:g}. It combines each fund's target weights from its "
            "most recent rebalance; the funds need not have rebalanced on the same day."
        )
    with st.expander("See the full tables", expanded=False):
        _allocation_tables(dollars, exposure)
    with st.expander("What this tool does not do", expanded=False):
        card(
            "It does not predict anything",
            "It does not forecast a return, combine the funds' risk statistics, or "
            "execute anything. Blending risk across funds would need a cross-fund "
            "relationship this project never estimated.",
            kind="peach",
        )
        note(NOT_ADVICE)
    disclosure_expander(data, key="allocate")


def _allocation_tables(dollars: pd.DataFrame, exposure: pd.DataFrame) -> None:
    plan = dollars[["fund_name", "weight_percent", "amount"]]
    st.dataframe(
        plan.rename(columns={
            "fund_name": "Fund", "weight_percent": "Weight",
            "amount": f"Amount ({logic.CURRENCY_PREFIX})",
        }),
        width="stretch", hide_index=True,
        column_config={
            "Weight": st.column_config.NumberColumn(format="%.2f%%"),
            f"Amount ({logic.CURRENCY_PREFIX})":
                st.column_config.NumberColumn(format="A$%.2f"),
        },
    )
    st.metric("Total allocated", logic.format_dollars(float(dollars["amount"].sum())))

    exposure_display = exposure[["sector_or_asset_class", "exposure_percent", "amount"]]
    st.dataframe(
        exposure_display.rename(columns={
            "sector_or_asset_class": "Sector / asset class",
            "exposure_percent": "Share of your plan",
            "amount": f"Amount ({logic.CURRENCY_PREFIX})",
        }),
        width="stretch", hide_index=True,
        height=min(430, 38 + 35 * min(len(exposure_display), 11)),
        column_config={
            "Share of your plan": st.column_config.NumberColumn(format="%.2f%%"),
            f"Amount ({logic.CURRENCY_PREFIX})":
                st.column_config.NumberColumn(format="A$%.2f"),
        },
    )
    st.download_button(
        "Download your plan (CSV)",
        data=logic.to_csv_bytes(logic.allocation_plan_csv(dollars, exposure), rename=False),
        file_name=f"{PRODUCT_SLUG}_allocation_plan.csv", mime="text/csv",
    )


# ---------------------------------------------------------------------------
# 5. Market mood
# ---------------------------------------------------------------------------

def render_sentiment(data: AppArtifacts) -> None:
    st.markdown('<p class="lt-eyebrow">Step 4 of 4 · Learn</p>', unsafe_allow_html=True)
    st.title("Market mood")
    observe("mood_learning")                # the learning content is on screen

    sectors = data.sectors
    latest = logic.latest_market_mood(data.sentiment_mood_states)
    reading = float(latest["mood_20d"])
    direction = "positive" if reading > 0 else "negative" if reading < 0 else "flat"
    state_label = str(latest["relative_state_label"]).lower()

    answer(
        f"On {_date(latest['date'])} the market-wide news tone was {reading:+.3f} — "
        f"{direction}, and {state_label}.",
        f"Two different ideas sit in that one line. <b>{direction.capitalize()}</b> means "
        f"the score is above zero. <b>{state_label.capitalize()}</b> means the same 20-day "
        "reading sits in the bottom third of everything observed <b>before</b> that date. "
        "A low reading can still be a positive one, as this is.",
    )
    note(
        "Low does not mean negative, and it does not mean bad news. The market-wide series "
        "is lagged by one trading day, so a headline can never be paired with the same "
        "day's fund comparison."
    )

    chosen = st.multiselect(
        "Sectors to show", options=sectors, default=sectors[:3],
        help="Add or remove sectors to see how their news tone moved.",
    )
    if not chosen:
        st.info("Pick at least one sector.")
        return

    shown = logic.sentiment_series(data.sentiment, chosen, "raw_sentiment_index")
    st.plotly_chart(
        ch.sentiment_chart(shown, show_daily=len(chosen) <= DAILY_UNDERLAY_MAX_SECTORS,
                           rolling_window=ROLLING_WINDOW),
        width="stretch", config={"displayModeBar": False},
    )

    note(
        "The chart above shows the <b>raw same-day</b> headline tone for each sector. The "
        "fund history below uses the <b>one-day-lagged, market-wide</b> series instead, so "
        "no fund is compared against news it could not have seen."
    )

    _mood_fund_connection(data)

    card(
        "What this score does and does not tell you",
        "It measures the <b>tone of the words</b> in news headlines about each sector — "
        "nothing more. It is not a forecast, and the one fund that traded on it did "
        "worse than the version that ignored it.",
        kind="peach",
    )

    st.write("")
    cta("See how it all works", "method", key="cta_sentiment",
        icon=":material/arrow_forward:")

    with st.expander("Sector-by-sector detail", expanded=False):
        _sentiment_detail(shown, chosen)

    coverage, coverage_open = lazy_expander("How news coverage varies",
                                            LAZY_SECTIONS["sentiment_coverage"])
    with coverage:
        if coverage_open:
            st.plotly_chart(ch.coverage_chart(shown), width="stretch",
                            config={"displayModeBar": False})
            note(
                "Share of each sector's five companies with at least one headline that "
                "day. Materials, Real Estate, and Utilities are covered about half as "
                "often as Consumer or Tech, and days with no news count as neutral."
            )
        else:
            st.caption("How often each sector's companies actually make the news. "
                       "Opens on click.")

    research, research_open = lazy_expander(
        "Research lab: How we tested financial-language sentiment",
        LAZY_SECTIONS["sentiment_research"]
    )
    with research:
        if research_open:
            _render_model_comparison(data)
        else:
            st.caption(f"A {BASELINE_MODEL}-versus-{RESEARCH_MODEL} robustness study on "
                       "the same headlines. Opens on click.")
    disclosure_expander(data, key="sentiment")

    _briefing_section(data)

def _sentiment_detail(series: pd.DataFrame, chosen: list[str]) -> None:
    summaries = [logic.sentiment_summary(series, sector) for sector in sorted(chosen)]
    table = pd.DataFrame([{
        "Sector": s["sector"],
        "As at": pd.Timestamp(s["latest_date"]).strftime("%d %b %Y"),
        "Recent tone": s["latest_rolling"],
        "Against its own history": s["rolling_percentile"],
        "Coverage that day": s["latest_coverage"],
        "Headlines in sample": s["total_headlines"],
    } for s in summaries])
    st.dataframe(
        table, width="stretch", hide_index=True,
        height=min(400, 38 + 35 * min(len(table), 10)),
        column_config={
            "Recent tone": st.column_config.NumberColumn(format="%.4f"),
            "Against its own history": st.column_config.NumberColumn(format="%.0f%%"),
            "Coverage that day": st.column_config.NumberColumn(format="percent"),
            "Headlines in sample": st.column_config.NumberColumn(format="%d"),
        },
    )
    note(
        f"“Recent tone” is a {ROLLING_WINDOW}-trading-day average of the sector's score, "
        "from -1 to +1. The percentile compares it against that sector's own history. "
        "A strategy may only act on the lagged series: a Saturday headline and a Monday "
        "headline both land on Monday, so both are first usable on Tuesday."
    )
    st.download_button(
        "Download this sentiment data (CSV)",
        data=logic.to_csv_bytes(series, rename=False),
        file_name=f"{PRODUCT_SLUG}_sector_sentiment.csv", mime="text/csv",
    )


def _render_model_comparison(data: AppArtifacts) -> None:
    """The VADER-vs-FinVADER robustness study, read from precomputed CSVs.

    Scope of the sentiment models, stated precisely because it is easy to overstate:
    only TWO published things consume a sentiment score - the standalone sector index,
    and the `Equity Risk Parity + Sentiment` fund. Every other fund is return-only
    portfolio strategies and touch neither model.
    """
    row = data.model_comparison.iloc[0]
    st.markdown(
        f"<p class='lt-lede'><b>{BASELINE_MODEL}</b> remains the "
        f"<b>{BASELINE_MODEL_ROLE}</b>: the standalone sector sentiment index above and "
        f"the published <b>{FUSED_FUND}</b> fund use it. The other "
        f"{RETURN_ONLY_FUNDS} funds are return-only and do not use either sentiment "
        f"model. <b>{RESEARCH_MODEL}</b> — {BASELINE_MODEL} plus two finance word lists "
        f"— was run over the same headlines as a <b>{RESEARCH_MODEL_ROLE}</b>. Nothing "
        "here changes a published fund.</p>",
        unsafe_allow_html=True,
    )

    columns = st.columns(3)
    columns[0].metric(
        f"{BASELINE_MODEL} scores exactly zero", f"{row['vader_exact_zero_pct']:.2f}%",
        help=f"Share of the {int(row['aligned_headline_rows']):,} aligned headlines the "
             "published model leaves at exactly zero.",
    )
    columns[1].metric(
        f"{RESEARCH_MODEL} scores exactly zero", f"{row['finvader_exact_zero_pct']:.2f}%",
        help="The two finance word lists match vocabulary the general-purpose lexicon "
             "does not carry, so fewer headlines score zero.",
    )
    columns[2].metric(
        "Scores that changed", f"{row['scores_changed_pct']:.1f}%",
        help=f"Pearson correlation between the two models is "
             f"{row['pearson_correlation']:.3f} across every aligned headline.",
    )

    st.markdown(
        f"The two models agree on the direction of the news far more often than not, but "
        f"{RESEARCH_MODEL} puts a number on headlines {BASELINE_MODEL} leaves at zero: "
        f"**{row['vader_zero_finvader_nonzero_pct']:.1f}%** of all headlines move from an "
        f"exact zero to a non-zero score. It also reads the same news less positively "
        f"overall — a mean compound score of **{row['finvader_mean_compound']:.4f}** "
        f"against **{row['vader_mean_compound']:.4f}**. Signs disagree on "
        f"**{row['sign_flips_both_nonzero_pct_of_all_rows']:.1f}%** of all aligned "
        f"headlines, equivalent to "
        f"**{row['sign_flips_pct_of_both_nonzero']:.1f}%** of the "
        f"{int(row['both_nonzero_rows']):,} headlines where both models produce "
        "non-zero scores."
    )

    if not MODEL_ACCURACY_IS_TESTABLE:
        card(
            "Better coverage is not better accuracy",
            f"{RESEARCH_MODEL} matches more finance vocabulary, so fewer headlines score "
            f"exactly zero. That is a <b>coverage</b> result. It is not evidence that the "
            f"new scores are <b>right</b>: none of these "
            f"{int(row['aligned_headline_rows']):,} headlines carries a human sentiment "
            f"label, so neither model's accuracy can be measured here. "
            f"{row['new_nonzero_below_negligible_pct']:.0f}% of the newly scored headlines "
            f"land within {row['negligible_score_threshold']:.2f} of zero anyway — close "
            "to the neutral reading they replaced.",
            kind="peach",
        )

    st.markdown("**Did the better lexicon change the portfolio conclusion?** No.")
    fusion_rows = data.finvader_fusion.set_index("metric")
    table = pd.DataFrame([{
        "Measure": label,
        f"{BASE_FUND} (base fund)": logic.format_scenario_metric(
            metric, fusion_rows.loc[metric, "published_base"]
        ),
        f"+ {BASELINE_MODEL} tilt (published)": logic.format_scenario_metric(
            metric, fusion_rows.loc[metric, "published_vader_fusion"]
        ),
        f"+ {RESEARCH_MODEL} tilt (research)": logic.format_scenario_metric(
            metric, fusion_rows.loc[metric, "finvader_research_scenario"]
        ),
    } for metric, label in logic.SCENARIO_TABLE_METRICS])
    # Values are pre-formatted strings: Streamlit's column_config applies one format per
    # COLUMN, but these rows mix percentages with a unitless ratio.
    st.dataframe(table, width="stretch", hide_index=True)

    sharpe = fusion_rows.loc["sharpe_ratio"]
    turnover = fusion_rows.loc["average_turnover"]
    note(
        f"Same {DECLARED_TILT_STRENGTH:.0%} multiplicative tilt, same {ROLLING_WINDOW}-day "
        f"signal window, same base fund, same dates, same walk-forward engine — only the "
        f"sentiment model differs, and the tilt strength was not re-chosen afterwards. The "
        f"{RESEARCH_MODEL} tilt scores "
        f"{sharpe['finvader_research_scenario']:.3f} against "
        f"{sharpe['published_vader_fusion']:.3f} for the published {BASELINE_MODEL} tilt, "
        f"so it is the better of the two tilts — but both sit below the untilted base fund "
        f"at {sharpe['published_base']:.3f}, and it turns over "
        f"{turnover['finvader_research_scenario']:.2%} against "
        f"{turnover['published_base']:.2%} to get there."
    )
    card(
        "This scenario is not a fund",
        # Never give this scenario a number. An ordinal invites the reader to count it
        # as a fund, and it goes stale the moment the shelf changes size.
        f"The {RESEARCH_MODEL} tilt is a robustness check, not an investable fund. It is "
        "not offered, not investable, and appears in no fact sheet, holdings table, or "
        f"allocation. {PRODUCT_NAME} continues to offer the same {EXPECTED_FUNDS} funds: "
        f"{RETURN_ONLY_FUNDS} return-only base funds and one published "
        f"{BASELINE_MODEL}-tilted fund. {RESEARCH_MODEL} remains a non-investable "
        "research scenario.",
        kind="lav",
    )


# ---------------------------------------------------------------------------
# 7. Advanced fund explorer (opt-in; the guided journey never routes here)
# ---------------------------------------------------------------------------

# Streamlit turns a container key into an `st-key-<key>` class on the wrapper,
# which is what the responsive rules in `inject_styles` target. Hyphens, not
# underscores, so the class reads the same way as the rest of the stylesheet.
RANK_DESKTOP_KEY = "lt-rank-desktop"
RANK_MOBILE_KEY = "lt-rank-mobile"

ADVANCED_TABLE_LABELS = {
    "historical_rank": "Rank",
    "fund_name": "Fund",
    "asset_family": "Family",
    "method": "Method",
    "annualised_return": "Annualised return",
    "annualised_volatility": "Annualised volatility",
    "sharpe_ratio": "Sharpe ratio",
    "max_drawdown": "Maximum drawdown",
    "average_turnover": "Average turnover",
}


def _rank_metric_text(column: str, value: float) -> str:
    """One metric, formatted the way the desktop table formats it."""
    if column in logic.PERCENT_METRICS:
        return _percent(value)
    return "n/a" if value is None or pd.isna(value) else f"{value:.3f}"


def _mobile_rank_list(ranked: pd.DataFrame, metric: str) -> str:
    """The ranking as one compact row per fund, for a phone-width screen.

    Carries the five things a narrow screen has room for - rank, fund, family,
    method, and the metric the active lens ranked on. Everything else stays in
    the "See all metrics" section below it.
    """
    label = logic.label_for(metric)
    rows = "".join(
        '<li class="lt-rank-row">'
        f'<span class="lt-rank-num">{int(row.historical_rank)}</span>'
        '<span class="lt-rank-body">'
        f'<span class="lt-rank-name">{row.fund_name}</span>'
        f'<span class="lt-rank-tags">{row.asset_family} &middot; {row.method}</span>'
        "</span>"
        '<span class="lt-rank-metric">'
        f"<b>{_rank_metric_text(metric, getattr(row, metric))}</b>"
        f'<span class="lt-rank-unit">{label}</span>'
        "</span></li>"
        for row in ranked.itertuples(index=False)
    )
    return f'<ol class="lt-rank">{rows}</ol>'


MOBILE_METRIC_COLUMNS = [
    "annualised_return", "annualised_volatility", "sharpe_ratio",
    "max_drawdown", "average_turnover",
]


def _mobile_metric_details(ranked: pd.DataFrame) -> str:
    """Every measure the desktop table shows, stacked one fund at a time.

    A three-column grid still clips its last column inside a 390px container,
    so each measure gets its own line with the label left and the value right.
    Nothing wide is left to scroll past.
    """
    blocks = []
    for row in ranked.itertuples(index=False):
        lines = "".join(
            f"<div><dt>{logic.label_for(column)}</dt>"
            f"<dd>{_rank_metric_text(column, getattr(row, column))}</dd></div>"
            for column in MOBILE_METRIC_COLUMNS
        )
        blocks.append(
            f'<div class="lt-metrics-fund">{int(row.historical_rank)}. '
            f"{row.fund_name}</div>"
            f'<dl class="lt-metrics-list">{lines}</dl>'
        )
    return f'<div class="lt-metrics">{"".join(blocks)}</div>'


def _narration_block(transcript: str, key: str) -> None:
    """Browser-generated narration. The transcript is passed as JSON, never spliced.

    Speech synthesis lives entirely in the browser: no audio file is produced, no
    text-to-speech service is called, and no key is needed. Everything the voice
    says is on the page in writing, so a browser without a voice loses nothing.
    """
    # JSON escaping, plus "</" so a payload can never close the script tag early.
    payload = json.dumps(transcript).replace("</", "<\\/")
    element = json.dumps(f"lt-speak-{key}")
    st.html(
        """
        <div class="lt-speak" style="display:flex;gap:.5rem;flex-wrap:wrap;
             align-items:center;margin:.25rem 0 .5rem">
          <button type="button" data-act="play">▶ Play narration</button>
          <button type="button" data-act="pause">⏸ Pause</button>
          <button type="button" data-act="replay">↻ Replay</button>
          <span data-role="status" style="font-size:.85rem;opacity:.75"></span>
        </div>
        <script>
        (function () {
          const text = """ + payload + """;
          const id = """ + element + """;
          const root = document.currentScript.parentElement;
          const status = root.querySelector('[data-role="status"]');
          const speech = window.speechSynthesis;
          if (!speech || typeof SpeechSynthesisUtterance === "undefined") {
            root.querySelectorAll("button").forEach(b => b.disabled = true);
            status.textContent = "Your browser cannot read this aloud. The transcript "
              + "below says exactly the same thing.";
            return;
          }
          let utterance = null;
          function speak(fromStart) {
            if (fromStart) { speech.cancel(); }
            if (!fromStart && speech.paused) {
              speech.resume(); status.textContent = "Playing."; return;
            }
            utterance = new SpeechSynthesisUtterance(text);
            utterance.rate = 1.0;
            utterance.onend = () => { status.textContent = "Finished."; };
            speech.speak(utterance);
            status.textContent = "Playing.";
          }
          root.querySelector('[data-act="play"]').addEventListener("click", () => speak(false));
          root.querySelector('[data-act="replay"]').addEventListener("click", () => speak(true));
          root.querySelector('[data-act="pause"]').addEventListener("click", () => {
            if (speech.speaking && !speech.paused) {
              speech.pause(); status.textContent = "Paused.";
            }
            else { speech.cancel(); status.textContent = "Stopped."; }
          });
          window.addEventListener("beforeunload", () => speech.cancel());
          void id;
        })();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def _briefing_section(data: AppArtifacts) -> None:
    """The lightweight Market Mood Briefing, inside the Market mood page."""
    st.divider()
    st.subheader("Market Mood Briefing")
    st.caption("A short look back at company news around one historical mood reading.")

    dates = data.briefing_dates
    labels = logic.briefing_options(dates)
    chosen = st.selectbox("Pick a briefing date", labels, key=BRIEFING_DATE_WIDGET)
    row = logic.briefing_for_label(dates, chosen)
    events = logic.briefing_events(data.briefings, row["briefing_date"])
    transcript = logic.briefing_transcript(row, events)
    seconds = logic.listening_seconds(transcript)
    available = str(row["availability"]) == "available"

    mood = float(row["aggregate_mood"])
    st.markdown(
        f"**{pd.Timestamp(row['briefing_date']):%d %B %Y}** · news tone {mood:+.3f}, "
        f"**{row['mood_standing']}** its own history · {logic.listening_label(seconds)}"
    )
    note(logic.BRIEFING_HISTORICAL)

    if not available:
        card("No briefing for this date", str(row["unavailable_reason"]),
             kind="lt-card-quiet")
    else:
        observe("read_briefing")
        for _, event in events.iterrows():
            move = logic.spoken_move(event["ticker_return_aligned_date"])
            st.markdown(
                f"""<div class="lt-card"><div class="lt-card-title">
                {event['ticker']} · {event['sector']}</div>
                <p>{event['event_summary']}</p>
                <p class="lt-muted">Story published {pd.Timestamp(
                    event['source_publication_date']):%d %b %Y} ·
                on the matched trading day the share price {move}</p></div>""",
                unsafe_allow_html=True,
            )
            st.link_button("Open the source story", str(event["source_url"]),
                           key=f"src_{row['briefing_date']:%Y%m%d}_{int(event['event_rank'])}")

    st.warning(f"{data.briefings['prototype_status'].iloc[0]}. {logic.BRIEFING_SOURCE_FIRST}",
               icon=":material/robot_2:")
    note(logic.BRIEFING_ASSOCIATION)

    st.markdown("**Listen**")
    st.caption(logic.NARRATION_NOTE)
    _narration_block(transcript, f"{row['briefing_date']:%Y%m%d}")

    body, opened = lazy_expander("Read the transcript", LAZY_SECTIONS["briefing_transcript"])
    with body:
        if opened:
            st.write(transcript)


def _challenge_card(item: dict, state: dict) -> None:
    """One learning checkpoint: what the app saw, and one short question."""
    key = item["key"]
    marks = ("✅" if state["activity_done"] else "⬜️",
             "✅" if state["quiz_passed"] else "⬜️")
    st.markdown(f"#### {item['label']}  ·  {state['points']} / "
                f"{logic.POINTS_PER_MILESTONE} points")
    st.markdown(
        f"{marks[0]} **In the app:** {item['activity']}  \n"
        f"<span class='lt-muted'>{item['activity_hint']}</span>  \n"
        f"{marks[1]} **Quick check:** answered correctly",
        unsafe_allow_html=True,
    )
    if state["missing"]:
        st.caption(state["missing"])

    if state["quiz_passed"]:
        st.success(item["why"], icon=":material/check_circle:")
        return

    st.radio(item["question"], options=list(range(len(item["options"]))),
             format_func=lambda index, options=item["options"]: options[index],
             index=None, key=f"quiz_{key}")
    st.button("Check my answer", key=f"submit_{key}", on_click=submit_check, args=(key,))
    if st.session_state.get(f"quiz_answered_{key}"):
        chosen = st.session_state.get(f"quiz_{key}")
        if chosen is None:
            st.info("Pick an answer first.", icon=":material/info:")
        else:
            st.warning(f"Not quite. {item['wrong']} Have another go.",
                       icon=":material/refresh:")


def render_rewards(data: AppArtifacts) -> None:
    """Responsible Rewards - a session-only prototype that rewards learning."""
    st.markdown('<p class="lt-eyebrow">Extra · Responsible Rewards</p>',
                unsafe_allow_html=True)
    st.title("Responsible Rewards")

    activities = st.session_state.get(REWARDS_STATE, ())
    passed = st.session_state.get(REWARDS_QUIZ, ())
    progress = logic.reward_progress(activities, passed)

    answer(
        f"You have {progress['points']} of {logic.MAX_REWARD_POINTS} points, worth an "
        f"illustrative {progress['discount']}% off a future subscription fee.",
        f"{logic.REWARD_WHY} Each checkpoint needs two things: the app has to see you do "
        f"the step, and you have to answer its question correctly.",
    )
    st.progress(progress["points"] / logic.MAX_REWARD_POINTS)

    top_left, top_right = st.columns([2, 1])
    with top_right:
        st.metric("Points", progress["points"])
        st.metric("Subscription-fee discount", f"{progress['discount']}%")
        if progress["next"]:
            st.info(f"Next: {progress['next']['activity']}", icon=":material/flag:")
        else:
            st.success("Every checkpoint is done. Nice work.",
                       icon=":material/celebration:")
        st.caption(logic.REWARD_BENEFIT)
        st.button("Reset the demo", key="reward_reset", on_click=reset_rewards)
    with top_left:
        st.markdown("**Your learning checkpoints**")
        st.caption("A short check, not an exam. Get one wrong and you can try again.")
        for item, state in zip(logic.REWARD_CHALLENGES, progress["milestones"],
                               strict=True):
            with st.container(border=True):
                _challenge_card(item, state)

    st.divider()
    cta("Back to market mood", "sentiment", key="rewards_to_sentiment")
    st.warning(logic.REWARD_PROTOTYPE, icon=":material/science:")
    note(logic.REWARD_EVIDENCE_NOTE)
    body, opened = lazy_expander("How the points work", "lazy_rewards_bands")
    with body:
        if opened:
            st.write(
                f"Each checkpoint is worth {logic.POINTS_PER_MILESTONE} points once the "
                f"app has seen you do the step AND you answer its question correctly, up "
                f"to {logic.MAX_REWARD_POINTS}. Points map to an illustrative discount on "
                "a future subscription fee: 0-39 points 0%, 40-79 points 3%, "
                f"80-99 points 6%, and {logic.MAX_REWARD_DISCOUNT}% at 100 points only. "
                "Nothing here depends on profit, returns, deposits, how much you trade, "
                "or how much risk you take, and no reward is ever cash or a discount on "
                "buying an investment."
            )


def render_advanced(data: AppArtifacts) -> None:
    """Rank the shelf yourself, one lens at a time.

    Everything here reads `logic.ADVANCED_LENSES`, `logic.rank_by_lens`, and the
    precomputed diagnostics. No ranking rule is re-implemented in this view, and
    no optimiser runs: the numbers were all computed once by the build scripts.
    """
    fact_sheet = data.fact_sheet
    st.markdown('<p class="lt-eyebrow">For experienced investors</p>',
                unsafe_allow_html=True)
    st.title("Advanced fund explorer")
    st.markdown(
        '<p class="lt-lede">Rank the whole shelf yourself. Every number below is '
        "<b>historical out-of-sample evidence</b> from the 2021-2023 backtest: it is "
        "not a prediction, not a recommendation, and not an assessment of whether a "
        "fund suits you.</p>",
        unsafe_allow_html=True,
    )

    # --- the lens ----------------------------------------------------------
    resolve_lens()
    lens = st.radio(
        "Rank by", options=list(logic.ADVANCED_LENS_ORDER), key=LENS_WIDGET,
        format_func=lambda key: str(logic.ADVANCED_LENSES[key]["label"]),
        horizontal=True,
        help="Three different questions. They do not have the same answer.",
    )
    spec = logic.ADVANCED_LENSES[lens]
    # `logic.label_for` turns the dataframe column into the investor-facing name.
    # The raw identifier is an implementation detail and never reaches the screen.
    metric_label = logic.label_for(str(spec["metric"]))
    card(
        str(spec["label"]),
        f"{spec['explains']}<br><b>What it does not mean.</b> {spec['does_not_mean']}"
        f"<br><span class='lt-note'>Ranking metric: <b>{metric_label}</b></span>",
        kind="mint",
    )

    # --- filters -----------------------------------------------------------
    families = sorted(fact_sheet["asset_family"].unique())
    methods = [m for m in METHOD_ORDER if m in set(fact_sheet["method"])]
    left, right = st.columns(2, gap="medium")
    with left:
        chosen_families = st.multiselect(
            "Asset families", options=families, default=families,
            key=ADV_FAMILY_WIDGET,
            help="Clear this to see nothing rather than everything.",
        )
    with right:
        chosen_methods = st.multiselect(
            "Allocation methods", options=methods, default=methods,
            key=ADV_METHOD_WIDGET,
        )

    ranked = logic.rank_by_lens(
        fact_sheet, lens, families=chosen_families, methods=chosen_methods
    )
    if ranked.empty:
        st.info(
            "No funds match those filters. Add an asset family or an allocation "
            "method to see the ranking.",
            icon=":material/filter_alt_off:",
        )
        _advanced_footer(data)
        return

    if logic.mixes_annualisation(fact_sheet, list(ranked["fund_name"])):
        st.warning(
            "This ranking mixes calendars. Crypto funds are annualised on **365** "
            "periods a year over 01 Jan 2021 to 31 Dec 2023; Equity and Combined funds "
            "use **252** trading days over 04 Jan 2021 to 29 Dec 2023. The live samples "
            "differ, so ranks across families are indicative rather than strictly "
            "like-for-like.",
            icon=":material/warning:",
        )

    # Not .lower(): "Sharpe" is a proper noun.
    st.subheader(f"Ranked by: {spec['label']}")
    # `rank_by_lens` puts `historical_rank` last; on screen the rank reads first.
    # `ranking_metric` duplicates whichever column the lens used, so it is dropped.
    display_order = ["historical_rank", *[
        c for c in logic.ADVANCED_TABLE_COLUMNS
        if c not in ("historical_rank", "ranking_metric")
    ]]
    with st.container(key=RANK_DESKTOP_KEY):
        st.dataframe(
            ranked[display_order].rename(columns=ADVANCED_TABLE_LABELS),
            width="stretch", hide_index=True,
            height=min(560, 38 + 35 * min(len(ranked), 14)),
            column_config={
                "Rank": st.column_config.NumberColumn(format="%d"),
                "Annualised return": st.column_config.NumberColumn(format="percent"),
                "Annualised volatility": st.column_config.NumberColumn(format="percent"),
                "Sharpe ratio": st.column_config.NumberColumn(format="%.3f"),
                "Maximum drawdown": st.column_config.NumberColumn(format="percent"),
                "Average turnover": st.column_config.NumberColumn(format="percent"),
            },
        )
    with st.container(key=RANK_MOBILE_KEY):
        st.markdown(_mobile_rank_list(ranked, str(spec["metric"])),
                    unsafe_allow_html=True)
        with st.expander("See all metrics"):
            st.markdown(_mobile_metric_details(ranked), unsafe_allow_html=True)
    note(
        "Rank 1 is simply the top of this ordering — it is not a “best” fund, and a "
        "different lens reorders the table. All figures are before transaction costs "
        "and assume a zero risk-free rate."
    )

    _rankings_disagree(fact_sheet)
    _advanced_selection(data, ranked)

    evidence, evidence_open = lazy_expander(
        f"{ADVANCED_METHOD}: what happened in practice",
        LAZY_SECTIONS["advanced_evidence"],
    )
    with evidence:
        if evidence_open:
            _max_sharpe_evidence(data)
        else:
            st.caption("Fallback counts, turnover, concentration, and the crypto "
                       "sleeve, straight from the optimiser's own records. "
                       "Opens on click.")
    _advanced_footer(data)


def _rankings_disagree(fact_sheet: pd.DataFrame) -> None:
    """The whole reason the three lenses are kept apart."""
    leaders = {
        key: logic.rank_by_lens(fact_sheet, key)["fund_name"].iloc[0]
        for key in logic.ADVANCED_LENS_ORDER
    }
    spread = ("the same fund leads more than one"
              if len(set(leaders.values())) < len(leaders)
              else "a different fund leads each")
    st.subheader("The rankings disagree")
    columns = st.columns(len(leaders), gap="medium")
    tints = ("mint", "lav", "peach")
    for column, (key, fund), tint in zip(columns, leaders.items(), tints, strict=True):
        with column:
            card(str(logic.ADVANCED_LENSES[key]["label"]),
                 f"Top of this ordering: <b>{fund}</b>", kind=tint)
    note(
        "Return, return per unit of risk, and size of movement answer different "
        f"questions, so they produce different orderings — {spread} here. "
        "None of the three is the “right” ranking; they simply measure "
        "different things about the same history."
    )


def _advanced_selection(data: AppArtifacts, ranked: pd.DataFrame) -> None:
    """Pick up to three funds from the filtered results and act on them."""
    available = list(ranked["fund_name"])
    # A fund the filters have removed must not linger in the widget's state.
    stale = [f for f in st.session_state.get(ADV_PICK_WIDGET, []) if f not in available]
    if stale:
        st.session_state[ADV_PICK_WIDGET] = [
            f for f in st.session_state[ADV_PICK_WIDGET] if f in available
        ]

    st.subheader("Take a closer look")
    picked = st.multiselect(
        "Funds to inspect", options=available, key=ADV_PICK_WIDGET,
        max_selections=MAX_ADVANCED_PICKS,
        help=f"Up to {MAX_ADVANCED_PICKS} at a time.",
    )
    if not picked:
        note(f"Pick up to {MAX_ADVANCED_PICKS} funds from the table to compare them "
             "side by side.")
        return

    comparison = logic.comparison_table(data.fact_sheet, picked)
    st.dataframe(
        logic.display_columns(comparison.drop(columns=["periods_per_year"])),
        width="stretch", hide_index=True,
        column_config={
            "Annualised return": st.column_config.NumberColumn(format="percent"),
            "Annualised volatility": st.column_config.NumberColumn(format="percent"),
            "Maximum drawdown": st.column_config.NumberColumn(format="percent"),
            "Average turnover": st.column_config.NumberColumn(format="percent"),
            "Sharpe ratio": st.column_config.NumberColumn(format="%.3f"),
            "Growth of $1": st.column_config.NumberColumn(format="$%.4f"),
            "Current holdings": st.column_config.NumberColumn(format="%d"),
        },
    )

    chart, chart_open = lazy_expander("Risk against return",
                                      LAZY_SECTIONS["advanced_chart"])
    with chart:
        if chart_open:
            st.plotly_chart(ch.risk_return_scatter(comparison), width="stretch",
                            config={"displayModeBar": False})
        else:
            st.caption("A risk-return map of the funds you picked. Opens on click.")

    left, right = st.columns(2, gap="medium")
    with left:
        if st.button("Build my plan with these", key="cta_advanced_plan",
                     type="primary", icon=":material/arrow_forward:", width="stretch"):
            goto("allocate", plan=logic.sanitise_plan(picked, data.fund_names))
    with right:
        if st.button("Open fund details", key="cta_advanced_details", width="stretch"):
            goto("factsheet", fund=picked[0])


def _max_sharpe_evidence(data: AppArtifacts) -> None:
    """What the optimiser actually did, read from the precomputed diagnostics."""
    diagnostics = data.diagnostics
    rows = []
    for family in FAMILIES:
        fund = f"{family} {ADVANCED_METHOD}"
        rows.append({
            "Family": family,
            "Optimised normally": logic.normal_rebalances(diagnostics, fund),
            "Defensive fallback": logic.fallback_rebalances(diagnostics, fund),
            "Rebalances": logic.total_rebalances(diagnostics, fund),
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    crypto_fund = f"{CRYPTO_LABEL} {ADVANCED_METHOD}"
    fallbacks = logic.fallback_rebalances(diagnostics, crypto_fund)
    total = logic.total_rebalances(diagnostics, crypto_fund)
    card(
        "When the objective stopped being usable",
        f"{crypto_fund} fell back to Minimum Variance in <b>{fallbacks} of {total}</b> "
        "rebalances. In those windows the weight limits left no portfolio with a "
        "positive estimated return, so maximising a negative ratio would have meant "
        "taking more risk to make it look less negative.",
        kind="peach",
    )

    turnover_rows = []
    for family in FAMILIES:
        result = logic.turnover_comparison(
            data.fact_sheet, f"{family} {ADVANCED_METHOD}", f"{family} Risk Parity"
        )
        turnover_rows.append({
            "Family": family,
            f"{ADVANCED_METHOD} turnover": _percent(result["fund_turnover"], 2),
            "Risk Parity turnover": _percent(result["versus_turnover"], 2),
            "Times larger": f"{result['ratio']:.1f}x",
        })
    st.dataframe(pd.DataFrame(turnover_rows), width="stretch", hide_index=True)

    combined = f"Combined {ADVANCED_METHOD}"
    equity = f"Equity {ADVANCED_METHOD}"
    crypto_share = logic.latest_crypto_share(data.allocations, combined)
    overlap = logic.holdings_overlap(data.holdings, combined, equity)
    card(
        "What “Combined” bought at the latest rebalance",
        f"{_percent(crypto_share, 1)} of {combined} currently sits in cryptocurrency, "
        f"and its holdings overlap <b>{_percent(overlap, 1)}</b> with {equity}. "
        "“Combined” describes the opportunity set the method may choose from — it does "
        "not guarantee a fixed cryptocurrency allocation.",
        kind="lav",
    )

    best = {
        family: data.fact_sheet[data.fact_sheet["asset_family"] == family]
        .sort_values("sharpe_ratio", ascending=False)["fund_name"].iloc[0]
        for family in FAMILIES
    }
    led_nothing = all(not fund.endswith(ADVANCED_METHOD) for fund in best.values())
    card(
        "How to read all of this",
        "The Sharpe ratio the optimiser aims for is an <b>estimate from past data, not "
        "the Sharpe ratio the fund went on to earn</b>, and expected-return estimates "
        "move around far more than risk estimates. The turnover above is measured but "
        "<b>never charged</b> in this backtest, so a high-turnover fund would give up "
        "the most once real costs applied. "
        + (f"In this sample {ADVANCED_METHOD} did not achieve the highest realised "
           f"Sharpe ratio in any family — those went to "
           f"{', '.join(sorted(set(best.values())))}." if led_nothing else ""),
        kind="peach",
    )


def _advanced_footer(data: AppArtifacts) -> None:
    st.write("")
    cta("Back to the guided fund chooser", "compare", key="cta_advanced_back",
        icon=":material/arrow_back:")
    disclosure_expander(data, key="advanced")


# ---------------------------------------------------------------------------
# 6. How it works
# ---------------------------------------------------------------------------

def _mood_fund_connection(data: AppArtifacts) -> None:
    """Market mood, answered for one fund at a time.

    Three counts and one card - deliberately not the three charts. Those live
    behind progressive disclosure on Fund details, and repeating them here would
    make the page long without saying anything new.
    """
    links = data.sentiment_fund_links
    counts = links["connection_class"].value_counts()
    fund_names = data.fund_names

    st.subheader("How does this connect to a fund?")
    columns = st.columns(3)
    columns[0].metric("News helps set weights", int(counts.get("direct", 0)),
                      help="One published fund uses the sector news score in its weights.")
    columns[1].metric("News describes holdings only", int(counts.get("exposure", 0)),
                      help="Return-only funds that hold sectors the news index scores.")
    columns[2].metric("No supported link", int(counts.get("none", 0)),
                      help="The news data covers equities, not cryptocurrencies.")
    note("These are counts of what the data supports - not a ranking, and not advice.")

    resolve_sentiment_fund(fund_names)
    fund = st.selectbox("Fund to connect with market mood", fund_names,
                        key=SENTIMENT_FUND_WIDGET)
    connection = logic.fund_sentiment_connection(links, fund)
    row = logic.fact_sheet_row(data.fact_sheet, fund)
    snapshot = _date(connection["as_of_date"])
    mapped = float(connection["mapped_weight_share_latest"])
    unmapped = float(connection["unmapped_weight_share_latest"])
    family = str(row["asset_family"])

    if connection["sets_weights"]:
        body = (
            "This is the only published fund whose monthly weights use the news score: it "
            f"scales the underlying {BASE_FUND} weights up or down by recent sector news "
            "before they are renormalised. The score changes how the fund is built. It does "
            f"not imply higher future returns. Snapshot: {snapshot}."
        )
    elif family == CRYPTO_LABEL:
        body = (
            "The dataset carries equity-sector news, not cryptocurrency news, so this fund "
            "has no supported holding-level signal. <b>Not covered does not mean neutral</b>, "
            f"positive or negative - there is simply no reading for these holdings. "
            f"Snapshot: {snapshot}."
        )
    else:
        crypto_sentence = (
            f" The other {_percent(unmapped, 1)} is in cryptocurrencies, which this dataset "
            "does not cover."
            if family == "Combined" and unmapped > 0 else ""
        )
        body = (
            f"{_percent(mapped, 1)} of this fund's latest target allocation sits in equity "
            f"sectors the news index scores.{crypto_sentence} The news score did not select "
            "or change these weights; coverage only identifies which holdings can be "
            f"discussed using sector news. Snapshot: {snapshot}."
        )
    card(str(connection["relationship_headline"]), body, kind="lav")

    holder, _ = st.columns([1, 1.4])
    with holder:
        if holder.button("Open this fund's full news history", key="cta_mood_factsheet",
                         icon=":material/arrow_forward:", width="stretch"):
            goto("factsheet", fund=fund)


def render_method(data: AppArtifacts) -> None:
    st.markdown('<p class="lt-eyebrow">Learn</p>', unsafe_allow_html=True)
    st.title("How it works")
    st.markdown(
        '<p class="lt-lede">Four ways of deciding how much to put in each holding. '
        "Each fund here uses one of them, applied the same way every month.</p>",
        unsafe_allow_html=True,
    )

    # Two by two rather than four columns: four cards side by side compress the
    # text to a few words per line at this width.
    method_cards = [
        ("Equal Weight", "Give every asset the same slice.",
         "No estimating and no guessing — the simple benchmark the others have to "
         "beat.", "mint"),
        ("Minimum Variance", "Try to reduce the portfolio's overall movement.",
         "It leans towards holdings that have moved less, and that have not moved "
         "together.", "lav"),
        ("Risk Parity", "Spread the sources of risk more evenly.",
         "Rather than equal money in each holding, it aims for each to contribute a "
         "similar share of the ups and downs.", "peach"),
        (ADVANCED_METHOD,
         "Use past returns and co-movements to look for the highest estimated "
         "return per unit of risk.",
         "It is the only method here that has to <b>guess future returns</b>, and it "
         "guesses them from the past.", "mint"),
    ]
    for start in (0, 2):
        row = st.columns(2, gap="medium")
        for column, (name, analogy, detail, tint) in zip(
            row, method_cards[start:start + 2], strict=True
        ):
            with column:
                card(name, f"<b>{analogy}</b><br>{detail}", kind=tint)

    # The clarifications belong beside the promise, not three clicks away: this is
    # the method whose headline is easiest to over-read.
    card(
        f"What to keep in mind about {ADVANCED_METHOD}",
        "It estimates expected returns from one window of history, and those "
        "estimates move around a lot. The Sharpe ratio it aims for is an "
        "<b>estimate, not the Sharpe ratio it went on to earn</b>. It often "
        "concentrates at the per-asset weight limit, and it trades substantially "
        "more than the other methods. It does <b>not always lead its family</b> "
        "— in this sample it does not.",
        kind="peach",
    )

    st.write("")
    cta("Back to building my plan", "allocate", key="cta_method",
        icon=":material/arrow_back:")

    with st.expander("Show the maths", expanded=False):
        st.markdown(
            "Minimum Variance searches for the mix with the smallest overall movement, "
            "measured by the covariance matrix Σ. Risk Parity instead searches for the "
            "mix where every holding contributes the same share of that movement. "
            f"{ADVANCED_METHOD} searches for the mix with the highest estimated return "
            "per unit of estimated risk. All three are long-only, fully invested, and "
            "capped per asset."
        )
        st.markdown("**Minimum Variance** — smallest total movement:")
        st.latex(r"\min_{w}\; w'\Sigma w")
        st.markdown("**Risk Parity** — equal risk contributions:")
        st.latex(r"w_i\,(\Sigma w)_i \;=\; \tfrac{1}{N}\, w'\Sigma w")
        st.markdown(f"**{ADVANCED_METHOD}** — highest estimated return per unit of risk:")
        st.latex(r"\max_{w}\; \frac{w'\mu}{\sqrt{w'\Sigma w}}")
        note(
            "The risk-free rate is zero, so μ is already the excess return. Both μ and "
            "Σ are estimated from the historical estimation window only — no data from "
            "the rebalance date or later enters either one. Capped at 10% per asset, or "
            "25% for the ten-coin crypto fund. Equal Weight simply gives every eligible "
            "asset 1/N with no estimation at all."
        )
        _fallback_explainer(data)

    with st.expander("See the full backtest design", expanded=False):
        st.markdown(
            "Every month, the fund decides its weights using only the data available "
            "before that day — never anything from the future. Those weights then earn "
            "the next month's returns. The first year of data is used up teaching the "
            "model, so results start in 2021."
        )
        st.latex(
            r"w_{t} = f\!\left(r_{t-W},\, \ldots,\, r_{t-1}\right), "
            r"\qquad W \in \{252, 365\}"
        )
        note(
            "At the first trading day of each month the optimiser sees the previous 252 "
            "return observations for equity and combined funds, or 365 for crypto funds "
            "— a window ending the trading day before the rebalance. Weights then drift "
            "with prices until the next rebalance."
        )

    signal, signal_open = lazy_expander("See how the sentiment signal works",
                                        LAZY_SECTIONS["method_signal"])
    with signal:
        st.markdown(
            "Each news headline gets a tone score. Those are averaged per company per "
            "day, then across the five companies in a sector. Sectors with better recent "
            "tone get nudged up, worse ones nudged down — by 25% of their weight at most, "
            "not 25 percentage points."
        )
        st.latex(
            r"w^{\text{tilted}}_i \;=\; \frac{w^{\text{base}}_i\,"
            r"\bigl(1 + 0.25\,\text{rank}_{s(i)}\bigr)}"
            r"{\sum_j w^{\text{base}}_j\,\bigl(1 + 0.25\,\text{rank}_{s(j)}\bigr)}"
        )
        note(
            f"Every **aligned** headline is scored with VADER's compound score. Days with "
            f"no news count as neutral zero. The tradable signal is the sector's "
            f"{ROLLING_WINDOW}-day mean of the **lagged** index, so same-day news can "
            f"never influence the same day's decision. The strength of "
            f"{DECLARED_TILT_STRENGTH} was fixed before the outcome was known."
        )
        st.markdown("**The result: the tilt reduced performance.**")
        # The words and the equation are cheap and stay; the two Plotly figures are
        # built only once this section is actually open.
        if signal_open:
            st.plotly_chart(ch.fusion_effect_chart(data.fusion_comparison),
                            width="stretch", config={"displayModeBar": False})
            st.plotly_chart(ch.sensitivity_chart(data.fusion_sensitivity),
                            width="stretch", config={"displayModeBar": False})
        else:
            st.caption("Before-and-after charts for the tilt. Opens on click.")
        note(
            "The Sharpe ratio falls as the tilt strengthens, and strength 0.00 reproduces "
            "the untilted fund exactly. This is a robustness check on one sample, not a "
            "statistical test, and the strength was never selected on the outcome."
        )

    with st.expander("Read the complete disclosures", expanded=False):
        _disclosure_cards(data)

    with st.expander("See how Project A connects", expanded=False):
        st.markdown(
            "Project A built the data foundation and tested a way of measuring crypto "
            "risk when crypto is squeezed onto the share-market calendar. It scales "
            "volatility only — it does not forecast returns."
        )
        st.markdown(
            f"The factor was **{CALENDAR_AWARE_FACTOR_FORMULA}**, where rho compares a "
            "coin's weekend-and-holiday movement with its weekday movement. The "
            "crypto-only funds here run on the full seven-day calendar and keep the "
            "standard **365-period** convention; the combined funds are measured on the "
            "share-market calendar and report **252 periods**."
        )
        if not CALENDAR_AWARE_APPLIED_TO_PROJECT_B:
            card(
                "The Project A factor is not used in these results",
                "The calendar-aware factor k was <b>not</b> applied to the covariance "
                "estimates, the optimisers, the fund weights, the backtests, or any "
                "fact-sheet value in this app. Every number here uses the fixed 252 or "
                "365 convention. Folding it in is a limitation of the current build and "
                "a possible future extension, not something already reflected in these "
                "funds.",
                kind="peach",
            )

    with st.expander("Data sources and sample", expanded=False):
        st.markdown(
            "- **Prices**: 50 US large-cap equities across 10 sectors and 10 "
            "cryptocurrencies, daily, 2020-2023, from the course data bundle.\n"
            f"- **News**: {CLEANED_HEADLINES:,} cleaned, deduplicated equity headlines, "
            f"2020-2023. {ALIGNED_HEADLINES:,} were aligned to an equity trading day and "
            f"scored with the NLTK VADER lexicon during the build; the remaining "
            f"{UNASSIGNABLE_HEADLINES} fall after the last available trading date and "
            "were not used.\n"
            "- **Estimation burn-in**: 2020 is consumed by the first estimation window "
            "and never appears in the live results.\n"
            "- **This app reads precomputed CSVs only.** It never re-runs the ETL, the "
            "optimisers, the backtests, VADER, or the fusion; those run once in "
            "`scripts/run_part_b.py`."
        )


def _fallback_explainer(data: AppArtifacts) -> None:
    """The defensive fallback, in plain English, with counts read from the data."""
    st.markdown(f"**When {ADVANCED_METHOD} steps aside.**")
    st.markdown(
        "If the weight limits leave no portfolio with a positive estimated return, "
        "the fund temporarily uses Minimum Variance instead of chasing a "
        "less-negative Sharpe ratio by taking more risk."
    )
    fallbacks = data.health["max_sharpe_fallbacks_by_family"]
    windows = int(data.health["max_sharpe_windows"]) // len(fallbacks)
    affected = [
        f"{count} of {windows} {family} rebalances"
        for family, count in fallbacks.items() if count
    ]
    if affected:
        note(
            f"In this sample that happened in {', and '.join(affected)}. Those windows "
            "are recorded as a defensive fallback and are never reported as an "
            "optimised result."
        )
    else:
        note("In this sample it did not happen in any rebalance.")


def _max_sharpe_fact_sheet_card(data: AppArtifacts, fund: str, row: pd.Series) -> None:
    """The method-specific disclosure, shown ONLY on a Maximum Sharpe fact sheet."""
    fallbacks = logic.fallback_rebalances(data.diagnostics, fund)
    total = logic.total_rebalances(data.diagnostics, fund)
    fallback_line = (
        f"It fell back to Minimum Variance in <b>{fallbacks} of {total}</b> rebalances. "
        if fallbacks else
        f"It solved the maximum-Sharpe problem at all {total} rebalances. "
    )
    card(
        f"How this {ADVANCED_METHOD} fund was built",
        "It aimed for the highest <b>estimated</b> return per unit of estimated risk, "
        "using only past returns and co-movements. Historically it returned "
        f"{_percent(row['annualised_return'], 1)} a year, moved "
        f"{_percent(row['annualised_volatility'], 1)}, earned "
        f"{row['sharpe_ratio']:.3f} per unit of risk, fell "
        f"{_percent(row['max_drawdown'], 1)} at worst, and traded "
        f"{_percent(row['average_turnover'], 1)} of itself each month. "
        + fallback_line +
        f"Its largest current position is {_percent(row['maximum_current_weight'], 1)}, "
        "which is where the per-asset limit binds. This is historical evidence only — "
        "not a prediction and not a recommendation.",
        kind="peach",
    )

    if fund.startswith("Combined"):
        crypto = logic.latest_crypto_share(data.allocations, fund)
        twin = f"Equity {ADVANCED_METHOD}"
        overlap = logic.holdings_overlap(data.holdings, fund, twin)
        card(
            "What “Combined” means here",
            f"Right now {_percent(crypto, 1)} of this fund sits in cryptocurrency, and "
            f"its holdings overlap <b>{_percent(overlap, 1)}</b> with {twin}. "
            "“Combined” describes the opportunity set the method may choose from — it "
            "does not guarantee a fixed cryptocurrency allocation, and the two funds "
            "can be close to identical in some months.",
            kind="lav",
        )


def _disclosure_cards(data: AppArtifacts) -> None:
    """Every material disclosure, unchanged in substance.

    The Project A product description leads: the beginner journey opens on the
    promise rather than the full tagline, so the tagline and the stated target
    audience live here rather than being dropped.
    """
    card(f"About {PRODUCT_NAME}", PRODUCT_TAGLINE, kind="mint")
    for title, body, tint in [
        ("Historical backtest evidence only",
         "Every return, Sharpe ratio, and drawdown on this site comes from a historical "
         "walk-forward backtest over 2021-2023. Nothing is live performance, and past "
         "results do not indicate future returns.", "peach"),
        ("Before transaction costs",
         "All returns are gross. Transaction costs, brokerage, spreads, slippage, taxes, "
         "and management fees are assumed to be zero. Turnover is measured and reported "
         "so the cost that would be incurred is visible.", "peach"),
        ("Zero risk-free rate",
         "Sharpe ratios use the conventional arithmetic-mean excess return over a zero "
         "risk-free rate, divided by the sample standard deviation. A non-zero rate "
         "would lower every Sharpe ratio shown.", ""),
        ("Two annualisation conventions",
         "Equity and combined funds trade the equity calendar and annualise on 252 "
         "periods over 04 Jan 2021 to 29 Dec 2023. Crypto funds trade all seven days and "
         "annualise on 365 periods over 01 Jan 2021 to 31 Dec 2023. Cross-family "
         "comparisons mix both the convention and the sample window.", ""),
        ("Current holdings are target weights",
         "Holdings shown are the target weights set at each fund's most recent rebalance "
         f"({_date(data.health['latest_rebalance'])}), not live drifted weights. "
         f"Positions at or below {HOLDING_PRESENTATION_TOLERANCE:g} are optimiser "
         "residue and are not published; the underlying model weights are never modified "
         "or renormalised.", ""),
        ("The sentiment tilt underperformed",
         "The sentiment-tilted fund produced a lower return and Sharpe ratio and roughly "
         "double the turnover of its untilted base over this sample. It is reported "
         "because a negative result is still evidence.", "lav"),
        ("Educational project",
         "An educational research project. Not financial advice, not an offer, and not a "
         "recommendation to buy or sell anything. No money is managed or invested.",
         "peach"),
    ]:
        card(title, body, kind=tint)


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

RENDERERS = {
    "overview": render_overview,
    "compare": render_compare,
    "factsheet": render_fact_sheet,
    "allocate": render_allocation,
    "sentiment": render_sentiment,
    "method": render_method,
    "advanced": render_advanced,
    "rewards": render_rewards,
}


def render_active_view(data: AppArtifacts, view: str) -> None:
    """Render only the selected view - nothing else is evaluated."""
    RENDERERS.get(view, render_overview)(data)


__all__ = [
    "BRIEFING_DATE_WIDGET",
    "DEFAULT_LENS",
    "DEFAULT_VIEW",
    "JOURNEY",
    "LAZY_SECTIONS",
    "LENS_SYNCED",
    "LENS_WIDGET",
    "MAX_ADVANCED_PICKS",
    "NOT_ADVICE",
    "PLAN_STATE",
    "PLAN_WIDGET",
    "PROMISE",
    "RANK_DESKTOP_KEY",
    "RANK_MOBILE_KEY",
    "RENDERERS",
    "REWARDS_QUIZ",
    "REWARDS_STATE",
    "SECONDARY",
    "SENTIMENT_FUND_SYNCED",
    "SENTIMENT_FUND_WIDGET",
    "STAGE_OF",
    "STANDING_NOTE",
    "VIEWS",
    "answer",
    "card",
    "cta",
    "current_plan",
    "goto",
    "inject_styles",
    "lazy_expander",
    "note",
    "observe",
    "pass_check",
    "render_active_view",
    "render_rewards",
    "render_sidebar",
    "reset_rewards",
    "resolve_fund",
    "resolve_lens",
    "resolve_plan_widget",
    "resolve_preference",
    "resolve_sentiment_fund",
    "resolve_view",
    "rewards_done",
    "submit_check",
    "sync_query_params",
]
