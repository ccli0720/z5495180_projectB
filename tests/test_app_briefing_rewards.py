"""The Market Mood Briefing and Responsible Rewards prototypes.

Offline: the app reads only committed public artifacts under `results/`, never
`private/` and never the network.

    python -m pytest -q tests/test_app_briefing_rewards.py
"""
import hashlib
import pathlib
import sys

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src import app_data
from src import app_logic as logic
from src import app_views as views

ROOT = pathlib.Path(__file__).resolve().parent.parent
APP = str(ROOT / "streamlit_app.py")
EVENTS = ROOT / "results" / "data" / "market_mood_briefings.csv"
DATES = ROOT / "results" / "data" / "market_mood_briefing_dates.csv"
PRIVATE = ROOT / "private" / "briefing_summary_review.csv"
AUDIT = ROOT / "private" / "briefing_candidate_quality_audit.csv"
# The private review material is Git-ignored working evidence. The published app
# never reads it, so a checkout without it must still run the whole suite.
needs_private = pytest.mark.skipif(not (PRIVATE.exists() and AUDIT.exists()),
                                   reason="private review material is not present")

LOCKED = {
    "results/data/fund_returns.csv":
        "e09bc2e722a6ff6009827a83730d305a334a2d89475152e345224f091802cae8",
    "results/data/fund_weights.csv":
        "3b02098d4b89661ce9309dca60dc4ee4ec42b7dbb1d4b9f348e53b4b3d439ab9",
    "results/data/sector_sentiment_index.csv":
        "5f783308e6964f43b5d10742c962c82afabad7b5bdebb4908a34f2ae6516da15",
    "results/tables/performance_metrics.csv":
        "f38fec4bb642cc9ad95446aa7c2a8fd03d9fd810b95b754d03d9fcc60d0851e6",
    "results/tables/optimiser_diagnostics.csv":
        "06485a49478a42ce45c0470ad63347c21690f0f31ed8ad9877c209d28e5c5adc",
    "results/tables/fusion_diagnostics.csv":
        "05c85e9ffbdf5accf68dc3acb1df5fe3f7fe83a609932e161b875b1c7e4f1aa3",
    "results/tables/fusion_comparison.csv":
        "40d7341cb16fe72dd02ea3e95a396dd5f8185c9e407d4f27da9d1e574bcb629f",
    "results/tables/fusion_sensitivity.csv":
        "f0f7b486ea9ff4b4941aa1a0c41932a99da454fe432a237dee1c770da3c34dd2",
    "results/tables/sentiment_diagnostics.csv":
        "d2986cffcb590998c532ee6a0f4514872d5aa5dbf04fe75e2510897434b5e3ae",
}


@pytest.fixture(scope="module")
def data():
    return app_data.read_artifacts()


def state(app, key, default=()):
    """AppTest session state has no .get(), so ask for the key directly."""
    try:
        return app.session_state[key]
    except KeyError:
        return default


def rendered(app) -> str:
    """Everything the user can read on the rendered page."""
    parts = []
    for group in (app.markdown, app.caption, app.title, app.subheader, app.header,
                  app.warning, app.info, app.success, app.error, app.metric):
        for element in group:
            parts.append(str(getattr(element, "value", "")))
            parts.append(str(getattr(element, "label", "")))
    return " ".join(parts)


# ---------------------------------------------------------------------------
# 1. The published artifacts
# ---------------------------------------------------------------------------

@needs_private
def test_only_clearly_aligned_rows_are_published(data):
    """Every published event was cleared by the audit as ticker-aligned."""
    audit = pd.read_csv(AUDIT, dtype=str, keep_default_na=False)
    aligned = set(audit.loc[audit["ticker_relevance"] == "clearly_aligned",
                            "source_headline_sha256"])
    rejected = set(audit.loc[audit["ticker_relevance"] != "clearly_aligned",
                             "source_headline_sha256"]) - aligned
    published = set(data.briefings["source_headline_sha256"])
    assert published <= aligned
    assert not published & rejected


def test_at_most_three_events_per_date_and_ranks_run_one_to_n(data):
    for date, block in data.briefings.groupby("briefing_date"):
        assert 1 <= len(block) <= app_data.MAX_BRIEFING_EVENTS, date
        assert sorted(block["event_rank"]) == list(range(1, len(block) + 1))
        assert set(block["event_count"]) == {len(block)}


def test_all_twelve_dates_are_represented_including_unavailable(data):
    assert len(data.briefing_dates) == app_data.BRIEFING_DATES_EXPECTED == 12
    assert data.briefing_dates["briefing_date"].is_unique
    counts = data.briefing_dates["event_count"]
    assert counts.between(0, 3).all()
    unavailable = data.briefing_dates[data.briefing_dates["availability"] == "unavailable"]
    assert (unavailable["event_count"] == 0).all()
    for _, row in unavailable.iterrows():
        assert str(row["unavailable_reason"]).strip()


def test_every_published_row_carries_the_prototype_disclosure(data):
    assert (data.briefings["prototype_status"]
            == app_data.BRIEFING_PROTOTYPE_STATUS).all()
    assert (data.briefing_dates["prototype_status"]
            == app_data.BRIEFING_PROTOTYPE_STATUS).all()
    assert "not human verified" in app_data.BRIEFING_PROTOTYPE_STATUS


@needs_private
def test_no_private_headline_text_is_published(data):
    """The public artifact carries a hash of the headline, never the headline."""
    private = pd.read_csv(PRIVATE, dtype=str, keep_default_na=False)
    published = " ".join(EVENTS.read_text(encoding="utf-8").split())
    for title in private["title"]:
        assert title not in published
    assert "title" not in data.briefings.columns
    assert set(data.briefings.columns) & {"headline", "headline_text", "body"} == set()


def test_the_public_artifact_holds_no_human_verification_fields(data):
    assert set(data.briefings.columns) & {"verified_by", "verified_on",
                                          "human_decision", "human_review_notes"} == set()


def test_locked_model_artifacts_are_unchanged():
    for path, digest in LOCKED.items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path


# ---------------------------------------------------------------------------
# 2. Summary quality gates on what actually shipped
# ---------------------------------------------------------------------------

@needs_private
def test_published_summaries_pass_the_quality_gates(data):
    from src import briefing

    banned = (*briefing.BANNED_SUMMARY_PHRASES, *briefing.CAUSAL_IMPLICATION_PHRASES)
    private = pd.read_csv(PRIVATE, dtype=str, keep_default_na=False)
    titles = dict(zip(private["source_headline_sha256"], private["title"], strict=True))
    for _, row in data.briefings.iterrows():
        summary = str(row["event_summary"])
        title = titles[row["source_headline_sha256"]]
        assert briefing.summary_word_count(summary) < briefing.summary_word_count(title)
        assert briefing._verbatim_run(title, summary) is None
        assert briefing._banned_phrase(summary, banned) is None
        assert summary.strip() and summary.strip()[0].isupper()
        assert summary.strip().endswith((".", "?", "!"))


def test_published_summaries_state_no_price_prediction(data):
    forbidden = ("will rise", "will fall", "should buy", "should sell", "guaranteed",
                 "price target", "will send")
    for summary in data.briefings["event_summary"]:
        lowered = str(summary).lower()
        for phrase in forbidden:
            assert phrase not in lowered, summary


# ---------------------------------------------------------------------------
# 3. App data loading fails closed
# ---------------------------------------------------------------------------

def broken(events: pd.DataFrame, dates: pd.DataFrame):
    return lambda: app_data._validate_briefings(events, dates)


def test_valid_briefing_artifacts_load(data):
    assert data.health["briefing_events"] == len(data.briefings)
    assert data.health["briefing_dates_total"] == 12
    assert data.health["briefing_max_events"] <= 3


@pytest.mark.parametrize("mutate", [
    lambda e, d: (e, d.iloc[:11]),
    lambda e, d: (e, pd.concat([d, d.iloc[:1]], ignore_index=True)),
    lambda e, d: (e, d.assign(prototype_status="")),
    lambda e, d: (e.assign(prototype_status=""), d),
    lambda e, d: (e.assign(event_rank=1), d),
    lambda e, d: (e, d.assign(event_count=d["event_count"] + 1)),
    lambda e, d: (e, d.assign(event_count=5)),
    lambda e, d: (e.assign(event_summary=" "), d),
    lambda e, d: (e.assign(source_url="ftp://news.test/x"), d),
    lambda e, d: (e, d.assign(availability="maybe")),
    lambda e, d: (e.assign(briefing_date=pd.Timestamp("2035-01-01")), d),
])
def test_a_broken_briefing_artifact_fails_closed(data, mutate):
    events, dates = mutate(data.briefings.copy(), data.briefing_dates.copy())
    with pytest.raises(app_data.ArtifactError):
        app_data._validate_briefings(events, dates)


def test_an_unavailable_date_without_a_reason_fails(data):
    dates = data.briefing_dates.copy()
    dates.loc[dates["availability"] == "unavailable", "unavailable_reason"] = ""
    if (dates["availability"] == "unavailable").any():
        with pytest.raises(app_data.ArtifactError, match="without a stated reason"):
            app_data._validate_briefings(data.briefings, dates)


# ---------------------------------------------------------------------------
# 4. Briefing logic
# ---------------------------------------------------------------------------

def test_every_date_offers_a_transcript(data):
    for _, row in data.briefing_dates.iterrows():
        events = logic.briefing_events(data.briefings, row["briefing_date"])
        transcript = logic.briefing_transcript(row, events)
        assert transcript.startswith("Market mood briefing for ")
        assert "not investment advice" in transcript
        seconds = logic.listening_seconds(transcript)
        assert 15 <= seconds <= 110, (row["briefing_date"], seconds)
        if str(row["availability"]) == "available":
            assert "VADER" in transcript
            assert "does not show that one caused the other" in transcript
            for summary in events["event_summary"]:
                assert str(summary) in transcript
        else:
            assert str(row["unavailable_reason"]).strip() in transcript


@needs_private
def test_the_transcript_never_carries_a_private_headline(data):
    private = pd.read_csv(PRIVATE, dtype=str, keep_default_na=False)
    scripts = " ".join(
        logic.briefing_transcript(row, logic.briefing_events(data.briefings,
                                                             row["briefing_date"]))
        for _, row in data.briefing_dates.iterrows())
    for title in private["title"]:
        assert title not in scripts


@pytest.mark.parametrize(("value", "expected"), [
    (0.004, "rose 0.4%"), (-0.012, "fell 1.2%"), (0.0, "did not move"),
    (float("nan"), "no movement recorded"),
])
def test_returns_read_the_same_way_every_time(value, expected):
    assert logic.spoken_move(value) == expected


def test_the_date_picker_lists_every_established_date(data):
    labels = logic.briefing_options(data.briefing_dates)
    assert len(labels) == 12
    row = logic.briefing_for_label(data.briefing_dates, labels[0])
    assert pd.Timestamp(row["briefing_date"]) == data.briefing_dates["briefing_date"].max()
    with pytest.raises(KeyError):
        logic.briefing_for_label(data.briefing_dates, "01 Jan 1900")


# ---------------------------------------------------------------------------
# 5. Rewards: two gates, verified activity plus a correct answer
# ---------------------------------------------------------------------------

def test_no_manual_completion_button_awards_points():
    """Clicking "I did it" must not exist, let alone pay."""
    source = (ROOT / "src" / "app_views.py").read_text(encoding="utf-8")
    assert "Mark this learning step complete" not in source
    assert "on_click=award" not in source
    assert not hasattr(views, "award")
    app = AppTest.from_file(APP, default_timeout=120)
    app.query_params["view"] = "rewards"
    app.run()
    labels = [str(b.label) for b in app.button]
    assert not [label for label in labels if "complete" in label.lower()]


def test_activity_alone_earns_nothing():
    assert logic.earned_milestones(["risk_check"], []) == []
    assert logic.reward_points(logic.earned_milestones(logic.REWARD_KEYS, [])) == 0


def test_a_correct_answer_without_the_activity_earns_nothing():
    assert logic.earned_milestones([], ["risk_check"]) == []
    assert logic.reward_points(logic.earned_milestones([], logic.REWARD_KEYS)) == 0


def test_a_wrong_answer_earns_nothing():
    for item in logic.REWARD_CHALLENGES:
        for choice in range(len(item["options"])):
            assert logic.is_correct(item["key"], choice) == (choice == item["answer"])
        assert not logic.is_correct(item["key"], None)


def test_verified_activity_plus_the_right_answer_earns_twenty():
    earned = logic.earned_milestones(["risk_check"], ["risk_check"])
    assert earned == ["risk_check"]
    assert logic.reward_points(earned) == logic.POINTS_PER_MILESTONE == 20


def test_a_milestone_cannot_be_awarded_twice():
    once = logic.reward_points(logic.earned_milestones(["risk_check"], ["risk_check"]))
    twice = logic.reward_points(logic.earned_milestones(
        ["risk_check"] * 3, ["risk_check"] * 3))
    assert once == twice == 20
    assert logic.reward_points(
        logic.earned_milestones(list(logic.REWARD_KEYS) * 4,
                                list(logic.REWARD_KEYS) * 4)) == 100


@pytest.mark.parametrize(("points", "discount"), [
    (0, 0), (20, 0), (39, 0), (40, 3), (60, 3), (79, 3), (80, 6), (99, 6),
    (100, 10), (10_000, 10), (-5, 0),
])
def test_discount_thresholds_are_correct(points, discount):
    assert logic.reward_discount(points) == discount


def test_ten_percent_needs_a_perfect_score():
    assert logic.reward_discount(100) == logic.MAX_REWARD_DISCOUNT == 10
    assert max(logic.reward_discount(p) for p in range(0, 100)) == 6
    assert logic.reward_discount(99) == 6


def test_every_check_has_one_unambiguous_answer():
    assert [item["key"] for item in logic.REWARD_CHALLENGES] == list(logic.REWARD_KEYS)
    assert len(logic.REWARD_CHALLENGES) == 5
    for item in logic.REWARD_CHALLENGES:
        assert len(item["options"]) >= 3
        assert len(set(item["options"])) == len(item["options"])
        assert 0 <= item["answer"] < len(item["options"])
        assert item["question"].strip().endswith("?")
        for field in ("why", "wrong", "activity", "activity_hint", "label"):
            assert str(item[field]).strip()


def test_progress_reports_what_is_missing():
    empty = logic.reward_progress([], [])
    assert empty["points"] == 0 and empty["discount"] == 0
    assert empty["next"]["key"] == logic.REWARD_KEYS[0]
    assert all(not m["earned"] for m in empty["milestones"])
    assert "Do the step" in empty["milestones"][0]["missing"]

    half = logic.reward_progress(["risk_check"], [])
    assert "answer the check" in half["milestones"][0]["missing"].lower()
    other = logic.reward_progress([], ["risk_check"])
    assert "do the step" in other["milestones"][0]["missing"].lower()

    full = logic.reward_progress(logic.REWARD_KEYS, logic.REWARD_KEYS)
    assert full["next"] is None and full["remaining"] == 0 and full["points"] == 100
    assert all(m["earned"] and m["points"] == 20 for m in full["milestones"])


def test_no_reward_depends_on_profit_trading_or_risk_taking():
    """What earns points is checked; the copy may still say what does NOT."""
    earning = " ".join([*(item["activity"] for item in logic.REWARD_CHALLENGES),
                        *(item["label"] for item in logic.REWARD_CHALLENGES)]).lower()
    for banned in ("profit", "return", "deposit", "trade", "trading", "volume",
                   "cash", "buy", "sell", "performance"):
        assert banned not in earning, banned
    assert "never profit, trading or taking more risk" in logic.REWARD_WHY.lower()
    assert "subscription" in logic.REWARD_BENEFIT.lower()
    assert "never cash" in logic.REWARD_BENEFIT.lower()
    assert "never a discount on buying" in logic.REWARD_BENEFIT.lower()


def test_the_prototype_does_not_claim_proof_of_learning():
    stated = logic.REWARD_EVIDENCE_NOTE.lower()
    assert "cannot prove you learned" in stated
    assert "saw you do the step" in stated and "right answer" in stated


# ---------------------------------------------------------------------------
# 6. The rendered app
# ---------------------------------------------------------------------------

def test_the_market_mood_page_shows_the_briefing():
    app = AppTest.from_file(APP, default_timeout=120)
    app.query_params["view"] = "sentiment"
    app.run()
    assert not app.exception
    assert any("Market Mood Briefing" in str(s.value) for s in app.subheader)
    assert app.selectbox(key=views.BRIEFING_DATE_WIDGET) is not None
    assert len(app.selectbox(key=views.BRIEFING_DATE_WIDGET).options) == 12
    page = rendered(app)
    assert "not human verified" in page
    assert "does not show that one caused the other" in page
    assert "not a live market update" in page


def test_an_available_date_renders_event_cards_and_a_transcript(data):
    available = data.briefing_dates[data.briefing_dates["availability"] == "available"]
    label = f"{available['briefing_date'].max():%d %b %Y}"
    app = AppTest.from_file(APP, default_timeout=120)
    app.query_params["view"] = "sentiment"
    app.run()
    app.selectbox(key=views.BRIEFING_DATE_WIDGET).set_value(label).run()
    assert not app.exception
    row = logic.briefing_for_label(data.briefing_dates, label)
    events = logic.briefing_events(data.briefings, row["briefing_date"])
    page = rendered(app)
    for _, event in events.iterrows():
        assert str(event["event_summary"]) in page
        assert str(event["ticker"]) in page
    assert any(str(event["source_url"]) in str(button.proto.url)
               for button in app.get("link_button")
               for _, event in events.iterrows())


def test_an_unavailable_date_renders_the_friendly_state(data):
    unavailable = data.briefing_dates[data.briefing_dates["availability"] == "unavailable"]
    if unavailable.empty:                                       # pragma: no cover
        pytest.skip("every established date has a briefing")
    label = f"{unavailable.iloc[0]['briefing_date']:%d %b %Y}"
    app = AppTest.from_file(APP, default_timeout=120)
    app.query_params["view"] = "sentiment"
    app.run()
    app.selectbox(key=views.BRIEFING_DATE_WIDGET).set_value(label).run()
    assert not app.exception
    page = rendered(app)
    assert "No briefing for this date" in page
    assert str(unavailable.iloc[0]["unavailable_reason"])[:40] in page


def test_the_narration_text_is_json_encoded_not_spliced():
    """The transcript reaches the browser as a JSON literal, never raw."""
    import json

    source = (ROOT / "src" / "app_views.py").read_text(encoding="utf-8")
    assert "json.dumps(transcript)" in source
    assert "unsafe_allow_javascript=True" in source
    assert 'replace("</", "<\\\\/")' in source or '"</"' in source
    tricky = 'He said "buy" </script><script>alert(1)</script>'
    payload = json.dumps(tricky).replace("</", "<\\/")
    assert "</script>" not in payload            # cannot close the tag early
    assert json.loads(payload.replace("<\\/", "</")) == tricky


def test_the_rewards_route_renders_and_is_reachable_by_url():
    assert "rewards" in views.VIEWS
    assert ("rewards", "Responsible Rewards") in views.SECONDARY
    app = AppTest.from_file(APP, default_timeout=120)
    app.query_params["view"] = "rewards"
    app.run()
    assert not app.exception
    assert [t.value for t in app.title] == ["Responsible Rewards"]
    page = rendered(app)
    assert "subscription" in page.lower()
    assert "prototype" in page.lower()
    assert "session" in page.lower()
    for _, label, _ in logic.REWARD_MILESTONES:
        assert label in page


def views_earned(app) -> list:
    """The milestones the running app has actually granted."""
    return logic.earned_milestones(state(app, views.REWARDS_STATE),
                                   state(app, views.REWARDS_QUIZ))


def test_visiting_market_mood_is_observed_but_pays_nothing_alone():
    app = AppTest.from_file(APP, default_timeout=120)
    app.query_params["view"] = "sentiment"
    app.run()
    assert "mood_learning" in state(app, views.REWARDS_STATE)
    assert "read_briefing" in state(app, views.REWARDS_STATE)
    assert views_earned(app) == []


def test_the_rewards_page_shows_both_gates():
    app = AppTest.from_file(APP, default_timeout=120)
    app.query_params["view"] = "rewards"
    app.run()
    assert not app.exception
    page = rendered(app)
    assert "In the app:" in page and "Quick check:" in page
    assert logic.REWARD_EVIDENCE_NOTE in page
    for item in logic.REWARD_CHALLENGES:
        assert app.radio(key=f"quiz_{item['key']}") is not None
        assert app.button(key=f"submit_{item['key']}") is not None


def test_the_correct_answer_is_not_revealed_before_submission():
    app = AppTest.from_file(APP, default_timeout=120)
    app.query_params["view"] = "rewards"
    app.run()
    page = rendered(app)
    for item in logic.REWARD_CHALLENGES:
        assert item["why"] not in page
        assert item["wrong"] not in page


def test_a_wrong_answer_earns_nothing_and_allows_a_retry():
    item = logic.CHALLENGE_BY_KEY["mood_learning"]
    wrong = next(i for i in range(len(item["options"])) if i != item["answer"])
    app = AppTest.from_file(APP, default_timeout=120)
    app.query_params["view"] = "sentiment"
    app.run()                                    # the activity is observed here
    app.session_state["view"] = "rewards"        # navigate as the sidebar would
    app.run()
    assert "mood_learning" in state(app, views.REWARDS_STATE)

    app.radio(key="quiz_mood_learning").set_value(wrong).run()
    app.button(key="submit_mood_learning").click().run()
    assert "mood_learning" not in state(app, views.REWARDS_QUIZ)
    assert logic.reward_points(views_earned(app)) == 0
    assert any("Not quite" in str(w.value) for w in app.warning)
    assert app.radio(key="quiz_mood_learning") is not None

    app.radio(key="quiz_mood_learning").set_value(item["answer"]).run()
    app.button(key="submit_mood_learning").click().run()
    assert "mood_learning" in state(app, views.REWARDS_QUIZ)
    assert logic.reward_points(views_earned(app)) == 20


def test_a_right_answer_without_the_activity_earns_nothing_in_the_app():
    item = logic.CHALLENGE_BY_KEY["compare_funds"]
    app = AppTest.from_file(APP, default_timeout=120)
    app.query_params["view"] = "rewards"
    app.run()
    assert "compare_funds" not in state(app, views.REWARDS_STATE)
    app.radio(key="quiz_compare_funds").set_value(item["answer"]).run()
    app.button(key="submit_compare_funds").click().run()
    assert "compare_funds" in state(app, views.REWARDS_QUIZ)
    assert "compare_funds" not in views_earned(app)
    assert logic.reward_points(views_earned(app)) == 0


def test_points_survive_a_rerun():
    item = logic.CHALLENGE_BY_KEY["mood_learning"]
    app = AppTest.from_file(APP, default_timeout=120)
    app.query_params["view"] = "sentiment"
    app.run()                                    # the activity is observed here
    app.session_state["view"] = "rewards"        # navigate as the sidebar would
    app.run()
    app.radio(key="quiz_mood_learning").set_value(item["answer"]).run()
    app.button(key="submit_mood_learning").click().run()
    assert logic.reward_points(views_earned(app)) == 20
    app.run()
    app.run()
    assert logic.reward_points(views_earned(app)) == 20


def test_reset_clears_activities_answers_and_points():
    item = logic.CHALLENGE_BY_KEY["mood_learning"]
    app = AppTest.from_file(APP, default_timeout=120)
    app.query_params["view"] = "sentiment"
    app.run()                                    # the activity is observed here
    app.session_state["view"] = "rewards"        # navigate as the sidebar would
    app.run()
    app.radio(key="quiz_mood_learning").set_value(item["answer"]).run()
    app.button(key="submit_mood_learning").click().run()
    assert logic.reward_points(views_earned(app)) == 20

    app.button(key="reward_reset").click().run()
    assert not state(app, views.REWARDS_STATE)
    assert not state(app, views.REWARDS_QUIZ)
    assert logic.reward_points(views_earned(app)) == 0
    assert not state(app, "quiz_answered_mood_learning", False)


def test_reading_a_briefing_is_observed():
    app = AppTest.from_file(APP, default_timeout=120)
    app.query_params["view"] = "sentiment"
    app.run()
    assert "read_briefing" in state(app, views.REWARDS_STATE)


@pytest.mark.parametrize("view", sorted(views.VIEWS))
def test_every_route_still_renders(view):
    app = AppTest.from_file(APP, default_timeout=120)
    app.query_params["view"] = view
    app.run()
    assert not app.exception, view
    assert app.session_state["view"] == view
