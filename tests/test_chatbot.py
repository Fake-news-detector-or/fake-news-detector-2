# -*- coding: utf-8 -*-
"""Tests for the project chatbot (src/chatbot.py + POST /api/chat + inline chat HTML)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import create_app
from src.chatbot import (
    MAX_MESSAGE_CHARS,
    ProjectChatbot,
    _clean_context,
    _clean_state,
    main as chatbot_cli,
    reply as chat_reply,
)


@pytest.fixture(scope="module")
def bot():
    return ProjectChatbot()


# What index.html sends as "context" after a successful /api/predict.
CONTEXT = {
    "label": "fake",
    "primary": "Char TF-IDF (cased) + SVM",
    "p_fake": 0.78,
    "agree": False,
    "models": {
        "TF-IDF + Logistic Regression": {"label": "real", "p_fake": 0.21},
        "LSTM": {"label": "real", "p_fake": 0.44},
        "Char TF-IDF (cased) + SVM": {"label": "fake", "p_fake": 0.78},
        "SBERT + SVM": {"label": "real", "p_fake": 0.35},
    },
}


# ---------------------------------------------------------------------------
# Layer 1: rule-based small talk (English + Arabic)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,lang,kind", [
    ("hi", "en", "greeting"),
    ("Hello!", "en", "greeting"),
    ("how are you?", "en", "how_are_you"),
    ("thanks!", "en", "thanks"),
    ("goodbye", "en", "bye"),
    ("مرحبا", "ar", "greeting"),
    ("السلام عليكم", "ar", "greeting"),
    ("كيف حالك", "ar", "how_are_you"),
    ("شكرا", "ar", "thanks"),
    ("مع السلامة", "ar", "bye"),
])
def test_small_talk_rules(bot, text, lang, kind):
    result = bot.reply(text)
    assert result["source"] == "rule"
    assert result["intent"] == kind
    assert result["lang"] == lang
    assert result["confidence"] == 1.0
    assert result["reply"]
    assert result["suggestions"]
    assert result["state"] == {"topic": None, "turns": 1}


# ---------------------------------------------------------------------------
# Layer 2: FAQ retrieval (TF-IDF cosine similarity)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("question,intent", [
    ("How accurate is the model?", "accuracy"),
    ("What is the accuracy?", "accuracy"),
    ("What did you change?", "improvement"),
    ("What is your improvement?", "improvement"),
    ("Why does it work", "why_it_works"),
    ("Which paper is this based on", "paper"),
    ("Which model does the app use", "primary_model"),
    ("Is the improvement statistically significant", "significance"),
    ("What are the limitations?", "limitations"),
    ("How do I run the app", "run_app"),
    ("How does the chatbot work", "chatbot"),
    ("What is ELIZA", "lesson_eliza"),
    ("How do I clear the chat", "chat_help"),
    ("hi, how accurate is it?", "accuracy"),       # leading greeting is stripped
])
def test_english_faq_retrieval(bot, question, intent):
    result = bot.reply(question)
    assert result["source"] == "retrieval"
    assert result["intent"] == intent
    assert result["lang"] == "en"
    assert result["confidence"] > 0
    assert result["matched"]                       # the stored FAQ question it matched
    assert result["reply"]
    assert result["state"]["topic"] == intent and result["state"]["turns"] == 1


def test_stop_word_only_questions_have_direct_answers(bot):
    who = bot.reply("who are you?")
    assert who["source"] == "retrieval" and who["intent"] == "chatbot"
    assert who["confidence"] == 1.0 and "assistant" in who["reply"].lower()
    do = bot.reply("what can you do?")
    assert do["source"] == "retrieval" and do["intent"] == "about"
    assert "project" in do["reply"].lower()


def test_session_question_reports_frame(bot):
    result = bot.reply("What do you remember in this session?")
    assert result["source"] == "session" and result["intent"] == "session"
    assert "topic = none yet" in result["reply"] and "turns = 1" in result["reply"]
    with_result = bot.reply("What do you remember in this session?", context=CONTEXT,
                            state={"topic": "accuracy", "turns": 4})
    assert "topic = accuracy" in with_result["reply"] and "turns = 5" in with_result["reply"]
    assert "attached (fake)" in with_result["reply"]


@pytest.mark.parametrize("question,intent", [
    ("ما هي الدقة؟", "accuracy"),
    ("ما هو التحسين؟", "improvement"),
    ("كيف اشغل التطبيق؟", "run_app"),
    ("ما هي حدود المشروع؟", "limitations"),
    ("من أنت؟", "chatbot"),
    ("مرحبا، ما هي الدقة؟", "accuracy"),           # Arabic leading greeting stripped
])
def test_arabic_faq_retrieval(bot, question, intent):
    result = bot.reply(question)
    assert result["source"] == "retrieval"
    assert result["intent"] == intent
    assert result["lang"] == "ar"
    assert result["confidence"] > 0
    assert result["matched"]
    # The reply is Arabic (contains Arabic letters).
    assert any("\u0600" <= ch <= "\u06FF" for ch in result["reply"])


@pytest.mark.parametrize("text", [
    "who won the world cup in 2018",
    "tell me a joke",
    "what is the weather today",
    "how do I cook pasta",
    "what is the capital of France",
    "write me a poem",
    "asdkjhaskjdh",
    "what is your favourite color",
    "من فاز بكأس العالم 2018",
    "كيف أطبخ باستا",
    "ما هي عاصمة فرنسا",
])
def test_off_topic_messages_fall_back(bot, text):
    result = bot.reply(text)
    assert result["source"] == "fallback"
    assert result["intent"] is None
    assert result["confidence"] == 0.0
    assert len(result["suggestions"]) >= 3
    assert result["state"] == {"topic": None, "turns": 1}


# ---------------------------------------------------------------------------
# Layer 3: session frame/slot ("tell me more", "why?")
# ---------------------------------------------------------------------------

def test_follow_ups_use_the_session_topic(bot):
    first = bot.reply("What is your improvement?")
    assert first["state"] == {"topic": "improvement", "turns": 1}

    more = bot.reply("tell me more", state=first["state"])
    assert more["source"] == "followup" and more["intent"] == "why_it_works"
    assert more["state"] == {"topic": "why_it_works", "turns": 2}
    assert "lowercases" in more["reply"] or "Character" in more["reply"]

    why = bot.reply("why?", state=more["state"])
    assert why["source"] == "followup" and why["intent"] == "significance"
    assert why["state"] == {"topic": "significance", "turns": 3}
    assert "+0.0157" in why["reply"]


def test_arabic_follow_ups(bot):
    first = bot.reply("ما هو التحسين؟")
    more = bot.reply("المزيد", state=first["state"])
    assert more["source"] == "followup" and more["intent"] == "why_it_works"
    why = bot.reply("لماذا؟", state=more["state"])
    assert why["source"] == "followup" and why["intent"] == "significance"
    assert why["state"] == {"topic": "significance", "turns": 3}


def test_follow_up_without_topic_asks_for_one(bot):
    result = bot.reply("tell me more")
    assert result["source"] == "followup"
    assert result["intent"] is None
    assert result["state"] == {"topic": None, "turns": 1}
    assert "what should i go deeper on" in result["reply"].lower()
    assert len(result["suggestions"]) >= 3


def test_state_is_validated(bot):
    assert _clean_state(None) == (None, 0)
    assert _clean_state("not a dict") == (None, 0)
    assert _clean_state({"topic": "accuracy", "turns": 3}) == ("accuracy", 3)
    assert _clean_state({"topic": "made_up", "turns": 5}) == (None, 5)
    assert _clean_state({"topic": "accuracy", "turns": True}) == ("accuracy", 0)   # bool is not a count
    assert _clean_state({"topic": "accuracy", "turns": -1}) == ("accuracy", 0)
    assert _clean_state({"topic": "accuracy", "turns": 10 ** 9}) == ("accuracy", 0)

    # A bad state from the browser never crashes the bot and is cleaned in the reply.
    result = bot.reply("How accurate is the model?", state={"topic": "made_up", "turns": -5})
    assert result["intent"] == "accuracy"
    assert result["state"] == {"topic": "accuracy", "turns": 1}


def test_empty_message_does_not_count_a_turn(bot):
    result = bot.reply("   ", state={"topic": "accuracy", "turns": 4})
    assert result["source"] == "empty"
    assert result["intent"] is None
    assert result["state"] == {"topic": "accuracy", "turns": 4}
    assert "question" in result["reply"].lower()


# ---------------------------------------------------------------------------
# Layer 4: page context (latest analysis result)
# ---------------------------------------------------------------------------

def test_context_requires_an_analysis_first(bot):
    result = bot.reply("Explain my last analysis")
    assert result["source"] == "context" and result["intent"] == "last_result"
    assert "don't have an analysis yet" in result["reply"]
    assert result["state"] == {"topic": None, "turns": 1}
    invalid = bot.reply("Explain my last analysis", context={"label": "maybe", "p_fake": 0.5})
    assert invalid["source"] == "context" and "don't have an analysis yet" in invalid["reply"]


def test_explain_question_without_context_still_uses_faq(bot):
    # Without an analysis, "why did the model predict fake?" should explain how the app explains
    # predictions, not just say "no analysis yet".
    result = bot.reply("why did the model predict fake")
    assert result["source"] == "retrieval" and result["intent"] == "explanations"


def test_context_explains_the_last_analysis(bot):
    result = bot.reply("Explain my last analysis", context=CONTEXT)
    assert result["source"] == "context" and result["intent"] == "last_result"
    assert result["lang"] == "en"
    assert result["state"] == {"topic": "last_result", "turns": 1}
    reply = result["reply"]
    assert "Char TF-IDF (cased) + SVM" in reply
    assert "Fake" in reply and "P(fake) = 0.78" in reply
    assert "LSTM" in reply and "real" in reply
    assert "do not all agree" in reply
    assert "not a fact-check" in reply


def test_context_when_all_models_agree_and_verdict_is_real(bot):
    context = {
        "label": "real",
        "primary": "TF-IDF + Logistic Regression",
        "p_fake": 0.1,
        "agree": True,
        "models": {"TF-IDF + Logistic Regression": {"label": "real", "p_fake": 0.1}},
    }
    result = bot.reply("was it real?", context=context)
    assert result["source"] == "context"
    assert "predicted Real" in result["reply"]
    assert "All loaded models agree" in result["reply"]


def test_arabic_context_reply(bot):
    result = bot.reply("اشرح آخر تحليل", context=CONTEXT)
    assert result["source"] == "context" and result["lang"] == "ar"
    assert "مزيف" in result["reply"] and "غير متفقة" in result["reply"]
    assert "Char TF-IDF (cased) + SVM" in result["reply"]

    missing = bot.reply("اشرح آخر تحليل")
    assert missing["source"] == "context" and "ليس لدي تحليل بعد" in missing["reply"]


def test_clean_context_keeps_only_safe_fields():
    cleaned = _clean_context(CONTEXT)
    assert cleaned["label"] == "fake" and cleaned["p_fake"] == 0.78
    assert cleaned["primary"] == "Char TF-IDF (cased) + SVM" and cleaned["agree"] is False
    assert len(cleaned["models"]) == 4
    assert cleaned["models"][0] == ("TF-IDF + Logistic Regression", "real", 0.21)

    assert _clean_context(None) is None
    assert _clean_context("text") is None
    assert _clean_context({"label": "fake"}) is None                 # missing p_fake
    assert _clean_context({"label": "fake", "p_fake": "abc"}) is None
    assert _clean_context({"label": "fake", "p_fake": "0.5"}) is None   # strings are not numbers
    assert _clean_context({"label": "fake", "p_fake": 1.2}) is None
    assert _clean_context({"label": "fake", "p_fake": True}) is None  # bool is not a probability

    big = {
        "label": "REAL", "p_fake": 0.2, "primary": "x" * 200, "agree": "yes",
        "models": {f"m{i}": {"label": "fake", "p_fake": 0.9} for i in range(12)}
        | {"bad": "not a dict", "worse": {"label": "?", "p_fake": 0.5}},
    }
    cleaned = _clean_context(big)
    assert cleaned["label"] == "real" and cleaned["agree"] is None
    assert len(cleaned["primary"]) == 80
    assert len(cleaned["models"]) == 8
    assert all(name.startswith("m") for name, _, _ in cleaned["models"])


# ---------------------------------------------------------------------------
# Web API: POST /api/chat, health flag, widget markup
# ---------------------------------------------------------------------------

def test_api_chat_endpoint(tmp_path):
    client = create_app(tmp_path).test_client()
    assert client.get("/api/health").json["chatbot"] is True

    first = client.post("/api/chat", json={"message": "What is your improvement?"})
    assert first.status_code == 200
    data = first.get_json()
    assert data["source"] == "retrieval" and data["intent"] == "improvement"
    assert data["state"] == {"topic": "improvement", "turns": 1}

    second = client.post("/api/chat", json={"message": "tell me more", "state": data["state"]})
    assert second.status_code == 200
    assert second.get_json()["intent"] == "why_it_works"
    assert second.get_json()["state"] == {"topic": "why_it_works", "turns": 2}

    with_context = client.post("/api/chat", json={"message": "Explain my last analysis", "context": CONTEXT})
    assert with_context.status_code == 200
    body = with_context.get_json()
    assert body["source"] == "context" and "Char TF-IDF (cased) + SVM" in body["reply"]

    arabic = client.post("/api/chat", json={"message": "ما هي الدقة؟"})
    assert arabic.status_code == 200 and arabic.get_json()["lang"] == "ar"
    assert arabic.get_json()["intent"] == "accuracy"


@pytest.mark.parametrize("kwargs", [
    {},                                                              # no body at all
    {"json": [1, 2, 3]},                                             # not an object
    {"json": {"context": CONTEXT}},                                  # missing message
    {"json": {"message": "   "}},                                    # blank message
    {"json": {"message": 123}},                                      # not a string
    {"json": {"message": "a" * (MAX_MESSAGE_CHARS + 1)}},            # too long
])
def test_api_chat_rejects_bad_requests(tmp_path, kwargs):
    client = create_app(tmp_path).test_client()
    response = client.post("/api/chat", **kwargs)
    assert response.status_code == 400
    assert response.get_json()["error"]


def test_api_chat_accepts_max_length_and_ignores_bad_session(tmp_path):
    client = create_app(tmp_path).test_client()
    limit = client.post("/api/chat", json={"message": "a" * MAX_MESSAGE_CHARS})
    assert limit.status_code == 200 and limit.get_json()["source"] == "fallback"

    junk = client.post("/api/chat", json={
        "message": "hi", "context": "not a dict", "state": {"topic": "made_up", "turns": "x"},
    })
    assert junk.status_code == 200
    assert junk.get_json()["intent"] == "greeting"
    assert junk.get_json()["state"] == {"topic": None, "turns": 1}


def test_homepage_contains_chat_widget(tmp_path):
    html = create_app(tmp_path).test_client().get("/").data.decode("utf-8")
    for marker in (
        'id="chat-widget"', 'id="chat-launcher"', 'id="chat-panel"', 'class="chat-panel chat-inline"',
        'id="chat-messages"', 'id="chat-input"', 'id="chat-form"', 'id="chat-teaser"',
        'class="chat-launcher"', 'aria-label="Open project chat"', 'aria-label="Project assistant chat"',
        'role="log"', 'aria-live="polite"', 'window.ProjectChat', 'setLastAnalysis', '"/api/chat"',
        'chat-ico-open', 'welcome();',
    ):
        assert marker in html, f"missing chat widget marker: {marker}"
    # The chat panel lives in the main field (inside <main>), always visible and usable.
    assert html.index("<main>") < html.index('id="chat-panel"') < html.index("</main>")
    assert html.index("<main>") < html.index('id="chat-input"') < html.index("</main>")
    assert 'id="chat-close"' not in html                 # inline chat is always open, not a popup
    assert "<script src" not in html                     # still one self-contained file


def test_module_shortcut_and_cli(bot, capsys):
    shortcut = chat_reply("What is your improvement?")
    assert shortcut["intent"] == "improvement" and shortcut["source"] == "retrieval"

    chatbot_cli(["How accurate is the model?"])
    printed = capsys.readouterr().out
    assert "0.9983" in printed
