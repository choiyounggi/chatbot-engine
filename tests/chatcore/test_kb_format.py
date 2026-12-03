"""Builder stage E-L: (F1) a text reply that renders empty falls back like a card that cannot be made;
(F2) the knowledge base's own answer uses the bot's `knowledge` response when it has one.
Contract: chatbot-widget .claude/tmp/specs/el-contract.md (F1, F2)."""

import random
import shutil

import pytest
from fastapi.testclient import TestClient

from chatcore.api import create_app
from chatcore.bot.loader import validate
from chatcore.bot.repository import InMemoryRepository
from chatcore.bot.schema import BotDefinition, Response
from chatcore.conversations import synthetic_actions
from chatcore.dialogue.commands import AnswerKnowledge, CommandFormatError, StartScenario, from_dict, to_dict
from chatcore.dialogue.engine import ScenarioEngine
from chatcore.dialogue.state import DialogueState
from chatcore.dialogue.turn import ScriptedInterpreter, TurnProcessor
from chatcore.dialogue.values import ActionRegistry, RenderError, StubAction, render_response
from chatcore.host import BotHost
from chatcore.knowledge import CosineJudge, Knowledge, KnowledgeIndex
from chatcore.store.memory import InMemoryStore

from .conftest import SAMPLE
from .test_knowledge import EMB, KB
from .test_rag import GENERATED, generator
from .test_rich_formats import REQUIRED, bot_with

REFUND = "결제 후 7일 안에 설정 > 구독에서 환불할 수 있어요."
REFUND_Q = "구독 환불은 어떻게 하나요"
CARD = {"text_card": {"title": "{{ results.knowledge.title }}", "description": "{{ results.knowledge.answer }}"},
        "quick_replies": ["처음으로"]}


class Pick(random.Random):
    """An rng whose choice() takes the given index (which variant is said; the last of a shorter list)."""

    def __init__(self, index: int) -> None:
        super().__init__(0)
        self.index = index

    def choice(self, seq):
        return seq[min(self.index, len(seq) - 1)]


def look(**result) -> ActionRegistry:
    actions = ActionRegistry()
    actions.register("look", StubAction(result))
    return actions


def turn(b, actions, commands=None, rng=None):
    """One turn of bot `b`; the messages as (response id, text, quick reply labels)."""
    script = {"보여줘": commands if commands is not None else [StartScenario("main")]}
    proc = TurnProcessor(b, InMemoryStore(), ScriptedInterpreter(script), actions, rng=rng or random.Random(0))
    return proc.handle("s1", "보여줘").messages


def block_saying(response: dict):
    return bot_with({"r": response}, steps=[{"action": "look"}, {"respond": "r"}])


# ---------------------------------------------------------------- F1: an empty text reply falls back


@pytest.mark.parametrize("text", ["{{ results.look.empty }}", "{{ results.look.blank }}",
                                  "{{ results.look.empty }}\n{{ results.look.blank }}"])
def test_a_text_that_renders_empty_or_blank_falls_back(text):
    (msg,) = turn(block_saying({"text": text}), look(empty="", blank=" \n\t"))
    assert msg.response == "fallback" and msg.text == "fallback"


def test_a_knowledge_miss_in_a_text_reply_falls_back_like_a_card():
    """The case 영기 asked for: a block runs `knowledge`, finds nothing, and its text reply shows the answer."""
    actions = ActionRegistry()
    actions.register("knowledge", StubAction({"found": "no", "answer": "", "source": "", "title": ""}))
    b = bot_with({"answer": {"text": "{{ results.knowledge.answer }}"}},
                 steps=[{"action": "knowledge"}, {"respond": "answer"}])
    assert [m.response for m in turn(b, actions)] == ["fallback"]


def test_an_empty_variant_falls_back_only_when_it_is_the_one_picked():
    b = block_saying({"variants": ["값은 {{ results.look.value }}", "{{ results.look.empty }}"]})
    actions = look(value="42", empty="")
    assert [(m.response, m.text) for m in turn(b, actions, rng=Pick(0))] == [("r", "값은 42")]
    assert [m.response for m in turn(b, actions, rng=Pick(1))] == ["fallback"]


def test_static_and_filled_texts_are_said_as_before():
    b = bot_with({"hi": {"text": "안녕하세요"}, "r": {"text": "{{ results.look.value }}"}},
                 steps=[{"respond": "hi"}, {"action": "look"}, {"respond": "r"}])
    assert [(m.response, m.text) for m in turn(b, look(value="0"))] == [("hi", "안녕하세요"), ("r", "0")]


def test_quick_replies_are_not_checked_but_an_empty_text_with_them_still_falls_back():
    shown = turn(block_saying({"text": "답", "quick_replies": ["{{ results.look.empty }}"]}), look(empty=""))
    assert [(m.response, m.text, m.quick_replies) for m in shown] == [("r", "답", ("",))]
    hidden = turn(block_saying({"text": "{{ results.look.empty }}", "quick_replies": ["처음으로"]}), look(empty=""))
    assert [(m.response, m.quick_replies) for m in hidden] == [("fallback", ())]


def test_render_response_raises_a_render_error_for_an_empty_text():
    response = Response.model_validate({"text": "{{ results.a.b }}"})
    with pytest.raises(RenderError, match="r: the text is empty"):
        render_response("r", response, {"results": {"a": {"b": "   "}}}, random.Random(0))


def test_an_empty_slot_question_falls_back():
    b = bot_doc({"r": {"text": "{{ results.look.empty }}"}},
                {"slots": {"city": {"entity": "sys.text", "ask": "r"}}, "steps": [{"action": "look"}, {"collect": "city"}]})
    assert [(m.response, m.text) for m in turn(b, look(empty=""))] == [("fallback", "fallback")]


def test_an_empty_on_error_reply_falls_back():
    actions = look(empty="")
    actions.register("boom", StubAction(error=RuntimeError("down")))
    b = bot_doc({"r": {"text": "{{ results.look.empty }}"}},
                {"on_error": "r", "steps": [{"action": "look"}, {"action": "boom"}, {"respond": "hi"}]})
    assert [(m.response, m.text) for m in turn(b, actions)] == [("fallback", "fallback")]


def test_an_empty_reply_of_the_welcome_block_falls_back():
    b = bot_doc({"r": {"text": "{{ results.look.empty }}"}}, {"steps": [{"action": "look"}, {"respond": "r"}]},
                system={"welcome": "main"})
    proc = TurnProcessor(b, InMemoryStore(), ScriptedInterpreter({}), look(empty=""), rng=random.Random(0))
    assert [(m.response, m.text) for m in proc.open("s1").messages] == [("fallback", "fallback")]


# ---------------------------------------------------------------- F2: the engine


def kb_bot(knowledge: dict | None) -> object:
    responses = {"hi": {"text": "안녕"}, **({"knowledge": knowledge} if knowledge is not None else {})}
    return bot_with(responses, steps=[{"respond": "hi"}])


def kb_turn(knowledge, cmd):
    """The engine's message for `cmd` (the engine alone: it runs documents the loader would refuse, too)."""
    out = ScenarioEngine(kb_bot(knowledge), ActionRegistry(), random.Random(0)).run(DialogueState(), [cmd])
    (msg,) = out.messages
    return msg


INSTANT = AnswerKnowledge(REFUND, (), ("refund",), REFUND_Q, "")
SUGGEST = AnswerKnowledge("골라 주세요", (("구독 환불은…", REFUND_Q), ("위젯", "위젯은 어떻게 추가하나요")),
                          ("refund", "widget"), REFUND_Q, "")


def test_instant_mode_fills_the_knowledge_response_with_the_answer():
    msg = kb_turn(CARD, INSTANT)
    assert (msg.response, msg.kind, msg.rich.title, msg.rich.description) == ("knowledge", "text_card", REFUND_Q, REFUND)
    assert msg.text == f"{REFUND_Q}\n{REFUND}" and msg.quick_replies == ("처음으로",)


def test_suggest_mode_appends_the_suggestions_after_the_responses_own_quick_replies():
    msg = kb_turn(CARD, SUGGEST)
    assert (msg.response, msg.kind, msg.rich.description) == ("knowledge", "text_card", "골라 주세요")
    assert [(r.label, r.action, r.message_text) for r in msg.replies] == [
        ("처음으로", "message", None), ("구독 환불은…", "message", REFUND_Q), ("위젯", "message", "위젯은 어떻게 추가하나요")]


def test_a_text_knowledge_response_sees_all_four_fields():
    cmd = AnswerKnowledge("위치 정보는 30일 뒤에 지웁니다.", (), ("policy#0",), "이용 안내 - 개인정보", "이용 안내")
    text = "{{ results.knowledge.found }}|{{ results.knowledge.title }}|{{ results.knowledge.answer }}|{{ results.knowledge.source }}"
    msg = kb_turn({"text": text}, cmd)
    assert (msg.response, msg.kind, msg.text) == ("knowledge", "text", "yes|이용 안내 - 개인정보|위치 정보는 30일 뒤에 지웁니다.|이용 안내")


@pytest.mark.parametrize("knowledge", [
    {"text_card": {"title": "{{ results.knowledge.source }}"}, "quick_replies": ["처음으로"]},  # an empty card
    {"text": "{{ results.knowledge.source }}", "quick_replies": ["처음으로"]},  # an empty text (F1)
    {"text": "{{ slots.city }}"},  # a missing variable (a document that was never validated)
])
def test_a_knowledge_response_that_cannot_be_made_sends_the_plain_answer_never_the_fallback(knowledge):
    msg = kb_turn(knowledge, SUGGEST)  # an FAQ answer: its source is empty
    assert (msg.response, msg.kind, msg.text, msg.rich) == ("knowledge", "text", "골라 주세요", None)
    assert msg.quick_replies == ("구독 환불은…", "위젯")  # the suggestions only, as before


def test_a_suggestion_the_response_already_offers_is_not_added_twice():
    msg = kb_turn({**CARD, "quick_replies": ["위젯", "처음으로"]}, SUGGEST)
    assert msg.quick_replies == ("위젯", "처음으로", "구독 환불은…")
    assert msg.replies[0].message_text is None  # the response's own button, not the suggestion


def test_a_knowledge_response_that_cannot_be_made_is_logged_with_the_bot_and_the_reason(caplog):
    with caplog.at_level("WARNING", logger="chatcore.dialogue.engine"):
        kb_turn({"text": "{{ results.knowledge.source }}"}, SUGGEST)
    (record,) = caplog.records
    assert record.getMessage() == ("bot t: the knowledge response could not be made (RenderError: knowledge: the "
                                   "text is empty); sending the plain answer")


def test_without_a_knowledge_response_the_answer_is_the_plain_bubble():
    msg = kb_turn(None, SUGGEST)
    assert (msg.response, msg.text, msg.quick_replies, msg.kind) == ("knowledge", "골라 주세요", ("구독 환불은…", "위젯"), "text")


def test_title_and_source_round_trip_and_are_left_out_of_the_log_when_empty():
    assert to_dict(INSTANT) == {"knowledge": {"text": REFUND, "replies": [], "items": ["refund"], "title": REFUND_Q}}
    assert from_dict(to_dict(INSTANT)) == INSTANT
    full = AnswerKnowledge("답", (), (), "제목", "문서")
    assert from_dict(to_dict(full)) == full
    assert to_dict(AnswerKnowledge("답")) == {"knowledge": {"text": "답", "replies": [], "items": []}}
    with pytest.raises(CommandFormatError):
        from_dict({"knowledge": {"text": "답", "title": 3}})


# ---------------------------------------------------------------- F2: validation


RENAME = ("response 'knowledge': the id 'knowledge' is the format of the knowledge base's own answer, which fills "
          "only results.knowledge.answer, results.knowledge.found, results.knowledge.source, "
          "results.knowledge.title; with {shown} that answer is sent as plain text. If this is a block reply, "
          "rename the response")
SOURCE_ONLY = ("response 'knowledge': a field that must not be empty shows only {{ results.knowledge.source }}, "
               "which is empty for FAQ answers, so they are sent as plain text")


def bot_doc(responses: dict, main: dict, **extra) -> BotDefinition:
    return BotDefinition.model_validate({"id": "t", "version": "v", "scenarios": {"main": main}, **extra,
                                         "responses": {**REQUIRED, "hi": {"text": "안녕"}, **responses}})


def test_the_knowledge_response_may_show_the_four_answer_fields_without_any_block():
    fields = " ".join(f"{{{{ results.knowledge.{f} }}}}" for f in ("found", "answer", "title", "source"))
    assert validate(kb_bot({"text": fields, "quick_replies": ["{{ results.knowledge.title }}"]})).errors == []
    report = validate(kb_bot(CARD))
    assert (report.errors, report.warnings) == ([], [])


@pytest.mark.parametrize("path, errors", [
    ("slots.city", []),  # a declared slot: no error, as before E-L
    ("results.weather.temp", []),  # an action some block runs
    ("results.knowledge.score", ["response 'knowledge': unknown variable {{ results.knowledge.score }}"]),
    ("results.knowledge", ["response 'knowledge': unknown variable {{ results.knowledge }}"]),
])
def test_anything_else_in_the_knowledge_response_is_a_warning_naming_the_path_and_errors_stay_as_before(path, errors):
    """A stored bot that used the id `knowledge` for a block reply must still load (review finding 1)."""
    b = bot_doc({"knowledge": {"text_card": {"description": f"답: {{{{ {path} }}}}"}}},
                {"slots": {"city": {"entity": "sys.text", "required": False}},
                 "steps": [{"action": "weather"}, {"collect": "city"}, {"respond": "hi"}]})
    report = validate(b)
    assert report.errors == errors
    assert report.warnings == [RENAME.format(shown=f"{{{{ {path} }}}}")]


@pytest.mark.parametrize("main", [
    {"steps": [{"respond": "knowledge"}]},
    {"on_error": "knowledge", "steps": [{"respond": "hi"}]},
    {"slots": {"city": {"entity": "sys.text", "ask": "knowledge"}}, "steps": [{"collect": "city"}]},
    {"slots": {"city": {"entity": "sys.text", "required": False, "validation": {"action": "check", "fail": "knowledge"}}},
     "steps": [{"collect": "city"}]},
], ids=["respond", "on_error", "slot ask", "validation fail"])
def test_a_block_that_says_the_knowledge_response_must_run_the_knowledge_action_as_before(main):
    without = bot_doc({"knowledge": CARD}, main)
    assert validate(without).errors == [
        "response 'knowledge': unknown variable {{ results.knowledge.answer }}",
        "response 'knowledge': unknown variable {{ results.knowledge.title }}"]
    with_action = bot_doc({"knowledge": CARD}, {**main, "steps": [{"action": "knowledge"}, *main["steps"]]})
    assert validate(with_action).errors == []


def test_a_block_reply_named_knowledge_with_other_variables_keeps_the_old_errors_and_warns():
    b = bot_doc({"knowledge": {"text": "{{ results.knowledge.answer }} {{ results.look.x }}"}},
                {"on_error": "knowledge", "steps": [{"respond": "hi"}]})
    report = validate(b)
    assert report.errors == ["response 'knowledge': unknown variable {{ results.knowledge.answer }}",
                             "response 'knowledge': unknown variable {{ results.look.x }}"]
    assert report.warnings == [RENAME.format(shown="{{ results.look.x }}")]


@pytest.mark.parametrize("count, warned", [(7, False), (8, True), (0, False)])
def test_quick_replies_plus_the_most_suggestions_over_kakaos_ten_warn(count, warned):
    from chatcore.bot.loader import KAKAO_QUICK_REPLIES, SUGGESTIONS
    from chatcore.knowledge import SUGGESTIONS as ENGINE_SUGGESTIONS

    assert (SUGGESTIONS, ENGINE_SUGGESTIONS, KAKAO_QUICK_REPLIES) == (3, 3, 10)  # compose() uses this one
    response = {"text": "{{ results.knowledge.answer }}", "quick_replies": [f"q{i}" for i in range(count)]}
    expected = [f"response 'knowledge': {count} quick replies + up to 3 suggestion buttons (답안 추천형) is more than "
                "Kakao shows (10)"] if warned else []
    assert validate(kb_bot(response)).warnings == expected


@pytest.mark.parametrize("response, warned", [
    ({"text": "{{ results.knowledge.source }}"}, True),
    ({"variants": ["{{ results.knowledge.answer }}", " {{ results.knowledge.source }} "]}, True),
    ({"text_card": {"title": "{{ results.knowledge.source }}"}}, True),
    ({"text_card": {"title": "{{ results.knowledge.source }}", "description": "{{ results.knowledge.answer }}"}}, True),
    ({"text": "출처: {{ results.knowledge.source }}"}, False),
    ({"text_card": {"title": "{{ results.knowledge.title }}", "description": "{{ results.knowledge.source }}{{ results.knowledge.answer }}"}}, False),
    (CARD, False),
])
def test_a_required_field_showing_only_the_source_warns(response, warned):
    assert validate(kb_bot(response)).warnings == ([SOURCE_ONLY] if warned else [])


# ---------------------------------------------------------------- F2: over HTTP (public chat and test chat)


@pytest.fixture
def make_host(fake_embedder, tmp_path, trained_sample):
    def make(judge=0.5, gen=None):
        shutil.copytree(trained_sample, tmp_path, dirs_exist_ok=True)
        h = BotHost(InMemoryRepository(), InMemoryStore(), fake_embedder, tmp_path, actions=synthetic_actions,
                    keep=1, min_f1=0.0, judge=CosineJudge(judge), generator=gen)
        h.seed(SAMPLE)
        return h
    return make


def save_with(host, knowledge: dict | None) -> None:
    doc = host.repository.get_draft("sample")
    if knowledge is not None:
        doc["responses"]["knowledge"] = knowledge
    check = host.save_draft("sample", doc)
    assert check.errors == [], check.errors


def go_live(host, knowledge: dict | None, settings: dict) -> TestClient:
    save_with(host, knowledge)
    info, _ = host.train_draft("sample")
    host.save_kb_draft("sample", {**KB, "settings": settings})
    host.deploy("sample", info.version, "", host.build_kb("sample").version)
    return TestClient(create_app(host))


def commands(host, session):
    return [e for e in host.store.events(f"sample:{session}") if e.type == "commands_received"]


def test_the_public_chat_answers_in_the_format_and_the_turn_stays_a_knowledge_answer(make_host):
    host = make_host()
    client = go_live(host, CARD, {"mode": "instant"})
    (msg,) = client.post("/v1/bots/sample/sessions/s/messages", json={"text": "구독 환불 어떻게 해요"}).json()["messages"]
    assert (msg["response"], msg["type"], msg["quick_replies"]) == ("knowledge", "text_card", ["처음으로"])
    assert (msg["text_card"]["title"], msg["text_card"]["description"]) == (REFUND_Q, REFUND)
    (received,) = commands(host, "s")
    assert received.nlu["rule"] == "knowledge" and received.commands[0]["knowledge"]["title"] == REFUND_Q
    queue = client.get("/v1/builder/bots/sample/misunderstood").json()["items"]
    assert "구독 환불 어떻게 해요" not in [i["text"] for i in queue]


def test_the_test_chat_answers_in_the_format_from_the_drafts(make_host):
    host = make_host(judge=0.05)
    save_with(host, CARD)
    host.save_kb_draft("sample", {**KB, "settings": {"mode": "suggest"}})
    build = host.build_test("sample")
    client = TestClient(create_app(host))
    r = client.post(f"/v1/builder/bots/sample/test/{build}/sessions/t/messages", json={"text": "구독 환불 어떻게 해요"})
    (msg,) = r.json()["messages"]
    assert (msg["response"], msg["type"]) == ("knowledge", "text_card")
    assert msg["text_card"]["description"] == "이런 답을 찾았어요. 골라 주세요."
    assert msg["quick_replies"] == ["처음으로", REFUND_Q, "위젯은 어떻게 추가하나요", "개인정보"]
    assert msg["quick_reply_items"][-1] == {"label": "개인정보", "action": "message",
                                            "message_text": "이용 안내 - 개인정보", "block_id": None}


def test_a_generated_answer_fills_the_format(make_host):
    gen, _ = generator(GENERATED)
    host = make_host(gen=gen)
    client = go_live(host, CARD, {"mode": "instant", "generate": True})
    (msg,) = client.post("/v1/bots/sample/sessions/s/messages", json={"text": "구독 환불 어떻게 해요"}).json()["messages"]
    assert (msg["response"], msg["type"]) == ("knowledge", "text_card")
    assert (msg["text_card"]["title"], msg["text_card"]["description"]) == (REFUND_Q, GENERATED)


# What origin/main (d23132a) answers, copied literally from its HTTP output.
NULLS = ('"type":"text","simple_image":null,"basic_card":null,"list_card":null,"carousel":null,"text_card":null,'
         '"commerce_card":null,"item_card":null')
MAIN_INSTANT = ('{"bot":"sample","session":"instant-kb","messages":[{"response":"knowledge","text":"결제 후 7일 안에 설정 > '
                '구독에서 환불할 수 있어요.","quick_replies":[],' + NULLS + ',"quick_reply_items":[]}],"nlu":null}')
MAIN_SUGGEST = ('{"bot":"sample","session":"suggest-low-kb","messages":[{"response":"knowledge","text":"이런 답을 찾았어요. 골라 '
                '주세요.","quick_replies":["구독 환불은 어떻게 하나요","위젯은 어떻게 추가하나요","개인정보"],' + NULLS
                + ',"quick_reply_items":[{"label":"구독 환불은 어떻게 하나요","action":"message","message_text":"구독 환불은 '
                '어떻게 하나요","block_id":null},{"label":"위젯은 어떻게 추가하나요","action":"message","message_text":"위젯은 '
                '어떻게 추가하나요","block_id":null},{"label":"개인정보","action":"message","message_text":"이용 안내 - '
                '개인정보","block_id":null}]}],"nlu":null}')


@pytest.mark.parametrize("mode, judge, session, expected", [("instant", 0.5, "instant-kb", MAIN_INSTANT),
                                                               ("suggest", 0.05, "suggest-low-kb", MAIN_SUGGEST)])
def test_without_a_knowledge_response_the_http_turn_is_byte_identical_to_main(make_host, mode, judge, session,
                                                                               expected):
    host = make_host(judge=judge)
    client = go_live(host, None, {"mode": mode})
    r = client.post(f"/v1/bots/sample/sessions/{session}/messages", json={"text": "구독 환불 어떻게 해요"})
    assert r.content.decode() == expected
    (received,) = commands(host, session)
    assert set(received.commands[0]["knowledge"]) == {"text", "replies", "items"}  # the log as before, too


# ---------------------------------------------------------------- title and source from the knowledge base


DOC_Q, DOC_TITLE = "위치 정보는 언제 지우나요", "이용 안내 - 개인정보"


def kb(settings, judge=0.05, gen=None):
    return Knowledge(KnowledgeIndex.build({**KB, "settings": settings}, EMB), CosineJudge(judge), EMB, gen)


@pytest.mark.parametrize("settings, text", [
    ({"mode": "instant"}, "위치 정보는 날씨 조회에만 쓰고 30일 뒤에 지웁니다.\n\n출처: 이용 안내"),
    ({"mode": "suggest"}, "이런 답을 찾았어요. 골라 주세요."),
])
def test_a_document_answer_carries_its_title_and_source(settings, text):
    _, answer = kb(settings).consult(DOC_Q, "fallback", 0.1, None)
    assert (answer.text, answer.title, answer.source) == (text, DOC_TITLE, "이용 안내")


def test_a_generated_answer_keeps_the_best_entrys_title_and_source():
    gen, _ = generator("위치 정보는 30일 뒤에 지워요.")
    _, answer = kb({"mode": "instant", "generate": True}, gen=gen).consult(DOC_Q, "fallback", 0.1, None)
    assert (answer.text, answer.title, answer.source) == ("위치 정보는 30일 뒤에 지워요.\n\n출처: 이용 안내", DOC_TITLE, "이용 안내")


def test_a_suggest_mode_card_shows_the_best_documents_title_and_source_over_http(make_host):
    host = make_host(judge=0.05)
    card = {"text_card": {"title": "{{ results.knowledge.title }}",
                          "description": "{{ results.knowledge.answer }} ({{ results.knowledge.source }})"}}
    client = go_live(host, card, {"mode": "suggest"})
    (msg,) = client.post("/v1/bots/sample/sessions/s/messages", json={"text": "개인정보는 언제 지워요"}).json()["messages"]
    assert (msg["response"], msg["type"]) == ("knowledge", "text_card")
    assert msg["text_card"]["title"] == DOC_TITLE
    assert msg["text_card"]["description"] == "이런 답을 찾았어요. 골라 주세요. (이용 안내)"
    assert msg["quick_replies"][0] == "개인정보"


# ---------------------------------------------------------------- a bot that already had a `knowledge` block reply


def test_a_stored_version_using_knowledge_as_a_block_reply_still_loads_and_serves(make_host, fake_embedder, tmp_path,
                                                                                  caplog):
    host = make_host()
    doc = host.repository.get_draft("sample")
    doc["responses"]["knowledge"] = {"text": "{{ slots.location|은 }} 확인했어요."}
    doc["scenarios"]["check_weather"]["steps"].append({"respond": "knowledge"})
    check = host.save_draft("sample", doc)
    assert check.errors == [] and RENAME.format(shown="{{ slots.location }}") in check.warnings  # the draft warns
    info, _ = host.train_draft("sample")
    host.save_kb_draft("sample", {**KB, "settings": {"mode": "instant"}})
    host.deploy("sample", info.version, "", host.build_kb("sample").version)
    fresh = BotHost(host.repository, InMemoryStore(), fake_embedder, tmp_path, actions=synthetic_actions,
                    min_f1=0.0, judge=CosineJudge(0.5))
    fresh.start()  # validates the stored version again
    assert fresh.live("sample") is not None and fresh.live("sample")[0] == info.version
    client = TestClient(create_app(fresh))

    def say(text):
        r = client.post("/v1/bots/sample/sessions/s/messages", json={"text": text})
        return [(m["response"], m["text"], m["type"]) for m in r.json()["messages"]]

    assert [m[0] for m in say("날씨 어때요?")] == ["ask_location"]
    answer = say("부산")
    assert [m[0] for m in answer] == ["weather_report", "knowledge"] and answer[1][1] == "부산은 확인했어요."
    with caplog.at_level("WARNING", logger="chatcore.dialogue.engine"):
        assert say("구독 환불 어떻게 해요") == [("knowledge", REFUND, "text")]  # the auto answer: plain text
    assert "bot sample: the knowledge response could not be made (MissingVariable" in caplog.text
