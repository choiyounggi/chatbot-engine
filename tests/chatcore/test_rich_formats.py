"""Builder stage E-K: Kakao's response formats (text, commerce and item cards, carousels of five card
kinds with a header, button layout, list item actions, Link pc/mobile). Contract:
chatbot-widget docs/rich-formats-plan.md §1."""

import json
import random

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from chatcore.actions.builtin import builtin_registry
from chatcore.api import MessageOut, create_app
from chatcore.bot.loader import validate
from chatcore.bot.schema import (
    BotDefinition,
    Carousel,
    CommerceCard,
    ItemCard,
    Link,
    ListItem,
    Response,
    TextCard,
    Thumbnail,
)
from chatcore.dialogue import values
from chatcore.dialogue.commands import StartScenario
from chatcore.dialogue.turn import ScriptedInterpreter, TurnProcessor
from chatcore.dialogue.values import ActionRegistry, RenderError, StubAction, final_price, render_response, summary
from chatcore.host import StaticHost
from chatcore.knowledge import CosineJudge, Knowledge, KnowledgeIndex
from chatcore.runtime import BotRuntime
from chatcore.store.memory import InMemoryStore

from .test_knowledge import EMB, KB

IMG = "https://img.example/a.png"
BUTTON = {"label": "열기", "action": "web_link", "web_link_url": "https://example.com"}
TEXT_CARD = {"title": "안내", "description": "설명", "buttons": [BUTTON], "button_layout": "horizontal"}
COMMERCE = {"title": "신발", "description": "편한 신발", "price": 10000, "currency": "won", "discount": 3000,
            "thumbnails": [{"image_url": IMG}], "profile": {"nickname": "가게", "image_url": IMG}, "buttons": [BUTTON]}
ITEM_CARD = {"thumbnail": {"image_url": IMG, "width": 800, "height": 400}, "head": {"title": "주문"},
             "image_title": {"title": "신발", "description": "1켤레", "image_url": IMG},
             "item_list": [{"title": "수량", "description": "1"}], "item_list_alignment": "right",
             "item_list_summary": {"title": "합계", "description": "10,000원"},
             "title": "제목", "description": "설명", "buttons": [BUTTON], "button_layout": "vertical"}
LIST_CARD = {"header": {"title": "목록"}, "items": [{"title": "하나", "action": "block", "block_id": "main"}]}
BASIC = {"title": "카드", "thumbnail": {"image_url": IMG}}


def errors(exc: pytest.ExceptionInfo[ValidationError]) -> list[tuple[str, str]]:
    return [(".".join(map(str, e["loc"])), e["msg"]) for e in exc.value.errors()]


# ---------------------------------------------------------------- Link, Thumbnail, button_layout


@pytest.mark.parametrize("fields", [{"web": "https://w"}, {"pc": "https://p"}, {"mobile": "{{ slots.url }}"},
                                    {"web": "https://w", "pc": "https://p", "mobile": "https://m"}])
def test_a_link_needs_any_one_address(fields):
    assert Link.model_validate(fields).model_dump(exclude_none=True) == fields


@pytest.mark.parametrize("fields, message", [
    ({}, "needs 'web', 'pc' or 'mobile'"),
    ({"web": "ftp://w"}, "link.web must start with http:// or https://"),  # the wording from before E-K
    ({"pc": "ftp://p"}, "link.pc must start with http:// or https://"),
    ({"mobile": ""}, "link.mobile must start with http:// or https://"),
])
def test_a_link_with_no_or_a_bad_address_is_an_error(fields, message):
    with pytest.raises(ValidationError, match=message):
        Link.model_validate(fields)


def test_thumbnail_size_is_optional_and_positive():
    assert Thumbnail.model_validate({"image_url": IMG}).width is None
    assert Thumbnail.model_validate({"image_url": IMG, "width": 1, "height": 1}).height == 1
    for bad in ({"width": 0}, {"height": -1}, {"width": True}, {"width": 1.5}):
        with pytest.raises(ValidationError):
            Thumbnail.model_validate({"image_url": IMG, **bad})


@pytest.mark.parametrize("kind, body", [("basic_card", BASIC), ("text_card", TEXT_CARD), ("commerce_card", COMMERCE),
                                        ("list_card", LIST_CARD), ("item_card", ITEM_CARD)])
def test_every_card_takes_a_button_layout(kind, body):
    for layout in ("vertical", "horizontal"):
        assert Response.model_validate({kind: {**body, "button_layout": layout}}).rich.button_layout == layout
    with pytest.raises(ValidationError, match="'vertical' or 'horizontal'"):
        Response.model_validate({kind: {**body, "button_layout": "grid"}})


# ---------------------------------------------------------------- text card


def test_text_card_with_title_or_description():
    assert TextCard.model_validate(TEXT_CARD).buttons[0].label == "열기"
    assert TextCard.model_validate({"title": "제목만"}).description is None
    assert TextCard.model_validate({"description": "설명만"}).title is None


@pytest.mark.parametrize("body, message", [({}, "needs a title or a description"),
                                           ({"buttons": [BUTTON]}, "needs a title or a description"),
                                           ({"title": " "}, "must not be empty"),
                                           ({"title": "t", "thumbnail": {"image_url": IMG}}, "Extra inputs")])
def test_text_card_errors(body, message):
    with pytest.raises(ValidationError, match=message):
        TextCard.model_validate(body)


# ---------------------------------------------------------------- commerce card


def test_commerce_card_full_and_boundaries():
    card = CommerceCard.model_validate(COMMERCE)
    assert (card.price, card.discount, card.currency, card.profile.nickname) == (10000, 3000, "won", "가게")
    free = CommerceCard.model_validate({"price": 0, "thumbnails": [{"image_url": IMG}]})
    assert free.price == 0 and free.currency is None and free.title is None
    full_off = CommerceCard.model_validate({**COMMERCE, "discount_rate": 100, "discounted_price": 0})
    assert full_off.discount_rate == 100 and full_off.discounted_price == 0
    assert CommerceCard.model_validate({**COMMERCE, "discount_rate": 0, "discounted_price": 10000}).discount_rate == 0


@pytest.mark.parametrize("change, message", [
    ({"thumbnails": []}, "exactly one thumbnail, got 0"),
    ({"thumbnails": [{"image_url": IMG}, {"image_url": IMG}]}, "exactly one thumbnail, got 2"),
    ({"currency": "usd"}, "'won'"),
    ({"discount_rate": 30}, "discount_rate needs discounted_price"),
    ({"discount_rate": 101, "discounted_price": 1}, "less than or equal to 100"),
    ({"discount_rate": -1, "discounted_price": 1}, "greater than or equal to 0"),
    ({"price": -1}, "greater than or equal to 0"),
    ({"price": "{{ slots.price }}"}, "valid integer"),
    ({"price": True}, "valid integer"),
    ({"discount": -1}, "greater than or equal to 0"),
    ({"discounted_price": -1}, "greater than or equal to 0"),
    ({"profile": {"nickname": ""}}, "must not be empty"),
    ({"profile": {"nickname": "n", "image_url": "x"}}, "http"),
    ({"description": ""}, "must not be empty"),
])
def test_commerce_card_errors(change, message):
    with pytest.raises(ValidationError, match=message):
        CommerceCard.model_validate({**COMMERCE, **change})


def test_commerce_card_discount_up_to_the_price():
    assert final_price(CommerceCard.model_validate({**COMMERCE, "price": 5000, "discount": 5000})) == 0
    with pytest.raises(ValidationError, match=r"discount \(5001\) cannot be more than its price \(5000\)"):
        CommerceCard.model_validate({**COMMERCE, "price": 5000, "discount": 5001})


def test_commerce_card_needs_price_and_thumbnails():
    with pytest.raises(ValidationError) as exc:
        CommerceCard.model_validate({"title": "t"})
    assert {loc for loc, _ in errors(exc)} == {"price", "thumbnails"}


# ---------------------------------------------------------------- item card


def test_item_card_full_and_minimal():
    card = ItemCard.model_validate(ITEM_CARD)
    assert card.thumbnail.width == 800 and card.head.title == "주문" and card.item_list_summary.title == "합계"
    minimal = ItemCard.model_validate({"item_list": [{"title": "a", "description": "b"}]})
    assert minimal.title is None and minimal.item_list_alignment is None
    with_profile = ItemCard.model_validate({"profile": {"title": "가게", "image_url": IMG, "width": 1, "height": 1},
                                            "item_list": [{"title": "a", "description": "b"}], "title": "t"})
    assert with_profile.profile.width == 1 and with_profile.head is None


@pytest.mark.parametrize("change, message", [
    ({"item_list": []}, "at least 1 item"),
    ({"profile": {"title": "가게"}}, "a head or a profile, not both"),
    ({"title": None}, "with a description needs a title"),
    ({"item_list_alignment": "center"}, "'left' or 'right'"),
    ({"item_list": [{"title": "a"}]}, "Field required"),
    ({"item_list": [{"title": "", "description": "b"}]}, "must not be empty"),
    ({"item_list_summary": {"title": "합계", "description": " "}}, "must not be empty"),
    ({"head": {"title": ""}}, "must not be empty"),
    ({"head": None, "profile": {"title": "p", "width": 0}}, "greater than 0"),
    ({"image_title": {"title": "t", "image_url": "nope"}}, "http"),
])
def test_item_card_errors(change, message):
    with pytest.raises(ValidationError, match=message):
        ItemCard.model_validate({**ITEM_CARD, **change})


def test_item_card_needs_item_list():
    with pytest.raises(ValidationError) as exc:
        ItemCard.model_validate({"title": "t"})
    assert errors(exc) == [("item_list", "Field required")]


# ---------------------------------------------------------------- list item actions


@pytest.mark.parametrize("item", [
    {"title": "a"},
    {"title": "a", "link": {"mobile": "https://m"}},
    {"title": "a", "action": "message", "message_text": "도와줘"},
    {"title": "a", "action": "block", "block_id": "main"},
])
def test_a_list_item_has_a_link_or_one_action(item):
    assert ListItem.model_validate(item).model_dump(exclude_none=True) == item


@pytest.mark.parametrize("item, message", [
    ({"action": "block"}, "action 'block' needs its target field"),
    ({"action": "message"}, "action 'message' needs its target field"),
    ({"action": "message", "message_text": "m", "block_id": "main"}, "cannot set the 'block' target"),
    ({"action": "block", "block_id": "main", "message_text": "m"}, "cannot set the 'message' target"),
    ({"action": "block", "block_id": "main", "link": {"web": "https://w"}}, "a link or an action, not both"),
    ({"message_text": "m"}, "without an action takes no message_text"),
    ({"block_id": "main"}, "without an action takes no message_text or block_id"),
    ({"action": "message", "message_text": ""}, "must not be empty"),
    ({"action": "web_link"}, "'message' or 'block'"),
])
def test_list_item_action_errors(item, message):
    with pytest.raises(ValidationError, match=message):
        ListItem.model_validate({"title": "a", **item})


# ---------------------------------------------------------------- carousel


HEADER = {"title": "머리", "description": "설명", "thumbnail": {"image_url": IMG}}


@pytest.mark.parametrize("kind, card", [("basic_card", BASIC), ("text_card", TEXT_CARD), ("commerce_card", COMMERCE),
                                        ("list_card", LIST_CARD), ("item_card", ITEM_CARD)])
def test_a_carousel_holds_cards_of_its_type(kind, card):
    c = Carousel.model_validate({"type": kind, "items": [card, card]})
    assert c.type == kind and len(c.items) == 2 and all(type(i).__name__ == type(c.items[0]).__name__ for i in c.items)
    assert type(c.items[0]).__name__.lower() == kind.replace("_", "")
    assert Carousel.model_validate(c.model_dump()) == c  # a dump reads back as the same cards


def test_carousel_type_defaults_to_basic_card_and_old_documents_still_read():
    c = Carousel.model_validate({"items": [BASIC]})
    assert c.type == "basic_card" and c.header is None


@pytest.mark.parametrize("kind", ["basic_card", "commerce_card", "item_card"])
def test_carousel_header_for_basic_commerce_and_item_cards(kind):
    card = {"basic_card": BASIC, "commerce_card": COMMERCE, "item_card": ITEM_CARD}[kind]
    assert Carousel.model_validate({"type": kind, "items": [card], "header": HEADER}).header.title == "머리"


@pytest.mark.parametrize("body, message", [
    ({"type": "list_card", "items": [LIST_CARD], "header": HEADER}, "a list_card carousel cannot have a header"),
    ({"type": "text_card", "items": [TEXT_CARD], "header": HEADER}, "a text_card carousel cannot have a header"),
    ({"type": "basic_card", "items": [BASIC], "header": {**HEADER, "description": ""}}, "must not be empty"),
    ({"type": "basic_card", "items": [BASIC], "header": {"title": "t", "description": "d"}}, "Field required"),
    ({"type": "basic_card", "items": [BASIC], "header": {**HEADER, "thumbnail": {"image_url": "x"}}}, "http"),
    ({"type": "quote_card", "items": [BASIC]}, "'basic_card', 'text_card'"),
    ({"type": "text_card", "items": []}, "at least 1 item"),
    ({"type": "text_card", "items": "카드"}, "valid list"),
    ("카드", "valid dictionary"),
])
def test_carousel_errors(body, message):
    with pytest.raises(ValidationError, match=message):
        Carousel.model_validate(body)


@pytest.mark.parametrize("kind, item, where", [
    ("text_card", BASIC, "items.0.thumbnail"),  # a basic card in a text card carousel
    ("basic_card", LIST_CARD, "items.0.header"),
    ("list_card", COMMERCE, "items.0.header"),
    ("commerce_card", TEXT_CARD, "items.0.price"),
    ("item_card", COMMERCE, "items.0.item_list"),
])
def test_a_card_of_another_kind_in_a_carousel_is_an_error_at_its_place(kind, item, where):
    with pytest.raises(ValidationError) as exc:
        Response.model_validate({"carousel": {"type": kind, "items": [item]}})
    assert f"carousel.{where}" in {loc for loc, _ in errors(exc)}


def test_a_card_object_of_another_kind_in_a_carousel_is_an_error():
    with pytest.raises(ValidationError, match="a text_card carousel cannot hold a BasicCard"):
        Carousel(type="text_card", items=[Carousel.model_validate({"items": [BASIC]}).items[0]])
    text = TextCard.model_validate(TEXT_CARD)
    assert Carousel(type="text_card", items=[text]).items == [text]


def test_errors_of_every_carousel_item_and_the_header_come_together():
    body = {"type": "commerce_card", "header": {"title": "머리"},
            "items": [{**COMMERCE, "price": -1}, COMMERCE, {**COMMERCE, "currency": "usd"}]}
    with pytest.raises(ValidationError) as exc:
        Carousel.model_validate(body)
    assert {loc for loc, _ in errors(exc)} == {"items.0.price", "items.2.currency", "header.description",
                                               "header.thumbnail"}
    with pytest.raises(ValidationError) as exc:
        Carousel.model_validate({"type": "list_card", "header": HEADER, "items": [LIST_CARD, {"header": {"title": ""}}]})
    assert errors(exc) == [("items.1.header.title", "String should have at least 1 character"), ("items.1.items", "Field required"),
                           ("header", "Value error, a list_card carousel cannot have a header")]
    with pytest.raises(ValidationError) as exc:
        Carousel(type="text_card", items=[TextCard.model_validate(TEXT_CARD), ItemCard.model_validate(ITEM_CARD)])
    assert errors(exc) == [("items.1", "Value error, a text_card carousel cannot hold a ItemCard")]


def test_errors_inside_a_carousel_card_keep_their_place():
    with pytest.raises(ValidationError) as exc:
        Response.model_validate({"carousel": {"type": "commerce_card", "items": [COMMERCE, {**COMMERCE, "price": -1}]}})
    assert errors(exc) == [("carousel.items.1.price", "Input should be greater than or equal to 0")]


@pytest.mark.parametrize("part", ["thumbnail", "head", "image_title"])
def test_item_card_carousel_parts_on_every_card_or_none(part):
    without = {k: v for k, v in ITEM_CARD.items() if k != part}
    assert Carousel.model_validate({"type": "item_card", "items": [ITEM_CARD, ITEM_CARD]})
    assert Carousel.model_validate({"type": "item_card", "items": [without, without]})
    with pytest.raises(ValidationError, match=f"every card or none has '{part}'"):
        Carousel.model_validate({"type": "item_card", "items": [ITEM_CARD, without]})


def test_item_card_carousel_profile_on_every_card_or_none():
    with_profile = {**{k: v for k, v in ITEM_CARD.items() if k != "head"}, "profile": {"title": "가게"}}
    with_head = ITEM_CARD
    assert Carousel.model_validate({"type": "item_card", "items": [with_profile, with_profile]})
    with pytest.raises(ValidationError, match="every card or none has 'head'"):
        Carousel.model_validate({"type": "item_card", "items": [with_head, with_profile]})


# ---------------------------------------------------------------- Response: kinds, buttons, block targets, texts


@pytest.mark.parametrize("kind, body", [("text_card", TEXT_CARD), ("commerce_card", COMMERCE), ("item_card", ITEM_CARD)])
def test_new_card_bodies_are_one_bubble(kind, body):
    r = Response.model_validate({kind: body})
    assert r.kind == kind and r.rich == getattr(r, kind) and len(r.cards()) == 1
    with pytest.raises(ValidationError, match="exactly one of 'text', 'variants'.*'item_card'"):
        Response.model_validate({kind: body, "text": "글"})


def block_button(target: str) -> dict:
    return {"label": target, "action": "block", "block_id": target}


def test_buttons_and_block_targets_reach_every_card_kind():
    blocks = {kind: block_button(kind) for kind in ("basic", "text", "commerce", "list", "item")}
    for kind, body in [("basic_card", BASIC), ("text_card", TEXT_CARD), ("commerce_card", COMMERCE),
                       ("list_card", LIST_CARD), ("item_card", ITEM_CARD)]:
        short = kind.removesuffix("_card")
        card = {**body, "buttons": [blocks[short]]}
        single = Response.model_validate({kind: card})
        carousel = Response.model_validate({"carousel": {"type": kind, "items": [card, card]}})
        expected = {short} | ({"main"} if kind == "list_card" else set())  # list items' own block
        assert single.block_targets() == expected and carousel.block_targets() == expected
        assert [b.label for b in single.buttons()] == [short] and len(carousel.buttons()) == 2
    assert Response.model_validate({"simple_image": {"image_url": IMG, "alt_text": "a"}}).buttons() == []
    assert Response.model_validate({"text": "a"}).cards() == []


def test_texts_cover_new_string_fields_but_not_choices_or_numbers():
    r = Response.model_validate({"carousel": {"type": "item_card", "header": HEADER, "items": [ITEM_CARD]}})
    texts = r.texts()
    for s in ("머리", "주문", "1켤레", "수량", "합계", "10,000원", IMG, "제목"):
        assert s in texts
    for choice in ("item_card", "vertical", "right", "web_link"):
        assert choice not in texts
    commerce = Response.model_validate({"commerce_card": COMMERCE}).texts()
    assert "won" not in commerce and "가게" in commerce and 10000 not in commerce
    item = Response.model_validate({"list_card": LIST_CARD}).texts()
    assert item == ["목록", "하나", "main"]  # block_id stays a text as before (it is checked as a scenario ID)


# ---------------------------------------------------------------- loader: Kakao's limits are warnings (§1-2)


REQUIRED = {k: {"text": k} for k in ("fallback", "cancelled", "restarted", "error", "clarify", "input_invalid")}


def bot_with(responses: dict, steps: list | None = None) -> BotDefinition:
    steps = steps or [{"respond": rid} for rid in responses]
    return BotDefinition.model_validate({"id": "t", "version": "v", "scenarios": {"main": {"steps": steps}},
                                         "responses": {**REQUIRED, **responses}})


def warnings_of(body: dict) -> list[str]:
    report = validate(bot_with({"r": body}))
    assert report.errors == []
    return report.warnings


def x(n: int) -> str:
    return "가" * n


BUTTONS = [{"label": str(i), "action": "message"} for i in range(4)]


@pytest.mark.parametrize("body, warning", [
    # card buttons: horizontal 2, vertical 3, the layout by button_layout or a fixed-ratio thumbnail (§2-1)
    ({"text_card": {"title": "t", "buttons": BUTTONS[:3], "button_layout": "horizontal"}},
     "a card with horizontal buttons has more than 2 buttons"),
    ({"basic_card": {"thumbnail": {"image_url": IMG, "fixed_ratio": True}, "buttons": BUTTONS[:3]}},
     "a card with horizontal buttons has more than 2 buttons"),
    ({"commerce_card": {**COMMERCE, "thumbnails": [{"image_url": IMG, "fixed_ratio": True}], "buttons": BUTTONS[:3]}},
     "a card with horizontal buttons has more than 2 buttons"),
    ({"item_card": {**ITEM_CARD, "button_layout": "vertical", "buttons": BUTTONS}}, "a card has more than 3 buttons"),
    ({"carousel": {"type": "list_card", "items": [{**LIST_CARD, "buttons": BUTTONS}]}},
     "a card has more than 3 buttons"),
    ({"carousel": {"type": "item_card", "items": [{**ITEM_CARD, "buttons": [{**BUTTON, "label": x(15)}]}]}},
     "labels longer than 14 characters are cut on Kakao"),
    ({"item_card": {**ITEM_CARD, "button_layout": None, "buttons": BUTTONS[:3],
                    "thumbnail": {"image_url": IMG, "fixed_ratio": True}}},
     "a card with horizontal buttons has more than 2 buttons"),
    # text_card 50 / 400 (128 in a carousel)
    ({"text_card": {"title": x(51)}}, "text_card title is 51 characters; Kakao shows at most 50"),
    ({"text_card": {"description": x(401)}}, "text_card description is 401 characters; Kakao shows at most 400"),
    ({"carousel": {"type": "text_card", "items": [{"description": x(129)}]}},
     "carousel card 1: text_card description is 129 characters; Kakao shows at most 128"),
    # basic_card 50 / 230
    ({"basic_card": {"title": x(51)}}, "basic_card title is 51 characters; Kakao shows at most 50"),
    ({"carousel": {"items": [BASIC, {"description": x(231)}]}},
     "carousel card 2: basic_card description is 231 characters; Kakao shows at most 230"),
    # commerce_card 30 / 40
    ({"commerce_card": {**COMMERCE, "title": x(31)}}, "commerce_card title is 31 characters; Kakao shows at most 30"),
    ({"commerce_card": {**COMMERCE, "description": x(41)}}, "commerce_card description is 41 characters"),
    # list_card 5 items (4 in a carousel)
    ({"list_card": {**LIST_CARD, "items": [{"title": str(i)} for i in range(6)]}}, "6 list items; Kakao shows at most 5"),
    ({"carousel": {"type": "list_card", "items": [{**LIST_CARD, "items": [{"title": str(i)} for i in range(5)]}]}},
     "carousel card 1: 5 list items; Kakao shows at most 4 in a carousel"),
    # item_card
    ({"item_card": {**ITEM_CARD, "item_list": [{"title": "a", "description": "b"}] * 11}},
     "11 item_list rows; Kakao shows at most 10"),
    ({"carousel": {"type": "item_card", "items": [{**ITEM_CARD, "item_list": [{"title": "a", "description": "b"}] * 6}]}},
     "6 item_list rows; Kakao shows at most 5 in a carousel"),
    ({"item_card": {**ITEM_CARD, "item_list": [{"title": x(7), "description": "b"}]}},
     "item_list title '가가가가가가가' is 7 characters; Kakao shows at most 6"),
    ({"item_card": {**ITEM_CARD, "item_list_summary": {"title": x(7), "description": "b"}}},
     "item_list_summary title is 7 characters"),
    ({"item_card": {**ITEM_CARD, "item_list_summary": {"title": "합계", "description": x(15)}}},
     "item_list_summary description is 15 characters; Kakao shows at most 14"),
    ({"item_card": {**ITEM_CARD, "head": None, "profile": {"title": x(16)}}},
     "item_card profile title is 16 characters; Kakao shows at most 15"),
    ({"item_card": {**ITEM_CARD, "title": x(100), "description": x(101)}},
     "item_card title + description is 201 characters; Kakao shows at most 200"),
    ({"carousel": {"type": "item_card", "items": [{**ITEM_CARD, "title": x(101), "description": None}]}},
     "item_card title + description is 101 characters; Kakao shows at most 100"),
    # carousel 10 cards (5 for list cards)
    ({"carousel": {"type": "text_card", "items": [{"title": "t"}] * 11}}, "11 carousel cards; Kakao shows at most 10"),
    ({"carousel": {"type": "list_card", "items": [LIST_CARD] * 6}}, "6 carousel cards; Kakao shows at most 5"),
    # alt_text 50
    ({"simple_image": {"image_url": IMG, "alt_text": x(51)}}, "is 51 characters; Kakao shows at most 50"),
    ({"basic_card": {"thumbnail": {"image_url": IMG, "alt_text": x(51)}}}, "is 51 characters; Kakao shows at most 50"),
    ({"commerce_card": {**COMMERCE, "thumbnails": [{"image_url": IMG, "alt_text": x(51)}]}},
     "alt_text '가가가가가가가가가가가가가가가가가가가가' is 51 characters"),
    ({"carousel": {"type": "item_card", "items": [{**ITEM_CARD, "thumbnail": {"image_url": IMG, "alt_text": x(51)}}]}},
     "is 51 characters; Kakao shows at most 50"),
])
def test_kakao_limits_of_the_new_formats_are_warnings(body, warning):
    assert any(warning in w for w in warnings_of(body)), (warning, warnings_of(body))


@pytest.mark.parametrize("body", [
    {"text_card": {"title": x(50), "description": x(400), "buttons": BUTTONS[:3]}},
    {"text_card": {"title": "t", "buttons": BUTTONS[:2], "button_layout": "horizontal"}},
    {"basic_card": {"title": x(50), "description": x(230), "thumbnail": {"image_url": IMG, "alt_text": x(50)}}},
    {"basic_card": {"thumbnail": {"image_url": IMG, "fixed_ratio": True}, "buttons": BUTTONS[:3],
                    "button_layout": "vertical"}},
    {"commerce_card": {**COMMERCE, "title": x(30), "description": x(40)}},
    {"list_card": {**LIST_CARD, "items": [{"title": str(i)} for i in range(5)]}},
    {"item_card": {**ITEM_CARD, "button_layout": None, "buttons": BUTTONS[:2],
                   "thumbnail": {"image_url": IMG, "fixed_ratio": True}}},
    {"carousel": {"type": "list_card", "items": [{**LIST_CARD, "items": [{"title": str(i)} for i in range(4)]}] * 5}},
    {"carousel": {"type": "text_card", "items": [{"description": x(128)}] * 10}},
    {"item_card": {**ITEM_CARD, "title": x(100), "description": x(100),
                   "item_list": [{"title": x(6), "description": x(50)}] * 10,
                   "item_list_summary": {"title": x(6), "description": x(14)}}},
    {"carousel": {"type": "item_card", "items": [{**ITEM_CARD, "title": x(50), "description": x(50),
                                                  "item_list": [{"title": "a", "description": "b"}] * 5}]}},
    {"item_card": {**ITEM_CARD, "head": None, "profile": {"title": x(15)}}},
])
def test_formats_at_kakaos_limits_have_no_warning(body):
    assert warnings_of(body) == []


def test_a_list_item_block_to_an_unknown_scenario_is_an_error():
    item = {"title": "가기", "action": "block", "block_id": "nowhere"}
    report = validate(bot_with({"r": {"carousel": {"type": "list_card", "items": [{**LIST_CARD, "items": [item]}]}}}))
    assert report.errors == ["response 'r': block button to unknown scenario 'nowhere'"]


def test_new_card_templates_are_checked_like_other_responses():
    body = {"text_card": {"title": "{{ slots.zzz }}"}}
    assert validate(bot_with({"r": body})).errors == ["response 'r': unknown variable {{ slots.zzz }}"]
    malformed = {"commerce_card": {**COMMERCE, "profile": {"nickname": "{{ results.x"}}}
    assert "malformed placeholder" in validate(bot_with({"r": malformed})).errors[0]


# ---------------------------------------------------------------- summary text and rendering


@pytest.mark.parametrize("card, price", [
    ({"price": 10000}, 10000),
    ({"price": 10000, "discount": 3000}, 7000),
    ({"price": 10000, "discount": 0}, 10000),
    ({"price": 10000, "discount": 3000, "discounted_price": 6500}, 6500),
    ({"price": 10000, "discount_rate": 100, "discounted_price": 0}, 0),
    ({"price": 0}, 0),
])
def test_final_price(card, price):
    assert final_price(CommerceCard.model_validate({**card, "thumbnails": [{"image_url": IMG}]})) == price


@pytest.mark.parametrize("kind, body, text", [
    ("text_card", {"title": "안내", "description": "설명"}, "안내\n설명"),
    ("text_card", {"description": "설명만"}, "설명만"),
    ("commerce_card", COMMERCE, "신발\n7,000원"),
    ("commerce_card", {"price": 1234567, "thumbnails": [{"image_url": IMG}]}, "1,234,567원"),
    ("item_card", ITEM_CARD, "제목\n설명\n수량: 1"),
    ("item_card", {"item_list": [{"title": "a", "description": "1"}, {"title": "b", "description": "2"}]}, "a: 1\nb: 2"),
    ("carousel", {"type": "text_card", "header": None, "items": [{"title": "하나"}, {"title": "둘"}]}, "하나\n\n둘"),
    ("carousel", {"type": "list_card", "items": [LIST_CARD]}, "목록\n- 하나"),
])
def test_summary_text_of_the_new_kinds(kind, body, text):
    assert summary(Response.model_validate({kind: body}).rich) == text


def test_rendering_fills_every_new_string_and_leaves_choices_and_numbers():
    body = {"carousel": {"type": "commerce_card", "header": {**HEADER, "title": "{{ slots.q }} 모음"},
                         "items": [{**COMMERCE, "title": "{{ slots.q }}", "button_layout": "vertical",
                                    "thumbnails": [{"image_url": "https://img/{{ slots.q }}.png",
                                                    "link": {"pc": "https://pc/{{ slots.q }}"}, "width": 10}],
                                    "profile": {"nickname": "{{ slots.q }}님"}}]}}
    msg = render_response("r", Response.model_validate(body), {"slots": {"q": "신발"}}, random.Random(0))
    card = msg.rich.items[0]
    assert (msg.rich.header.title, card.title, card.profile.nickname) == ("신발 모음", "신발", "신발님")
    assert card.thumbnails[0].image_url == "https://img/신발.png" and card.thumbnails[0].link.pc == "https://pc/신발"
    assert (card.price, card.discount, card.thumbnails[0].width, card.currency) == (10000, 3000, 10, "won")
    assert msg.kind == "carousel" and msg.text == "신발\n7,000원"


def test_choice_fields_are_never_rendered(monkeypatch):
    seen: list[str] = []
    real = values.render
    monkeypatch.setattr(values, "render", lambda template, context: seen.append(template) or real(template, context))
    body = {"carousel": {"type": "commerce_card", "items": [{**COMMERCE, "button_layout": "horizontal"}]}}
    msg = render_response("r", Response.model_validate(body), {}, random.Random(0))
    assert "신발" in seen and "편한 신발" in seen  # text is rendered
    assert not {"commerce_card", "horizontal", "won", "web_link"} & set(seen)  # choices are not
    item = render_response("r", Response.model_validate({"item_card": ITEM_CARD}), {}, random.Random(0))
    assert "right" not in seen and "vertical" not in seen and "수량" in seen
    assert msg.rich.items[0].button_layout == "horizontal" and item.rich.item_list_alignment == "right"
    rows = {"item_card": {**ITEM_CARD, "item_list": [{"title": "이름", "description": "{{ slots.name }}"}]}}
    rendered = render_response("r", Response.model_validate(rows), {"slots": {"name": "깜몬"}}, random.Random(0))
    assert rendered.rich.item_list[0].description == "깜몬" and rendered.text == "제목\n설명\n이름: 깜몬"


def test_rendering_reaches_list_item_actions_links_and_image_titles():
    body = {"carousel": {"type": "list_card", "items": [{"header": {"title": "목록"}, "items": [
        {"title": "{{ slots.q }}", "action": "message", "message_text": "{{ slots.q|을 }} 알려줘"},
        {"title": "링크", "link": {"mobile": "https://m.example/{{ slots.q }}"}}]}]}}
    msg = render_response("r", Response.model_validate(body), {"slots": {"q": "날씨"}}, random.Random(0))
    said, linked = msg.rich.items[0].items
    assert (said.title, said.message_text, linked.link.mobile) == ("날씨", "날씨를 알려줘", "https://m.example/날씨")
    item = {"item_card": {**ITEM_CARD, "image_title": {"title": "t", "image_url": "https://img/{{ slots.q }}.png"}}}
    rendered = render_response("r", Response.model_validate(item), {"slots": {"q": "날씨"}}, random.Random(0))
    assert rendered.rich.image_title.image_url == "https://img/날씨.png"
    broken = {"item_card": {**ITEM_CARD, "image_title": {"title": "t", "image_url": "{{ slots.q }}"}}}
    with pytest.raises(RenderError, match="image_url must start with http"):  # checked again after rendering
        render_response("r", Response.model_validate(broken), {"slots": {"q": "날씨"}}, random.Random(0))


def test_a_template_that_empties_a_required_card_field_is_a_render_error():
    body = {"item_card": {"item_list": [{"title": "이름", "description": "{{ slots.name }}"}]}}
    with pytest.raises(RenderError, match="must not be empty"):
        render_response("r", Response.model_validate(body), {"slots": {"name": " "}}, random.Random(0))


# ---------------------------------------------------------------- a real turn over HTTP


SAMPLES = {
    "text_card": {"text_card": {**TEXT_CARD, "buttons": [block_button("main")]}},
    "commerce_card": {"commerce_card": COMMERCE},
    "item_card": {"item_card": ITEM_CARD},
    "carousel": {"carousel": {"type": "list_card", "items": [LIST_CARD, LIST_CARD]}},
}


def http_turn(b: BotDefinition, actions: ActionRegistry, script: dict, text: str) -> list[dict]:
    store = InMemoryStore()
    proc = TurnProcessor(b, store, ScriptedInterpreter(script), actions, rng=random.Random(0))
    client = TestClient(create_app(StaticHost({"t": BotRuntime(b, proc, None)}, store)))
    response = client.post("/v1/bots/t/sessions/s1/messages", json={"text": text})
    assert response.status_code == 200, response.text
    return response.json()["messages"]


@pytest.mark.parametrize("kind", list(SAMPLES))
def test_each_new_kind_round_trips_through_a_real_turn(kind):
    b = bot_with(SAMPLES, steps=[{"respond": kind}])
    assert validate(b).errors == []
    (msg,) = http_turn(b, ActionRegistry(), {"보여줘": [StartScenario("main")]}, "보여줘")
    assert msg["type"] == kind and msg["response"] == kind
    expected = Response.model_validate(SAMPLES[kind]).rich
    assert MessageOut.model_validate(msg).model_dump()[kind] == expected.model_dump()  # the body comes back whole
    others = {"simple_image", "basic_card", "list_card", "carousel", "text_card", "commerce_card", "item_card"} - {kind}
    assert all(msg[k] is None for k in others)
    assert json.loads(MessageOut.model_validate(msg).model_dump_json()) == msg


def test_a_knowledge_answer_fills_a_text_card():
    """RAG through a card: the block runs `knowledge`, then answers with its answer in a text card."""
    knowledge = Knowledge(KnowledgeIndex.build(KB, EMB), CosineJudge(0.5), EMB)
    actions = builtin_registry().extended({}, replace={"knowledge": (knowledge.action(), None)})
    responses = {"answer": {"text_card": {"title": "{{ results.knowledge.title }}",
                                          "description": "{{ results.knowledge.answer }}"}}}
    b = bot_with(responses, steps=[{"action": "knowledge", "args": {"query": "구독 환불은 어떻게 하나요"}},
                                   {"respond": "answer"}])
    assert validate(b, actions=actions.names()).errors == []
    (msg,) = http_turn(b, actions, {"환불": [StartScenario("main")]}, "환불")
    answer = "결제 후 7일 안에 설정 > 구독에서 환불할 수 있어요."
    assert msg["type"] == "text_card" and msg["text_card"]["description"] == answer
    assert msg["text_card"]["title"] == "구독 환불은 어떻게 하나요" and msg["text"] == f"구독 환불은 어떻게 하나요\n{answer}"


def test_a_knowledge_miss_with_an_empty_answer_falls_back():
    """found "no" gives an empty answer; a text card cannot show an empty description, so the turn falls back."""
    actions = ActionRegistry()
    actions.register("knowledge", StubAction({"found": "no", "answer": "", "source": "", "title": ""}))
    b = bot_with({"answer": {"text_card": {"description": "{{ results.knowledge.answer }}"}}},
                 steps=[{"action": "knowledge"}, {"respond": "answer"}])
    (msg,) = http_turn(b, actions, {"환불": [StartScenario("main")]}, "환불")
    assert msg["response"] == "fallback"


# ---------------------------------------------------------------- documents written before E-K


OLD_BUTTONS = [{"label": "열기", "action": "web_link", "web_link_url": "https://example.com"},
               {"label": "처음으로", "action": "block", "block_id": "main"},
               {"label": "전화", "action": "phone", "phone_number": "02-123-4567"},
               {"label": "열네글자를넘는아주긴버튼이름들", "action": "message", "message_text": "도와줘"}]
OLD = {
    "pic": {"simple_image": {"image_url": IMG, "alt_text": "지도"}},
    "fixed": {"basic_card": {"title": "{{ slots.code }} 안내", "description": "설명",
                             "thumbnail": {"image_url": IMG, "fixed_ratio": True, "link": {"web": "https://w"}},
                             "buttons": OLD_BUTTONS[:2]}},
    "plain": {"basic_card": {"thumbnail": {"image_url": IMG, "alt_text": "사진"}, "buttons": OLD_BUTTONS}},
    "list": {"list_card": {"header": {"title": "목록"},
                           "items": [{"title": f"항목{i}", "description": "설명", "image_url": IMG,
                                      "link": {"web": f"https://w/{i}"}} for i in range(6)],
                           "buttons": OLD_BUTTONS[:1]},
             "quick_replies": [f"q{i}" for i in range(11)]},
    "cards": {"carousel": {"items": [{"title": f"카드{i}", "buttons": OLD_BUTTONS[:1]} for i in range(11)]}},
}


def test_a_document_with_every_old_kind_says_and_warns_as_before():
    """Expected values are what origin/main (f852d25) gives for this document, copied literally."""
    b = BotDefinition.model_validate({
        "id": "old", "version": "v", "responses": {**REQUIRED, **OLD},
        "scenarios": {"main": {"slots": {"code": {"entity": "sys.text", "required": False, "default": "ABC"}},
                               "steps": [{"respond": r} for r in OLD]}}})
    report = validate(b)
    assert report.errors == []
    assert report.warnings == [
        "response 'plain': labels longer than 14 characters are cut on Kakao: ['열네글자를넘는아주긴버튼이름들']",
        "response 'plain': a card has more than 3 buttons (Kakao's limit)",
        "response 'list': 11 quick replies; Kakao shows at most 10",
        "response 'list': 6 list items; Kakao shows at most 5",
        "response 'cards': 11 carousel cards; Kakao shows at most 10",
        "scenario main: 5 responses in one block; a Kakao channel shows at most 3",
    ]
    said = {r: render_response(r, b.responses[r], {"slots": {"code": "ABC"}}, random.Random(0)).text for r in OLD}
    assert said == {
        "pic": "지도",
        "fixed": "ABC 안내\n설명",
        "plain": "사진",
        "list": "목록\n- 항목0\n- 항목1\n- 항목2\n- 항목3\n- 항목4\n- 항목5",
        "cards": "카드0\n\n카드1\n\n카드2\n\n카드3\n\n카드4\n\n카드5\n\n카드6\n\n카드7\n\n카드8\n\n카드9\n\n카드10",
    }
