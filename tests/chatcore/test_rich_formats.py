"""Builder stage E-K: Kakao's response formats (text, commerce and item cards, carousels of five card
kinds with a header, button layout, list item actions, Link pc/mobile). Contract:
chatbot-widget docs/rich-formats-plan.md §1."""

import pytest
from pydantic import ValidationError

from chatcore.bot.schema import (
    Carousel,
    CommerceCard,
    ItemCard,
    Link,
    ListItem,
    Response,
    TextCard,
    Thumbnail,
)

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


@pytest.mark.parametrize("fields, message", [({}, "needs 'web', 'pc' or 'mobile'"),
                                             ({"pc": "ftp://p"}, "http"), ({"mobile": ""}, "http")])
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
