"""Bot definition: the data a builder edits (docs/engine-core-plan.md §3.1).

Keys of `intents`, `entities`, `scenarios` and `responses` are stable IDs;
`label` is the editable display name. Events and session state refer to IDs
only, so renaming a label never breaks a running conversation.
"""

from __future__ import annotations

import re
import urllib.parse
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_core import ErrorDetails, InitErrorDetails

ID = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*$", max_length=64)]
# {{ path }} or {{ path|은 }} (a Korean particle chosen by the value's final consonant, see bot/josa.py)
PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)*)\s*(?:\|\s*([가-힣]+)\s*)?\}\}")
SYSTEM_ENTITIES = frozenset({
    "sys.number", "sys.date", "sys.time", "sys.text", "sys.url",
    "sys.number.ordinal", "sys.number.age", "sys.number.percent", "sys.date.period", "sys.time.period",
    "sys.unit.currency", "sys.unit.length", "sys.unit.weight", "sys.unit.volume", "sys.unit.temperature",
    "sys.unit.speed",
})
# A link or image address: http(s), or a template that renders one (checked again after rendering).
URL = re.compile(r"https?://\S+")
MAX_QUICK_REPLY = 40  # characters; longer is an error (Kakao's 14 is only a warning, bot/loader.py)
# Responses the engine itself needs; every bot must define them.
REQUIRED_RESPONSES = frozenset({"fallback", "cancelled", "restarted", "error", "clarify", "input_invalid"})


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# Builder's 5-step similarity dial (engine-core-plan.md "빌더 단계 E-B4"): a target out-of-scope
# rejection rate, not a fixed number. Deploy training searches intent_threshold/similarity_threshold
# for the pair that best meets it (chatcore.nlu.train._search_thresholds).
SimilarityLevel = Literal["low", "normal", "somewhat_high", "high", "very_high"]


class Settings(Model):
    intent_threshold: float = Field(0.30, ge=0, le=1)
    similarity_threshold: float = Field(0.39, ge=0, le=1)
    ambiguity_margin: float = Field(0.10, ge=0, le=1)
    # confidence needed to leave a pending question for another intent
    switch_threshold: float = Field(0.80, ge=0, le=1)
    rerun_window: int = Field(3, ge=0, le=20)  # user turns after a scenario ends during which "부산은?" re-runs it
    max_attempts: int = Field(3, ge=1, le=10)  # failed re-asks of one slot before giving up
    max_steps_per_turn: int = Field(20, ge=1, le=200)
    max_stack_depth: int = Field(5, ge=1, le=20)
    # None: intent_threshold/similarity_threshold above are used as given (today's behaviour).
    # Set: deploy training ignores them and searches for thresholds meeting this level's target
    # out-of-scope rejection rate (needs the bot to have out_of_scope examples).
    similarity_level: SimilarityLevel | None = None
    keyword_match: bool = False  # core-morpheme exact match in addition to literal text (nlu/keyword.py)


class Intent(Model):
    label: str = ""
    examples: list[str] = Field(min_length=1)
    # left out of classifier training and cross-validation (still needs >= 2 non-exact_only
    # intents to train); its examples still match exactly, by text and by keyword match
    exact_only: bool = False


class DictionaryEntity(Model):
    kind: Literal["dictionary"]
    label: str = ""
    values: dict[str, list[str]] = Field(min_length=1)  # canonical value -> synonyms

    def canonical(self, value: str) -> str | None:
        """The canonical value for a canonical value or any of its synonyms."""
        if value in self.values:
            return value
        for canon, synonyms in self.values.items():
            if value in synonyms:
                return canon
        return None


class RegexEntity(Model):
    kind: Literal["regex"]
    label: str = ""
    pattern: str

    @field_validator("pattern")
    @classmethod
    def _compiles(cls, v: str) -> str:
        try:
            re.compile(v)
        except re.error as exc:
            raise ValueError(f"invalid regex: {exc}") from exc
        return v


Entity = Annotated[DictionaryEntity | RegexEntity, Field(discriminator="kind")]


SlotDefault = str | int | float


class Validation(Model):
    """Check a value with an action before accepting it (Kakao: parameter validation)."""

    action: str  # called with {"value": <the value as text>, "slot": <slot name>}; must return {"valid": bool}
    fail: str  # response ID said when the value is rejected; the slot is then asked again


class Slot(Model):
    entity: str  # an entity ID or one of SYSTEM_ENTITIES
    ask: str | None = None  # response ID used to ask for the value (required slots only)
    required: bool = True  # optional slots take a value from the user's words but are never asked for
    default: SlotDefault | None = None  # optional slots: the value when the user gave none
    validation: Validation | None = None

    @field_validator("default", mode="before")
    @classmethod
    def _no_bool(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("a default must be text or a number, not true/false")
        return v

    @model_validator(mode="after")
    def _ask_or_optional(self) -> Slot:
        if self.required and self.ask is None:
            raise ValueError("a required slot needs 'ask' (the response that asks for it)")
        if self.required and self.default is not None:
            raise ValueError("a required slot cannot have a default (it would never be asked); set required: false")
        return self


# ---------------------------------------------------------------- responses
# Rich bodies follow Kakao's skill response format field for field, in snake_case
# (simpleImage -> simple_image, basicCard.thumbnail.imageUrl -> basic_card.thumbnail.image_url,
# blockId -> block_id), so a Kakao channel adapter is a key rename. A "block" is a scenario ID.


def _text(v: str | None, what: str) -> str | None:
    if v is not None and not v.strip():
        raise ValueError(f"{what} must not be empty")
    return v


def _url(v: str | None, what: str) -> str | None:
    if v is not None and not (v.strip().startswith("{{") or URL.fullmatch(PLACEHOLDER.sub("x", v.strip()))):
        raise ValueError(f"{what} must start with http:// or https:// (or be a {{{{ template }}}})")
    return v


def _nonblank(v: str) -> str:
    if not v.strip():
        raise ValueError("must not be empty")
    return v


def _address(v: str, info: ValidationInfo) -> str:
    return _url(v, info.field_name or "an address") or v


Text = Annotated[str, AfterValidator(_nonblank)]  # a required string that is not empty or blank
Url = Annotated[str, AfterValidator(_address)]  # http(s) or a {{ template }}
Size = Annotated[int, Field(gt=0, strict=True)]  # image width/height in pixels
Amount = Annotated[int, Field(ge=0, strict=True)]  # a price in won
ButtonLayout = Literal["vertical", "horizontal"]  # unset: horizontal when the thumbnail has fixed_ratio


class Link(Model):
    """Where a thumbnail or list item leads; a client picks web, then mobile or pc for its device."""

    web: str | None = None
    pc: str | None = None
    mobile: str | None = None

    @field_validator("web", "pc", "mobile")
    @classmethod
    def _address(cls, v: str | None, info: ValidationInfo) -> str | None:
        return _url(v, f"link.{info.field_name}")

    @model_validator(mode="after")
    def _any(self) -> Link:
        if self.web is None and self.pc is None and self.mobile is None:
            raise ValueError("a link needs 'web', 'pc' or 'mobile'")
        return self


class Thumbnail(Model):
    image_url: str
    alt_text: str | None = None
    link: Link | None = None
    fixed_ratio: bool = False
    width: Size | None = None  # item_card: a 2:1 width/height shows the thumbnail 2:1, otherwise 1:1
    height: Size | None = None

    @field_validator("image_url")
    @classmethod
    def _image(cls, v: str) -> str:
        return _url(v, "image_url") or v


class Button(Model):
    """Kakao card button: webLink / message / block / phone."""

    label: str = Field(min_length=1, max_length=MAX_QUICK_REPLY)
    action: Literal["web_link", "message", "block", "phone"]
    web_link_url: str | None = None
    message_text: str | None = None  # message and block: what the user is shown to say (default: label)
    block_id: str | None = None  # scenario ID
    phone_number: str | None = None

    @model_validator(mode="after")
    def _fields_for_action(self) -> Button:
        _check_action(self.action, {"web_link": self.web_link_url, "block": self.block_id,
                                    "phone": self.phone_number}, "button")
        _url(self.web_link_url, "web_link_url")
        if self.phone_number is not None and not re.fullmatch(r"\+?[0-9][0-9 -]{1,30}", self.phone_number):
            raise ValueError("phone_number must be digits (with optional +, spaces and hyphens)")
        _text(self.message_text, "message_text")
        if self.action not in ("message", "block") and self.message_text is not None:
            raise ValueError(f"a {self.action} button takes no message_text")
        return self


class QuickReply(Model):
    """Kakao quick reply (바로연결): sends a message, or starts a block without understanding."""

    label: str = Field(min_length=1, max_length=MAX_QUICK_REPLY)
    action: Literal["message", "block"] = "message"
    message_text: str | None = None  # default: label
    block_id: str | None = None  # scenario ID, for action "block"

    @model_validator(mode="after")
    def _fields_for_action(self) -> QuickReply:
        if not self.label.strip():
            raise ValueError("a quick reply label must not be empty")
        _check_action(self.action, {"block": self.block_id}, "quick reply")
        _text(self.message_text, "message_text")
        return self


def _check_action(action: str, targets: dict[str, str | None], what: str) -> None:
    """The field an action needs is set, and no other action's field is."""
    for name, value in targets.items():
        if name == action and value is None:
            raise ValueError(f"a {what} with action {action!r} needs its target field")
        if name != action and value is not None:
            raise ValueError(f"a {what} with action {action!r} cannot set the {name!r} target")


class SimpleImage(Model):
    image_url: str
    alt_text: str = Field(min_length=1)  # what text-only channels show

    @field_validator("image_url")
    @classmethod
    def _image(cls, v: str) -> str:
        return _url(v, "image_url") or v


class BasicCard(Model):
    title: str | None = None
    description: str | None = None
    thumbnail: Thumbnail | None = None
    buttons: list[Button] = Field(default_factory=list)
    button_layout: ButtonLayout | None = None

    @model_validator(mode="after")
    def _has_content(self) -> BasicCard:
        _text(self.title, "title")
        _text(self.description, "description")
        if self.title is None and self.description is None and self.thumbnail is None:
            raise ValueError("a card needs a title, a description or a thumbnail")
        return self


class ListItem(Model):
    """Pressing an item opens its link, says message_text (action "message") or starts block_id (action
    "block", saying the item's title); at most one of these."""

    title: str = Field(min_length=1)
    description: str | None = None
    image_url: str | None = None
    link: Link | None = None
    action: Literal["message", "block"] | None = None
    message_text: Text | None = None
    block_id: str | None = None  # scenario ID

    @field_validator("image_url")
    @classmethod
    def _image(cls, v: str | None) -> str | None:
        return _url(v, "image_url")

    @model_validator(mode="after")
    def _one_way_to_press(self) -> ListItem:
        if self.action is None:
            if self.message_text is not None or self.block_id is not None:
                raise ValueError("a list item without an action takes no message_text or block_id")
            return self
        if self.link is not None:
            raise ValueError("a list item has a link or an action, not both")
        _check_action(self.action, {"message": self.message_text, "block": self.block_id}, "list item")
        return self


class ListHeader(Model):
    title: str = Field(min_length=1)


class ListCard(Model):
    header: ListHeader
    items: list[ListItem] = Field(min_length=1)
    buttons: list[Button] = Field(default_factory=list)
    button_layout: ButtonLayout | None = None


class TextCard(Model):
    title: Text | None = None
    description: Text | None = None
    buttons: list[Button] = Field(default_factory=list)
    button_layout: ButtonLayout | None = None

    @model_validator(mode="after")
    def _has_text(self) -> TextCard:
        if self.title is None and self.description is None:
            raise ValueError("a text card needs a title or a description")
        return self


class Profile(Model):
    nickname: Text
    image_url: Url | None = None


class CommerceCard(Model):
    """Final price: discounted_price, else price - discount, else price."""

    title: Text | None = None
    description: Text | None = None
    price: Amount
    currency: Literal["won"] | None = None  # Kakao supports won only
    discount: Amount | None = None
    discount_rate: Annotated[int, Field(ge=0, le=100, strict=True)] | None = None  # percent
    discounted_price: Amount | None = None
    thumbnails: list[Thumbnail]  # exactly one
    profile: Profile | None = None
    buttons: list[Button] = Field(default_factory=list)
    button_layout: ButtonLayout | None = None

    @model_validator(mode="after")
    def _rules(self) -> CommerceCard:
        if len(self.thumbnails) != 1:
            raise ValueError(f"a commerce card needs exactly one thumbnail, got {len(self.thumbnails)}")
        if self.discount_rate is not None and self.discounted_price is None:
            raise ValueError("a commerce card with discount_rate needs discounted_price")
        if self.discount is not None and self.discount > self.price:
            raise ValueError(f"a commerce card's discount ({self.discount}) cannot be more than its price "
                             f"({self.price})")
        return self


class ItemHead(Model):
    title: Text


class ItemProfile(Model):
    title: Text
    image_url: Url | None = None
    width: Size | None = None
    height: Size | None = None


class ImageTitle(Model):
    title: Text
    description: Text | None = None
    image_url: Url | None = None


class ItemRow(Model):
    """One line of an item card: title (the label column) and description (the value)."""

    title: Text
    description: Text


class ItemCard(Model):
    thumbnail: Thumbnail | None = None
    head: ItemHead | None = None
    profile: ItemProfile | None = None
    image_title: ImageTitle | None = None
    item_list: list[ItemRow] = Field(min_length=1)
    item_list_alignment: Literal["left", "right"] | None = None
    item_list_summary: ItemRow | None = None
    title: Text | None = None
    description: Text | None = None
    buttons: list[Button] = Field(default_factory=list)
    button_layout: ButtonLayout | None = None

    @model_validator(mode="after")
    def _rules(self) -> ItemCard:
        if self.description is not None and self.title is None:
            raise ValueError("an item card with a description needs a title")
        if self.head is not None and self.profile is not None:
            raise ValueError("an item card has a head or a profile, not both")
        return self


Card = BasicCard | TextCard | CommerceCard | ListCard | ItemCard
CAROUSEL_CARDS: dict[str, type[Card]] = {
    "basic_card": BasicCard, "text_card": TextCard, "commerce_card": CommerceCard,
    "list_card": ListCard, "item_card": ItemCard,
}
# item_card carousel: each of these is set on every card or on none
ITEM_CAROUSEL_PARTS = ("thumbnail", "head", "profile", "image_title")


def _error(loc: tuple[str | int, ...], message: str, value: Any) -> InitErrorDetails:
    """A rule's error at `loc`, worded like a validator's ValueError."""
    return InitErrorDetails(type="value_error", loc=loc, input=value, ctx={"error": ValueError(message)})


def _moved(error: ErrorDetails, prefix: tuple[str | int, ...]) -> InitErrorDetails:
    """A nested model's validation error, placed under `prefix`."""
    moved = InitErrorDetails(type=error["type"], loc=(*prefix, *error["loc"]), input=error["input"])
    if "ctx" in error:
        moved["ctx"] = error["ctx"]
    return moved


class HeaderThumbnail(Model):
    image_url: Url


class CarouselHeader(Model):
    title: Text
    description: Text
    thumbnail: HeaderThumbnail


class Carousel(Model):
    """Cards of one kind side by side; a header (not for text_card or list_card) comes first."""

    type: Literal["basic_card", "text_card", "commerce_card", "list_card", "item_card"] = "basic_card"
    items: list[Card] = Field(min_length=1)
    header: CarouselHeader | None = None

    @model_validator(mode="before")
    @classmethod
    def _items_of_type(cls, data: Any) -> Any:
        """Read every item as the carousel type's card, so a field of another kind is an error."""
        if not isinstance(data, dict) or not isinstance(data.get("items"), list):
            return data
        kind = data.get("type", "basic_card")
        model = CAROUSEL_CARDS.get(kind) if isinstance(kind, str) else None
        if model is None:
            return data  # the type's own error is reported
        items: list[Any] = []
        errors: list[InitErrorDetails] = []  # every item's errors, reported together
        for i, item in enumerate(data["items"]):
            if isinstance(item, BaseModel):
                if isinstance(item, model):
                    items.append(item)
                else:
                    errors.append(_error(("items", i), f"a {kind} carousel cannot hold a {type(item).__name__}", item))
                continue
            try:
                items.append(model.model_validate(item))
            except ValidationError as exc:  # keep each error's place inside the item
                errors += [_moved(e, ("items", i)) for e in exc.errors()]
        header = data.get("header")
        if header is not None and kind in ("text_card", "list_card"):
            errors.append(_error(("header",), f"a {kind} carousel cannot have a header", header))
        elif errors and header is not None and not isinstance(header, BaseModel):
            try:  # raising here skips the header's own check: report it with the rest
                CarouselHeader.model_validate(header)
            except ValidationError as exc:
                errors += [_moved(e, ("header",)) for e in exc.errors()]
        if errors:
            raise ValidationError.from_exception_data(cls.__name__, errors)
        return {**data, "items": items}

    @model_validator(mode="after")
    def _rules(self) -> Carousel:
        if self.type == "item_card":
            for part in ITEM_CAROUSEL_PARTS:
                if len({getattr(card, part) is None for card in self.items}) > 1:
                    raise ValueError(f"in an item_card carousel, every card or none has {part!r}")
        return self


RichBody = SimpleImage | BasicCard | ListCard | Carousel | TextCard | CommerceCard | ItemCard
RICH_KINDS = ("simple_image", "basic_card", "list_card", "carousel", "text_card", "commerce_card", "item_card")


class Response(Model):
    """One speech bubble: text (or random variants) or one rich body, plus quick replies."""

    text: str | None = None
    variants: list[str] | None = None  # one is picked at random
    simple_image: SimpleImage | None = None
    basic_card: BasicCard | None = None
    list_card: ListCard | None = None
    carousel: Carousel | None = None
    text_card: TextCard | None = None
    commerce_card: CommerceCard | None = None
    item_card: ItemCard | None = None
    quick_replies: list[str | QuickReply] = Field(default_factory=list)  # a plain string sends itself

    @model_validator(mode="after")
    def _exactly_one_body(self) -> Response:
        given = [k for k in ("text", "variants", *RICH_KINDS) if getattr(self, k) is not None]
        if len(given) != 1:
            raise ValueError("a response needs exactly one of 'text', 'variants', "
                             f"{', '.join(repr(k) for k in RICH_KINDS)}; got {given or 'none'}")
        if self.variants is not None and (not self.variants or any(not v.strip() for v in self.variants)):
            raise ValueError("'variants' must be non-empty strings")
        if self.text is not None and not self.text.strip():
            raise ValueError("'text' must not be empty")
        if any(isinstance(q, str) and (not q.strip() or len(q) > MAX_QUICK_REPLY) for q in self.quick_replies):
            raise ValueError(f"quick replies must be 1-{MAX_QUICK_REPLY} characters")
        return self

    @property
    def kind(self) -> str:
        return next((k for k in RICH_KINDS if getattr(self, k) is not None), "text")

    @property
    def rich(self) -> RichBody | None:
        return (self.simple_image or self.basic_card or self.list_card or self.carousel or self.text_card
                or self.commerce_card or self.item_card)

    def bodies(self) -> list[str]:
        """The text bodies (one is said); empty for a rich response."""
        return [self.text] if self.text is not None else list(self.variants or [])

    def replies(self) -> list[QuickReply]:
        return [QuickReply(label=q) if isinstance(q, str) else q for q in self.quick_replies]

    def cards(self) -> list[Card]:
        """Every card: the body card, or each card of a carousel."""
        if self.carousel is not None:
            return list(self.carousel.items)
        cards = (self.basic_card, self.text_card, self.commerce_card, self.list_card, self.item_card)
        return [c for c in cards if c is not None]

    def buttons(self) -> list[Button]:
        return [b for c in self.cards() for b in c.buttons]

    def block_targets(self) -> set[str]:
        """Scenario IDs this response offers to start directly (quick replies, buttons and list items)."""
        items = [i for c in self.cards() if isinstance(c, ListCard) for i in c.items]
        targets = ([q.block_id for q in self.replies()] + [b.block_id for b in self.buttons()]
                   + [i.block_id for i in items])
        return {t for t in targets if t is not None}

    def texts(self, replies: bool = True) -> list[str]:
        """Every string that may hold a {{ template }}: bodies, rich fields and (unless
        replies=False) quick replies."""
        out = list(self.bodies())
        if self.rich is not None:
            out += _strings(self.rich.model_dump(exclude_none=True))
        for q in self.replies() if replies else []:
            out += [q.label] + ([q.message_text] if q.message_text else [])
        return out


# keys whose values are choices, not text (never a {{ template }})
NOT_TEXT = frozenset({"action", "type", "button_layout", "item_list_alignment", "currency"})


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for k, v in value.items() if k not in NOT_TEXT for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


class CollectStep(Model):
    collect: str


class ActionStep(Model):
    action: str
    args: dict[str, str] = Field(default_factory=dict)  # values may contain {{ templates }}


class RespondStep(Model):
    respond: str


class CallStep(Model):
    call: str  # scenario ID


class Branch(Model):
    on: str  # template path, e.g. "results.get_weather.ok"
    cases: dict[str, str] = Field(min_length=1)  # rendered value -> scenario ID
    default: str | None = None  # scenario ID; None = continue without calling


class BranchStep(Model):
    branch: Branch


Step = CollectStep | ActionStep | RespondStep | CallStep | BranchStep
STEP_KEYS: dict[str, type[Model]] = {
    "collect": CollectStep, "action": ActionStep, "respond": RespondStep, "call": CallStep, "branch": BranchStep,
}


class Trigger(Model):
    intent: str


class Scenario(Model):
    label: str = ""
    group: str | None = Field(None, min_length=1, max_length=50)  # the builder's folder for this block
    trigger: Trigger | None = None  # None: only reachable through call/branch
    exclusive: bool = False  # starting it ends every running scenario first (e.g. a goodbye)
    slots: dict[str, Slot] = Field(default_factory=dict)
    steps: list[Step] = Field(min_length=1)
    on_error: str | None = None  # response ID when an action fails; default "error"

    @field_validator("steps", mode="before")
    @classmethod
    def _parse_steps(cls, raw: Any) -> Any:
        if not isinstance(raw, list):
            return raw
        parsed: list[Any] = []
        for i, item in enumerate(raw):
            if isinstance(item, BaseModel):
                parsed.append(item)
                continue
            kinds = [k for k in STEP_KEYS if isinstance(item, dict) and k in item]
            if len(kinds) != 1:
                raise ValueError(f"step {i} must have exactly one of {sorted(STEP_KEYS)}: {item!r}")
            parsed.append(STEP_KEYS[kinds[0]].model_validate(item))
        return parsed


class Escape(Model):
    """Kakao's 탈출 block: these exact phrases end every running scenario."""

    phrases: list[str] = Field(min_length=1)  # compared like other exact phrases (spacing and edge punctuation ignored)
    scenario: str | None = None  # run afterwards; None: say the "cancelled" response

    @field_validator("phrases")
    @classmethod
    def _non_empty(cls, v: list[str]) -> list[str]:
        if any(not p.strip() for p in v):
            raise ValueError("escape phrases must not be empty")
        return v


class SessionTimeout(Model):
    """A session idle longer than this starts over at its next message (Kakao: 최대 대기 시간)."""

    minutes: int = Field(ge=1, le=1440)
    notice: str | None = None  # response ID said when a conversation in progress is dropped; default "restarted"


class System(Model):
    """System blocks (all optional; a document without them behaves as before)."""

    welcome: str | None = None  # scenario run when a session is opened (POST .../sessions/{id}/open)
    escape: Escape | None = None
    timeout: SessionTimeout | None = None


# {{ secret.NAME }}: a value from the bot's secret store (chatcore/skills.py), usable in skill headers only
SECRET_REF = re.compile(r"\{\{\s*secret\.([A-Za-z_][A-Za-z0-9_]{0,63})\s*\}\}")
SECRET_NAME = r"^[A-Za-z_][A-Za-z0-9_]{0,63}$"
HEADER_NAME = re.compile(r"^[A-Za-z0-9!#$%&'*+.^_`|~-]{1,64}$")  # an HTTP token (RFC 9110)
SKILL_URL = re.compile(r"^https?://[^\s/?#]+[^\s]*$")


class Skill(Model):
    """An HTTP skill (builder plan E10): an action the bot's scenarios call by its id."""

    label: str = ""
    url: str = Field(max_length=2000)
    test_url: str | None = Field(None, max_length=2000)  # the builder's test run calls this one when set
    headers: dict[str, str] = Field(default_factory=dict)  # values may hold {{ secret.NAME }}
    timeout_ms: int = Field(3000, ge=100, le=10_000)

    @field_validator("url", "test_url")
    @classmethod
    def _http_url(cls, v: str | None) -> str | None:
        if v is None:
            return v
        if not SKILL_URL.match(v):
            raise ValueError("a skill URL must start with http:// or https:// and have a host")
        if not v.isascii():
            raise ValueError("a skill URL must be ASCII (percent-encode other characters)")
        try:
            parts = urllib.parse.urlsplit(v)
            parts.port  # noqa: B018 - raises for a bad port
        except ValueError as exc:
            raise ValueError(f"a skill URL needs a valid host and port: {exc}") from exc
        if not parts.hostname:
            raise ValueError("a skill URL needs a host")
        return v

    @field_validator("headers")
    @classmethod
    def _headers(cls, v: dict[str, str]) -> dict[str, str]:
        for name, value in v.items():
            if not HEADER_NAME.match(name):
                raise ValueError(f"{name!r} is not a header name")
            if any(c in value for c in "\r\n\0"):
                raise ValueError(f"header {name!r} has a line break")
            if "{{" in SECRET_REF.sub("", value):
                raise ValueError(f"header {name!r}: only {{{{ secret.NAME }}}} may be used in headers")
            if not value.isascii():
                raise ValueError(f"header {name!r}: header values must be ASCII")
        return v


class BotDocument(Model):
    """What a builder edits and stores: a bot without its computed version."""

    id: ID
    label: str = ""
    settings: Settings = Settings()
    system: System = System()
    intents: dict[ID, Intent] = Field(default_factory=dict)
    entities: dict[ID, Entity] = Field(default_factory=dict)
    scenarios: dict[ID, Scenario] = Field(min_length=1)
    responses: dict[ID, Response] = Field(min_length=1)
    skills: dict[ID, Skill] = Field(default_factory=dict)


class BotDefinition(BotDocument):
    version: str  # content hash of the document (bot/loader.py document_version)

    def block_targets(self) -> set[str]:
        """Scenarios a client may start directly, because a response offers them as a block button."""
        return {t for r in self.responses.values() for t in r.block_targets()}
