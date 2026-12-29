"""A0 只选证据，A1 提议带引用的逐项草稿。正式话术及来源只能由后端发布。"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Ask(Contract):
    question: str = Field(min_length=1, max_length=1000, strict=True)


type Variant = Literal["A0", "A1", "A2", "A3", "A4"]
type Ref = Annotated[str, Field(pattern=r"^E[1-9]\d{0,3}$")]
type Kind = Literal["direct", "steps", "combine", "unknown", "conflict", "account", "clarify"]
type Gap = Literal[
    "none",
    "condition",
    "rule",
    "value",
    "limit",
    "exception",
    "operation",
    "device",
    "role",
    "symptom",
]


class Choice(Contract):
    target: int = Field(ge=1, strict=True)
    kind: Kind
    refs: list[Ref] = Field(max_length=32)
    gap: Gap

    @model_validator(mode="after")
    def enforce_shape(self):
        positive = self.kind in {"direct", "combine", "steps"}
        if positive != bool(self.refs) or (positive and self.gap != "none"):
            raise ValueError("结论与证据不一致")
        if self.kind in {"account", "conflict"} and self.gap != "none":
            raise ValueError("不适用的缺失项")
        return self


class Plan(Contract):
    choices: list[Choice] = Field(min_length=1, max_length=32)


class DraftClaim(Contract):
    text: str = Field(min_length=1, max_length=600, repr=False)
    refs: list[Ref] = Field(min_length=1, max_length=8)


class Draft(Contract):
    target: int = Field(ge=1, strict=True)
    kind: Kind
    claims: list[DraftClaim] = Field(max_length=16)
    gap: Gap
    topic: str | None = Field(default=None, repr=False)
    guide_refs: list[Ref] = Field(default_factory=list, max_length=2)

    def selection(self) -> Choice:
        return Choice(
            target=self.target,
            kind=self.kind,
            gap=self.gap,
            refs=list(dict.fromkeys(ref for claim in self.claims for ref in claim.refs)),
        )

    @model_validator(mode="after")
    def enforce_shape(self):
        self.selection()
        if self.guide_refs and self.kind != "account":
            raise ValueError("只有个案可以另附自查入口")
        return self


class DraftPlan(Contract):
    choices: list[Draft] = Field(min_length=1, max_length=32)


class Lookup(Contract):
    """仅供首轮提出线索，不具备发布权限。"""

    anchors: list[Ref] = Field(default_factory=list, max_length=3)
    terms: list[Annotated[str, Field(min_length=1, max_length=20)]] = Field(
        default_factory=list, max_length=6, repr=False
    )


class SearchDraft(Draft):
    lookup: Lookup | None = None


class SearchPlan(Contract):
    choices: list[SearchDraft] = Field(min_length=1, max_length=32)


class Capacity(Contract):
    """模型只提议原文位置。上限、操作数和结果由后端独立读取与计算。"""

    ref: Ref
    rule: str = Field(min_length=1, max_length=150, repr=False)
    current: str = Field(min_length=1, max_length=32, repr=False)
    increase: str = Field(min_length=1, max_length=32, repr=False)


class ReasonedDraft(SearchDraft):
    # 非肯定结论可以省略空数组。肯定结论仍由 Draft.enforce_shape 强制要求有引用。
    claims: list[DraftClaim] = Field(default_factory=list, max_length=16)
    subject: str | None = Field(default=None, min_length=1, max_length=80, repr=False)
    depends_on: list[Annotated[int, Field(ge=1, le=32, strict=True)]] = Field(
        default_factory=list, max_length=8
    )
    conditions: list[Annotated[str, Field(min_length=1, max_length=120)]] = Field(
        default_factory=list, max_length=6, repr=False
    )
    calculation: Capacity | None = Field(default=None, repr=False)

    @field_validator("target", mode="before")
    @classmethod
    def match_json_key(cls, value):
        # 输入 targets 的 JSON 对象键必为字符串。只兼容原样返回的规范正整数键。
        if isinstance(value, str) and value in {str(i) for i in range(1, 33)}:
            return int(value)
        return value


class ReasonedPlan(Contract):
    choices: list[ReasonedDraft] = Field(min_length=1, max_length=32)


class Claim(Contract):
    text: str
    refs: list[Ref] = Field(min_length=1)
    mode: Literal["draft", "original", "policy", "guide"]
    shared_targets: list[int] = Field(default_factory=list)


class Source(Contract):
    id: str
    doc_id: str
    doc_version: str
    section_id: str
    heading_path: list[str]
    line: int
    original: str


class Part(Contract):
    # 仅供同一次请求内撤回子问后重新组装复制文本，保持 API 响应不变。
    _copy_prefix: str = PrivateAttr(default="")
    target: int
    status: Literal["answered", "unknown", "clarify"]
    reason_code: str
    text: str
    refs: list[str] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)


type EditIssue = Literal[
    "multi_reference",
    "multiline",
    "label_changed",
    "sentence_mismatch",
    "sentence_order",
    "missing_protected_sentence",
    "qualification",
    "number_changed",
    "quantity_scope",
    "invalid_calculation",
    "condition_mismatch",
    "unsupported_wording",
]


class FallbackDetail(Contract):
    target: int
    ref: Ref
    reason: EditIssue
    protected: bool


class Diagnostics(Contract):
    variant: Variant = "A0"
    fallback_count: int = 0
    fallbacks: list[FallbackDetail] = Field(default_factory=list)
    elapsed_ms: int = 0
    retrieval_rounds: int = 0
    embedding_calls: int = 0
    generation_calls: int = 0
    embedding_tokens: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    embedding_ms: int | None = None
    generation_ms: int | None = None
    degraded: bool = False
    supplement_stop: str | None = None
    added_evidence: int = 0


class Reply(Contract):
    request_id: str
    kb_version: str | None
    status: Literal["answered", "unknown", "clarify", "partial", "error"]
    reason_code: str
    parts: list[Part] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    copy_text: str = ""
    message: str = ""
    diagnostics: Diagnostics
