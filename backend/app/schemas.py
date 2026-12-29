"""模型只有选择权。公开答案与模型返回结构分离，模型不能写话术或来源。"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Ask(Contract):
    question: str = Field(min_length=1, max_length=1000, strict=True)


type Kind = Literal["direct", "steps", "combine", "unknown", "conflict", "account", "clarify"]
type Gap = Literal[
    "none", "condition", "rule", "value", "exception", "operation", "device", "role", "symptom"
]


class Choice(Contract):
    target: int = Field(ge=1, strict=True)
    kind: Kind
    refs: list[Annotated[str, Field(pattern=r"^E[1-9]\d{0,3}$")]] = Field(max_length=32)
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


class Source(Contract):
    id: str
    doc_id: str
    doc_version: str
    section_id: str
    heading_path: list[str]
    line: int
    original: str


class Part(Contract):
    target: int
    status: Literal["answered", "unknown", "clarify"]
    reason_code: str
    text: str
    refs: list[str] = Field(default_factory=list)


class Diagnostics(Contract):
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
