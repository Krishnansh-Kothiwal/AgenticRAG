from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

RetrievalStrategy = Literal["DIRECT", "SINGLE_HOP", "MULTI_HOP"]
SourceType = Literal["local", "mcp_fetch", "git_committed", "repo_working_tree", "calculation"]


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Passage(Schema):
    id: str
    file: str
    heading: str = ""
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=1)
    document_hash: str
    text: str
    kind: Literal["source", "calculation"] = "source"
    derived_from: list[str] = Field(default_factory=list)
    # Optional provenance fields distinguishing external/MCP evidence from local notes.
    source_type: SourceType = "local"
    uri: str | None = None
    server_name: str | None = None
    tool_name: str | None = None
    retrieved_at: str | None = None
    untrusted: bool = True


class Hit(Schema):
    passage: Passage
    score: float
    dense_rank: int | None = None
    bm25_rank: int | None = None
    rerank_score: float | None = None


class RouteDecisionOutput(Schema):
    """Structured output schema returned by the DeepSeek retrieval-policy router."""

    strategy: RetrievalStrategy
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(default="", max_length=600)
    needs_external_evidence: bool = False


class PolicyDecision(Schema):
    """Normalized retrieval-policy decision recorded in traces and answers."""

    strategy: RetrievalStrategy
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = ""
    needs_external_evidence: bool = False
    source: Literal["prism", "deepseek", "fallback", "override"] = "deepseek"
    probabilities: dict[str, float] = Field(default_factory=dict)
    fallback_used: bool = False
    fallback_reason: str | None = None


class DirectAnswer(Schema):
    """Ungrounded general-knowledge response returned only when explicitly allowed."""

    answer: str = Field(min_length=1, max_length=6000)
    caveats: list[str] = Field(default_factory=list, max_length=6)


class Step(Schema):
    id: str
    question: str = Field(min_length=1, max_length=1500)
    depends_on: list[str] = Field(default_factory=list)
    required_facts: list[str] = Field(min_length=1, max_length=8)


class Plan(Schema):
    steps: list[Step] = Field(min_length=1, max_length=5)

    @model_validator(mode="after")
    def valid_dag(self):
        ids = [s.id for s in self.steps]
        if len(set(ids)) != len(ids) or any(not x for x in ids):
            raise ValueError("Step IDs must be unique and nonempty")
        remaining = {s.id: set(s.depends_on) for s in self.steps}
        if any(not deps.issubset(ids) or sid in deps for sid, deps in remaining.items()):
            raise ValueError("Unknown or self-referential dependency")
        done = set()
        while remaining:
            ready = {sid for sid, deps in remaining.items() if deps <= done}
            if not ready:
                raise ValueError("Cyclic dependencies")
            done |= ready
            remaining = {sid: deps for sid, deps in remaining.items() if sid not in ready}
        return self


class Citation(Schema):
    evidence_id: str
    quote: str = Field(min_length=1)
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)


class Claim(Schema):
    id: str
    text: str = Field(min_length=1, max_length=2500)
    citations: list[Citation] = Field(min_length=1, max_length=8)


class ReadRequest(Schema):
    file: str
    start_line: int = Field(default=1, ge=1)
    limit: int = Field(default=50, ge=1, le=150)


class Assessment(Schema):
    status: Literal["sufficient", "missing", "conflicting"]
    findings: list[Claim] = Field(default_factory=list, max_length=12)
    missing: list[str] = Field(default_factory=list, max_length=8)
    conflicts: list[str] = Field(default_factory=list, max_length=8)
    queries: list[str] = Field(default_factory=list, max_length=3)
    reads: list[ReadRequest] = Field(default_factory=list, max_length=3)
    exact_patterns: list[str] = Field(default_factory=list, max_length=3)


class Draft(Schema):
    claims: list[Claim] = Field(default_factory=list, max_length=20)


class Verdict(Schema):
    claim_id: str
    status: Literal["supported", "unsupported", "conflicting"]
    reason: str


class Verification(Schema):
    verdicts: list[Verdict]


class Coverage(Schema):
    complete: bool
    missing_requirements: list[str] = Field(default_factory=list)


class StepResult(Schema):
    step_id: str
    status: Literal["resolved", "missing", "conflicting", "blocked"]
    findings: list[Claim] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    rounds: int = 0


class Answer(Schema):
    question: str
    status: Literal["answered", "partial", "insufficient_evidence", "direct", "error"]
    strategy: (
        Literal[
            "direct",
            "single_hop",
            "multi_hop",
            "baseline",
            "dense",
            "bm25",
            "hybrid",
            "rerank",
            "full",
        ]
        | None
    ) = None
    direct_answer: str | None = None
    claims: list[Claim] = Field(default_factory=list)
    evidence: list[Passage] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    plan: Plan | None = None
    steps: list[StepResult] = Field(default_factory=list)
    policy_decision: dict | None = None
    mcp_calls: list[dict] = Field(default_factory=list)
    trace: list[dict] = Field(default_factory=list)
    model_info: dict = Field(default_factory=dict)
    usage: dict = Field(default_factory=dict)
    error: str | None = None
