from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class MathCheckRequest(BaseModel):
    expected: str = Field(..., examples=["(x-1)*(x+1)"])
    answer: str = Field(..., examples=["x^2 - 1"])


class MathCheckResponse(BaseModel):
    equivalent: bool
    method: Literal["symbolic", "numeric", "parse_error"]
    expected_normalized: str | None = None
    answer_normalized: str | None = None
    error: str | None = None


class AnswerIn(BaseModel):
    question_id: str
    question_type: Literal["text", "math", "choice"] = "text"
    answer: str = ""
    is_correct: bool
    time_ms: float = Field(..., ge=0)
    n_blur: int = 0
    blur_ms: float = 0
    n_paste: int = 0
    n_changes: int | None = None
    platform: str | None = None


class AttemptIn(BaseModel):
    attempt_id: str
    student_id: str
    answers: list[AnswerIn]


class AnalyzeRequest(BaseModel):
    quiz_id: str
    attempts: list[AttemptIn]
    text_similarity_threshold: float = 0.59
    collusion_eps: float = 0.45
    flag_top_share: float = 0.10


class AttemptFlag(BaseModel):
    attempt_id: str
    student_id: str
    score: float
    flagged: bool
    reasons: list[str]


class CollusionGroup(BaseModel):
    student_ids: list[str]
    shared_mistakes: list[str]


class SimilarPair(BaseModel):
    question_id: str
    student_a: str
    student_b: str
    similarity: float


class IntegrityReport(BaseModel):
    quiz_id: str
    n_attempts: int
    attempts: list[AttemptFlag]
    groups: list[CollusionGroup]
    similar_answers: list[SimilarPair]
    warnings: list[str] = []
