"""Request models for the web API (the research request reuses HiringRequest)."""

from pydantic import BaseModel, Field, field_validator

MAX_ANSWER_LENGTH = 2000
MAX_ANSWER_COUNT = 10


class ResumeRequest(BaseModel):
    """Clarification answers submitted to resume an interrupted workflow."""

    answers: dict[str, str] | str = Field(
        ...,
        description="Either {question: answer} pairs or a single free-text answer.",
    )

    @field_validator("answers")
    @classmethod
    def validate_answers(cls, value: dict[str, str] | str) -> dict[str, str] | str:
        if isinstance(value, str):
            if len(value) > MAX_ANSWER_LENGTH:
                raise ValueError(f"Answer must not exceed {MAX_ANSWER_LENGTH} characters.")
            return value.strip()
        if len(value) > MAX_ANSWER_COUNT:
            raise ValueError(f"At most {MAX_ANSWER_COUNT} answers are accepted.")
        cleaned: dict[str, str] = {}
        for question, answer in value.items():
            if len(question) > MAX_ANSWER_LENGTH or len(answer) > MAX_ANSWER_LENGTH:
                raise ValueError(f"Each answer must not exceed {MAX_ANSWER_LENGTH} characters.")
            cleaned[question.strip()] = answer.strip()
        return cleaned
