from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator
from typing import Any


def _validated_stamp(value):
    if value is None:
        return None
    try:
        datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError('effective_at 必须是 ISO 时间') from error
    return value


class CorrectionCreate(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    run_id: int = Field(gt=0)
    piece_id: str = Field(min_length=1, max_length=80)
    dress_run_id: str = Field(min_length=1, max_length=80)
    effective_at: str | None = Field(default=None, max_length=32)

    @field_validator('effective_at')
    @classmethod
    def _check_stamp(cls, value):
        return _validated_stamp(value)


class CloseCreate(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    settings: dict[str, Any] = Field(default_factory=dict, max_length=20)
    effective_at: str | None = Field(default=None, max_length=32)
    request_key: str = Field(min_length=4, max_length=160)

    @field_validator('effective_at')
    @classmethod
    def _check_stamp(cls, value):
        return _validated_stamp(value)
