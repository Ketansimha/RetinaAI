
from pydantic import (
    BaseModel,
    EmailStr,
    Field,
    field_validator
)

from webapp.core.config import (
    MIN_PASSWORD_LENGTH,
    MAX_PASSWORD_LENGTH
)


class RegisterRequest(BaseModel):

    full_name: str = Field(
        min_length=2,
        max_length=100
    )

    email: EmailStr

    password: str = Field(
        min_length=MIN_PASSWORD_LENGTH,
        max_length=MAX_PASSWORD_LENGTH
    )

    @field_validator("full_name")
    @classmethod
    def validate_name(cls, value):

        value = value.strip()

        if len(value) < 2:
            raise ValueError("Enter a valid name.")

        return value


class LoginRequest(BaseModel):

    email: EmailStr

    password: str = Field(
        min_length=1,
        max_length=MAX_PASSWORD_LENGTH
    )


class UserResponse(BaseModel):

    id: int

    full_name: str

    email: EmailStr


class MessageResponse(BaseModel):

    message: str
