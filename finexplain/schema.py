from pydantic import BaseModel, ConfigDict, Field


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    months: int = Field(ge=4, le=72)
    amount: int = Field(ge=250, le=18424)
    credits: int = Field(ge=1, le=4)
    checking: str = Field(pattern="^A1[1-4]$")
    savings: str = Field(pattern="^A6[1-5]$")
