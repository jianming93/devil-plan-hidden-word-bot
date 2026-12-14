from pydantic import BaseModel, Field


class Session(BaseModel):
    chat_id: int = Field(..., description="The chat group ID")
