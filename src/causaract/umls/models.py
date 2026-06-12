from pydantic import BaseModel


class UmlsMatch(BaseModel):
    cui: str
    preferred_term: str
    matched_term: str
