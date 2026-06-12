from pydantic import BaseModel


class SnomedMatch(BaseModel):
    concept_id: str
    preferred_term: str
    matched_term: str
