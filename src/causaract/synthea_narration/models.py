from pydantic import BaseModel


class EventSpanTrace(BaseModel):
    source_item_id: str
    text_span: str


class NarratedEpisode(BaseModel):
    note_text: str
    event_spans: list[EventSpanTrace]
