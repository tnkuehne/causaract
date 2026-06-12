"""Parse E3C WebAnno XMI files into typed ground-truth structures."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

_NS = {
    "xmi": "http://www.omg.org/XMI",
    "cas": "http:///uima/cas.ecore",
    "custom": "http:///webanno/custom.ecore",
}


@dataclass(frozen=True)
class E3CEvent:
    xmi_id: str
    begin: int
    end: int
    text_span: str
    polarity: str
    doc_time_rel: str
    contextual_modality: str
    tlink_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class E3CClinEntity:
    xmi_id: str
    begin: int
    end: int
    text_span: str
    entity_id: str


@dataclass(frozen=True)
class E3CTimex3:
    xmi_id: str
    begin: int
    end: int
    text_span: str
    timex3_class: str
    value: str
    timex_link_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class E3CTemporalLink:
    xmi_id: str
    role: str
    source_xmi_id: str
    target_xmi_id: str
    link_type: str  # "event_tlink" | "timex3_link"


@dataclass(frozen=True)
class E3CDocument:
    doc_name: str
    doc_time: str
    sofa_string: str
    events: list[E3CEvent]
    clinical_entities: list[E3CClinEntity]
    timex3s: list[E3CTimex3]
    temporal_links: list[E3CTemporalLink]


def parse_xmi(path: Path) -> E3CDocument:
    """Parse a single E3C XMI file into an E3CDocument."""
    tree = ET.parse(path)  # noqa: S314
    root = tree.getroot()

    sofa = _parse_sofa(root)
    doc_name, doc_time = _parse_metadata(root)
    events, event_link_owner = _parse_events(root, sofa)
    clinical_entities = _parse_clinical_entities(root, sofa)
    timex3s, timex3_link_owner = _parse_timex3s(root, sofa)
    temporal_links = _parse_temporal_links(root, event_link_owner, timex3_link_owner)

    return E3CDocument(
        doc_name=doc_name,
        doc_time=doc_time,
        sofa_string=sofa,
        events=events,
        clinical_entities=clinical_entities,
        timex3s=timex3s,
        temporal_links=temporal_links,
    )


def _parse_sofa(root: ET.Element) -> str:
    for elem in root.iter("{http:///uima/cas.ecore}Sofa"):
        s = elem.get("sofaString")
        if s is not None:
            return s
    msg = "No cas:Sofa element with sofaString found"
    raise ValueError(msg)


def _parse_metadata(root: ET.Element) -> tuple[str, str]:
    for elem in root.iter("{http:///webanno/custom.ecore}METADATA"):
        return elem.get("docName", ""), elem.get("docTime", "")
    return "", ""


def _parse_events(root: ET.Element, sofa: str) -> tuple[list[E3CEvent], dict[str, str]]:
    """Returns events and a mapping {link_xmi_id: source_event_xmi_id}."""
    events: list[E3CEvent] = []
    link_owner: dict[str, str] = {}

    for elem in root.iter("{http:///webanno/custom.ecore}EVENT"):
        xmi_id = elem.get("{http://www.omg.org/XMI}id", "")
        begin = int(elem.get("begin", "0"))
        end = int(elem.get("end", "0"))
        tlink_str = elem.get("TLINK", "")
        tlink_ids = tuple(tlink_str.split()) if tlink_str else ()

        for lid in tlink_ids:
            link_owner[lid] = xmi_id

        events.append(
            E3CEvent(
                xmi_id=xmi_id,
                begin=begin,
                end=end,
                text_span=sofa[begin:end],
                polarity=elem.get("polarity", ""),
                doc_time_rel=elem.get("docTimeRel", ""),
                contextual_modality=elem.get("contextualModality", ""),
                tlink_ids=tlink_ids,
            )
        )
    return events, link_owner


def _parse_clinical_entities(root: ET.Element, sofa: str) -> list[E3CClinEntity]:
    entities: list[E3CClinEntity] = []
    for elem in root.iter("{http:///webanno/custom.ecore}CLINENTITY"):
        xmi_id = elem.get("{http://www.omg.org/XMI}id", "")
        begin = int(elem.get("begin", "0"))
        end = int(elem.get("end", "0"))
        entity_id = elem.get("entityID", "") or elem.get("discontinuous", "")
        if entity_id == "DISCONTINUOUS":
            entity_id = ""
        entities.append(
            E3CClinEntity(
                xmi_id=xmi_id,
                begin=begin,
                end=end,
                text_span=sofa[begin:end],
                entity_id=entity_id,
            )
        )
    return entities


def _parse_timex3s(root: ET.Element, sofa: str) -> tuple[list[E3CTimex3], dict[str, str]]:
    """Returns timex3s and a mapping {link_xmi_id: source_timex3_xmi_id}."""
    timex3s: list[E3CTimex3] = []
    link_owner: dict[str, str] = {}

    for elem in root.iter("{http:///webanno/custom.ecore}TIMEX3"):
        xmi_id = elem.get("{http://www.omg.org/XMI}id", "")
        begin = int(elem.get("begin", "0"))
        end = int(elem.get("end", "0"))
        link_str = elem.get("timexLink", "")
        link_ids = tuple(link_str.split()) if link_str else ()

        for lid in link_ids:
            link_owner[lid] = xmi_id

        timex3s.append(
            E3CTimex3(
                xmi_id=xmi_id,
                begin=begin,
                end=end,
                text_span=sofa[begin:end],
                timex3_class=elem.get("timex3Class", ""),
                value=elem.get("value", ""),
                timex_link_ids=link_ids,
            )
        )
    return timex3s, link_owner


def _parse_temporal_links(
    root: ET.Element,
    event_link_owner: dict[str, str],
    timex3_link_owner: dict[str, str],
) -> list[E3CTemporalLink]:
    links: list[E3CTemporalLink] = []

    for elem in root.iter("{http:///webanno/custom.ecore}EVENTTLINKLink"):
        xmi_id = elem.get("{http://www.omg.org/XMI}id", "")
        links.append(
            E3CTemporalLink(
                xmi_id=xmi_id,
                role=elem.get("role", ""),
                source_xmi_id=event_link_owner.get(xmi_id, ""),
                target_xmi_id=elem.get("target", ""),
                link_type="event_tlink",
            )
        )

    for elem in root.iter("{http:///webanno/custom.ecore}TIMEX3TimexLinkLink"):
        xmi_id = elem.get("{http://www.omg.org/XMI}id", "")
        links.append(
            E3CTemporalLink(
                xmi_id=xmi_id,
                role=elem.get("role", ""),
                source_xmi_id=timex3_link_owner.get(xmi_id, ""),
                target_xmi_id=elem.get("target", ""),
                link_type="timex3_link",
            )
        )

    return links
