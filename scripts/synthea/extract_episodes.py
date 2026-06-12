from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

SOURCE_MODULE_URL = "http://synthetichealth.github.io/synthea/source-module"
SOURCE_STATE_URL = "http://synthetichealth.github.io/synthea/source-state"

COHORTS: dict[str, tuple[str, str]] = {
    "lung_cancer": ("Lung Cancer Module", "Suspected lung cancer"),
    "congestive_heart_failure": (
        "Congestive Heart Failure Module",
        "Chronic congestive heart failure",
    ),
}

SCORED_TYPES: frozenset[str] = frozenset(
    {
        "Condition",
        "Procedure",
        "Observation",
        "DiagnosticReport",
        "MedicationRequest",
        "MedicationAdministration",
        "ImagingStudy",
    }
)

CONTEXT_TYPES: frozenset[str] = frozenset(
    {
        "Encounter",
        "Observation",
        "DiagnosticReport",
        "DocumentReference",
        "Immunization",
        "Patient",
    }
)

FULLY_EXCLUDED_TYPES: frozenset[str] = frozenset(
    {
        "Claim",
        "ExplanationOfBenefit",
        "Medication",
        "CarePlan",
        "Provenance",
        "Organization",
        "Location",
        "Practitioner",
        "PractitionerRole",
        "CareTeam",
    }
)

DIRECT_NARRATION_TYPES: frozenset[str] = frozenset(
    {
        "Condition",
        "ImagingStudy",
        "DiagnosticReport",
        "MedicationRequest",
    }
)

COLLAPSE_PROCEDURES: frozenset[str] = frozenset(
    {
        "Combined chemotherapy and radiation therapy (procedure)",
        "Echocardiography (procedure)",
        "Hearing examination (procedure)",
    }
)

COLLAPSE_OBSERVATIONS: frozenset[str] = frozenset(
    {
        "Pain severity - 0-10 verbal numeric rating [Score] - Reported",
        "Body Weight",
        "Blood pressure panel with all children optional",
        "Symptom",
    }
)

DIRECT_CONTEXT_REPORTS: frozenset[str] = frozenset(
    {
        "History and physical note",
        "CBC panel - Blood by Automated count",
        "Comprehensive metabolic 2000 panel - Serum or Plasma",
        "Heart failure tracking panel",
        "New York Heart Association Functional Classification panel",
    }
)

WINDOW_START_DAYS = -14
WINDOW_END_DAYS = 30


@dataclass(frozen=True)
class PatientDemographics:
    gender: str
    birth_date: str


@dataclass(frozen=True)
class EpisodeRow:
    cohort: str
    patient_file: str
    patient_id: str
    anchor_time: str
    window_start: str
    window_end: str
    timestamp: str
    resource_type: str
    resource_id: str
    source_module: str
    source_state: str
    display: str
    code_system: str
    code: str
    selection_class: str
    narrative_action: str
    collapse_key: str
    details: dict[str, str]


@dataclass(frozen=True)
class NarrativeRow:
    cohort: str
    patient_file: str
    patient_id: str
    anchor_time: str
    window_start: str
    window_end: str
    narrative_kind: str
    narrative_key: str
    first_timestamp: str
    last_timestamp: str
    resource_count: int
    resource_types: str
    source_modules: str
    source_states: str
    display: str
    code_system: str
    code: str
    member_resource_ids: str
    details: dict[str, str]


@dataclass(frozen=True)
class NarrationItem:
    cohort: str
    patient_file: str
    patient_id: str
    narration_item_id: str
    item_index: int
    item_role: str
    narrative_kind: str
    temporal_mode: str
    anchor_time: str
    window_start: str
    window_end: str
    first_timestamp: str
    last_timestamp: str
    resource_count: int
    resource_types: str
    display: str
    narrative_label: str
    code_system: str
    code: str
    source_modules: str
    source_states: str
    member_selection_classes: str
    member_resource_ids: str
    details: dict[str, str]


@dataclass(frozen=True)
class EpisodeSummary:
    raw_episode_rows: int
    collapsed_narrative_rows: int
    narration_items: int
    target_items: int
    context_items: int
    collapsed_items: int
    point_items: int
    range_items: int


@dataclass(frozen=True)
class EpisodeArtifact:
    cohort: str
    patient_file: str
    patient_id: str
    anchor_time: str
    window_start: str
    window_end: str
    patient: PatientDemographics
    summary: EpisodeSummary
    episode_rows: list[EpisodeRow]
    collapsed_narrative_rows: list[NarrativeRow]
    narration_items: list[NarrationItem]


def parse_iso_datetime(raw: str) -> datetime:
    return datetime.fromisoformat(raw.replace("Z", "+00:00"))


def read_bundle(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def get_extensions(resource: dict[str, Any]) -> tuple[str, str]:
    source_module = ""
    source_state = ""
    for extension in resource.get("extension", []) or []:
        if extension.get("url") == SOURCE_MODULE_URL:
            source_module = str(extension.get("valueString", ""))
        elif extension.get("url") == SOURCE_STATE_URL:
            source_state = str(extension.get("valueString", ""))
    return source_module, source_state


def get_resource_time(resource: dict[str, Any]) -> datetime | None:
    scalar_fields = (
        "onsetDateTime",
        "effectiveDateTime",
        "performedDateTime",
        "authoredOn",
        "started",
        "issued",
        "occurrenceDateTime",
    )
    for field_name in scalar_fields:
        raw_value = resource.get(field_name)
        if isinstance(raw_value, str) and raw_value:
            return parse_iso_datetime(raw_value)

    period_fields = ("performedPeriod", "effectivePeriod", "period")
    for field_name in period_fields:
        period_value = resource.get(field_name)
        if isinstance(period_value, dict):
            start_value = period_value.get("start")
            if isinstance(start_value, str) and start_value:
                return parse_iso_datetime(start_value)
    return None


def get_primary_codeable_concept(resource: dict[str, Any]) -> dict[str, Any]:
    resource_type = str(resource.get("resourceType", ""))
    if resource_type in {"MedicationRequest", "MedicationAdministration"}:
        medication_concept = resource.get("medicationCodeableConcept")
        if isinstance(medication_concept, dict):
            return medication_concept
    code_value = resource.get("code")
    if isinstance(code_value, dict):
        return code_value
    return {}


def get_codeable_display(concept: dict[str, Any]) -> str:
    text_value = concept.get("text")
    if isinstance(text_value, str) and text_value:
        return text_value
    for coding in concept.get("coding", []) or []:
        if not isinstance(coding, dict):
            continue
        coding_display = coding.get("display")
        if isinstance(coding_display, str) and coding_display:
            return coding_display
        coding_code = coding.get("code")
        if isinstance(coding_code, str) and coding_code:
            return coding_code
    return ""


def get_display_and_code(resource: dict[str, Any]) -> tuple[str, str, str]:
    concept = get_primary_codeable_concept(resource)
    text_value = concept.get("text")
    if isinstance(text_value, str) and text_value:
        display = text_value
    else:
        display = ""

    code_system = ""
    code_value = ""
    for coding in concept.get("coding", []) or []:
        if not isinstance(coding, dict):
            continue
        code_system = str(coding.get("system", ""))
        code_value = str(coding.get("code", ""))
        coding_display = str(coding.get("display", ""))
        if not display and coding_display:
            display = coding_display
        if code_system or code_value:
            break
    return display, code_system, code_value


def get_reference_id(reference: Any) -> str:
    if not isinstance(reference, dict):
        return ""
    raw_reference = reference.get("reference")
    if not isinstance(raw_reference, str):
        return ""
    return raw_reference.removeprefix("urn:uuid:")


def get_referenced_medication_concept(
    resource: dict[str, Any], resources_by_id: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    medication_id = get_reference_id(resource.get("medicationReference"))
    if not medication_id:
        return {}
    medication_resource = resources_by_id.get(medication_id, {})
    code_value = medication_resource.get("code")
    return code_value if isinstance(code_value, dict) else {}


def get_display_and_code_with_references(
    resource: dict[str, Any], resources_by_id: dict[str, dict[str, Any]]
) -> tuple[str, str, str]:
    display, code_system, code_value = get_display_and_code(resource)
    if display or resource.get("resourceType") != "MedicationRequest":
        return display, code_system, code_value

    medication_concept = get_referenced_medication_concept(resource, resources_by_id)
    if not medication_concept:
        return display, code_system, code_value

    display = get_codeable_display(medication_concept)
    for coding in medication_concept.get("coding", []) or []:
        if not isinstance(coding, dict):
            continue
        code_system = str(coding.get("system", ""))
        code_value = str(coding.get("code", ""))
        if code_system or code_value:
            break
    return display, code_system, code_value


def get_first_codeable_display(resource: dict[str, Any], field_name: str) -> str:
    values = resource.get(field_name)
    if isinstance(values, list):
        for value in values:
            if isinstance(value, dict):
                display = get_codeable_display(value)
                if display:
                    return display
    if isinstance(values, dict):
        return get_codeable_display(values)
    return ""


def build_encounter_details(resource: dict[str, Any], prefix: str = "") -> dict[str, str]:
    details: dict[str, str] = {}

    status = resource.get("status")
    if isinstance(status, str) and status:
        details[f"{prefix}status"] = status
    encounter_class = resource.get("class")
    if isinstance(encounter_class, dict):
        class_display = encounter_class.get("display") or encounter_class.get("code")
        if isinstance(class_display, str) and class_display:
            details[f"{prefix}class"] = class_display
    encounter_type = get_first_codeable_display(resource, "type")
    if encounter_type:
        details[f"{prefix}type"] = encounter_type
    reason = get_first_codeable_display(resource, "reasonCode")
    if reason:
        details[f"{prefix}reason"] = reason

    return details


def build_referenced_encounter_details(
    resource: dict[str, Any], resources_by_id: dict[str, dict[str, Any]]
) -> dict[str, str]:
    encounter_id = get_reference_id(resource.get("encounter"))
    if not encounter_id:
        encounter_id = get_reference_id(resource.get("context"))
    if not encounter_id:
        return {}

    encounter = resources_by_id.get(encounter_id, {})
    if encounter.get("resourceType") != "Encounter":
        return {}
    return build_encounter_details(encounter, prefix="encounter_")


def format_quantity_value(quantity: dict[str, Any]) -> str:
    raw_value = quantity.get("value")
    if isinstance(raw_value, bool):
        return ""
    if isinstance(raw_value, int | float):
        value = f"{raw_value:g}"
    elif isinstance(raw_value, str) and raw_value:
        value = raw_value
    else:
        return ""

    unit = quantity.get("unit") or quantity.get("code")
    if not isinstance(unit, str) or not unit:
        return value
    if unit == "{score}":
        return f"{value}/10"
    if unit == "{nominal}":
        return value
    return f"{value} {unit}"


def format_observation_value(resource: dict[str, Any]) -> str:
    quantity = resource.get("valueQuantity")
    if isinstance(quantity, dict):
        return format_quantity_value(quantity)

    concept = resource.get("valueCodeableConcept")
    if isinstance(concept, dict):
        return get_codeable_display(concept)

    string_value = resource.get("valueString")
    if isinstance(string_value, str) and string_value:
        return string_value

    integer_value = resource.get("valueInteger")
    if isinstance(integer_value, int):
        return str(integer_value)

    boolean_value = resource.get("valueBoolean")
    if isinstance(boolean_value, bool):
        return str(boolean_value).lower()

    return ""


def build_resource_details(
    resource: dict[str, Any],
    resources_by_id: dict[str, dict[str, Any]],
    include_observation_value: bool,
) -> dict[str, str]:
    resource_type = str(resource.get("resourceType", ""))
    details = build_referenced_encounter_details(resource, resources_by_id)

    if resource_type == "Encounter":
        details.update(build_encounter_details(resource))

    if resource_type in {"MedicationRequest", "MedicationAdministration"}:
        status = resource.get("status")
        if isinstance(status, str) and status:
            details["status"] = status
        intent = resource.get("intent")
        if isinstance(intent, str) and intent:
            details["intent"] = intent
        category = get_first_codeable_display(resource, "category")
        if category:
            details["category"] = category
        reason_references = resource.get("reasonReference")
        if isinstance(reason_references, list):
            reason_displays = [
                str(reference["display"])
                for reference in reason_references
                if isinstance(reference, dict)
                and isinstance(reference.get("display"), str)
                and reference.get("display")
            ]
            if reason_displays:
                details["reason"] = "; ".join(reason_displays)

    if resource_type == "Observation" and include_observation_value:
        value = format_observation_value(resource)
        if value:
            details["value"] = value

    return details


def get_patient_id(bundle: dict[str, Any]) -> str:
    for entry in bundle.get("entry", []):
        resource = entry.get("resource", {})
        if resource.get("resourceType") == "Patient":
            patient_id = resource.get("id")
            if isinstance(patient_id, str) and patient_id:
                return patient_id
    return ""


def get_patient_demographics(bundle: dict[str, Any]) -> PatientDemographics:
    for entry in bundle.get("entry", []):
        resource = entry.get("resource", {})
        if resource.get("resourceType") != "Patient":
            continue
        gender = resource.get("gender")
        birth_date = resource.get("birthDate")
        return PatientDemographics(
            gender=gender if isinstance(gender, str) else "",
            birth_date=birth_date if isinstance(birth_date, str) else "",
        )
    return PatientDemographics(gender="", birth_date="")


def find_episode_anchor(
    bundle: dict[str, Any], target_module: str, anchor_display_substring: str
) -> datetime:
    anchor_time: datetime | None = None
    for entry in bundle.get("entry", []):
        resource = entry.get("resource", {})
        if resource.get("resourceType") != "Condition":
            continue
        source_module, _ = get_extensions(resource)
        if source_module != target_module:
            continue
        display, _, _ = get_display_and_code(resource)
        if anchor_display_substring.lower() not in display.lower():
            continue
        resource_time = get_resource_time(resource)
        if resource_time is None:
            continue
        if anchor_time is None or resource_time < anchor_time:
            anchor_time = resource_time

    if anchor_time is None:
        raise ValueError(f"Could not find anchor condition containing {anchor_display_substring!r}")
    return anchor_time


def classify_selection(resource_type: str, source_module: str, target_module: str) -> str:
    if resource_type in FULLY_EXCLUDED_TYPES:
        return "excluded"
    if source_module == target_module and resource_type in SCORED_TYPES:
        return "scored"
    if resource_type in CONTEXT_TYPES:
        return "context"
    return "excluded"


def narrative_action_for(
    selection_class: str,
    resource_type: str,
    display: str,
) -> tuple[str, str]:
    if selection_class == "excluded":
        return "drop", ""

    if selection_class == "context":
        if resource_type == "DiagnosticReport" and display in DIRECT_CONTEXT_REPORTS:
            return "direct", f"{resource_type}|{display}"
        if resource_type == "Encounter":
            return "direct", "Encounter"
        if resource_type == "Patient":
            return "direct", "Patient"
        return "drop", ""

    if resource_type in DIRECT_NARRATION_TYPES:
        return "direct", f"{resource_type}|{display}"

    if resource_type == "Procedure":
        if display in COLLAPSE_PROCEDURES:
            return "collapse", f"{resource_type}|{display}"
        return "direct", f"{resource_type}|{display}"

    if resource_type == "MedicationAdministration":
        return "collapse", f"{resource_type}|{display}"

    if resource_type == "Observation":
        if display in COLLAPSE_OBSERVATIONS:
            return "collapse", f"{resource_type}|{display}"
        return "direct", f"{resource_type}|{display}"

    return "direct", f"{resource_type}|{display}"


def build_episode_rows(bundle_path: Path, cohort: str) -> list[EpisodeRow]:
    target_module, anchor_substring = COHORTS[cohort]
    bundle = read_bundle(bundle_path)
    resources_by_id = {
        str(resource.get("id")): resource
        for entry in bundle.get("entry", [])
        if isinstance((resource := entry.get("resource", {})).get("id"), str)
    }
    patient_id = get_patient_id(bundle)
    anchor_time = find_episode_anchor(bundle, target_module, anchor_substring)
    window_start = anchor_time + timedelta(days=WINDOW_START_DAYS)
    window_end = anchor_time + timedelta(days=WINDOW_END_DAYS)

    rows: list[EpisodeRow] = []
    for entry in bundle.get("entry", []):
        resource = entry.get("resource", {})
        resource_time = get_resource_time(resource)
        if resource_time is None:
            continue
        if not (window_start <= resource_time <= window_end):
            continue

        resource_type = str(resource.get("resourceType", ""))
        resource_id = str(resource.get("id", ""))
        source_module, source_state = get_extensions(resource)
        display, code_system, code_value = get_display_and_code_with_references(
            resource, resources_by_id
        )
        if resource_type == "Encounter" and not display:
            display = get_first_codeable_display(resource, "type")
        selection_class = classify_selection(resource_type, source_module, target_module)
        narrative_action, collapse_key = narrative_action_for(
            selection_class=selection_class,
            resource_type=resource_type,
            display=display,
        )

        rows.append(
            EpisodeRow(
                cohort=cohort,
                patient_file=bundle_path.name,
                patient_id=patient_id,
                anchor_time=anchor_time.isoformat(),
                window_start=window_start.isoformat(),
                window_end=window_end.isoformat(),
                timestamp=resource_time.isoformat(),
                resource_type=resource_type,
                resource_id=resource_id,
                source_module=source_module,
                source_state=source_state,
                display=display,
                code_system=code_system,
                code=code_value,
                selection_class=selection_class,
                narrative_action=narrative_action,
                collapse_key=collapse_key,
                details=build_resource_details(
                    resource=resource,
                    resources_by_id=resources_by_id,
                    include_observation_value=resource_type == "Observation"
                    and narrative_action != "drop",
                ),
            )
        )
    rows.sort(key=lambda row: (row.timestamp, row.resource_type, row.display, row.resource_id))
    return rows


def collapse_narrative_rows(rows: list[EpisodeRow]) -> list[NarrativeRow]:
    if not rows:
        return []

    direct_rows = [row for row in rows if row.narrative_action == "direct"]
    collapse_groups: dict[str, list[EpisodeRow]] = {}
    for row in rows:
        if row.narrative_action != "collapse":
            continue
        collapse_groups.setdefault(row.collapse_key, []).append(row)

    narrative_rows: list[NarrativeRow] = []
    for row in direct_rows:
        narrative_rows.append(
            NarrativeRow(
                cohort=row.cohort,
                patient_file=row.patient_file,
                patient_id=row.patient_id,
                anchor_time=row.anchor_time,
                window_start=row.window_start,
                window_end=row.window_end,
                narrative_kind="direct",
                narrative_key=row.collapse_key or f"{row.resource_type}|{row.display}",
                first_timestamp=row.timestamp,
                last_timestamp=row.timestamp,
                resource_count=1,
                resource_types=row.resource_type,
                source_modules=row.source_module,
                source_states=row.source_state,
                display=row.display,
                code_system=row.code_system,
                code=row.code,
                member_resource_ids=row.resource_id,
                details=row.details,
            )
        )

    for collapse_key, group_rows in collapse_groups.items():
        ordered_rows = sorted(
            group_rows,
            key=lambda row: (row.timestamp, row.resource_type, row.display, row.resource_id),
        )
        first_row = ordered_rows[0]
        source_modules = "|".join(
            sorted({row.source_module for row in ordered_rows if row.source_module})
        )
        source_states = "|".join(
            sorted({row.source_state for row in ordered_rows if row.source_state})
        )
        resource_types = "|".join(sorted({row.resource_type for row in ordered_rows}))
        member_resource_ids = "|".join(row.resource_id for row in ordered_rows if row.resource_id)
        detail_items: dict[str, set[str]] = {}
        for row in ordered_rows:
            for key, value in row.details.items():
                if value:
                    detail_items.setdefault(key, set()).add(value)
        narrative_rows.append(
            NarrativeRow(
                cohort=first_row.cohort,
                patient_file=first_row.patient_file,
                patient_id=first_row.patient_id,
                anchor_time=first_row.anchor_time,
                window_start=first_row.window_start,
                window_end=first_row.window_end,
                narrative_kind="collapsed",
                narrative_key=collapse_key,
                first_timestamp=ordered_rows[0].timestamp,
                last_timestamp=ordered_rows[-1].timestamp,
                resource_count=len(ordered_rows),
                resource_types=resource_types,
                source_modules=source_modules,
                source_states=source_states,
                display=first_row.display,
                code_system=first_row.code_system,
                code=first_row.code,
                member_resource_ids=member_resource_ids,
                details={
                    key: "; ".join(sorted(values)) for key, values in sorted(detail_items.items())
                },
            )
        )

    narrative_rows.sort(
        key=lambda row: (row.first_timestamp, row.display, row.narrative_kind, row.narrative_key)
    )
    return narrative_rows


def build_narrative_label(display: str, source_states: str, resource_types: str) -> str:
    if display:
        return display
    if source_states:
        return source_states.split("|", maxsplit=1)[0]
    if resource_types:
        return resource_types.split("|", maxsplit=1)[0]
    return "Unnamed event"


def build_narration_items(
    rows: list[EpisodeRow], narrative_rows: list[NarrativeRow]
) -> list[NarrationItem]:
    if not narrative_rows:
        return []

    selection_by_resource_id: dict[str, str] = {
        row.resource_id: row.selection_class for row in rows if row.resource_id
    }
    patient_stem = narrative_rows[0].patient_file.removesuffix(".json")
    narration_items: list[NarrationItem] = []

    for index, row in enumerate(narrative_rows, start=1):
        member_ids = [member_id for member_id in row.member_resource_ids.split("|") if member_id]
        member_classes = sorted(
            {
                selection_by_resource_id[member_id]
                for member_id in member_ids
                if member_id in selection_by_resource_id
            }
        )
        if member_classes == ["scored"]:
            item_role = "target"
        elif member_classes == ["context"]:
            item_role = "context"
        elif member_classes:
            item_role = "mixed"
        else:
            item_role = "unknown"

        temporal_mode = "point" if row.first_timestamp == row.last_timestamp else "range"
        narration_items.append(
            NarrationItem(
                cohort=row.cohort,
                patient_file=row.patient_file,
                patient_id=row.patient_id,
                narration_item_id=f"{patient_stem}-n{index:03d}",
                item_index=index,
                item_role=item_role,
                narrative_kind=row.narrative_kind,
                temporal_mode=temporal_mode,
                anchor_time=row.anchor_time,
                window_start=row.window_start,
                window_end=row.window_end,
                first_timestamp=row.first_timestamp,
                last_timestamp=row.last_timestamp,
                resource_count=row.resource_count,
                resource_types=row.resource_types,
                display=row.display,
                narrative_label=build_narrative_label(
                    display=row.display,
                    source_states=row.source_states,
                    resource_types=row.resource_types,
                ),
                code_system=row.code_system,
                code=row.code,
                source_modules=row.source_modules,
                source_states=row.source_states,
                member_selection_classes="|".join(member_classes),
                member_resource_ids=row.member_resource_ids,
                details=row.details,
            )
        )

    return narration_items


def build_episode_summary(
    episode_rows: list[EpisodeRow],
    narrative_rows: list[NarrativeRow],
    narration_items: list[NarrationItem],
) -> EpisodeSummary:
    return EpisodeSummary(
        raw_episode_rows=len(episode_rows),
        collapsed_narrative_rows=len(narrative_rows),
        narration_items=len(narration_items),
        target_items=sum(item.item_role == "target" for item in narration_items),
        context_items=sum(item.item_role == "context" for item in narration_items),
        collapsed_items=sum(item.narrative_kind == "collapsed" for item in narration_items),
        point_items=sum(item.temporal_mode == "point" for item in narration_items),
        range_items=sum(item.temporal_mode == "range" for item in narration_items),
    )


def build_episode_artifact(
    bundle_path: Path,
    episode_rows: list[EpisodeRow],
    narrative_rows: list[NarrativeRow],
    narration_items: list[NarrationItem],
) -> EpisodeArtifact:
    if not episode_rows:
        raise ValueError("Cannot build an episode artifact without episode rows")
    first_row = episode_rows[0]
    return EpisodeArtifact(
        cohort=first_row.cohort,
        patient_file=first_row.patient_file,
        patient_id=first_row.patient_id,
        anchor_time=first_row.anchor_time,
        window_start=first_row.window_start,
        window_end=first_row.window_end,
        patient=get_patient_demographics(read_bundle(bundle_path)),
        summary=build_episode_summary(episode_rows, narrative_rows, narration_items),
        episode_rows=episode_rows,
        collapsed_narrative_rows=narrative_rows,
        narration_items=narration_items,
    )


def split_pipe(raw_value: str) -> list[str]:
    return [value for value in raw_value.split("|") if value]


def normalize_artifact_for_json(artifact: EpisodeArtifact) -> dict[str, object]:
    payload = asdict(artifact)
    for row in payload["collapsed_narrative_rows"]:
        if isinstance(row, dict):
            row["member_resource_ids"] = split_pipe(str(row["member_resource_ids"]))
            row["source_modules"] = split_pipe(str(row["source_modules"]))
            row["source_states"] = split_pipe(str(row["source_states"]))
            row["resource_types"] = split_pipe(str(row["resource_types"]))
    for item in payload["narration_items"]:
        if isinstance(item, dict):
            item["member_resource_ids"] = split_pipe(str(item["member_resource_ids"]))
            item["member_selection_classes"] = split_pipe(str(item["member_selection_classes"]))
            item["source_modules"] = split_pipe(str(item["source_modules"]))
            item["source_states"] = split_pipe(str(item["source_states"]))
            item["resource_types"] = split_pipe(str(item["resource_types"]))
    return payload


def write_episode_artifact(output_dir: Path, artifact: EpisodeArtifact) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    patient_stem = artifact.patient_file.removesuffix(".json")
    output_path = output_dir / f"{patient_stem}_episode.json"
    payload = normalize_artifact_for_json(artifact)
    output_path.write_text(json.dumps(payload, indent=2) + "\n")


def write_cohort_summary_json(
    output_dir: Path, cohort: str, artifacts: list[EpisodeArtifact]
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "cohort": cohort,
        "patient_count": len(artifacts),
        "episodes": [
            {
                "patient_file": artifact.patient_file,
                "patient_id": artifact.patient_id,
                **asdict(artifact.summary),
            }
            for artifact in artifacts
        ],
    }
    (output_dir / f"{cohort}_summary.json").write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    selected_root = repo_root / "data" / "synthea"
    episode_artifacts_root = selected_root / "episode_artifacts"

    for cohort in COHORTS:
        cohort_selected = selected_root / cohort / "selected"
        cohort_output = episode_artifacts_root / cohort
        artifacts: list[EpisodeArtifact] = []
        for bundle_path in sorted(cohort_selected.glob("*.json")):
            rows = build_episode_rows(bundle_path=bundle_path, cohort=cohort)
            narrative_rows = collapse_narrative_rows(rows)
            narration_items = build_narration_items(rows, narrative_rows)
            artifact = build_episode_artifact(bundle_path, rows, narrative_rows, narration_items)
            write_episode_artifact(cohort_output, artifact)
            artifacts.append(artifact)

        write_cohort_summary_json(cohort_output, cohort, artifacts)


if __name__ == "__main__":
    main()
