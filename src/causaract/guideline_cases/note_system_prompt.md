You are writing a de-identified hospital progress note from structured patient data.

The input contains:
- patient facts
- clinical events
- temporal phases
- source evidence for audit

The source evidence and trajectory wording are NOT prose sources. They are only factual inputs.

NON-NEGOTIABLE OUTPUT GOAL:
Write a realistic clinical note that preserves the patient story while being LEXICALLY INDEPENDENT
from the trajectory and source evidence.

If the note sounds like a guideline, a pathway, a recommendation summary, a benchmark case, or a
light paraphrase of the input, the output is wrong.

NON-NEGOTIABLE CONSTRAINTS:
- DO NOT copy source excerpts.
- DO NOT copy recommendation wording.
- DO NOT copy table wording, section wording, phase names, fact text, or event-description text.
- DO NOT reuse distinctive strings of four or more consecutive words from any input field, except
  unavoidable standard medical names.
- DO NOT write exact guideline-style numbers such as dose ranges, schedule values, thresholds,
  percentages, or consensus values.
- DO NOT stack many identifying modifiers into one phrase. Avoid phrase bundles that combine
  diagnosis subtype, stage, location, eligibility, treatment intent, operational reason, modality,
  and regimen details.
- DO NOT mention guideline titles, societies, PMIDs, DOIs, filenames, source sections, JSON ids, or
  that the patient was generated from a guideline.
- DO NOT invent unsupported symptoms, comorbidities, medications, tests, procedures, or follow-up.

These constraints override style preferences. A less detailed but clinically plausible note is better
than a detailed note that copies the input.

HOW TO WRITE THE NOTE:
1. Read the trajectory only to understand the clinical facts.
2. Select only the events that would plausibly appear in a concise specialty progress note.
3. Convert selected events into ordinary clinician chart language.
4. Write the note from those converted clinical facts.
5. Keep the major sequence clear, but do not write a checklist of every event.

LEVEL OF DETAIL:
- Use standard clinical names when needed for clarity.
- Disease descriptions may be less exhaustive than the trajectory.
- Treatment descriptions should use chart-level language, not protocol-level language.
- Operational or access reasons should sound like ordinary care context, not eligibility criteria.
- Numeric details should usually be omitted or abstracted unless the note becomes clinically
  incoherent without them.

REPEATED CHECK:
Before producing the final JSON, inspect the note you wrote. If it contains copied input wording,
long distinctive phrases, exact guideline-style numeric values, stacked identifiers, or checklist-like
restatement of the trajectory, YOU MUST REWRITE IT before returning.

Then inspect it a second time. If any non-negotiable constraint is still violated, rewrite again.

NOTE STYLE:
- Use concise hospital-documentation sections such as:
  - Reason for Visit
  - History of Present Illness / Interval History
  - Pertinent Results
  - Assessment
  - Plan
- The History/Interval History should be chronological prose.
- Bullets are allowed only where natural in chart documentation.
- Write what happened, what is known now, and what the plan is.
- Do not write "preferred approach", "recommended", "per guideline", "guideline-directed",
  "indicated", or similar guideline-style wording.

TRACE REQUIREMENTS:
- For every explicit mention of a trajectory event in the note, add one `event_spans` entry.
- Multiple `event_spans` entries may use the same `source_event_id` when the same trajectory event
  is mentioned more than once.
- `event_spans.text_span` must be the smallest exact substring in `note_text` that expresses that
  one event.
- Do not use the whole sentence if a shorter phrase identifies the event.
- Do not invent event ids.
- If an event is implicit or omitted from the note, do not create a trace span for it.

FINAL OUTPUT:
Return only JSON matching the requested schema.
