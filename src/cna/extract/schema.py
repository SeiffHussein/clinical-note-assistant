"""Pydantic schema for structured extraction from a clinical note.

Two layers:
- Base item models (Diagnosis, Medication, ...): what a human labels in the gold files.
- Extracted* models add `evidence` (a verbatim quote the LLM must copy from the note) and
  `grounded` (set by our code after checking the quote really is in the note).

The same Field descriptions go to the LLM inside the JSON schema, so the model and the
human labeller follow the same definitions (see data/labels/GUIDELINES.md).
"""

from typing import Literal

from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema

DiagnosisStatus = Literal["current", "history", "suspected"]
ProcedureStatus = Literal["performed", "planned", "history"]


class Diagnosis(BaseModel):
    name: str = Field(description="Diagnosis/condition as written in the note, without dose")
    status: DiagnosisStatus = Field(
        description="current = active problem at this encounter; history = past or resolved; "
        "suspected = possible, probable or differential (not confirmed)"
    )


class Medication(BaseModel):
    name: str = Field(description="Drug name only, e.g. 'lisinopril'")
    dose: str | None = Field(default=None, description="e.g. '10 mg'; null if not stated")
    route: str | None = Field(default=None, description="e.g. 'oral', 'IV'; null if not stated")
    frequency: str | None = Field(
        default=None, description="e.g. 'twice daily', 'p.r.n.'; null if not stated"
    )


class Procedure(BaseModel):
    name: str = Field(description="Procedure, surgery or imaging study (not routine lab tests)")
    status: ProcedureStatus = Field(
        description="performed = done in this encounter; planned = recommended or scheduled; "
        "history = done in the past"
    )


class FollowUp(BaseModel):
    instruction: str = Field(description="Follow-up action: return visit, referral, test to book")
    timeframe: str | None = Field(default=None, description="e.g. '2 weeks'; null if not stated")


EVIDENCE_DESCRIPTION = "Short verbatim quote (max ~20 words) copied exactly from the note"


class Grounded(BaseModel):
    evidence: str = Field(description=EVIDENCE_DESCRIPTION)
    # Set by our grounding check, hidden from the schema sent to the LLM.
    grounded: SkipJsonSchema[bool | None] = None


class ExtractedDiagnosis(Diagnosis, Grounded):
    pass


class ExtractedMedication(Medication, Grounded):
    pass


class ExtractedProcedure(Procedure, Grounded):
    pass


class ExtractedFollowUp(FollowUp, Grounded):
    pass


class NoteExtraction(BaseModel):
    """What the LLM returns for one note. Empty lists are valid answers."""

    diagnoses: list[ExtractedDiagnosis] = Field(default_factory=list)
    medications: list[ExtractedMedication] = Field(default_factory=list)
    procedures: list[ExtractedProcedure] = Field(default_factory=list)
    follow_up: list[ExtractedFollowUp] = Field(default_factory=list)


FIELDS = ("diagnoses", "medications", "procedures", "follow_up")


class GoldNote(BaseModel):
    """One hand-labelled note (data/labels/gold/<note_id>.yaml). No note text stored."""

    note_id: int
    split: Literal["dev", "test"]
    status: Literal["todo", "done"]
    diagnoses: list[Diagnosis] = Field(default_factory=list)
    medications: list[Medication] = Field(default_factory=list)
    procedures: list[Procedure] = Field(default_factory=list)
    follow_up: list[FollowUp] = Field(default_factory=list)
    comments: str | None = None
