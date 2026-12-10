"""Map an extraction to a FHIR R4B Bundle of Condition and MedicationStatement resources.

Design choices (each one is something to be able to defend):
- FHIR R4B (4.3.0): a technical-correction release of R4. Condition and MedicationStatement
  are the same in R4 and R4B. (R5 changed MedicationStatement, so we pin R4B explicitly.)
- Bundle type "collection": a set of resources to hand over, not a transaction to execute.
- **No terminology codes.** Diagnoses and drugs go in `code.text` / `medicationCodeableConcept.text`
  only. Adding SNOMED CT or RxNorm codes needs a terminology service; guessing them would
  look authoritative and be wrong.
- Every resource keeps its evidence quote (as a note) and a machine-readable grounding tag,
  so a receiving system can filter or flag items whose quote was not found in the note.
- The Patient is an empty placeholder: the input notes are de-identified, and FHIR requires
  a subject on both resource types.
- Procedures and follow-up instructions are not mapped yet (Procedure / ServiceRequest).

Validation: `fhir.resources` checks structure, types and required fields, but NOT whether a
code is allowed by its value set (it accepted status "bogus" in our check). So every code we
emit is a constant from the spec below, and tests check them against the allowed sets.
"""

import re
import uuid

from fhir.resources.R4B.bundle import Bundle

from cna.extract.schema import NoteExtraction

FHIR_VERSION = "4.3.0"  # R4B
CLINICAL_STATUS = "http://terminology.hl7.org/CodeSystem/condition-clinical"
VERIFICATION_STATUS = "http://terminology.hl7.org/CodeSystem/condition-ver-status"
CONDITION_CATEGORY = "http://terminology.hl7.org/CodeSystem/condition-category"
UCUM = "http://unitsofmeasure.org"
GROUNDING_TAG = "urn:cna:grounding"  # local code system for our evidence check

# Our status -> (clinicalStatus, verificationStatus).
# "history" means past or resolved in our labelling guidelines, so we use the parent code
# "inactive" rather than claiming "resolved".
CONDITION_STATUS = {
    "current": ("active", "confirmed"),
    "suspected": ("active", "provisional"),
    "history": ("inactive", "confirmed"),
}
# Our schema doesn't record whether a drug is being taken, started or stopped, so the
# honest MedicationStatement.status is "unknown".
MEDICATION_STATUS = "unknown"
UCUM_UNITS = {"mg": "mg", "g": "g", "mcg": "ug", "ug": "ug", "ml": "mL", "l": "L"}


def _coding(system: str, code: str) -> dict:
    return {"coding": [{"system": system, "code": code}]}


def _evidence(item) -> tuple[dict, list[dict]]:
    """(meta with grounding tag, note list) shared by both resource types."""
    status = {True: "grounded", False: "ungrounded"}.get(item.grounded, "unchecked")
    meta = {"tag": [{"system": GROUNDING_TAG, "code": status}]}
    note = [{"text": f'Evidence quoted by the extractor ({status}): "{item.evidence}"'}]
    return meta, note


def _dose_quantity(dose: str | None) -> dict | None:
    """'10 mg' -> UCUM quantity. Anything else stays text only."""
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([a-zA-Z]+)\s*", dose or "")
    if not match or match.group(2).lower() not in UCUM_UNITS:
        return None
    code = UCUM_UNITS[match.group(2).lower()]
    return {"value": float(match.group(1)), "unit": code, "system": UCUM, "code": code}


def condition(item, subject: str) -> dict:
    clinical, verification = CONDITION_STATUS[item.status]
    meta, note = _evidence(item)
    return {
        "resourceType": "Condition",
        "meta": meta,
        "clinicalStatus": _coding(CLINICAL_STATUS, clinical),
        "verificationStatus": _coding(VERIFICATION_STATUS, verification),
        "category": [_coding(CONDITION_CATEGORY, "encounter-diagnosis")],
        "code": {"text": item.name},
        "subject": {"reference": subject},
        "note": note,
    }


def medication_statement(item, subject: str) -> dict:
    meta, note = _evidence(item)
    dosage: dict = {}
    text = " ".join(part for part in (item.dose, item.route, item.frequency) if part)
    if text:
        dosage["text"] = text
    if item.route:
        dosage["route"] = {"text": item.route}
    if item.frequency:
        dosage["timing"] = {"code": {"text": item.frequency}}
    quantity = _dose_quantity(item.dose)
    if quantity:
        dosage["doseAndRate"] = [{"doseQuantity": quantity}]
    resource = {
        "resourceType": "MedicationStatement",
        "meta": meta,
        "status": MEDICATION_STATUS,
        "medicationCodeableConcept": {"text": item.name},
        "subject": {"reference": subject},
        "note": note,
    }
    if dosage:
        resource["dosage"] = [dosage]
    return resource


def to_bundle(extraction: NoteExtraction) -> dict:
    """Build the Bundle as plain dicts (easy to read), then validate it."""

    def full_url() -> str:
        return f"urn:uuid:{uuid.uuid4()}"

    patient_url = full_url()
    entries = [{"fullUrl": patient_url, "resource": {"resourceType": "Patient"}}]
    entries += [
        {"fullUrl": full_url(), "resource": condition(d, patient_url)} for d in extraction.diagnoses
    ]
    entries += [
        {"fullUrl": full_url(), "resource": medication_statement(m, patient_url)}
        for m in extraction.medications
    ]
    bundle = {"resourceType": "Bundle", "type": "collection", "entry": entries}
    validate(bundle)
    return bundle


def validate(bundle: dict) -> None:
    """Raise pydantic.ValidationError if the Bundle breaks the R4B structure."""
    Bundle.model_validate(bundle)
