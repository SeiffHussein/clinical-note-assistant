"""FHIR mapping tests: structure (fhir.resources R4B) and codes (checked here, see mapping.py)."""

import pytest
from pydantic import ValidationError

from cna.extract.schema import NoteExtraction
from cna.fhir import mapping
from cna.fhir.mapping import to_bundle, validate

# Required code sets copied from the FHIR R4/R4B specification. fhir.resources does not
# enforce these, so we do.
ALLOWED = {
    mapping.CLINICAL_STATUS: {
        "active",
        "recurrence",
        "relapse",
        "inactive",
        "remission",
        "resolved",
    },
    mapping.VERIFICATION_STATUS: {
        "unconfirmed",
        "provisional",
        "differential",
        "confirmed",
        "refuted",
        "entered-in-error",
    },
    mapping.CONDITION_CATEGORY: {"problem-list-item", "encounter-diagnosis"},
}
MEDICATION_STATEMENT_STATUS = {
    "active", "completed", "entered-in-error", "intended", "stopped", "on-hold", "unknown",
    "not-taken",
}  # fmt: skip

EXTRACTION = NoteExtraction.model_validate(
    {
        "diagnoses": [
            {"name": "hypertension", "status": "current", "evidence": "a", "grounded": True},
            {"name": "pneumonia", "status": "suspected", "evidence": "b", "grounded": False},
            {"name": "appendicitis", "status": "history", "evidence": "c", "grounded": True},
        ],
        "medications": [
            {
                "name": "lisinopril",
                "dose": "10 mg",
                "route": "oral",
                "frequency": "daily",
                "evidence": "d",
                "grounded": True,
            },
            {"name": "insulin", "dose": "10 units", "evidence": "e"},  # not checked
        ],
        "procedures": [{"name": "appendectomy", "status": "history", "evidence": "f"}],
        "follow_up": [
            {"instruction": "return in 2 weeks", "timeframe": "2 weeks", "evidence": "g"}
        ],
    }
)


@pytest.fixture
def bundle():
    return to_bundle(EXTRACTION)


def resources(bundle, kind):
    return [e["resource"] for e in bundle["entry"] if e["resource"]["resourceType"] == kind]


def test_bundle_is_valid_r4b(bundle):
    validate(bundle)  # raises if not
    assert bundle["type"] == "collection"
    assert len(resources(bundle, "Patient")) == 1
    assert len(resources(bundle, "Condition")) == 3
    assert len(resources(bundle, "MedicationStatement")) == 2


def test_every_code_is_in_its_value_set(bundle):
    for resource in resources(bundle, "Condition"):
        for field in ("clinicalStatus", "verificationStatus"):
            coding = resource[field]["coding"][0]
            assert coding["code"] in ALLOWED[coding["system"]]
        category = resource["category"][0]["coding"][0]
        assert category["code"] in ALLOWED[category["system"]]
    for resource in resources(bundle, "MedicationStatement"):
        assert resource["status"] in MEDICATION_STATEMENT_STATUS


def test_status_mapping(bundle):
    by_name = {c["code"]["text"]: c for c in resources(bundle, "Condition")}

    def codes(name):
        c = by_name[name]
        return c["clinicalStatus"]["coding"][0]["code"], c["verificationStatus"]["coding"][0][
            "code"
        ]

    assert codes("hypertension") == ("active", "confirmed")
    assert codes("pneumonia") == ("active", "provisional")
    assert codes("appendicitis") == ("inactive", "confirmed")


def test_subjects_point_to_the_patient_in_the_bundle(bundle):
    patient_url = next(
        e["fullUrl"] for e in bundle["entry"] if e["resource"]["resourceType"] == "Patient"
    )
    for kind in ("Condition", "MedicationStatement"):
        assert all(r["subject"]["reference"] == patient_url for r in resources(bundle, kind))
    urls = [e["fullUrl"] for e in bundle["entry"]]
    assert len(urls) == len(set(urls))  # bdl-7: fullUrl must be unique


def test_text_only_codes_no_invented_terminology(bundle):
    condition = resources(bundle, "Condition")[0]
    assert condition["code"] == {"text": "hypertension"}  # no SNOMED coding
    med = resources(bundle, "MedicationStatement")[0]
    assert med["medicationCodeableConcept"] == {"text": "lisinopril"}  # no RxNorm coding


def test_dosage(bundle):
    lisinopril, insulin = resources(bundle, "MedicationStatement")
    dosage = lisinopril["dosage"][0]
    assert dosage["text"] == "10 mg oral daily"
    assert dosage["route"] == {"text": "oral"}
    assert dosage["timing"]["code"]["text"] == "daily"
    assert dosage["doseAndRate"][0]["doseQuantity"] == {
        "value": 10.0,
        "unit": "mg",
        "system": "http://unitsofmeasure.org",
        "code": "mg",
    }
    # "units" is not in our small UCUM table, so it stays text only.
    assert "doseAndRate" not in insulin["dosage"][0]
    assert insulin["dosage"][0]["text"] == "10 units"


def test_grounding_is_carried_as_tag_and_note(bundle):
    tags = {c["code"]["text"]: c["meta"]["tag"][0]["code"] for c in resources(bundle, "Condition")}
    assert tags == {
        "hypertension": "grounded",
        "pneumonia": "ungrounded",
        "appendicitis": "grounded",
    }
    insulin = resources(bundle, "MedicationStatement")[1]
    assert insulin["meta"]["tag"][0]["code"] == "unchecked"
    assert '"e"' in insulin["note"][0]["text"]


def test_empty_extraction_gives_patient_only():
    bundle = to_bundle(NoteExtraction())
    assert [e["resource"]["resourceType"] for e in bundle["entry"]] == ["Patient"]


def test_validator_catches_broken_resources(bundle):
    resources(bundle, "Condition")[0].pop("subject")
    with pytest.raises(ValidationError):
        validate(bundle)
