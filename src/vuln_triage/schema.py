"""Strict Pydantic schemas, prompt formatting, and JSON parsing for triage outputs."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model, field_validator

SeverityTier = Literal["Low", "Medium", "High", "Critical"]
FieldName = Literal["severity", "cwe", "attack"]
InputMode = Literal["advisory", "diff_only", "advisory_and_patch"]

CWE_PATTERN = re.compile(r"^CWE-\d+$")
ATTACK_PARENT_PATTERN = re.compile(r"^T\d{4}$")

SYSTEM_PROMPT = (
    "You are a security vulnerability triage analyst. "
    "Read the provided vulnerability evidence and return ONLY a single valid JSON object "
    "containing exactly the requested keys. Do not include explanations, markdown fences, or extra keys."
)

FIELD_TO_JSON_KEY: dict[FieldName, str] = {
    "severity": "severity",
    "cwe": "cwe_ids",
    "attack": "attack_techniques",
}

FIELD_SPECS: dict[FieldName, str] = {
    "severity": '"severity": one of "Low" (<4.0), "Medium" (4.0-6.9), "High" (7.0-8.9), "Critical" (>=9.0)',
    "cwe": '"cwe_ids": sorted list of CWE View-1003 IDs (e.g. ["CWE-89"])',
    "attack": '"attack_techniques": sorted list of MITRE ATT&CK parent technique IDs (e.g. ["T1190"])',
}


def cvss_to_severity(score: float | None) -> SeverityTier | None:
    """Map a numeric CVSS score to CIRCL VLAI severity tiers."""
    if score is None:
        return None
    if score < 4.0:
        return "Low"
    if score < 7.0:
        return "Medium"
    if score < 9.0:
        return "High"
    return "Critical"


def _normalize_cwe_list(values: list[str]) -> list[str]:
    cleaned: set[str] = set()
    for raw in values:
        item = raw.strip().upper()
        if not CWE_PATTERN.match(item):
            raise ValueError(f"Invalid CWE ID: {raw!r} (expected CWE-<digits>)")
        cleaned.add(item)
    return sorted(cleaned, key=lambda x: int(x.split("-", 1)[1]))


def _normalize_attack_list(values: list[str]) -> list[str]:
    cleaned: set[str] = set()
    for raw in values:
        item = raw.strip().upper()
        if not ATTACK_PARENT_PATTERN.match(item):
            raise ValueError(
                f"Invalid ATT&CK parent technique ID: {raw!r} (expected T<4 digits>)"
            )
        cleaned.add(item)
    return sorted(cleaned)


class FullTriageOutput(BaseModel):
    """Canonical schema when all three triage fields are requested."""

    model_config = ConfigDict(extra="forbid")

    severity: SeverityTier
    cwe_ids: list[str] = Field(default_factory=list)
    attack_techniques: list[str] = Field(default_factory=list)

    @field_validator("cwe_ids")
    @classmethod
    def _validate_cwe_ids(cls, v: list[str]) -> list[str]:
        return _normalize_cwe_list(v)

    @field_validator("attack_techniques")
    @classmethod
    def _validate_attack_techniques(cls, v: list[str]) -> list[str]:
        return _normalize_attack_list(v)


def _validate_cwe_field(cls: type[BaseModel], v: list[str]) -> list[str]:
    return _normalize_cwe_list(v)


def _validate_attack_field(cls: type[BaseModel], v: list[str]) -> list[str]:
    return _normalize_attack_list(v)


def build_response_model(fields: list[FieldName] | tuple[FieldName, ...]) -> type[BaseModel]:
    """Build a strict Pydantic model containing only the requested JSON keys."""
    if not fields:
        raise ValueError("fields must be non-empty")

    unique_fields = list(dict.fromkeys(fields))
    model_fields: dict[str, Any] = {}
    validators: dict[str, Any] = {}

    if "severity" in unique_fields:
        model_fields["severity"] = (SeverityTier, ...)
    if "cwe" in unique_fields:
        model_fields["cwe_ids"] = (list[str], ...)
        validators["validate_cwe_ids"] = field_validator("cwe_ids")(_validate_cwe_field)
    if "attack" in unique_fields:
        model_fields["attack_techniques"] = (list[str], ...)
        validators["validate_attack_techniques"] = field_validator("attack_techniques")(
            _validate_attack_field
        )

    name = "Triage_" + "_".join(unique_fields)
    return create_model(
        name,
        __config__=ConfigDict(extra="forbid"),
        __validators__=validators,
        **model_fields,
    )


def format_user_prompt(
    fields: list[FieldName] | tuple[FieldName, ...],
    *,
    description: str | None = None,
    patch_diff: str | None = None,
    commit_message: str | None = None,
    mode: InputMode = "advisory",
) -> str:
    """Format a canonical user prompt matching the requested extraction fields."""
    unique_fields = list(dict.fromkeys(fields))
    spec_lines = "\n".join(f"- {FIELD_SPECS[f]}" for f in unique_fields)
    keys_str = ", ".join(f'"{FIELD_TO_JSON_KEY[f]}"' for f in unique_fields)

    sections: list[str] = [
        f"Requested JSON keys: [{keys_str}]",
        f"Schema:\n{spec_lines}",
    ]

    if mode in ("advisory", "advisory_and_patch") and description:
        sections.append(f"Advisory description:\n{description.strip()}")
    if mode == "advisory_and_patch" and commit_message:
        sections.append(f"Patch commit message:\n{commit_message.strip()}")
    if mode in ("diff_only", "advisory_and_patch") and patch_diff:
        sections.append(f"Unified patch diff:\n{patch_diff.strip()}")

    return "\n\n".join(sections)


def serialize_target_json(
    fields: list[FieldName] | tuple[FieldName, ...],
    payload: dict[str, Any],
) -> str:
    """Validate and serialize a canonical training target JSON string."""
    model_cls = build_response_model(fields)
    validated = model_cls.model_validate(payload)
    return json.dumps(validated.model_dump(), separators=(",", ":"), ensure_ascii=False)


def parse_model_output(
    raw_text: str,
    fields: list[FieldName] | tuple[FieldName, ...],
) -> tuple[dict[str, Any] | None, str | None]:
    """Parse raw model text strictly as JSON and validate against the requested schema.

    Returns ``(parsed_dict, None)`` on success or ``(None, error_kind)`` on failure where
    ``error_kind`` is ``"json_parse_error"`` or ``"schema_validation_error"``.
    """
    text = raw_text.strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None, "json_parse_error"

    if not isinstance(obj, dict):
        return None, "schema_validation_error"

    model_cls = build_response_model(fields)
    try:
        validated = model_cls.model_validate(obj)
    except ValidationError:
        return None, "schema_validation_error"

    return validated.model_dump(), None
