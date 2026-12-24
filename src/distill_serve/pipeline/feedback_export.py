"""Turn captured human feedback into ChatML SFT records (the serving -> retraining loop).

Only *accepted* predictions and human *corrections* become training targets. Rejections without
a correction carry no label, so they are counted and skipped rather than guessed at. Every exported
row is tagged ``data_origin="human_feedback"`` and ``synthetic=False`` so downstream filtering and
documentation can distinguish human labels from teacher-generated ones.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from distill_serve.f1_motorsport import F1RaceEventInput, F1TriagePrediction, build_f1_prompt_messages
from distill_serve.interfaces import DatabaseProtocol
from distill_serve.prompts import to_chatml_sft_record
from distill_serve.schemas import LabeledTicketExample, TicketInput, TriagePrediction


def export_feedback_to_sft(
    db: DatabaseProtocol,
    out_path: str | Path = "data/synthetic/human_feedback.jsonl",
    domain: str | None = None,
    limit: int = 5000,
) -> dict[str, Any]:
    """Export usable feedback rows as ChatML JSONL for a follow-up LoRA SFT run.

    Returns a report with ``exported``, ``skipped_no_label``, ``invalid_rows`` and the output path.
    """
    rows = db.get_feedback(limit=limit, domain=domain)
    records: list[dict[str, Any]] = []
    skipped_no_label = 0
    invalid_rows = 0

    for row in rows:
        verdict = row.get("verdict")
        target = row.get("corrected") if verdict == "correct" else row.get("prediction")
        if not target:
            skipped_no_label += 1
            continue
        row_domain = row.get("domain")

        try:
            if row_domain == "support":
                ticket = TicketInput.model_validate(row["input"])
                label = TriagePrediction.model_validate(target)
                example = LabeledTicketExample(
                    ticket=ticket,
                    label=label,
                    synthetic=False,
                    data_origin="human_feedback",
                    teacher_confidence=1.0,
                )
                record = to_chatml_sft_record(example)
                record["data_origin"] = "human_feedback"
                record["synthetic"] = False
                record["feedback_id"] = row.get("id")
                records.append(record)
            elif row_domain == "f1_pitwall":
                event = F1RaceEventInput.model_validate(row["input"])
                label = F1TriagePrediction.model_validate(target)
                records.append(
                    {
                        "event_id": event.event_id,
                        "synthetic": False,
                        "data_origin": "human_feedback",
                        "feedback_id": row.get("id"),
                        "messages": [
                            *build_f1_prompt_messages(event)[:1],
                            {
                                "role": "user",
                                "content": build_f1_prompt_messages(event)[1]["content"],
                            },
                            {
                                "role": "assistant",
                                "content": json.dumps(label.model_dump(mode="json"), sort_keys=True),
                            },
                        ],
                    }
                )
            else:
                skipped_no_label += 1
        except Exception:  # noqa: BLE001 - one malformed row must not abort the export
            invalid_rows += 1

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, sort_keys=True) + "\n")

    return {
        "exported": len(records),
        "skipped_no_label": skipped_no_label,
        "invalid_rows": invalid_rows,
        "total_feedback_rows": len(rows),
        "domain": domain or "all",
        "output_path": str(path),
        "note": (
            "Human-labelled records (synthetic=False). Merge with the filtered synthetic train "
            "split or fine-tune again on this file to close the loop."
        ),
    }
