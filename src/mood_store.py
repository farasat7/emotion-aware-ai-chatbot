"""Small helpers for exporting session-only mood check-ins."""
from __future__ import annotations

import csv
from io import StringIO
from typing import Iterable, Mapping, Any


def mood_entries_to_csv(entries: Iterable[Mapping[str, Any]]) -> str:
    """Convert check-ins to CSV without storing them anywhere."""
    fields = ["date", "time", "mood", "mood_score", "energy", "note"]
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for entry in entries:
        writer.writerow({field: entry.get(field, "") for field in fields})
    return output.getvalue()
