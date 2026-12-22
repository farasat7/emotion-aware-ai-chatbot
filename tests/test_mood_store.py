import csv
from io import StringIO

from src.mood_store import mood_entries_to_csv


def test_mood_export_writes_header_and_rows():
    data = mood_entries_to_csv([
        {"date": "2026-12-22", "time": "18:00", "mood": "Good", "mood_score": 4, "energy": "High", "note": "Nice day"}
    ])
    rows = list(csv.DictReader(StringIO(data)))
    assert len(rows) == 1
    assert rows[0]["mood"] == "Good"
    assert rows[0]["note"] == "Nice day"
