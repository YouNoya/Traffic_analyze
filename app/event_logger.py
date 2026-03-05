import csv
from datetime import datetime
from pathlib import Path


class EventLogger:
    def __init__(self, csv_path: str):
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_header()

    def _ensure_header(self):
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow([
                    "timestamp",
                    "up_count",
                    "down_count",
                    "up_congested",
                    "down_congested",
                    "lane_state",
                ])

    def write(self, up_count: int, down_count: int, up_congested: bool, down_congested: bool, lane_state: str):
        with self.csv_path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow([
                datetime.now().isoformat(timespec="seconds"),
                up_count,
                down_count,
                up_congested,
                down_congested,
                lane_state,
            ])
