"""Build the technical page's backtest file from the two kept result folders.

uv run python scripts/technical_backtest.py FIRST SECOND writes apps/api/technical_backtest.json.
Every number is read from a file that matches the folder's SHA256SUMS; percents become ratios.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

OUT = Path(__file__).resolve().parent.parent / "apps" / "api" / "technical_backtest.json"
SUMS = "SHA256SUMS"
SUMMARY, TAGS, DAILY = "summary.csv", "tags.json", "daily.csv"
INDEX = "TAIEX_TR"
BOOKS = ("discounted", "full")
RUNS = (("first", "研究腳本"), ("second", "平台程式（PR #246）"))
SEEN_UNTIL = "2025-01-01"
Row = dict[str, Any]


class SourceError(ValueError):
    """The folders do not hold what the page may show."""


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified(folder: Path) -> dict[str, str]:
    """The folder's recorded hashes, once every recorded file still matches its own."""
    lines = (folder / SUMS).read_text().splitlines()
    sums = {name: known for known, name in (line.split(maxsplit=1) for line in lines)}
    changed = [name for name, known in sums.items() if digest(folder / name) != known]
    missing = {SUMMARY, TAGS, DAILY} - set(sums)
    if changed or missing:
        raise SourceError(f"{folder}: changed {changed}, not recorded {sorted(missing)}")
    return sums


def share(percent: float | str) -> float:
    return float(percent) / 100


def result(row: dict[str, str]) -> Row:
    years = {name: share(value) for name, value in row.items() if name.isdigit()}
    return {
        "annual": share(row["annual"]),
        "max_drawdown": share(row["drawdown"]),
        "years": years,
    }


def book(row: dict[str, str], index: Row) -> Row:
    """A book's figures and the years it ended behind the index."""
    figures = result(row)
    return {
        **figures,
        "sales": int(row["sales"]),
        "win_rate": share(row["win_rate"]),
        "stops": int(row["stops"]),
        "behind": [
            year for year, value in figures["years"].items() if value < index["years"][year]
        ],
    }


def summary(folder: Path) -> tuple[Row, Row]:
    """The run's two books and its index."""
    with (folder / SUMMARY).open(newline="") as lines:
        rows = {row["book"]: row for row in csv.DictReader(lines)}
    index = result(rows[INDEX])
    return {name: book(rows[name], index) for name in BOOKS}, index


def tag_rows(tags: Row) -> list[Row]:
    return [
        {
            "tag": name,
            "trades": found["trades"],
            "days": found["days"],
            "excess_pool": share(found["excess_pool"]),
            "excess_rank": share(found["excess_rank"]),
            "net": {
                cost: {key: share(value) for key, value in figures.items()}
                for cost, figures in found["net"].items()
            },
        }
        for name, found in tags["tags"].items()
    ]


def period(folder: Path) -> Row:
    """The books' first and last signal days and the day they are valued to."""
    with (folder / DAILY).open(newline="") as lines:
        days = sorted({row["date"] for row in csv.DictReader(lines)})
    return {"first_signal": days[0], "last_signal": days[-2], "priced_to": days[-1]}


def same(first: object, second: object, what: str) -> None:
    if first != second:
        raise SourceError(f"the two runs differ in {what}")


def build(folders: tuple[Path, Path]) -> Row:
    """The page's file; refused when the runs do not belong together or read past 2024."""
    sums = [verified(folder) for folder in folders]
    same(sums[0][TAGS], sums[1][TAGS], TAGS)
    tags: Row = json.loads((folders[0] / TAGS).read_text())
    spans = [period(folder) for folder in folders]
    same(spans[0], spans[1], "their period")
    if max(spans[0]["priced_to"], tags["priced_to"]) >= SEEN_UNTIL:
        raise SourceError(f"the runs are priced to {spans[0]['priced_to']}, not before 2025")
    parts = [summary(folder) for folder in folders]
    same(parts[0][1], parts[1][1], INDEX)
    runs: list[Row] = [
        {"run": run, "scores": scores, "books": books}
        for (run, scores), (books, _) in zip(RUNS, parts, strict=True)
    ]
    lower = min(runs, key=lambda entry: entry["books"]["discounted"]["annual"])
    return {
        "period": spans[0],
        "headline": lower["run"],
        "runs": runs,
        "index": parts[0][1],
        "tag_period": {name: tags[name] for name in ("first_signal", "last_signal", "priced_to")},
        "tags": tag_rows(tags),
        "sources": [
            {
                "run": run,
                "folder": folder.name,
                "commit": tags["commit"],
                "prereg": tags["prereg"],
                "sha256": {
                    SUMS: digest(folder / SUMS),
                    **{name: recorded[name] for name in (SUMMARY, TAGS, DAILY)},
                },
            }
            for (run, _), folder, recorded in zip(RUNS, folders, sums, strict=True)
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    data = build((args.first, args.second))
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
