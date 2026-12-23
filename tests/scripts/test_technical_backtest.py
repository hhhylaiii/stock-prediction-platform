import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest

from apps.research.technical.setups import TAGS
from scripts.technical_backtest import OUT, SourceError, build

HEAD = "book,annual,drawdown,2023,2024,sales,win_rate,stops,limit_down_opens,waited_days\n"
FULL = "full,30.5,-20.25,40.0,10.0,200,55.5,21,1,3\n"
MAIN = "discounted,{annual},-22.0,30.0,{last},200,53.0,21,1,3\n"
INDEX = "TAIEX_TR,16.5,-28.5,31.5,12.5,,,,,\n"
TAG = {
    "trades": 30,
    "days": 12,
    "excess_pool": 1.5,
    "excess_rank": 0.5,
    "net": {"full": {"win_rate": 57.0, "mean": 1.5}, "discounted": {"win_rate": 55.0, "mean": 1.2}},
}


def folder(
    root: Path, name: str, annual: float = 26.5, last: float = 9.0, end: str = "2024-12-31"
) -> Path:
    """A result folder with two books, one tag and its recorded hashes."""
    out = root / name
    out.mkdir()
    main = MAIN.format(annual=annual, last=last)
    (out / "summary.csv").write_text(HEAD + FULL + main + INDEX)
    days = ("2016-01-04", "2024-12-30", end)
    (out / "daily.csv").write_text("date,worth\n" + "".join(f"{day},1\n" for day in days))
    tags = {
        "commit": "c" * 40,
        "prereg": "d" * 40,
        "first_signal": "2016-01-04",
        "last_signal": "2024-12-16",
        "priced_to": "2024-12-31",
        "tags": {"long_black": TAG},
    }
    (out / "tags.json").write_text(json.dumps(tags))
    record(out)
    return out


def record(out: Path) -> None:
    names = ("summary.csv", "daily.csv", "tags.json")
    lines = [f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in names]
    (out / "SHA256SUMS").write_text("".join(lines))


def test_every_percent_is_read_as_a_ratio(tmp_path: Path) -> None:
    data = build((folder(tmp_path, "a"), folder(tmp_path, "b", annual=30.0, last=20.0)))

    assert data["runs"][0]["books"]["discounted"] == {
        "annual": 0.265,
        "max_drawdown": -0.22,
        "years": {"2023": 0.3, "2024": 0.09},
        "sales": 200,
        "win_rate": 0.53,
        "stops": 21,
        "behind": ["2023", "2024"],
    }
    assert data["runs"][1]["books"]["discounted"]["behind"] == ["2023"]
    assert data["runs"][0]["books"]["full"]["behind"] == ["2024"]
    assert data["index"]["annual"] == 0.165
    [tag] = data["tags"]
    assert (tag["excess_pool"], tag["excess_rank"]) == (0.015, 0.005)
    assert tag["net"]["discounted"] == {"win_rate": 0.55, "mean": 0.012}
    assert data["period"] == {
        "first_signal": "2016-01-04",
        "last_signal": "2024-12-30",
        "priced_to": "2024-12-31",
    }
    assert data["tag_period"]["last_signal"] == "2024-12-16"


@pytest.mark.parametrize(("annuals", "run"), [((26.5, 30.0), "first"), ((30.0, 26.5), "second")])
def test_the_headline_is_the_run_whose_main_book_grew_less(
    tmp_path: Path, annuals: tuple[float, float], run: str
) -> None:
    first, second = annuals
    data = build((folder(tmp_path, "a", first), folder(tmp_path, "b", second)))

    assert data["headline"] == run


def test_a_file_changed_after_it_was_recorded_is_refused(tmp_path: Path) -> None:
    first, second = folder(tmp_path, "a"), folder(tmp_path, "b")
    (second / "summary.csv").write_text(HEAD + FULL + MAIN.format(annual=99, last=9) + INDEX)

    with pytest.raises(SourceError, match="changed"):
        build((first, second))


def test_different_tag_statistics_are_refused(tmp_path: Path) -> None:
    first, second = folder(tmp_path, "a"), folder(tmp_path, "b")
    (second / "tags.json").write_text((second / "tags.json").read_text().replace("57.0", "58.0"))
    record(second)

    with pytest.raises(SourceError, match="tags"):
        build((first, second))


def test_a_run_priced_into_2025_is_refused(tmp_path: Path) -> None:
    runs = (folder(tmp_path, "a", end="2025-01-02"), folder(tmp_path, "b", end="2025-01-02"))

    with pytest.raises(SourceError, match="2025"):
        build(runs)


def committed() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(OUT.read_text())
    return data


def test_the_committed_file_names_its_sources() -> None:
    data = committed()

    assert [source["run"] for source in data["sources"]] == ["first", "second"]
    for source in data["sources"]:
        assert re.fullmatch(r"[0-9a-f]{40}", source["commit"])
        assert re.fullmatch(r"[0-9a-f]{40}", source["prereg"])
        assert all(re.fullmatch(r"[0-9a-f]{64}", value) for value in source["sha256"].values())
    assert data["period"]["priced_to"] < "2025-01-01"


def test_the_committed_figures_agree_with_each_other() -> None:
    data = committed()
    annual = {run["run"]: run["books"]["discounted"]["annual"] for run in data["runs"]}

    assert annual[data["headline"]] == min(annual.values())
    for run in data["runs"]:
        for book in run["books"].values():
            assert book["behind"] == [
                year
                for year, value in book["years"].items()
                if value < data["index"]["years"][year]
            ]
    assert [tag["tag"] for tag in data["tags"]] == [tag.name for tag in TAGS]
