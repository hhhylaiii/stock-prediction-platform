import hashlib
from pathlib import Path

from django.conf import settings

VENDOR = Path(settings.BASE_DIR) / "apps" / "web" / "static" / "web" / "vendor"


def listed() -> dict[str, str]:
    lines = (VENDOR / "SHA256SUMS").read_text().splitlines()
    return {name: digest for digest, name in (line.split(maxsplit=1) for line in lines)}


def test_every_vendored_file_matches_its_recorded_sha256() -> None:
    sums = listed()

    assert set(sums) == {path.name for path in VENDOR.iterdir()} - {"SHA256SUMS"}
    for name, digest in sums.items():
        assert hashlib.sha256((VENDOR / name).read_bytes()).hexdigest() == digest, name


def test_the_chart_library_ships_with_its_license_and_notice() -> None:
    assert {"LICENSE", "NOTICE"} <= set(listed())
    assert "Apache License" in (VENDOR / "LICENSE").read_text()
    assert "KLineChart v10.1.1" in (VENDOR / "klinecharts-10.1.1.min.js").read_text()[:400]
