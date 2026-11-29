"""Repeatable shift fixture for the simulated 宁砺精研 quality desk."""

from random import Random

from .spec import COLUMNS, FAIL, PASS, PENDING


def demo_rows() -> list[dict[str, str]]:
    """Generate archived qualification results and the next shift's work queue.

    After each wheel dressing, 宁砺精研's two grinder cells produce short-run
    first pieces for several work orders. A quick check is recorded before
    the QA bench makes the independent final qualification decision.
    """
    rng = Random(20261129)
    rows = []
    for run in range(1, 25):
        grinder = f"GR-{1 + run % 2:02}"
        shift = rng.uniform(-0.11, 0.11)
        for piece, severity in enumerate((0.09, 0.26, 0.43, 0.56, 0.69, 0.92), start=1):
            signal = severity + shift
            runout = 3.0 + 9.1 * signal + rng.uniform(-1.2, 1.2)
            vibration = 0.60 + 2.85 * signal + rng.uniform(-0.30, 0.30)
            power = -2.2 + 20.5 * signal + rng.uniform(-3.6, 3.6)
            roughness = 0.20 + 0.68 * signal + rng.uniform(-0.09, 0.09)
            # Some borderline pieces fail the later bench check for issues the
            # quick measurements only partially capture, such as burn marks.
            failed = (
                piece == 6
                or (piece == 5 and run % 4 != 0)
                or (piece == 4 and (run % 5 == 0 or run % 6 == 5))
            )
            rows.append(_entry(
                f"FP-{run:03}-{piece:02}", f"DR-{run:03}", grinder,
                runout, vibration, power, roughness, FAIL if failed else PASS,
            ))

    for suffix, group, grinder, measurements in (
        ("01", "DR-025", "GR-01", (4.2, 0.92, 2.5, 0.31)),
        ("02", "DR-025", "GR-01", (7.5, 2.04, 9.0, 0.55)),
        ("03", "DR-025", "GR-01", (10.0, 2.98, 16.8, 0.74)),
        ("04", "DR-026", "GR-02", (12.0, 0.94, 2.7, 0.31)),
        ("05", "DR-026", "GR-02", (13.4, 3.8, 21.0, 0.91)),
    ):
        rows.append(_entry(f"FP-NEXT-{suffix}", group, grinder, *measurements, PENDING))
    return rows


def _entry(piece: str, group: str, grinder: str, runout: float, vibration: float,
           power: float, roughness: float, outcome: str) -> dict[str, str]:
    return dict(zip(COLUMNS, (
        piece, group, grinder, f"{runout:.2f}", f"{vibration:.2f}",
        f"{power:.2f}", f"{roughness:.2f}", outcome,
    ), strict=True))
