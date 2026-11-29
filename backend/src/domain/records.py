"""Parse shop-floor CSV entries into typed measurement records."""

from dataclasses import dataclass

from .spec import COLUMNS, FEATURES, MEASUREMENT_RANGES, OUTCOMES


@dataclass(frozen=True, slots=True)
class FirstPiece:
    piece_id: str
    dress_run_id: str
    grinder_id: str
    runout_um: float
    vibration_mm_s: float
    power_rise_pct: float
    quick_ra_um: float
    outcome: str

    def features(self) -> tuple[float, ...]:
        return tuple(getattr(self, name) for name in FEATURES)


def parse_rows(raw_rows: list[dict[str, str]]) -> list[FirstPiece]:
    """Require explicit pass, fail or pending from the independent final inspection."""
    if not isinstance(raw_rows, list) or not raw_rows:
        raise ValueError("CSV 至少需要一条首件记录")

    parsed = []
    seen_pieces = set()
    run_grinders: dict[str, str] = {}
    required = set(COLUMNS)
    for line, raw in enumerate(raw_rows, start=2):
        if not isinstance(raw, dict) or raw.keys() != required:
            raise ValueError(f"CSV 第 {line} 行的字段必须为：{', '.join(COLUMNS)}")
        if any(not isinstance(raw[field], str) or not raw[field].strip() for field in COLUMNS):
            raise ValueError(f"CSV 第 {line} 行的各字段均须填写文本值")

        ids = {field: raw[field].strip() for field in COLUMNS[:3]}
        for field, value in ids.items():
            if len(value) > 80 or not value.isprintable():
                raise ValueError(f"CSV 第 {line} 行的 {field} 必须是最多 80 个可打印字符的编号")
        piece_id = ids["piece_id"]
        if piece_id in seen_pieces:
            raise ValueError(f"CSV 第 {line} 行的首件编号重复：{piece_id}")
        seen_pieces.add(piece_id)
        group = ids["dress_run_id"]
        machine = ids["grinder_id"]
        if run_grinders.setdefault(group, machine) != machine:
            raise ValueError(f"CSV 第 {line} 行的同一修整批次关联了不同磨床：{group}")

        measurements = {}
        for field, (minimum, maximum) in MEASUREMENT_RANGES.items():
            try:
                value = float(raw[field])
            except ValueError as exc:
                raise ValueError(f"CSV 第 {line} 行的 {field} 必须是数值") from exc
            if not minimum <= value <= maximum:
                raise ValueError(f"CSV 第 {line} 行的 {field} 必须是 {minimum:g} 至 {maximum:g} 范围内的有限数值")
            measurements[field] = value

        outcome = raw["outcome"].strip().lower()
        if outcome not in OUTCOMES:
            raise ValueError(f"CSV 第 {line} 行的 outcome 必须为 pass、fail 或 pending")
        parsed.append(FirstPiece(**ids, **measurements, outcome=outcome))
    return parsed
