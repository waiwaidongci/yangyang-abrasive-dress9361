"""CSV and analysis contracts for the simulated first-piece inspection desk."""

TITLE = "砂轮修整首件复验分流"
METHOD = "代价敏感线性分类 · LinearSVC"
PROJECT = {
    "id": "yangyang-abrasive-dress",
    "title": TITLE,
    "direction": "代价敏感线性分类",
    "method": "代价加权线性 SVM",
    "entities": "首件测量、代价配置、复验单",
    "dataset_name": "yangyang-abrasive-dress-demo",
}

FEATURE_LABELS = {
    "runout_um": "砂轮径向跳动（μm）",
    "vibration_mm_s": "试磨主轴振动（mm/s RMS）",
    "power_rise_pct": "试磨功率相对基线增幅（%）",
    "quick_ra_um": "试磨面快测粗糙度 Ra（μm）",
}
FEATURES = tuple(FEATURE_LABELS)
COLUMNS = ("piece_id", "dress_run_id", "grinder_id", *FEATURES, "outcome")

PASS = "pass"
FAIL = "fail"
PENDING = "pending"
OUTCOMES = (PASS, FAIL, PENDING)

# Broad input bounds detect bad units while still accepting excursions for triage.
MEASUREMENT_RANGES = {
    "runout_um": (0.0, 150.0),
    "vibration_mm_s": (0.0, 50.0),
    "power_rise_pct": (-100.0, 300.0),
    "quick_ra_um": (0.0, 30.0),
}

# Illustrative limits for the fixture's process family. Equality triggers a hold.
HARD_LIMITS = {"runout_um": 12.0, "vibration_mm_s": 3.5, "quick_ra_um": 0.85}

PARAMETERS = {
    "false_pass_cost": {
        "label": "误放行代价（相对合格件复验）",
        "type": "number", "default": 6.0, "min": 1.0, "max": 30.0,
    },
    "review_margin": {
        "label": "放行候选前的复验区间宽度",
        "type": "number", "default": 0.35, "min": 0.0, "max": 3.0,
    },
    "holdout_fraction": {
        "label": "留出修整批次比例",
        "type": "number", "default": 0.30, "min": 0.10, "max": 0.50,
    },
    "seed": {
        "label": "分组留出随机种子",
        "type": "integer", "default": 29, "min": 0, "max": 2**32 - 1,
    },
}
EXAMPLE_OPTIONS = {name: rule["default"] for name, rule in PARAMETERS.items()}


def validate_options(options: dict) -> dict[str, int | float]:
    if not isinstance(options, dict):
        raise ValueError("分析选项必须是对象")
    unknown = options.keys() - PARAMETERS.keys()
    if unknown:
        raise ValueError(f"未知分析选项：{', '.join(sorted(map(str, unknown)))}")

    resolved = {}
    for name, rule in PARAMETERS.items():
        value = options.get(name, rule["default"])
        accepted_types = (int,) if rule["type"] == "integer" else (int, float)
        if type(value) not in accepted_types or not rule["min"] <= value <= rule["max"]:
            expected = "整数" if rule["type"] == "integer" else "数值"
            raise ValueError(f"{name} 必须是 {rule['min']} 至 {rule['max']} 范围内的{expected}")
        resolved[name] = value if rule["type"] == "integer" else float(value)
    return resolved
