"""Conservative shop-floor triage for a model's signed failure margin."""

from dataclasses import dataclass

from .records import FirstPiece
from .spec import FEATURES, FEATURE_LABELS, HARD_LIMITS

HOLD = "hold"
RECHECK = "recheck"
RELEASE_CANDIDATE = "release_candidate"
ROUTES = (HOLD, RECHECK, RELEASE_CANDIDATE)

_RECHECK_ACTIONS = {
    "runout_um": "清洁砂轮法兰并用百分表复测径向跳动",
    "vibration_mm_s": "在相同转速下复测主轴振动，检查平衡和装夹",
    "power_rise_pct": "核对同配方功率基线，检查进给与修整状态后再试磨",
    "quick_ra_um": "用粗糙度仪复测三处试磨面，检查磨痕和烧伤",
}


@dataclass(frozen=True)
class Verdict:
    route: str
    reason_code: str
    reason: str
    next_action: str


def triage(row: FirstPiece, score: float, contributions: list[float], review_margin: float) -> Verdict:
    exceeded = [feature for feature, limit in HARD_LIMITS.items() if getattr(row, feature) >= limit]
    if exceeded:
        readings = "；".join(
            f"{FEATURE_LABELS[feature]} {getattr(row, feature):g} ≥ {HARD_LIMITS[feature]:g}"
            for feature in exceeded
        )
        checks = "；".join(_RECHECK_ACTIONS[feature] for feature in exceeded)
        return Verdict(HOLD, "hard_limit", readings, f"隔离首件并暂停对应工单，{checks}，送质量台复验")

    if score < -review_margin:
        return Verdict(RELEASE_CANDIDATE, "below_review_band", "快测满足工序限值且风险分数低于复验区间",
                       "核对规定的首件检验记录，由质量人员签字决定是否放行")

    strongest = max(range(len(FEATURES)), key=contributions.__getitem__)
    feature = FEATURES[strongest]
    if contributions[strongest] > 0:
        context = f"，推高风险分数最多的快测项为{FEATURE_LABELS[feature]}"
        check = _RECHECK_ACTIONS[feature]
    else:
        context = ""
        check = "按首件工艺卡复测跳动、振动和试磨面"
    if score >= 0:
        return Verdict(HOLD, "model_risk", f"风险分数达到拦截线{context}",
                       f"隔离首件并暂停对应工单，{check}，送质量台复验")
    return Verdict(RECHECK, "review_band", f"风险分数位于复验区间{context}",
                   f"保持待检，{check}，由质量人员复核")
