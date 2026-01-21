from dataclasses import dataclass
from typing import List

@dataclass
class DarveSignals:
    object_score: float
    ritual_score: float
    scene_score: float
    active_pooja_score: float

@dataclass
class DarveResult:
    status: str
    confidence: float
    reasons: List[str]
def darve_decide(signals: DarveSignals):
    #  Stage 0: Invalid image
    if signals.object_score < 0.5:
        return DarveResult(
            status="INVALID",
            confidence=0.0,
            reasons=["No ritual objects detected"]
        )

    # Stage 1: Not a ritual scene
    if signals.ritual_score < 0.6:
        return DarveResult(
            status="INVALID",
            confidence=0.0,
            reasons=["Not a pooja or ritual scene"]
        )

    # Stage 2: NO ACTIVE POOJA (STRICT)
    if signals.active_pooja_score < 0.6:
        return DarveResult(
            status="NOT_DONE",
            confidence=0.25,
            reasons=["No active pooja detected"]
        )

    # Stage 3: Shrine mismatch
    if signals.scene_score < 0.7:
        return DarveResult(
            status="UNCLEAR",
            confidence=0.45,
            reasons=["Different shrine or altered setup"]
        )

    # DONE
    confidence = round(
        0.4 * signals.active_pooja_score +
        0.35 * signals.ritual_score +
        0.25 * signals.scene_score,
        3
    )

    return DarveResult(
        status="DONE",
        confidence=confidence,
        reasons=["Active pooja verified"]
    )
