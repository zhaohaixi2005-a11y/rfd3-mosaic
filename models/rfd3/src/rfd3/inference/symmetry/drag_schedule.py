"""Deterministic drag schedules, independent of EDM and its random stream."""

from typing import Literal

DragSchedule = Literal["constant", "early_stop", "linear_decay"]
DRAG_SCHEDULES = frozenset(("constant", "early_stop", "linear_decay"))


def rigid_drag_scales(schedule: str, *, denoising_steps: int) -> list[float]:
    """One scale per denoiser call; the first call never has preceding drag.

    At 50 noise levels there are 49 denoiser calls and 48 drag opportunities.
    early_stop keeps the first 24 moves. linear_decay goes from 1 to 0 over
    the 48 opportunities, with the same nominal scale sum of 24. This does
    not match physical displacement, which also depends on changing geometry.
    """

    if schedule not in DRAG_SCHEDULES:
        raise ValueError(f"drag_schedule must be one of {sorted(DRAG_SCHEDULES)}")
    if denoising_steps < 1:
        raise ValueError("denoising_steps must be positive")
    moves = denoising_steps - 1
    if schedule == "constant" or moves <= 1:
        return [0.0] + [1.0] * moves
    if schedule == "early_stop":
        active = (moves + 1) // 2
        return [0.0] + [1.0] * active + [0.0] * (moves - active)
    return [0.0] + [(moves - i) / (moves - 1) for i in range(1, moves + 1)]
