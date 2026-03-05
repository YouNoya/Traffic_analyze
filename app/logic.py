from dataclasses import dataclass


@dataclass
class LaneDecision:
    up_congested: bool
    down_congested: bool
    lane_state: str


class LaneStateStabilizer:
    def __init__(self, confirm_frames: int = 3):
        self.confirm_frames = max(1, int(confirm_frames))
        self._stable: LaneDecision | None = None
        self._candidate_state: str | None = None
        self._candidate_count = 0

    def update(self, decision: LaneDecision) -> LaneDecision:
        if self._stable is None:
            self._stable = decision
            return decision

        if decision.lane_state == self._stable.lane_state:
            self._candidate_state = None
            self._candidate_count = 0
            return self._stable

        if decision.lane_state != self._candidate_state:
            self._candidate_state = decision.lane_state
            self._candidate_count = 1
            return self._stable

        self._candidate_count += 1
        if self._candidate_count >= self.confirm_frames:
            self._stable = decision
            self._candidate_state = None
            self._candidate_count = 0

        return self._stable


class CongestionHysteresis:
    def __init__(
        self,
        up_on: int,
        down_on: int,
        up_off: int | None = None,
        down_off: int | None = None,
    ):
        self.up_on = up_on
        self.down_on = down_on
        self.up_off = up_off if up_off is not None else max(0, up_on - 2)
        self.down_off = down_off if down_off is not None else max(0, down_on - 2)
        self.up_state = False
        self.down_state = False

    def update(self, up_count: int, down_count: int) -> tuple[bool, bool]:
        if self.up_state:
            if up_count <= self.up_off:
                self.up_state = False
        elif up_count >= self.up_on:
            self.up_state = True

        if self.down_state:
            if down_count <= self.down_off:
                self.down_state = False
        elif down_count >= self.down_on:
            self.down_state = True

        return self.up_state, self.down_state


def decide_lane_state_from_flags(up_congested: bool, down_congested: bool) -> LaneDecision:
    if up_congested and not down_congested:
        lane_state = "가변차로: 상행 개방"
    elif down_congested and not up_congested:
        lane_state = "가변차로: 하행 개방"
    elif up_congested and down_congested:
        lane_state = "가변차로: 중립/고정 (양방향 혼잡)"
    else:
        lane_state = "가변차로: 닫힘 (원래 차로 운영)"

    return LaneDecision(
        up_congested=up_congested,
        down_congested=down_congested,
        lane_state=lane_state,
    )


def decide_lane_state(up_count: int, down_count: int, up_threshold: int, down_threshold: int) -> LaneDecision:
    return decide_lane_state_from_flags(
        up_congested=(up_count >= up_threshold),
        down_congested=(down_count >= down_threshold),
    )
