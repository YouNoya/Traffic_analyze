from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import List

import cv2
import numpy as np

from app.logic import CongestionHysteresis, LaneStateStabilizer, decide_lane_state_from_flags
from app.roi import draw_polygon, point_in_polygon


WIDTH, HEIGHT = 1280, 720
LANE_COUNT_PER_DIR = 4
LANE_WIDTH = 58
ROAD_CENTER_X = WIDTH // 2
MEDIAN_WIDTH = 64

LEFT_ROAD_RIGHT = ROAD_CENTER_X - MEDIAN_WIDTH // 2
LEFT_ROAD_LEFT = LEFT_ROAD_RIGHT - (LANE_COUNT_PER_DIR * LANE_WIDTH)
RIGHT_ROAD_LEFT = ROAD_CENTER_X + MEDIAN_WIDTH // 2
RIGHT_ROAD_RIGHT = RIGHT_ROAD_LEFT + (LANE_COUNT_PER_DIR * LANE_WIDTH)

VARIABLE_LANE_X = ROAD_CENTER_X

UP_LANE_X = [LEFT_ROAD_LEFT + (i * LANE_WIDTH) + LANE_WIDTH // 2 for i in range(LANE_COUNT_PER_DIR)]
DOWN_LANE_X = [RIGHT_ROAD_LEFT + (i * LANE_WIDTH) + LANE_WIDTH // 2 for i in range(LANE_COUNT_PER_DIR)]

UP_ROI = [
    (LEFT_ROAD_LEFT - 15, 220),
    (LEFT_ROAD_RIGHT - 30, 220),
    (LEFT_ROAD_RIGHT - 20, 510),
    (LEFT_ROAD_LEFT - 30, 510),
]

DOWN_ROI = [
    (RIGHT_ROAD_LEFT + 30, 220),
    (RIGHT_ROAD_RIGHT + 30, 220),
    (RIGHT_ROAD_RIGHT + 15, 510),
    (RIGHT_ROAD_LEFT + 20, 510),
]


@dataclass
class Vehicle:
    direction: str  # 'up' | 'down'
    lane_idx: int
    x: int
    y: float
    width: int
    height: int
    speed: float
    desired_speed: float
    color: tuple[int, int, int]
    kind: str
    target_x: float
    use_variable_lane: bool
    lane_change_cooldown: int

    def center(self) -> tuple[int, int]:
        return int(self.x), int(self.y)


@dataclass
class MergeEvent:
    direction: str
    y: float
    ttl: int


class TrafficSimulator:
    def __init__(self):
        self.vehicles: List[Vehicle] = []
        self.last_spawn_up = 0.0
        self.last_spawn_down = 0.0

        self.base_spawn_interval_up = 0.30
        self.base_spawn_interval_down = 0.30
        self.jam_spawn_interval = 0.12
        self.jam_burst_spawn_prob = 0.38

        self.up_congestion_force = False
        self.down_congestion_force = False

        self.up_threshold = 8
        self.down_threshold = 8
        self.up_off_threshold = 6
        self.down_off_threshold = 6

        self.hysteresis = CongestionHysteresis(
            up_on=self.up_threshold,
            down_on=self.down_threshold,
            up_off=self.up_off_threshold,
            down_off=self.down_off_threshold,
        )
        self.stabilizer = LaneStateStabilizer(confirm_frames=3)
        self.lane_state = "가변차로: 닫힘 (원래 차로 운영)"
        self.variable_lane_half_width = 22
        self.variable_lane_entry_prob = 0.12
        self.variable_lane_max_share = 0.42
        self.speed_recover_boost = 1.08
        self.max_variable_entries_per_tick = 1
        self.merge_slowdown_factor = 0.55
        self.merge_influence_y = 105
        self.merge_influence_x = int(LANE_WIDTH * 1.8)
        self.merge_event_ttl = 26
        self.merge_wave_y = 240
        self.merge_wave_slowdown = 0.62
        self.merge_events: List[MergeEvent] = []
        self.auto_lane_change_prob = 0.26
        self.auto_lane_change_cooldown = 42
        self.lane_change_gain_threshold = 26.0
        self.max_lane_shift_per_change = 1

        self.close_balance_margin = 1
        self.close_clear_frames_required = 18
        self.close_clear_counter = 0
        self.force_variable_closed = False

    def _can_enter_variable_lane(self, candidate: Vehicle) -> bool:
        for other in self.vehicles:
            if other is candidate:
                continue
            if other.direction != candidate.direction:
                continue
            if not other.use_variable_lane:
                continue

            min_gap = (other.height + candidate.height) * 0.5 + 24
            if abs(other.y - candidate.y) < min_gap:
                return False
        return True

    def _lane_priority(self, direction: str, lane_idx: int) -> int:
        if direction == "up":
            return abs(lane_idx - 3)
        return abs(lane_idx - 0)

    def _new_vehicle(self, direction: str) -> Vehicle:
        lane_idx = random.randint(0, LANE_COUNT_PER_DIR - 1)
        is_bus = random.random() < 0.12
        is_truck = random.random() < 0.18

        if is_bus:
            kind = "bus"
            width, height = 42, 90
            color = (0, 165, 255)
            base_speed = random.uniform(2.6, 4.2)
        elif is_truck:
            kind = "truck"
            width, height = 40, 80
            color = (255, 200, 0)
            base_speed = random.uniform(2.8, 4.5)
        else:
            kind = "car"
            width, height = 34, 64
            color = (0, 255, 0)
            base_speed = random.uniform(3.2, 5.4)

        if direction == "up":
            x = UP_LANE_X[lane_idx]
            y = HEIGHT + height
        else:
            x = DOWN_LANE_X[lane_idx]
            y = -height

        return Vehicle(
            direction=direction,
            lane_idx=lane_idx,
            x=x,
            y=y,
            width=width,
            height=height,
            speed=base_speed,
            desired_speed=base_speed,
            color=color,
            kind=kind,
            target_x=float(x),
            use_variable_lane=False,
            lane_change_cooldown=0,
        )

    def set_lane_state(self, lane_state: str):
        self.lane_state = lane_state

    def toggle_variable_lane_force_closed(self):
        self.force_variable_closed = not self.force_variable_closed
        if self.force_variable_closed:
            self.lane_state = "가변차로: 닫힘 (원래 차로 운영)"
            self.close_clear_counter = 0

    def _can_rejoin_normal_lane(self, candidate: Vehicle) -> bool:
        for other in self.vehicles:
            if other is candidate:
                continue
            if other.direction != candidate.direction:
                continue
            if other.use_variable_lane:
                continue
            if other.lane_idx != candidate.lane_idx:
                continue

            min_gap = (other.height + candidate.height) * 0.5 + 20
            if abs(other.y - candidate.y) < min_gap:
                return False

        return True

    def update_lane_state(self, up_count: int, down_count: int) -> str:
        if self.force_variable_closed:
            self.lane_state = "가변차로: 닫힘 (원래 차로 운영)"
            self.close_clear_counter = 0
            return self.lane_state

        current_up_open = "상행 개방" in self.lane_state
        current_down_open = "하행 개방" in self.lane_state

        if not current_up_open and not current_down_open:
            if up_count >= self.up_threshold and up_count > down_count:
                self.lane_state = "가변차로: 상행 개방"
                self.close_clear_counter = 0
            elif down_count >= self.down_threshold and down_count > up_count:
                self.lane_state = "가변차로: 하행 개방"
                self.close_clear_counter = 0
            else:
                self.lane_state = "가변차로: 닫힘 (원래 차로 운영)"
            return self.lane_state

        if current_up_open:
            active_count = up_count
            other_count = down_count
            active_threshold = self.up_threshold
            other_threshold = self.down_threshold
        else:
            active_count = down_count
            other_count = up_count
            active_threshold = self.down_threshold
            other_threshold = self.up_threshold

        active_spare = active_threshold - active_count
        other_spare = other_threshold - other_count
        similar_spare = abs(active_spare - other_spare) <= self.close_balance_margin
        low_pressure = active_count <= active_threshold and other_count <= other_threshold

        if similar_spare and low_pressure:
            self.close_clear_counter += 1
        else:
            self.close_clear_counter = 0

        if self.close_clear_counter >= self.close_clear_frames_required:
            self.lane_state = "가변차로: 닫힘 (원래 차로 운영)"
            self.close_clear_counter = 0

        return self.lane_state

    def _is_variable_open_for(self, direction: str) -> bool:
        if direction == "up":
            return "상행 개방" in self.lane_state
        return "하행 개방" in self.lane_state

    def _apply_variable_lane(self):
        up_open = self._is_variable_open_for("up")
        down_open = self._is_variable_open_for("down")

        def _dir_counts(direction: str) -> tuple[int, int]:
            normal_active = 0
            variable_active = 0
            for vehicle in self.vehicles:
                if vehicle.direction != direction:
                    continue
                in_active_zone = 90 < vehicle.y < HEIGHT - 90
                if not in_active_zone:
                    continue
                if vehicle.use_variable_lane:
                    variable_active += 1
                else:
                    normal_active += 1
            return normal_active, variable_active

        up_normal_active, up_variable_active = _dir_counts("up")
        down_normal_active, down_variable_active = _dir_counts("down")

        for vehicle in self.vehicles:
            open_for_this_direction = self._is_variable_open_for(vehicle.direction)

            lane_centers = UP_LANE_X if vehicle.direction == "up" else DOWN_LANE_X
            normal_center_x = lane_centers[vehicle.lane_idx]

            if open_for_this_direction:
                if vehicle.use_variable_lane:
                    vehicle.target_x = float(VARIABLE_LANE_X)
                elif not vehicle.use_variable_lane:
                    vehicle.target_x = float(normal_center_x)
            else:
                if vehicle.use_variable_lane:
                    if self._can_rejoin_normal_lane(vehicle):
                        vehicle.use_variable_lane = False
                        vehicle.target_x = float(normal_center_x)
                        vehicle.lane_change_cooldown = max(vehicle.lane_change_cooldown, self.auto_lane_change_cooldown)
                        self.merge_events.append(
                            MergeEvent(
                                direction=vehicle.direction,
                                y=vehicle.y,
                                ttl=max(8, int(self.merge_event_ttl * 0.6)),
                            )
                        )
                    else:
                        vehicle.target_x = float(VARIABLE_LANE_X)
                else:
                    vehicle.target_x = float(normal_center_x)

            if vehicle.use_variable_lane and not open_for_this_direction:
                vehicle.use_variable_lane = False
                vehicle.target_x = float(normal_center_x)

        def _try_assign(direction: str, normal_active: int, variable_active: int, is_open: bool) -> tuple[int, int]:
            if not is_open:
                return normal_active, variable_active

            entry_lane = 3 if direction == "up" else 0
            candidates = []
            for vehicle in self.vehicles:
                if vehicle.direction != direction:
                    continue
                if vehicle.use_variable_lane:
                    continue
                if vehicle.lane_idx != entry_lane:
                    continue
                if not (90 < vehicle.y < HEIGHT - 90):
                    continue
                lane_centers = UP_LANE_X if direction == "up" else DOWN_LANE_X
                current_center_x = lane_centers[vehicle.lane_idx]
                if abs(vehicle.x - current_center_x) > 2:
                    continue
                candidates.append(vehicle)

            if direction == "up":
                candidates.sort(key=lambda vehicle: (self._lane_priority(direction, vehicle.lane_idx), -vehicle.y))
            else:
                candidates.sort(key=lambda vehicle: (self._lane_priority(direction, vehicle.lane_idx), vehicle.y))

            new_entries = 0
            for vehicle in candidates:
                if new_entries >= self.max_variable_entries_per_tick:
                    break

                total_active = normal_active + variable_active
                current_share = variable_active / max(total_active, 1)
                if current_share >= self.variable_lane_max_share:
                    break

                if not self._can_enter_variable_lane(vehicle):
                    continue

                vehicle.use_variable_lane = True
                vehicle.target_x = float(VARIABLE_LANE_X)
                vehicle.lane_change_cooldown = max(vehicle.lane_change_cooldown, self.auto_lane_change_cooldown)
                normal_active = max(0, normal_active - 1)
                variable_active += 1
                new_entries += 1
                self.merge_events.append(
                    MergeEvent(
                        direction=direction,
                        y=vehicle.y,
                        ttl=self.merge_event_ttl,
                    )
                )

            return normal_active, variable_active

        up_normal_active, up_variable_active = _try_assign("up", up_normal_active, up_variable_active, up_open)
        down_normal_active, down_variable_active = _try_assign("down", down_normal_active, down_variable_active, down_open)

        for vehicle in self.vehicles:
            open_for_this_direction = self._is_variable_open_for(vehicle.direction)
            lane_centers = UP_LANE_X if vehicle.direction == "up" else DOWN_LANE_X
            normal_center_x = lane_centers[vehicle.lane_idx]
            if not open_for_this_direction and vehicle.use_variable_lane:
                if self._can_rejoin_normal_lane(vehicle):
                    vehicle.use_variable_lane = False
                    vehicle.target_x = float(normal_center_x)
                    vehicle.lane_change_cooldown = max(vehicle.lane_change_cooldown, self.auto_lane_change_cooldown)
                else:
                    vehicle.target_x = float(VARIABLE_LANE_X)

            lateral_step = 4.2 if vehicle.use_variable_lane else 3.0
            if vehicle.x < vehicle.target_x - lateral_step:
                vehicle.x += int(lateral_step)
            elif vehicle.x > vehicle.target_x + lateral_step:
                vehicle.x -= int(lateral_step)
            else:
                vehicle.x = int(vehicle.target_x)

    def _headway_for_lane(self, vehicle: Vehicle, lane_idx: int) -> float:
        nearest_gap = float("inf")
        for other in self.vehicles:
            if other is vehicle:
                continue
            if other.direction != vehicle.direction:
                continue
            if other.use_variable_lane:
                continue
            if other.lane_idx != lane_idx:
                continue

            if vehicle.direction == "up":
                if other.y >= vehicle.y:
                    continue
                center_gap = vehicle.y - other.y
            else:
                if other.y <= vehicle.y:
                    continue
                center_gap = other.y - vehicle.y

            body_gap = center_gap - ((vehicle.height + other.height) * 0.5)
            nearest_gap = min(nearest_gap, body_gap)

        if nearest_gap == float("inf"):
            return 999.0
        return max(0.0, nearest_gap)

    def _can_change_to_lane(self, vehicle: Vehicle, target_lane_idx: int) -> bool:
        for other in self.vehicles:
            if other is vehicle:
                continue
            if other.direction != vehicle.direction:
                continue
            if other.use_variable_lane:
                continue
            if other.lane_idx != target_lane_idx:
                continue

            y_gap = abs(other.y - vehicle.y)
            min_gap = (other.height + vehicle.height) * 0.5 + 22
            if y_gap < min_gap:
                return False

        return True

    def _auto_lane_change(self):
        for vehicle in self.vehicles:
            if vehicle.lane_change_cooldown > 0:
                vehicle.lane_change_cooldown -= 1

        candidates = []
        for vehicle in self.vehicles:
            if vehicle.use_variable_lane:
                continue
            if vehicle.lane_change_cooldown > 0:
                continue
            if not (80 < vehicle.y < HEIGHT - 80):
                continue
            candidates.append(vehicle)

        random.shuffle(candidates)
        for vehicle in candidates:
            jam_mode = (vehicle.direction == "up" and self.up_congestion_force) or (
                vehicle.direction == "down" and self.down_congestion_force
            )

            current_gap = self._headway_for_lane(vehicle, vehicle.lane_idx)
            need_change = jam_mode or current_gap < 52.0
            if not need_change:
                continue

            adjacent_lanes = []
            if vehicle.lane_idx - 1 >= 0:
                adjacent_lanes.append(vehicle.lane_idx - 1)
            if vehicle.lane_idx + 1 < LANE_COUNT_PER_DIR:
                adjacent_lanes.append(vehicle.lane_idx + 1)

            best_lane = None
            best_gap = current_gap
            for lane_idx in adjacent_lanes:
                if not self._can_change_to_lane(vehicle, lane_idx):
                    continue

                lane_gap = self._headway_for_lane(vehicle, lane_idx)
                if lane_gap > best_gap + self.lane_change_gain_threshold:
                    best_lane = lane_idx
                    best_gap = lane_gap

            if best_lane is None:
                continue

            if abs(best_lane - vehicle.lane_idx) > self.max_lane_shift_per_change:
                continue

            trigger_prob = self.auto_lane_change_prob if jam_mode else (self.auto_lane_change_prob * 0.55)
            if random.random() > trigger_prob:
                continue

            vehicle.lane_idx = best_lane
            lane_centers = UP_LANE_X if vehicle.direction == "up" else DOWN_LANE_X
            vehicle.target_x = float(lane_centers[vehicle.lane_idx])
            vehicle.lane_change_cooldown = self.auto_lane_change_cooldown

            self.merge_events.append(
                MergeEvent(
                    direction=vehicle.direction,
                    y=vehicle.y,
                    ttl=max(10, int(self.merge_event_ttl * 0.7)),
                )
            )

    def _spawn(self):
        now = time.time()

        up_interval = self.base_spawn_interval_up
        down_interval = self.base_spawn_interval_down

        if self.up_congestion_force:
            up_interval = self.jam_spawn_interval
        if self.down_congestion_force:
            down_interval = self.jam_spawn_interval

        if now - self.last_spawn_up >= up_interval:
            self.vehicles.append(self._new_vehicle("up"))
            if self.up_congestion_force and random.random() < self.jam_burst_spawn_prob:
                self.vehicles.append(self._new_vehicle("up"))
            self.last_spawn_up = now

        if now - self.last_spawn_down >= down_interval:
            self.vehicles.append(self._new_vehicle("down"))
            if self.down_congestion_force and random.random() < self.jam_burst_spawn_prob:
                self.vehicles.append(self._new_vehicle("down"))
            self.last_spawn_down = now

    def _apply_car_following(self):
        up_by_lane = {i: [] for i in range(LANE_COUNT_PER_DIR)}
        down_by_lane = {i: [] for i in range(LANE_COUNT_PER_DIR)}
        up_by_lane["var"] = []
        down_by_lane["var"] = []

        for vehicle in self.vehicles:
            if vehicle.direction == "up":
                lane_key = "var" if vehicle.use_variable_lane else vehicle.lane_idx
                up_by_lane[lane_key].append(vehicle)
            else:
                lane_key = "var" if vehicle.use_variable_lane else vehicle.lane_idx
                down_by_lane[lane_key].append(vehicle)

        for lane_idx in up_by_lane:
            lane_vehicles = sorted(up_by_lane[lane_idx], key=lambda item: item.y)
            if lane_vehicles:
                lead = lane_vehicles[0]
                lead_target = lead.desired_speed * self.speed_recover_boost
                lead_accel = 0.42 if self.up_congestion_force else 0.95
                lead.speed = max(lead.speed, min(lead_target, lead.speed + lead_accel))
            for idx in range(len(lane_vehicles) - 1):
                front = lane_vehicles[idx]
                rear = lane_vehicles[idx + 1]
                gap = rear.y - front.y
                min_gap = (front.height + rear.height) * 0.5 + 12
                if gap < min_gap:
                    rear.y = front.y + min_gap
                    rear.speed = min(rear.speed, front.speed * 0.95)
                elif gap < min_gap + 24:
                    rear.speed = min(rear.speed, front.speed)
                elif gap > min_gap + (115 if self.up_congestion_force else 70):
                    recover_target = rear.desired_speed * self.speed_recover_boost
                    recover_step = 0.62 if self.up_congestion_force else 1.05
                    rear.speed = max(rear.speed, min(recover_target, rear.speed + recover_step))

        for lane_idx in down_by_lane:
            lane_vehicles = sorted(down_by_lane[lane_idx], key=lambda item: item.y, reverse=True)
            if lane_vehicles:
                lead = lane_vehicles[0]
                lead_target = lead.desired_speed * self.speed_recover_boost
                lead_accel = 0.42 if self.down_congestion_force else 0.95
                lead.speed = max(lead.speed, min(lead_target, lead.speed + lead_accel))
            for idx in range(len(lane_vehicles) - 1):
                front = lane_vehicles[idx]
                rear = lane_vehicles[idx + 1]
                gap = front.y - rear.y
                min_gap = (front.height + rear.height) * 0.5 + 12
                if gap < min_gap:
                    rear.y = front.y - min_gap
                    rear.speed = min(rear.speed, front.speed * 0.95)
                elif gap < min_gap + 24:
                    rear.speed = min(rear.speed, front.speed)
                elif gap > min_gap + (115 if self.down_congestion_force else 70):
                    recover_target = rear.desired_speed * self.speed_recover_boost
                    recover_step = 0.62 if self.down_congestion_force else 1.05
                    rear.speed = max(rear.speed, min(recover_target, rear.speed + recover_step))

    def _update_desired_speed(self):
        for vehicle in self.vehicles:
            speed_factor = 1.0

            # 정체 강제 시 기본적으로 느려지되, 가변차로로 진입한 차량은 회복 여지 부여
            if vehicle.direction == "up" and self.up_congestion_force:
                speed_factor *= 0.58
            if vehicle.direction == "down" and self.down_congestion_force:
                speed_factor *= 0.58

            if vehicle.use_variable_lane and self._is_variable_open_for(vehicle.direction):
                speed_factor *= 1.2

            target_speed = vehicle.desired_speed * speed_factor
            target_speed = max(1.2, min(target_speed, vehicle.desired_speed * 1.25))

            # 가속/감속을 분리해 자연스럽게 회복
            accel_step = 0.45 if (
                (vehicle.direction == "up" and self.up_congestion_force)
                or (vehicle.direction == "down" and self.down_congestion_force)
            ) else 0.7

            if vehicle.speed < target_speed:
                vehicle.speed = min(target_speed, vehicle.speed + accel_step)
            else:
                vehicle.speed = max(target_speed, vehicle.speed - 0.35)

    def _apply_merge_friction(self):
        merging_vehicles = [
            vehicle
            for vehicle in self.vehicles
            if vehicle.use_variable_lane
            and self._is_variable_open_for(vehicle.direction)
            and abs(vehicle.x - vehicle.target_x) > 2
        ]

        for merging in merging_vehicles:
            merging.speed = min(merging.speed, max(1.15, merging.desired_speed * 0.72))

            for other in self.vehicles:
                if other is merging:
                    continue
                if other.direction != merging.direction:
                    continue

                y_gap = abs(other.y - merging.y)
                x_gap = abs(other.x - merging.x)
                if y_gap > self.merge_influence_y or x_gap > self.merge_influence_x:
                    continue

                safe_floor = 0.85
                slowed = max(safe_floor, other.speed * self.merge_slowdown_factor)
                other.speed = min(other.speed, slowed)

        alive_events: List[MergeEvent] = []
        for event in self.merge_events:
            if event.ttl <= 0:
                continue

            for other in self.vehicles:
                if other.direction != event.direction:
                    continue

                if event.direction == "up":
                    # 상행은 y가 클수록 뒤차
                    if other.y < event.y:
                        continue
                    y_dist = other.y - event.y
                else:
                    # 하행은 y가 작을수록 뒤차
                    if other.y > event.y:
                        continue
                    y_dist = event.y - other.y

                if y_dist > self.merge_wave_y:
                    continue

                influence = 1.0 - (y_dist / max(self.merge_wave_y, 1))
                influence = max(0.0, min(1.0, influence))
                ttl_ratio = event.ttl / max(self.merge_event_ttl, 1)
                shock_strength = influence * ttl_ratio

                dynamic_factor = 1.0 - ((1.0 - self.merge_wave_slowdown) * shock_strength)
                safe_floor = 0.75
                other.speed = min(other.speed, max(safe_floor, other.speed * dynamic_factor))

            # 이벤트 전파: 소폭 위/아래로 이동해 쇼크웨이브처럼 보이게
            wave_step = 0.9 + 0.4 * math.sin((self.merge_event_ttl - event.ttl) * 0.35)
            if event.direction == "up":
                event.y += wave_step
            else:
                event.y -= wave_step

            event.ttl -= 1
            if event.ttl > 0:
                alive_events.append(event)

        self.merge_events = alive_events

    def _move(self):
        for vehicle in self.vehicles:
            speed_factor = 1.0
            if vehicle.direction == "up" and self.up_congestion_force:
                speed_factor *= 0.86
            if vehicle.direction == "down" and self.down_congestion_force:
                speed_factor *= 0.86
            if vehicle.use_variable_lane and self._is_variable_open_for(vehicle.direction):
                speed_factor *= 1.12

            if vehicle.direction == "up":
                vehicle.y -= vehicle.speed * speed_factor
            else:
                vehicle.y += vehicle.speed * speed_factor

        self.vehicles = [
            vehicle
            for vehicle in self.vehicles
            if -120 <= vehicle.y <= HEIGHT + 120
        ]

    def update(self):
        self._spawn()
        self._apply_variable_lane()
        self._auto_lane_change()
        self._update_desired_speed()
        self._apply_merge_friction()
        self._apply_car_following()
        self._move()

    def count_roi(self) -> tuple[int, int]:
        up_count = 0
        down_count = 0

        for vehicle in self.vehicles:
            center = vehicle.center()
            in_up = point_in_polygon(center, UP_ROI)
            in_down = point_in_polygon(center, DOWN_ROI)

            if in_up:
                up_count += 1
            if in_down:
                down_count += 1

            in_variable_strip = abs(center[0] - VARIABLE_LANE_X) <= self.variable_lane_half_width
            if not in_up and not in_down and in_variable_strip:
                if "상행 개방" in self.lane_state:
                    up_count += 1
                elif "하행 개방" in self.lane_state:
                    down_count += 1

        return up_count, down_count


def draw_road(frame):
    frame[:] = (42, 42, 42)

    cv2.rectangle(frame, (LEFT_ROAD_LEFT, 0), (LEFT_ROAD_RIGHT, HEIGHT), (58, 58, 58), -1)
    cv2.rectangle(frame, (RIGHT_ROAD_LEFT, 0), (RIGHT_ROAD_RIGHT, HEIGHT), (58, 58, 58), -1)
    cv2.rectangle(frame, (ROAD_CENTER_X - MEDIAN_WIDTH // 2, 0), (ROAD_CENTER_X + MEDIAN_WIDTH // 2, HEIGHT), (24, 80, 24), -1)
    cv2.rectangle(frame, (ROAD_CENTER_X - 21, 0), (ROAD_CENTER_X + 21, HEIGHT), (82, 82, 82), -1)
    cv2.line(frame, (ROAD_CENTER_X, 0), (ROAD_CENTER_X, HEIGHT), (245, 245, 0), 2, lineType=cv2.LINE_AA)

    for i in range(1, LANE_COUNT_PER_DIR):
        x = LEFT_ROAD_LEFT + i * LANE_WIDTH
        cv2.line(frame, (x, 0), (x, HEIGHT), (180, 180, 180), 1, lineType=cv2.LINE_AA)

    for i in range(1, LANE_COUNT_PER_DIR):
        x = RIGHT_ROAD_LEFT + i * LANE_WIDTH
        cv2.line(frame, (x, 0), (x, HEIGHT), (180, 180, 180), 1, lineType=cv2.LINE_AA)

    cv2.putText(frame, "UP (4 lanes)", (LEFT_ROAD_LEFT + 20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 240, 240), 2)
    cv2.putText(frame, "DOWN (4 lanes)", (RIGHT_ROAD_LEFT + 10, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 240, 240), 2)



def draw_vehicle(frame, vehicle: Vehicle):
    x1 = int(vehicle.x - vehicle.width // 2)
    y1 = int(vehicle.y - vehicle.height // 2)
    x2 = int(vehicle.x + vehicle.width // 2)
    y2 = int(vehicle.y + vehicle.height // 2)

    base_color = (0, 180, 255) if vehicle.direction == "up" else (255, 200, 0)
    color = (80, 255, 80) if vehicle.use_variable_lane else base_color
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.circle(frame, (int(vehicle.x), int(vehicle.y)), 4, color, -1)



def _to_display_lane_state(lane_state: str) -> str:
    if "상행 개방" in lane_state:
        return "Variable Lane: OPEN FOR UP"
    if "하행 개방" in lane_state:
        return "Variable Lane: OPEN FOR DOWN"
    if "중립/고정" in lane_state:
        return "Variable Lane: BOTH CONGESTED / HOLD"
    return "Variable Lane: CLOSED"


def draw_hud(frame, up_count: int, down_count: int, lane_state: str, fps: float, simulator: TrafficSimulator):
    up_color = (0, 0, 255) if up_count >= simulator.up_threshold else (0, 255, 0)
    down_color = (0, 0, 255) if down_count >= simulator.down_threshold else (0, 255, 0)

    cv2.putText(frame, f"UP ROI Count: {up_count} / Th={simulator.up_threshold}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.85, up_color, 2)
    cv2.putText(frame, f"DOWN ROI Count: {down_count} / Th={simulator.down_threshold}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.85, down_color, 2)

    lane_color = (0, 200, 255)
    if "상행" in lane_state:
        lane_color = (0, 180, 255)
    elif "하행" in lane_state:
        lane_color = (255, 180, 0)
    elif "닫힘" in lane_state:
        lane_color = (200, 200, 200)

    cv2.rectangle(frame, (15, 130), (920, 170), (25, 25, 25), -1)
    cv2.putText(frame, _to_display_lane_state(lane_state), (20, 158), cv2.FONT_HERSHEY_SIMPLEX, 0.82, lane_color, 2)

    if "상행 개방" in lane_state:
        cv2.putText(frame, "Variable Lane: UP", (860, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 180, 255), 2)
        cv2.arrowedLine(frame, (ROAD_CENTER_X, HEIGHT - 60), (ROAD_CENTER_X, 70), (0, 180, 255), 3, tipLength=0.04)
    elif "하행 개방" in lane_state:
        cv2.putText(frame, "Variable Lane: DOWN", (840, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 180, 0), 2)
        cv2.arrowedLine(frame, (ROAD_CENTER_X, 70), (ROAD_CENTER_X, HEIGHT - 60), (255, 180, 0), 3, tipLength=0.04)
    else:
        cv2.putText(frame, "Variable Lane: CLOSED", (830, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (190, 190, 190), 2)

    cv2.putText(frame, f"FPS: {fps:.1f}", (20, 198), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

    mode_text = f"Traffic Mode - UP:{'JAM' if simulator.up_congestion_force else 'NORMAL'} / DOWN:{'JAM' if simulator.down_congestion_force else 'NORMAL'}"
    cv2.putText(frame, mode_text, (20, HEIGHT - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)
    var_ctrl_text = "VarCtrl: MANUAL OFF" if simulator.force_variable_closed else "VarCtrl: AUTO"
    cv2.putText(frame, var_ctrl_text, (980, HEIGHT - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (180, 230, 255), 2)
    cv2.putText(frame, "Keys: 1=UP jam, 2=DOWN jam, 3=BOTH jam, 0=normal, v=toggle variable, q=quit", (20, HEIGHT - 58), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (220, 220, 220), 1)



def main():
    simulator = TrafficSimulator()

    window_name = "Traffic Simulator (UP/DOWN 4 lanes)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    prev_time = time.time()

    while True:
        simulator.update()

        frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        draw_road(frame)

        for vehicle in simulator.vehicles:
            draw_vehicle(frame, vehicle)

        up_count, down_count = simulator.count_roi()
        lane_state = simulator.update_lane_state(up_count, down_count)

        draw_polygon(frame, UP_ROI, color=(0, 165, 255), label="UP ROI")
        draw_polygon(frame, DOWN_ROI, color=(255, 200, 0), label="DOWN ROI")

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        draw_hud(frame, up_count, down_count, lane_state, fps, simulator)

        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("1"):
            simulator.up_congestion_force = not simulator.up_congestion_force
        elif key == ord("2"):
            simulator.down_congestion_force = not simulator.down_congestion_force
        elif key == ord("3"):
            simulator.up_congestion_force = True
            simulator.down_congestion_force = True
        elif key == ord("0"):
            simulator.up_congestion_force = False
            simulator.down_congestion_force = False
        elif key == ord("v"):
            simulator.toggle_variable_lane_force_closed()
        elif key in (ord("q"), 27):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
