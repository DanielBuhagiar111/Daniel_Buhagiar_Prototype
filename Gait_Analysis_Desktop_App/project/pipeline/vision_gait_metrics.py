from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import math


class VisionGaitMetrics:
    def __init__(self, dataset_name: str = "coco_25", person_id_preference: str = "0"):
        self.dataset_name = dataset_name
        self.person_id_preference = person_id_preference

        self.nose_idx = 0

        self.left_hip_idx = 12
        self.right_hip_idx = 13

        self.left_knee_idx = 15
        self.right_knee_idx = 16

        self.left_ankle_idx = 17
        self.right_ankle_idx = 18

        self.left_big_toe_idx = 19
        self.left_heel_idx = 21

        self.right_big_toe_idx = 22
        self.right_heel_idx = 24

        self.g = 9.80665

    def calculate_stats(
        self,
        camera_json: Dict[str, Any],
        phone_json: Dict[str, Any],
        *,
        known_knee_to_ankle_m: Optional[float] = None,
        known_hip_to_knee_m: Optional[float] = None,
        meters_per_pixel: Optional[float] = None,
        axis: str = "x",
        min_conf: float = 0.35,
        smooth_window: int = 5,
        min_step_interval_ms: int = 350,
        frame_width: Optional[int] = None,
        frame_height: Optional[int] = None,
        heel_peak_prominence_px: float = 2.0,
        vgrf_window_ms: int = 60,
        vgrf_baseline_ms: int = 250,
        vgrf_use_smooth: bool = True,
        vgrf_pos_smooth_window: int = 5,
        user_mass_kg: Optional[float] = None,
    ) -> Dict[str, Any]:
        timing = camera_json.get("timing", {}) or {}
        cam_start_wall_ms = timing.get("start_wall_ms")
        if cam_start_wall_ms is None:
            frames0 = camera_json.get("frames", []) or []
            cam_start_wall_ms = frames0[0].get("wall_ms") if frames0 else None

        gait_sessions = phone_json.get("gait_sessions", {}) or {}
        if not gait_sessions:
            raise ValueError("phone_json missing gait_sessions")
        session = next(iter(gait_sessions.values()))
        phone_start_wall_ms = session.get("phone_start_wall_ms")

        if cam_start_wall_ms is None:
            raise ValueError("camera_json missing timing.start_wall_ms (and no frames[0].wall_ms fallback).")
        if phone_start_wall_ms is None:
            raise ValueError("phone_json missing gait_sessions[*].phone_start_wall_ms")

        wall_ms_h, l_heel_xy, r_heel_xy, l_heel_c, r_heel_c = self.extract_heels(camera_json)
        if len(wall_ms_h) < 5:
            return self._empty_stats()

        l_heel_xy_s = self.smooth_xy(l_heel_xy, window=smooth_window)
        r_heel_xy_s = self.smooth_xy(r_heel_xy, window=smooth_window)

        l_events = self.detect_steps_from_heel_y_peaks(
            wall_ms=wall_ms_h,
            heel_xy=l_heel_xy,
            heel_conf=l_heel_c,
            min_conf=min_conf,
            min_step_interval_ms=min_step_interval_ms,
            peak_prominence_px=heel_peak_prominence_px,
        )
        r_events = self.detect_steps_from_heel_y_peaks(
            wall_ms=wall_ms_h,
            heel_xy=r_heel_xy,
            heel_conf=r_heel_c,
            min_conf=min_conf,
            min_step_interval_ms=min_step_interval_ms,
            peak_prominence_px=heel_peak_prominence_px,
        )

        if meters_per_pixel is None:
            meters_per_pixel = self.estimate_meters_per_pixel_from_segments(
                camera_json=camera_json,
                known_knee_to_ankle_m=known_knee_to_ankle_m,
                known_hip_to_knee_m=known_hip_to_knee_m,
                min_conf=min_conf,
            )

        event_times_ms, step_px, step_conf = self.compute_step_lengths_from_heel_events(
            wall_ms=wall_ms_h,
            l_heel_xy=l_heel_xy_s,
            r_heel_xy=r_heel_xy_s,
            l_heel_c=l_heel_c,
            r_heel_c=r_heel_c,
            l_events=l_events,
            r_events=r_events,
            min_conf=min_conf,
            axis=axis,
            require_alternating=True,
        )

        n_steps = len(step_px)
        if n_steps == 0:
            return self._empty_stats()

        if meters_per_pixel is None:
            step_m = [0.0 for _ in step_px]
        else:
            step_m = [float(meters_per_pixel) * float(d) for d in step_px]

        step_count = int(len(step_m))
        estimated_distance_m = float(sum(step_m))

        avg_step_length = self._mean(step_m)
        avg_step_time = self._avg_step_time_from_events(event_times_ms)
        cadence = self.cadence_from_intervals(event_times_ms)

        gait_speed_m_s = 0.0
        if avg_step_time > 1e-9:
            gait_speed_m_s = float(avg_step_length) / (float(avg_step_time) / 1000.0)

        stride_time_avg = self._stride_time_avg(event_times_ms)
        stride_length_avg = self._stride_length_avg(step_m)

        base_conf = self._clamp01(self._mean([float(c) for c in step_conf]) if step_conf else 0.0)

        step_intervals = [
            float(event_times_ms[i] - event_times_ms[i - 1])
            for i in range(1, len(event_times_ms))
            if (event_times_ms[i] - event_times_ms[i - 1]) > 0
        ]
        dt_cv = self._cv(step_intervals) if step_intervals else 1.0

        len_cv = self._cv([float(x) for x in step_m]) if step_m else 1.0

        stride_intervals = [
            float(event_times_ms[i + 2] - event_times_ms[i])
            for i in range(0, len(event_times_ms) - 2)
            if (event_times_ms[i + 2] - event_times_ms[i]) > 0
        ]
        stride_dt_cv = self._cv(stride_intervals) if stride_intervals else 1.0

        stride_lengths = [float(step_m[i] + step_m[i + 1]) for i in range(0, len(step_m) - 1, 2)]
        stride_len_cv = self._cv(stride_lengths) if stride_lengths else 1.0

        scale_conf = 1.0 if meters_per_pixel is not None else 0.35

        step_time_conf = self._clamp01(base_conf * self._cv_to_conf(dt_cv, k=4.0))
        cadence_conf = self._clamp01(base_conf * self._cv_to_conf(dt_cv, k=3.0))
        step_length_conf = self._clamp01(base_conf * float(scale_conf) * self._cv_to_conf(len_cv, k=6.0))
        gait_speed_conf = self._clamp01(
            base_conf
            * float(scale_conf)
            * math.sqrt(max(0.0, self._cv_to_conf(len_cv, k=6.0) * self._cv_to_conf(dt_cv, k=4.0)))
        )
        stride_time_conf = self._clamp01(base_conf * self._cv_to_conf(stride_dt_cv, k=4.0)) if stride_time_avg > 0.0 else 0.0
        stride_length_conf = (
            self._clamp01(base_conf * float(scale_conf) * self._cv_to_conf(stride_len_cv, k=6.0))
            if stride_length_avg > 0.0
            else 0.0
        )

        if event_times_ms:
            l_vis = self._mean([float(c) for c in l_heel_c]) if l_heel_c else 0.0
            r_vis = self._mean([float(c) for c in r_heel_c]) if r_heel_c else 0.0
            use_right = r_vis >= l_vis

            heel_xy = r_heel_xy if use_right else l_heel_xy
            heel_c = r_heel_c if use_right else l_heel_c

            if vgrf_use_smooth:
                heel_xy_i = self.smooth_xy(heel_xy, window=int(max(1, vgrf_pos_smooth_window)))
            else:
                heel_xy_i = list(heel_xy)

            a_mag = self._second_derivative_mag_from_xy(
                t_ms=wall_ms_h,
                xy=heel_xy_i,
                meters_per_pixel=meters_per_pixel,
            )

            event_idx = [self._nearest_index_in_time(wall_ms_h, int(t)) for t in event_times_ms]
            event_idx = [i for i in event_idx if i is not None]

            a_peaks, _, _, event_q = self._impact_metrics_for_events_vision(
                t_ms=wall_ms_h,
                a_mag=a_mag,
                event_idx=[int(i) for i in event_idx],
                event_conf=heel_c,
                window_ms=int(vgrf_window_ms),
                baseline_ms=int(vgrf_baseline_ms),
            )

            vgrf_peaks_BW = [float(a) / max(1e-9, self.g) for a in a_peaks]
            avg_vgrf_BW = self.median(vgrf_peaks_BW) if vgrf_peaks_BW else 0.0

            signal_conf = self._clamp01(self._mean(event_q)) if event_q else 0.0
            vgrf_cv = self._cv(vgrf_peaks_BW) if len(vgrf_peaks_BW) >= 3 else 1.0
            vgrf_conf = self._clamp01(base_conf * float(scale_conf) * signal_conf * self._cv_to_conf(vgrf_cv, k=4.0))
        else:
            avg_vgrf_BW = 0.0
            vgrf_conf = 0.0

        out = {
            "step_length_m": float(avg_step_length),
            "step_length_conf": float(step_length_conf),
            "step_time_ms": float(avg_step_time),
            "step_time_conf": float(step_time_conf),
            "cadence_spm": float(cadence),
            "cadence_conf": float(cadence_conf),
            "gait_speed_m_s": float(gait_speed_m_s),
            "gait_speed_conf": float(gait_speed_conf),
            "stride_length_m": float(stride_length_avg),
            "stride_length_conf": float(stride_length_conf),
            "stride_time_ms": float(stride_time_avg),
            "stride_time_conf": float(stride_time_conf),
            "vgrf_peak_BW": float(avg_vgrf_BW),
            "vgrf_conf": float(vgrf_conf),
            "step_count": int(step_count),
            "estimated_distance_m": float(estimated_distance_m),
        }

        out.pop("vgrf_peak_N", None)
        out.pop("vgrf_peak_N_conf", None)

        return out

    def pick_person_id(self, kp_block: Dict[str, Any]) -> str:
        if self.person_id_preference in kp_block:
            return self.person_id_preference
        keys = list(kp_block.keys())
        return keys[0] if keys else self.person_id_preference

    def safe_joint(self, joints: List[Any], idx: int) -> Tuple[float, float, float]:
        if 0 <= idx < len(joints):
            j = joints[idx]
            if isinstance(j, (list, tuple)) and len(j) >= 3:
                y, x, c = float(j[0]), float(j[1]), float(j[2])
                return x, y, c
        return 0.0, 0.0, 0.0

    def _segment_length_px(
        self,
        joints: List[Any],
        idx_a: int,
        idx_b: int,
        min_conf: float,
    ) -> Optional[float]:
        a = self.safe_joint(joints, idx_a)
        b = self.safe_joint(joints, idx_b)

        if a[2] < min_conf or b[2] < min_conf:
            return None

        dx = float(a[0] - b[0])
        dy = float(a[1] - b[1])
        d = math.sqrt(dx * dx + dy * dy)

        if d <= 1e-6:
            return None
        return d

    def extract_heels(
        self,
        camera_json: Dict[str, Any],
    ) -> Tuple[List[int], List[Tuple[float, float]], List[Tuple[float, float]], List[float], List[float]]:
        frames = camera_json.get("frames", []) or []
        wall_ms: List[int] = []
        l_xy: List[Tuple[float, float]] = []
        r_xy: List[Tuple[float, float]] = []
        l_c: List[float] = []
        r_c: List[float] = []

        for f in frames:
            wm = f.get("wall_ms")
            if wm is None:
                continue

            kp_block = f.get("keypoints", {}) or {}
            pid = self.pick_person_id(kp_block)
            joints = kp_block.get(pid)
            if not joints or not isinstance(joints, list):
                continue

            l = self.safe_joint(joints, self.left_heel_idx)
            r = self.safe_joint(joints, self.right_heel_idx)

            wall_ms.append(int(wm))
            l_xy.append((l[0], l[1]))
            r_xy.append((r[0], r[1]))
            l_c.append(l[2])
            r_c.append(r[2])

        return wall_ms, l_xy, r_xy, l_c, r_c

    def detect_steps_from_heel_y_peaks(
        self,
        *,
        wall_ms: List[int],
        heel_xy: List[Tuple[float, float]],
        heel_conf: List[float],
        min_conf: float = 0.35,
        min_step_interval_ms: int = 350,
        peak_prominence_px: float = 2.0,
        start_motion_px: float = 3.5,
        start_motion_frames: int = 3,
    ) -> List[int]:
        n = min(len(wall_ms), len(heel_xy), len(heel_conf))
        if n < 5:
            return []

        y: List[Optional[float]] = [heel_xy[i][1] if heel_conf[i] >= min_conf else None for i in range(n)]

        motion_count = 0
        start_idx = 0
        prev_y: Optional[float] = None

        for i in range(n):
            if y[i] is None:
                continue
            if prev_y is None:
                prev_y = y[i]
                start_idx = i
                continue

            dy = abs(y[i] - prev_y)
            prev_y = y[i]

            if dy >= float(start_motion_px):
                motion_count += 1
            else:
                motion_count = 0

            if motion_count >= int(start_motion_frames):
                start_idx = max(0, i - int(start_motion_frames))
                break

        candidates: List[int] = []
        for i in range(max(1, start_idx), n - 1):
            if y[i] is None or y[i - 1] is None or y[i + 1] is None:
                continue

            if y[i] >= y[i - 1] and y[i] >= y[i + 1]:
                prom = y[i] - min(y[i - 1], y[i + 1])
                if prom >= float(peak_prominence_px):
                    candidates.append(i)

        peaks: List[int] = []
        last_t: Optional[int] = None
        for idx in candidates:
            t = int(wall_ms[idx])
            if last_t is None or (t - last_t) >= int(min_step_interval_ms):
                peaks.append(idx)
                last_t = t
            else:
                prev = peaks[-1]
                if y[idx] is not None and y[prev] is not None and y[idx] > y[prev]:
                    peaks[-1] = idx
                    last_t = t

        return peaks

    def compute_step_lengths_from_heel_events(
        self,
        *,
        wall_ms: List[int],
        l_heel_xy: List[Tuple[float, float]],
        r_heel_xy: List[Tuple[float, float]],
        l_heel_c: List[float],
        r_heel_c: List[float],
        l_events: List[int],
        r_events: List[int],
        min_conf: float = 0.35,
        axis: str = "x",
        require_alternating: bool = True,
    ) -> Tuple[List[int], List[float], List[float]]:
        ax_i = 0 if axis.lower().strip() == "x" else 1
        events: List[Tuple[int, str, float, float]] = []

        for idx in l_events:
            if 0 <= idx < len(wall_ms) and l_heel_c[idx] >= min_conf:
                events.append((int(wall_ms[idx]), "L", float(l_heel_xy[idx][ax_i]), float(l_heel_c[idx])))

        for idx in r_events:
            if 0 <= idx < len(wall_ms) and r_heel_c[idx] >= min_conf:
                events.append((int(wall_ms[idx]), "R", float(r_heel_xy[idx][ax_i]), float(r_heel_c[idx])))

        events.sort(key=lambda e: e[0])
        if len(events) < 2:
            return [], [], []

        event_times_ms: List[int] = [int(events[0][0])]
        step_px: List[float] = []
        step_conf: List[float] = []

        prev_t, prev_foot, prev_pos, prev_c = events[0]

        for t, foot, pos, c in events[1:]:
            if require_alternating and foot == prev_foot:
                continue

            d = abs(pos - prev_pos)
            event_times_ms.append(int(t))
            step_px.append(float(d))
            step_conf.append(float(0.5 * (prev_c + c)))

            prev_t, prev_foot, prev_pos, prev_c = t, foot, pos, c

        return event_times_ms, step_px, step_conf

    def estimate_meters_per_pixel_from_segments(
        self,
        *,
        camera_json: Dict[str, Any],
        known_knee_to_ankle_m: Optional[float] = None,
        known_hip_to_knee_m: Optional[float] = None,
        min_conf: float = 0.35,
    ) -> Optional[float]:
        frames = camera_json.get("frames", []) or []
        scales: List[float] = []

        for f in frames:
            kp_block = f.get("keypoints", {}) or {}
            pid = self.pick_person_id(kp_block)
            joints = kp_block.get(pid)
            if not joints or not isinstance(joints, list):
                continue

            if known_knee_to_ankle_m is not None:
                l_shank_px = self._segment_length_px(
                    joints, self.left_knee_idx, self.left_ankle_idx, min_conf
                )
                r_shank_px = self._segment_length_px(
                    joints, self.right_knee_idx, self.right_ankle_idx, min_conf
                )

                if l_shank_px is not None and l_shank_px > 10.0:
                    scales.append(float(known_knee_to_ankle_m) / float(l_shank_px))
                if r_shank_px is not None and r_shank_px > 10.0:
                    scales.append(float(known_knee_to_ankle_m) / float(r_shank_px))

            if known_hip_to_knee_m is not None:
                l_thigh_px = self._segment_length_px(
                    joints, self.left_hip_idx, self.left_knee_idx, min_conf
                )
                r_thigh_px = self._segment_length_px(
                    joints, self.right_hip_idx, self.right_knee_idx, min_conf
                )

                if l_thigh_px is not None and l_thigh_px > 10.0:
                    scales.append(float(known_hip_to_knee_m) / float(l_thigh_px))
                if r_thigh_px is not None and r_thigh_px > 10.0:
                    scales.append(float(known_hip_to_knee_m) / float(r_thigh_px))

        if len(scales) < 5:
            return None

        scale_med = self.median(scales)
        if scale_med <= 1e-9:
            return None
        return float(scale_med)

    def _nearest_index_in_time(self, t_ms: List[int], target_t: int) -> Optional[int]:
        if not t_ms:
            return None
        best_i = None
        best_dt = None
        for i, t in enumerate(t_ms):
            dt = abs(int(t) - int(target_t))
            if best_dt is None or dt < best_dt:
                best_dt = dt
                best_i = i
        return best_i

    def _second_derivative_mag_from_xy(
        self,
        *,
        t_ms: List[int],
        xy: List[Tuple[float, float]],
        meters_per_pixel: Optional[float] = None,
    ) -> List[float]:
        n = min(len(t_ms), len(xy))
        if n < 3:
            return [0.0] * n

        scale = float(meters_per_pixel) if meters_per_pixel is not None else 1.0
        xs = [float(xy[i][0]) * scale for i in range(n)]
        ys = [float(xy[i][1]) * scale for i in range(n)]

        vx = [0.0] * n
        vy = [0.0] * n
        for i in range(1, n - 1):
            dt = max(1e-6, (float(t_ms[i + 1] - t_ms[i - 1])) / 1000.0)
            vx[i] = (xs[i + 1] - xs[i - 1]) / dt
            vy[i] = (ys[i + 1] - ys[i - 1]) / dt

        ax = [0.0] * n
        ay = [0.0] * n
        for i in range(1, n - 1):
            dt = max(1e-6, (float(t_ms[i + 1] - t_ms[i - 1])) / 1000.0)
            ax[i] = (vx[i + 1] - vx[i - 1]) / dt
            ay[i] = (vy[i + 1] - vy[i - 1]) / dt

        return [math.sqrt(ax[i] ** 2 + ay[i] ** 2) for i in range(n)]

    def _indices_in_time_range(self, t_ms: List[int], start_t: int, end_t: int) -> List[int]:
        if not t_ms or end_t < start_t:
            return []
        out: List[int] = []
        for i, t in enumerate(t_ms):
            if t < start_t:
                continue
            if t > end_t:
                break
            out.append(i)
        return out

    def _impact_metrics_for_events_vision(
        self,
        *,
        t_ms: List[int],
        a_mag: List[float],
        event_idx: List[int],
        event_conf: List[float],
        window_ms: int,
        baseline_ms: int,
    ) -> Tuple[List[float], List[float], List[float], List[float]]:
        if not event_idx:
            return [], [], [], []

        peaks: List[float] = []
        peaks_g: List[float] = []
        impulses: List[float] = []
        event_q: List[float] = []

        for e in event_idx:
            if e < 0 or e >= len(t_ms):
                continue

            t0 = int(t_ms[e])

            w_inds = self._indices_in_time_range(t_ms, t0 - int(window_ms), t0 + int(window_ms))
            if len(w_inds) < 2:
                continue

            b_inds = self._indices_in_time_range(t_ms, t0 - int(baseline_ms), t0 - 10)
            baseline = self._mean([a_mag[i] for i in b_inds]) if b_inds else self.median(a_mag)

            peak = max(float(a_mag[i]) for i in w_inds)
            peaks.append(float(peak))
            peaks_g.append(float(peak / max(1e-9, self.g)))

            imp = 0.0
            for k in range(1, len(w_inds)):
                i_prev = w_inds[k - 1]
                i_cur = w_inds[k]
                dt = max(0.0, float(t_ms[i_cur] - t_ms[i_prev])) / 1000.0
                v_prev = max(0.0, float(a_mag[i_prev] - baseline))
                v_cur = max(0.0, float(a_mag[i_cur] - baseline))
                imp += 0.5 * (v_prev + v_cur) * dt
            impulses.append(float(imp))

            q = self._mean([float(event_conf[i]) for i in w_inds if 0 <= i < len(event_conf)])
            event_q.append(self._clamp01(q))

        return peaks, peaks_g, impulses, event_q

    def smooth_xy(self, xy: List[Tuple[float, float]], *, window: int) -> List[Tuple[float, float]]:
        if window <= 1 or len(xy) < 3:
            return list(xy)
        w = int(window)
        if w % 2 == 0:
            w += 1
        half = w // 2

        out: List[Tuple[float, float]] = []
        n = len(xy)
        for i in range(n):
            a = max(0, i - half)
            b = min(n, i + half + 1)
            sx = 0.0
            sy = 0.0
            for j in range(a, b):
                sx += xy[j][0]
                sy += xy[j][1]
            denom = float(b - a)
            out.append((sx / denom, sy / denom))
        return out

    def median(self, x: List[float]) -> float:
        if not x:
            return 0.0
        xs = sorted(float(v) for v in x)
        n = len(xs)
        mid = n // 2
        if n % 2 == 1:
            return xs[mid]
        return 0.5 * (xs[mid - 1] + xs[mid])

    def _mean(self, x: List[float]) -> float:
        return float(sum(x) / len(x)) if x else 0.0

    def _variance(self, x: List[float]) -> float:
        if not x:
            return 0.0
        m = self._mean(x)
        return float(sum((float(v) - m) ** 2 for v in x) / len(x))

    def _std(self, x: List[float]) -> float:
        return math.sqrt(self._variance(x))

    def _cv(self, x: List[float]) -> float:
        m = abs(self._mean(x))
        if m < 1e-9:
            return 1.0
        return float(self._std(x) / m)

    def _clamp01(self, x: float) -> float:
        return float(max(0.0, min(1.0, x)))

    def _cv_to_conf(self, cv: float, *, k: float) -> float:
        return self._clamp01(1.0 / (1.0 + float(k) * float(cv)))

    def _avg_step_time_from_events(self, step_times_ms: List[int]) -> float:
        if len(step_times_ms) < 2:
            return 0.0
        dt_sum = 0.0
        for i in range(1, len(step_times_ms)):
            dt_sum += float(step_times_ms[i] - step_times_ms[i - 1])
        return float(dt_sum / float(len(step_times_ms) - 1))

    def cadence_from_intervals(self, step_times_ms: List[int]) -> float:
        if len(step_times_ms) < 3:
            return 0.0

        dts = [step_times_ms[i] - step_times_ms[i - 1] for i in range(1, len(step_times_ms))]
        dts = [dt for dt in dts if dt > 0]
        if len(dts) < 2:
            return 0.0

        dt_med = self.median([float(dt) for dt in dts])
        if dt_med <= 1e-9:
            return 0.0

        return float(60000.0 / dt_med)

    def _stride_time_avg(self, step_times_ms: List[int]) -> float:
        if len(step_times_ms) < 3:
            return 0.0
        stride_times: List[float] = []
        for i in range(0, len(step_times_ms) - 2):
            stride_times.append(float(step_times_ms[i + 2] - step_times_ms[i]))
        return self._mean(stride_times)

    def _stride_length_avg(self, step_lengths_m: List[float]) -> float:
        if len(step_lengths_m) < 2:
            return 0.0
        stride_lengths: List[float] = []
        for i in range(0, len(step_lengths_m) - 1, 2):
            stride_lengths.append(float(step_lengths_m[i] + step_lengths_m[i + 1]))
        return self._mean(stride_lengths)

    def _empty_stats(self) -> Dict[str, Any]:
        return {
            "step_length_m": 0.0,
            "step_length_conf": 0.0,
            "step_time_ms": 0.0,
            "step_time_conf": 0.0,
            "cadence_spm": 0.0,
            "cadence_conf": 0.0,
            "gait_speed_m_s": 0.0,
            "gait_speed_conf": 0.0,
            "stride_length_m": 0.0,
            "stride_length_conf": 0.0,
            "stride_time_ms": 0.0,
            "stride_time_conf": 0.0,
            "vgrf_peak_BW": 0.0,
            "vgrf_conf": 0.0,
            "step_count": 0,
            "estimated_distance_m": 0.0,
        }