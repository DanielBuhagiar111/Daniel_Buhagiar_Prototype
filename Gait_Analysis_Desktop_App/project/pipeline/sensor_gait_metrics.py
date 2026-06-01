from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import math


class SensorGaitMetrics:
    def __init__(
        self,
        accel_sensor_name: str = "ACCEL",
        gravity_m_s2: float = 9.80665,
    ):
        self.accel_sensor_name = accel_sensor_name
        self.g = float(gravity_m_s2)

    def calculate_stats(
        self,
        phone_json: Dict[str, Any],
        *,
        k: Optional[float] = None,
        true_distance_m: Optional[float] = None,
        smooth_window: int = 7,
        min_step_interval_ms: int = 350,
        peak_prominence: Optional[float] = None,
        start_motion_a: float = 0.15,
        start_motion_frames: int = 6,
        group_events: bool = True,
        event_gap_ms: int = 250,
        min_event_cluster_len: int = 1,
        window_ms: int = 400,
        subtract_gravity: bool = False,
        conf_good_steps: int = 10,
        vgrf_window_ms: int = 60,
        vgrf_baseline_ms: int = 250,
        vgrf_use_smooth: bool = True,
        user_mass_kg: Optional[float] = None,
    ) -> Dict[str, Any]:
        t_ms, a_mag = self.extract_accel_magnitude(phone_json, subtract_gravity=subtract_gravity)
        if len(t_ms) < 10:
            return self._empty_stats()

        a_smooth = self.moving_average(a_mag, window=smooth_window)

        step_idx_raw, step_conf_raw = self.detect_steps_from_accel(
            t_ms,
            a_smooth,
            min_step_interval_ms=int(min_step_interval_ms),
            peak_prominence=peak_prominence,
            start_motion_a=float(start_motion_a),
            start_motion_frames=int(start_motion_frames),
        )
        if not step_idx_raw:
            return self._empty_stats()

        if group_events:
            step_idx = self.group_step_indices_by_time(
                t_ms=t_ms,
                a_mag=a_smooth,
                step_idx=step_idx_raw,
                gap_ms=int(event_gap_ms),
                min_cluster_len=int(min_event_cluster_len),
            )
            step_conf = self._step_conf_from_indices(t_ms, a_smooth, step_idx)
        else:
            step_idx = step_idx_raw
            step_conf = step_conf_raw

        n_steps = len(step_idx)
        if n_steps == 0:
            return self._empty_stats()

        step_times = [int(t_ms[i]) for i in step_idx]

        features = self.compute_weinberg_features(
            t_ms,
            a_smooth,
            step_idx,
            window_ms=int(window_ms),
        )

        used_default_k = False
        if k is None:
            if true_distance_m is not None and len(features) > 0:
                k_used = self.calibrate_weinberg_k(features, true_distance_m=float(true_distance_m))
            else:
                k_used = 0.4
                used_default_k = True
        else:
            k_used = float(k)

        step_lengths = [float(k_used) * float(f) for f in features]
        step_count = int(len(step_lengths))
        estimated_distance_m = float(sum(step_lengths))

        avg_step_length = self._mean(step_lengths)
        avg_step_time = self._avg_step_time_from_events(step_times)
        cadence = self.cadence_from_intervals(step_times)

        gait_speed_m_s = 0.0
        if avg_step_time > 1e-9:
            gait_speed_m_s = float(avg_step_length) / (float(avg_step_time) / 1000.0)

        stride_time_avg = self._stride_time_avg(step_times)
        stride_length_avg = self._stride_length_avg(step_lengths)

        base_conf = self._mean([float(c) for c in step_conf]) if step_conf else 0.0
        count_conf = self._count_factor(n_steps, n_good=int(conf_good_steps))
        overall_conf = self._clamp01(float(base_conf) * float(count_conf))

        step_intervals = [
            float(step_times[i] - step_times[i - 1])
            for i in range(1, len(step_times))
            if (step_times[i] - step_times[i - 1]) > 0
        ]
        dt_cv = self._cv(step_intervals) if step_intervals else 1.0
        len_cv = self._cv([float(x) for x in step_lengths]) if step_lengths else 1.0

        stride_intervals = [
            float(step_times[i + 2] - step_times[i])
            for i in range(0, len(step_times) - 2)
            if (step_times[i + 2] - step_times[i]) > 0
        ]
        stride_dt_cv = self._cv(stride_intervals) if stride_intervals else 1.0

        stride_lengths = [
            float(step_lengths[i] + step_lengths[i + 1])
            for i in range(0, len(step_lengths) - 1, 2)
        ]
        stride_len_cv = self._cv(stride_lengths) if stride_lengths else 1.0

        scale_conf = 0.45 if used_default_k else 1.0

        step_time_conf = self._clamp01(overall_conf * self._cv_to_conf(dt_cv, k=4.0))
        cadence_conf = self._clamp01(overall_conf * self._cv_to_conf(dt_cv, k=3.0))
        step_length_conf = self._clamp01(overall_conf * scale_conf * self._cv_to_conf(len_cv, k=6.0))
        gait_speed_conf = self._clamp01(
            overall_conf
            * scale_conf
            * math.sqrt(max(0.0, self._cv_to_conf(len_cv, k=6.0) * self._cv_to_conf(dt_cv, k=4.0)))
        )
        stride_time_conf = self._clamp01(overall_conf * self._cv_to_conf(stride_dt_cv, k=4.0)) if stride_time_avg > 0.0 else 0.0
        stride_length_conf = self._clamp01(
            overall_conf * scale_conf * self._cv_to_conf(stride_len_cv, k=6.0)
        ) if stride_length_avg > 0.0 else 0.0

        a_for_vgrf = a_smooth if vgrf_use_smooth else a_mag

        vgrf_peaks_accel, _, _, vgrf_step_conf = self._impact_metrics_for_events(
            t_ms=t_ms,
            a=a_for_vgrf,
            event_idx=step_idx,
            step_conf=step_conf,
            step_idx=step_idx,
            window_ms=int(vgrf_window_ms),
            baseline_ms=int(vgrf_baseline_ms),
        )

        vgrf_peaks_BW = [float(a) / max(1e-9, self.g) for a in vgrf_peaks_accel]
        avg_vgrf_BW = self.median(vgrf_peaks_BW) if vgrf_peaks_BW else 0.0

        vgrf_signal_conf = self._clamp01(self._mean(vgrf_step_conf)) if vgrf_step_conf else 0.0
        vgrf_cv = self._cv(vgrf_peaks_BW) if len(vgrf_peaks_BW) >= 3 else 1.0
        vgrf_conf = self._clamp01(overall_conf * vgrf_signal_conf * self._cv_to_conf(vgrf_cv, k=4.0))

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
            "weinberg_k_used": float(k_used),
            "used_default_k": bool(used_default_k),
        }

        out.pop("vgrf_peak_N", None)
        out.pop("vgrf_peak_N_conf", None)

        return out

    def extract_accel_magnitude(
        self,
        phone_json: Dict[str, Any],
        *,
        subtract_gravity: bool = False,
    ) -> Tuple[List[int], List[float]]:
        chunks = phone_json.get("chunks", {}) or {}
        samples_out: List[Tuple[int, float]] = []

        for _, chunk in chunks.items():
            for s in (chunk.get("samples", []) or []):
                if s.get("sensor") != self.accel_sensor_name:
                    continue
                t = s.get("wall_time_ms")
                x = s.get("x")
                y = s.get("y")
                z = s.get("z")
                if t is None or x is None or y is None or z is None:
                    continue

                mag = math.sqrt(float(x) ** 2 + float(y) ** 2 + float(z) ** 2)
                if subtract_gravity:
                    mag = max(0.0, mag - self.g)

                samples_out.append((int(t), float(mag)))

        samples_out.sort(key=lambda p: p[0])
        return [p[0] for p in samples_out], [p[1] for p in samples_out]

    def detect_steps_from_accel(
        self,
        t_ms: List[int],
        a_mag: List[float],
        *,
        min_step_interval_ms: int = 250,
        peak_prominence: Optional[float] = None,
        start_motion_a: float = 0.15,
        start_motion_frames: int = 6,
        window_frac: float = 0.70,
    ) -> Tuple[List[int], List[float]]:
        n = min(len(t_ms), len(a_mag))
        if n < 5:
            return [], []

        med = self.median(a_mag)
        mad = self.median([abs(v - med) for v in a_mag]) or 1e-6
        sigma = 1.4826 * mad

        if peak_prominence is None:
            peak_prominence = max(1.0 * sigma, 0.4)

        active = 0
        start_idx = 0
        for i in range(n):
            if abs(a_mag[i] - med) >= float(start_motion_a):
                active += 1
            else:
                active = 0
            if active >= int(start_motion_frames):
                start_idx = max(0, i - int(start_motion_frames))
                break

        candidates: List[int] = []
        for i in range(max(1, start_idx), n - 1):
            if a_mag[i] > a_mag[i - 1] and a_mag[i] >= a_mag[i + 1]:
                candidates.append(i)

        prom_list: List[Tuple[int, float]] = []
        for idx in candidates:
            prom = self._local_prominence(t_ms, a_mag, idx, neighborhood_ms=200)
            if prom >= float(peak_prominence):
                prom_list.append((idx, prom))

        if len(prom_list) < 1:
            return [], []

        prom_list.sort(key=lambda p: t_ms[p[0]])

        if len(prom_list) >= 2:
            cand_times = [t_ms[i] for i, _ in prom_list]
            cand_dts = [cand_times[i] - cand_times[i - 1] for i in range(1, len(cand_times))]
            cand_dts = [dt for dt in cand_dts if dt > 0]
            dt_med = self.median([float(dt) for dt in cand_dts]) if len(cand_dts) >= 2 else 0.0
        else:
            dt_med = 0.0

        window_ms = int(max(min_step_interval_ms, window_frac * dt_med)) if dt_med > 0 else int(min_step_interval_ms)

        steps: List[int] = []
        confs: List[float] = []

        j = 0
        while j < len(prom_list):
            i0, p0 = prom_list[j]
            t0 = t_ms[i0]

            best_i = i0
            best_p = p0

            k = j + 1
            while k < len(prom_list):
                ii, pp = prom_list[k]
                if (t_ms[ii] - t0) >= window_ms:
                    break
                if pp > best_p:
                    best_p = pp
                    best_i = ii
                k += 1

            steps.append(best_i)
            confs.append(self._prom_to_conf(best_p, sigma=sigma))
            j = k

        return steps, confs

    def _local_prominence(self, t_ms: List[int], a: List[float], idx: int, *, neighborhood_ms: int) -> float:
        t0 = t_ms[idx]

        left = idx
        while left > 0 and (t0 - t_ms[left]) <= neighborhood_ms:
            left -= 1

        right = idx
        while right < len(t_ms) - 1 and (t_ms[right] - t0) <= neighborhood_ms:
            right += 1

        left_min = min(a[left:idx]) if idx - left >= 2 else a[idx]
        right_min = min(a[idx + 1:right + 1]) if right - idx >= 2 else a[idx]
        base = max(left_min, right_min)
        return float(a[idx] - base)

    def _prom_to_conf(self, prom: float, *, sigma: float) -> float:
        denom = max(1e-6, 2.0 * sigma)
        x = float(prom) / denom
        return float(x / (1.0 + x))

    def group_step_indices_by_time(
        self,
        *,
        t_ms: List[int],
        a_mag: List[float],
        step_idx: List[int],
        gap_ms: int = 120,
        min_cluster_len: int = 1,
    ) -> List[int]:
        if not step_idx:
            return []

        idx = sorted(set(int(i) for i in step_idx if 0 <= int(i) < len(t_ms)), key=lambda i: t_ms[i])

        clusters: List[List[int]] = [[idx[0]]]
        for i in idx[1:]:
            if int(t_ms[i]) - int(t_ms[clusters[-1][-1]]) <= int(gap_ms):
                clusters[-1].append(i)
            else:
                clusters.append([i])

        clusters = [c for c in clusters if len(c) >= int(min_cluster_len)]
        if not clusters:
            return []

        reps: List[int] = []
        for c in clusters:
            best = max(c, key=lambda j: float(a_mag[j]))
            reps.append(int(best))

        reps.sort(key=lambda i: t_ms[i])
        return reps

    def compute_weinberg_features(
        self,
        t_ms: List[int],
        a_mag: List[float],
        step_indices: List[int],
        *,
        window_ms: int = 400,
    ) -> List[float]:
        if not step_indices:
            return []

        half = int(window_ms // 2)
        features: List[float] = []

        for idx in step_indices:
            t0 = t_ms[idx]

            l = idx
            while l > 0 and (t0 - t_ms[l]) <= half:
                l -= 1
            r = idx
            while r < len(t_ms) - 1 and (t_ms[r] - t0) <= half:
                r += 1

            seg = a_mag[l:r + 1]
            if len(seg) < 3:
                features.append(0.0)
                continue

            amax = max(seg)
            amin = min(seg)
            diff = max(0.0, float(amax - amin))
            features.append(diff ** 0.25)

        return features

    def calibrate_weinberg_k(self, features: List[float], *, true_distance_m: float) -> float:
        s = sum(float(f) for f in features)
        if s <= 1e-9:
            return 0.0
        return float(true_distance_m) / s

    def cadence_from_intervals(self, step_times_ms: List[int]) -> float:
        if len(step_times_ms) < 3:
            return 0.0

        dts = [int(step_times_ms[i] - step_times_ms[i - 1]) for i in range(1, len(step_times_ms))]
        dts = [dt for dt in dts if dt > 0]
        if len(dts) < 2:
            return 0.0

        dt_med = self.median([float(dt) for dt in dts])
        if dt_med <= 1e-9:
            return 0.0

        return float(60000.0 / dt_med)

    def _impact_metrics_for_events(
        self,
        *,
        t_ms: List[int],
        a: List[float],
        event_idx: List[int],
        step_conf: List[float],
        step_idx: List[int],
        window_ms: int,
        baseline_ms: int,
    ) -> Tuple[List[float], List[float], List[float], List[float]]:
        if not event_idx:
            return [], [], [], []

        step_idx_sorted = sorted([int(i) for i in step_idx if 0 <= i < len(t_ms)], key=lambda i: t_ms[i])

        peaks: List[float] = []
        peaks_g: List[float] = []
        impulses: List[float] = []
        confs: List[float] = []

        for e in event_idx:
            if e < 0 or e >= len(t_ms):
                continue

            t0 = int(t_ms[e])

            w_start_t = t0 - int(window_ms)
            w_end_t = t0 + int(window_ms)
            w_inds = self._indices_in_time_range(t_ms, w_start_t, w_end_t)
            if len(w_inds) < 2:
                continue

            b_start_t = t0 - int(baseline_ms)
            b_end_t = t0 - 10
            b_inds = self._indices_in_time_range(t_ms, b_start_t, b_end_t)
            baseline = self._mean([a[i] for i in b_inds]) if b_inds else self.median(a)

            peak = max(float(a[i]) for i in w_inds)
            peaks.append(float(peak))
            peaks_g.append(float(peak / max(1e-9, self.g)))

            imp = 0.0
            for ii in range(1, len(w_inds)):
                i_prev = w_inds[ii - 1]
                i_cur = w_inds[ii]
                dt = max(0.0, float(t_ms[i_cur] - t_ms[i_prev])) / 1000.0
                v_prev = max(0.0, float(a[i_prev] - baseline))
                v_cur = max(0.0, float(a[i_cur] - baseline))
                imp += 0.5 * (v_prev + v_cur) * dt
            impulses.append(float(imp))

            nearest_step_pos = self._nearest_index_by_time(t_ms, step_idx_sorted, t0)
            if nearest_step_pos is None:
                confs.append(0.0)
            else:
                try:
                    j = step_idx.index(nearest_step_pos)
                    c = float(step_conf[j]) if 0 <= j < len(step_conf) else 0.0
                except ValueError:
                    c = 0.0
                confs.append(self._clamp01(c))

        return peaks, peaks_g, impulses, confs

    def _indices_in_time_range(self, t_ms: List[int], start_t: int, end_t: int) -> List[int]:
        if not t_ms:
            return []
        if end_t < start_t:
            return []
        out: List[int] = []
        for i, t in enumerate(t_ms):
            if t < start_t:
                continue
            if t > end_t:
                break
            out.append(i)
        return out

    def _nearest_index_by_time(self, t_ms: List[int], idxs_sorted: List[int], target_t: int) -> Optional[int]:
        if not idxs_sorted:
            return None
        best = None
        best_dt = None
        for i in idxs_sorted:
            dt = abs(int(t_ms[i]) - int(target_t))
            if best_dt is None or dt < best_dt:
                best_dt = dt
                best = i
        return best

    def _step_conf_from_indices(self, t_ms: List[int], a_mag: List[float], idxs: List[int]) -> List[float]:
        if not idxs:
            return []

        med = self.median(a_mag)
        mad = self.median([abs(v - med) for v in a_mag]) or 1e-6
        sigma = 1.4826 * mad

        out: List[float] = []
        for i in idxs:
            if i <= 0 or i >= len(a_mag) - 1:
                out.append(0.0)
                continue
            prom = self._local_prominence(t_ms, a_mag, i, neighborhood_ms=200)
            out.append(self._prom_to_conf(prom, sigma=sigma))
        return out

    def _clamp01(self, x: float) -> float:
        return float(max(0.0, min(1.0, x)))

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

    def _cv_to_conf(self, cv: float, *, k: float) -> float:
        return self._clamp01(1.0 / (1.0 + float(k) * float(cv)))

    def moving_average(self, x: List[float], *, window: int) -> List[float]:
        if window <= 1 or len(x) < 3:
            return list(x)
        w = int(window)
        if w % 2 == 0:
            w += 1
        half = w // 2
        out: List[float] = []
        n = len(x)
        for i in range(n):
            a = max(0, i - half)
            b = min(n, i + half + 1)
            out.append(sum(x[a:b]) / (b - a))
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

    def _avg_step_time_from_events(self, step_times_ms: List[int]) -> float:
        if len(step_times_ms) < 2:
            return 0.0
        dt_sum = 0.0
        for i in range(1, len(step_times_ms)):
            dt_sum += float(step_times_ms[i] - step_times_ms[i - 1])
        return float(dt_sum / float(len(step_times_ms) - 1))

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

    def _count_factor(self, n: int, *, n_good: int = 10) -> float:
        if n <= 0:
            return 0.0
        return float(min(1.0, float(n) / float(max(1, n_good))))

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
            "weinberg_k_used": 0.0,
            "used_default_k": True,
        }