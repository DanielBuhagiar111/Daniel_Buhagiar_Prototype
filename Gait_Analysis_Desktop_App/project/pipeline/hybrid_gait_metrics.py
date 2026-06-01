from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

Number = float

@dataclass
class _MetricSpec:
    out_key: str
    cam_key: str
    sen_key: str
    cam_conf_key: str
    sen_conf_key: str
    prefer: Optional[str] = None
    kind: str = "generic"


class HybridGaitMetrics:
    def __init__(
        self,
        *,
        min_conf_to_use: float = 0.15,
        strong_conf: float = 0.65,
        max_rel_diff_for_fusion: float = 0.25,
        max_abs_diff_step_time_ms: float = 120.0,
        max_abs_diff_stride_time_ms: float = 220.0,
        event_match_tolerance_ms: int = 500,
        cluster_gap_frames: int = 2,
    ) -> None:
        self.min_conf_to_use = float(min_conf_to_use)
        self.strong_conf = float(strong_conf)
        self.max_rel_diff_for_fusion = float(max_rel_diff_for_fusion)
        self.max_abs_diff_step_time_ms = float(max_abs_diff_step_time_ms)
        self.max_abs_diff_stride_time_ms = float(max_abs_diff_stride_time_ms)
        self.event_match_tolerance_ms = int(event_match_tolerance_ms)
        self.cluster_gap_frames = int(cluster_gap_frames)

        self._metric_specs: List[_MetricSpec] = [
            _MetricSpec(
                out_key="step_length_m",
                cam_key="step_length_m",
                sen_key="step_length_m",
                cam_conf_key="step_length_conf",
                sen_conf_key="step_length_conf",
                kind="generic",
            ),
            _MetricSpec(
                out_key="step_time_ms",
                cam_key="step_time_ms",
                sen_key="step_time_ms",
                cam_conf_key="step_time_conf",
                sen_conf_key="step_time_conf",
                kind="time_ms",
            ),
            _MetricSpec(
                out_key="cadence_spm",
                cam_key="cadence_spm",
                sen_key="cadence_spm",
                cam_conf_key="cadence_conf",
                sen_conf_key="cadence_conf",
                kind="generic",
            ),
            _MetricSpec(
                out_key="gait_speed_m_s",
                cam_key="gait_speed_m_s",
                sen_key="gait_speed_m_s",
                cam_conf_key="gait_speed_conf",
                sen_conf_key="gait_speed_conf",
                kind="generic",
            ),
            _MetricSpec(
                out_key="stride_length_m",
                cam_key="stride_length_m",
                sen_key="stride_length_m",
                cam_conf_key="stride_length_conf",
                sen_conf_key="stride_length_conf",
                kind="generic",
            ),
            _MetricSpec(
                out_key="stride_time_ms",
                cam_key="stride_time_ms",
                sen_key="stride_time_ms",
                cam_conf_key="stride_time_conf",
                sen_conf_key="stride_time_conf",
                kind="time_ms",
            ),
            _MetricSpec(
                out_key="vgrf_peak_BW",
                cam_key="vgrf_peak_BW",
                sen_key="vgrf_peak_BW",
                cam_conf_key="vgrf_conf",
                sen_conf_key="vgrf_conf",
                kind="impact",
                prefer="sensor",
            ),
        ]

    def fuse(self, camera: Dict[str, Any], sensor: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}

        for spec in self._metric_specs:
            cam_v = camera.get(spec.cam_key)
            sen_v = sensor.get(spec.sen_key)

            cam_c = float(camera.get(spec.cam_conf_key, 0.0) or 0.0)
            sen_c = float(sensor.get(spec.sen_conf_key, 0.0) or 0.0)

            cam_vn = self._as_float_or_none(cam_v)
            sen_vn = self._as_float_or_none(sen_v)

            cam_c = self._clamp01(cam_c)
            sen_c = self._clamp01(sen_c)

            if cam_vn is None and sen_vn is None:
                out[spec.out_key] = None
                out[f"{spec.out_key}_conf"] = 0.0
                continue

            if cam_vn is None:
                out[spec.out_key] = sen_vn
                out[f"{spec.out_key}_conf"] = sen_c
                continue

            if sen_vn is None:
                out[spec.out_key] = cam_vn
                out[f"{spec.out_key}_conf"] = cam_c
                continue

            if cam_c < self.min_conf_to_use and sen_c < self.min_conf_to_use:
                out[spec.out_key] = cam_vn if cam_c >= sen_c else sen_vn
                out[f"{spec.out_key}_conf"] = max(cam_c, sen_c)
                continue

            prefer = self._decide_prefer(
                metric=spec.out_key,
                kind=spec.kind,
                prefer=spec.prefer,
                camera_value=cam_vn,
                sensor_value=sen_vn,
                camera_conf=cam_c,
                sensor_conf=sen_c,
                camera=camera,
                sensor=sensor,
            )

            if prefer == "camera":
                out[spec.out_key] = cam_vn
                out[f"{spec.out_key}_conf"] = cam_c
                continue
            if prefer == "sensor":
                out[spec.out_key] = sen_vn
                out[f"{spec.out_key}_conf"] = sen_c
                continue

            if self._is_large_disagreement(spec.out_key, spec.kind, float(cam_vn), float(sen_vn)):
                if cam_c >= sen_c:
                    out[spec.out_key] = cam_vn
                    out[f"{spec.out_key}_conf"] = cam_c
                else:
                    out[spec.out_key] = sen_vn
                    out[f"{spec.out_key}_conf"] = sen_c
                continue

            fused_v, fused_c = self._weighted_fuse(float(cam_vn), cam_c, float(sen_vn), sen_c)
            out[spec.out_key] = fused_v
            out[f"{spec.out_key}_conf"] = fused_c

        out.pop("vgrf_peak_N", None)
        out.pop("vgrf_peak_N_conf", None)

        return out

    def _decide_prefer(
        self,
        *,
        metric: str,
        kind: str,
        prefer: Optional[str],
        camera_value: Optional[float],
        sensor_value: Optional[float],
        camera_conf: float,
        sensor_conf: float,
        camera: Dict[str, Any],
        sensor: Dict[str, Any],
    ) -> Optional[str]:
        if kind == "impact":
            if sensor_conf >= max(self.min_conf_to_use, 0.20) and sensor_conf > camera_conf:
                return "sensor"
            if camera_conf >= max(self.min_conf_to_use, 0.20) and camera_conf > sensor_conf:
                return "camera"

        if kind == "time_ms":
            if camera_conf >= self.strong_conf and sensor_conf < self.strong_conf:
                return "camera"
            if sensor_conf >= self.strong_conf and camera_conf < self.strong_conf:
                return "sensor"

        if prefer == "camera" and camera_value is not None and camera_conf >= self.min_conf_to_use:
            return "camera"
        if prefer == "sensor" and sensor_value is not None and sensor_conf >= self.min_conf_to_use:
            return "sensor"
        return None

    def _is_large_disagreement(self, metric: str, kind: str, a: float, b: float) -> bool:
        if kind == "time_ms":
            if metric == "step_time_ms":
                return abs(a - b) > self.max_abs_diff_step_time_ms
            if metric == "stride_time_ms":
                return abs(a - b) > self.max_abs_diff_stride_time_ms
            return abs(a - b) > self.max_abs_diff_step_time_ms

        denom = max(1e-9, (abs(a) + abs(b)) / 2.0)
        rel = abs(a - b) / denom
        return rel > self.max_rel_diff_for_fusion

    def _weighted_fuse(self, a: float, a_conf: float, b: float, b_conf: float) -> Tuple[float, float]:
        a_w = max(1e-9, float(a_conf))
        b_w = max(1e-9, float(b_conf))
        v = (a * a_w + b * b_w) / (a_w + b_w)
        c = self._combine_confidences(a_conf, b_conf)
        return float(v), float(c)

    def _combine_confidences(self, a: float, b: float) -> float:
        a = self._clamp01(a)
        b = self._clamp01(b)
        return self._clamp01(1.0 - (1.0 - a) * (1.0 - b))

    def _as_float_or_none(self, v: Any) -> Optional[float]:
        if v is None:
            return None
        try:
            return float(v)
        except Exception:
            return None

    def _clamp01(self, v: Any) -> float:
        try:
            x = float(v)
        except Exception:
            return 0.0
        if x < 0.0:
            return 0.0
        if x > 1.0:
            return 1.0
        return x