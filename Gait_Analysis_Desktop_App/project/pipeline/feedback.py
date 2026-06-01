from __future__ import annotations

from typing import Dict, Any, Optional


class GaitFeedbackGenerator:
    # Healthy adult normative ranges (18–60 years) [3]
    STEP_LENGTH_RANGE = (0.55, 0.85)   # m
    CADENCE_RANGE = (95.0, 120.0)      # steps/min
    GAIT_SPEED_RANGE = (1.0, 1.6)      # m/s

    # Healthy adult normative ranges (20–59 years) [4]
    STRIDE_LENGTH_RANGE = (1.35, 1.65)  # m
    STRIDE_TIME_RANGE = (0.98, 1.14)    # s (Cycle Duration)
    STEP_TIME_RANGE = (0.49, 0.57)      # s

    # Healthy young adults (18–35 years) [10]
    VGRF_PEAK_BW_RANGE = (1.10, 1.35)   # BW

    SLIGHT_THRESHOLD = 0.05  
    MIN_CONF_FOR_FEEDBACK = 0.15

    @classmethod
    def _level(cls, value: float, lo: float, hi: float) -> str:
        if lo <= value <= hi:
            return "good"
        if value < lo:
            dev = (lo - value) / lo
            return "slightly low" if dev <= cls.SLIGHT_THRESHOLD else "low"
        dev = (value - hi) / hi
        return "slightly high" if dev <= cls.SLIGHT_THRESHOLD else "high"

    @staticmethod
    def _fmt_range(lo: float, hi: float, unit: str) -> str:
        return f"({lo:.2f}–{hi:.2f} {unit})"

    @classmethod
    def _make_message(cls, value: float, lo: float, hi: float, unit: str, name: str) -> str:
        level = cls._level(value, lo, hi)
        rr = cls._fmt_range(lo, hi, unit)

        if level == "good":
            return f"{name} of {value:.2f} {unit} is within the healthy adult reference range {rr}. Keep it up."
        if level == "slightly low":
            return f"{name} of {value:.2f} {unit} is slightly below the healthy adult reference range {rr}. Slightly increase {name.lower()}."
        if level == "low":
            return f"{name} of {value:.2f} {unit} is below the healthy adult reference range {rr}. Increase {name.lower()}."
        if level == "slightly high":
            return f"{name} of {value:.2f} {unit} is slightly above the healthy adult reference range {rr}. Slightly decrease {name.lower()}."
        return f"{name} of {value:.2f} {unit} is above the healthy adult reference range {rr}. Decrease {name.lower()}."

    @classmethod
    def _make_vgrf_message(cls, value: float, lo: float, hi: float) -> str:
        level = cls._level(value, lo, hi)
        rr = cls._fmt_range(lo, hi, "BW")
        name = "Estimated Peak vGRF (proxy)"

        if level == "good":
            return f"{name} of {value:.2f} BW is within the healthy adult reference range {rr}. Keep it up."
        if level in ("slightly low", "low"):
            return f"{name} of {value:.2f} BW is below the healthy adult reference range {rr}. Walk at your normal pace and retest."
        if level == "slightly high":
            return f"{name} of {value:.2f} BW is slightly above the healthy adult reference range {rr}. Aim for a softer foot strike."
        return f"{name} of {value:.2f} BW is above the healthy adult reference range {rr}. Reduce impact with a softer foot strike."

    @classmethod
    def _make_time_message(cls, value_s: float, lo: float, hi: float, name: str) -> str:
        level = cls._level(value_s, lo, hi)
        rr = cls._fmt_range(lo, hi, "s")

        if level == "good":
            return f"{name} of {value_s:.2f} s is within the healthy adult reference range {rr}. Keep it up."
        if level == "slightly low":
            return f"{name} of {value_s:.2f} s is slightly below the healthy adult reference range {rr}. Slightly slow your rhythm."
        if level == "low":
            return f"{name} of {value_s:.2f} s is below the healthy adult reference range {rr}. Slow your rhythm."
        if level == "slightly high":
            return f"{name} of {value_s:.2f} s is slightly above the healthy adult reference range {rr}. Slightly speed up your rhythm."
        return f"{name} of {value_s:.2f} s is above the healthy adult reference range {rr}. Speed up your rhythm."

    @classmethod
    def _make_speed_message(cls, value: float, lo: float, hi: float) -> str:
        level = cls._level(value, lo, hi)
        rr = cls._fmt_range(lo, hi, "m/s")
        name = "Gait speed"

        if level == "good":
            return f"{name} of {value:.2f} m/s is within the healthy adult reference range {rr}. Keep it up."
        if level == "slightly low":
            return f"{name} of {value:.2f} m/s is slightly below the healthy adult reference range {rr}. Walk slightly faster."
        if level == "low":
            return f"{name} of {value:.2f} m/s is below the healthy adult reference range {rr}. Walk faster."
        if level == "slightly high":
            return f"{name} of {value:.2f} m/s is slightly above the healthy adult reference range {rr}. Walk slightly slower."
        return f"{name} of {value:.2f} m/s is above the healthy adult reference range {rr}. Walk slower."

    @classmethod
    def _make_cadence_message(cls, value: float, lo: float, hi: float) -> str:
        level = cls._level(value, lo, hi)
        rr = cls._fmt_range(lo, hi, "steps/min")
        name = "Cadence"

        if level == "good":
            return f"{name} of {value:.1f} steps/min is within the healthy adult reference range {rr}. Keep it up."
        if level == "slightly low":
            return f"{name} of {value:.1f} steps/min is slightly below the healthy adult reference range {rr}. Slightly increase cadence."
        if level == "low":
            return f"{name} of {value:.1f} steps/min is below the healthy adult reference range {rr}. Increase cadence."
        if level == "slightly high":
            return f"{name} of {value:.1f} steps/min is slightly above the healthy adult reference range {rr}. Slightly decrease cadence."
        return f"{name} of {value:.1f} steps/min is above the healthy adult reference range {rr}. Decrease cadence."

    @classmethod
    def generate_feedback(cls, hybrid_payload: Dict[str, Any]) -> Dict[str, Any]:
        feedback: Dict[str, Any] = {}

        def get_num(key: str) -> Optional[float]:
            v = hybrid_payload.get(key)
            return float(v) if isinstance(v, (int, float)) else None

        def get_conf(key: str) -> float:
            c = hybrid_payload.get(f"{key}_conf", 1.0)
            return float(c) if isinstance(c, (int, float)) else 1.0

        def unavailable() -> str:
            return "Result unavailable (low confidence). Please retest."

        def msg_or_unavailable(*, value_ok: bool, conf_ok: bool, make: callable) -> str:
            if (not conf_ok) or (not value_ok):
                return unavailable()
            return make()

        v = get_num("step_length_m")
        c = get_conf("step_length_m")
        feedback["step_length_message"] = msg_or_unavailable(
            value_ok=(v is not None and v > 0.0),
            conf_ok=(c >= cls.MIN_CONF_FOR_FEEDBACK),
            make=lambda: cls._make_message(v, *cls.STEP_LENGTH_RANGE, "m", "Step length"),
        )

        v = get_num("cadence_spm")
        c = get_conf("cadence_spm")
        feedback["cadence_message"] = msg_or_unavailable(
            value_ok=(v is not None and v > 0.0),
            conf_ok=(c >= cls.MIN_CONF_FOR_FEEDBACK),
            make=lambda: cls._make_cadence_message(v, *cls.CADENCE_RANGE),
        )

        v = get_num("gait_speed_m_s")
        c = get_conf("gait_speed_m_s")
        feedback["gait_speed_message"] = msg_or_unavailable(
            value_ok=(v is not None and v > 0.0),
            conf_ok=(c >= cls.MIN_CONF_FOR_FEEDBACK),
            make=lambda: cls._make_speed_message(v, *cls.GAIT_SPEED_RANGE),
        )

        v = get_num("stride_length_m")
        c = get_conf("stride_length_m")
        feedback["stride_length_message"] = msg_or_unavailable(
            value_ok=(v is not None and v > 0.0),
            conf_ok=(c >= cls.MIN_CONF_FOR_FEEDBACK),
            make=lambda: cls._make_message(v, *cls.STRIDE_LENGTH_RANGE, "m", "Stride length"),
        )

        v_ms = get_num("stride_time_ms")
        c = get_conf("stride_time_ms")
        feedback["stride_time_message"] = msg_or_unavailable(
            value_ok=(v_ms is not None and v_ms > 0.0),
            conf_ok=(c >= cls.MIN_CONF_FOR_FEEDBACK),
            make=lambda: cls._make_time_message((v_ms / 1000.0), *cls.STRIDE_TIME_RANGE, "Stride time"),
        )

        v_ms = get_num("step_time_ms")
        c = get_conf("step_time_ms")
        feedback["step_time_message"] = msg_or_unavailable(
            value_ok=(v_ms is not None and v_ms > 0.0),
            conf_ok=(c >= cls.MIN_CONF_FOR_FEEDBACK),
            make=lambda: cls._make_time_message((v_ms / 1000.0), *cls.STEP_TIME_RANGE, "Step time"),
        )

        v = get_num("vgrf_peak_BW")
        c = get_conf("vgrf_peak_BW")
        feedback["vgrf_peak_BW_message"] = msg_or_unavailable(
            value_ok=(v is not None and v > 0.0),
            conf_ok=(c >= cls.MIN_CONF_FOR_FEEDBACK),
            make=lambda: cls._make_vgrf_message(v, *cls.VGRF_PEAK_BW_RANGE),
        )

        return feedback