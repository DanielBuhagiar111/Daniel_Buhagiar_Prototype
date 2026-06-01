from __future__ import annotations
# env\vitpose_env\Scripts\activate
# run with python -m project.pipeline.main

import os
import json
import queue
from typing import Any, Optional, Dict, List, Tuple

import customtkinter as ctk  # type: ignore
from .backend import Backend

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from PIL import Image, ImageTk

import statistics
import re

from datetime import datetime


RANGES: Dict[str, Tuple[float, float, str]] = {
    "step_length_m": (0.55, 0.85, "m"),
    "cadence_spm": (95.0, 120.0, "steps/min"),
    "gait_speed_m_s": (1.00, 1.60, "m/s"),
    "stride_length_m": (1.35, 1.65, "m"),
    "stride_time_ms": (0.98 * 1000.0, 1.14 * 1000.0, "ms"),
    "step_time_ms": (0.49 * 1000.0, 0.57 * 1000.0, "ms"),
    "vgrf_peak_BW": (1.10, 1.35, "BW"),
}

FEEDBACK_ORDER = [
    ("step_length_m", "Step Length", "step_length_message"),
    ("cadence_spm", "Cadence", "cadence_message"),
    ("gait_speed_m_s", "Gait Speed", "gait_speed_message"),
    ("stride_length_m", "Stride Length", "stride_length_message"),
    ("stride_time_ms", "Stride Time", "stride_time_message"),
    ("step_time_ms", "Step Time", "step_time_message"),
    ("vgrf_peak_BW", "Estimated Peak vGRF (proxy)", "vgrf_peak_BW_message"),
]

EXAMPLE_IMAGES = {
    "step_length_m": os.path.join(".", "project", "Figures", "Step Length.png"),
    "cadence_spm": os.path.join(".", "project", "Figures", "Cadence.png"),
    "gait_speed_m_s": os.path.join(".", "project", "Figures", "Gait Speed.png"),
    "stride_length_m": os.path.join(".", "project", "Figures", "Stride Length.png"),
    "stride_time_ms": os.path.join(".", "project", "Figures", "Stride Time.png"),
    "step_time_ms": os.path.join(".", "project", "Figures", "Step Time.png"),
    "vgrf_peak_BW": os.path.join(".", "project", "Figures", "Peak vGRF.png"),
}

_ORIGINAL_EXAMPLE_IMAGES: Dict[str, Image.Image] = {}


def _get_original_example_image(metric_key: str) -> Optional[Image.Image]:
    path = EXAMPLE_IMAGES.get(metric_key)
    if not path or not os.path.exists(path):
        return None

    if metric_key not in _ORIGINAL_EXAMPLE_IMAGES:
        try:
            with Image.open(path) as im:
                _ORIGINAL_EXAMPLE_IMAGES[metric_key] = im.convert("RGBA").copy()
        except Exception:
            return None

    return _ORIGINAL_EXAMPLE_IMAGES.get(metric_key)


def _make_example_image_to_fit(
    metric_key: str,
    box_w: int,
    box_h: int,
    pad_x: int = 16,
    pad_y: int = 16,
) -> Optional[Image.Image]:
    img = _get_original_example_image(metric_key)
    if img is None:
        return None

    if box_w <= 1 or box_h <= 1:
        return None

    avail_w = max(1, box_w - (pad_x * 2))
    avail_h = max(1, box_h - (pad_y * 2))

    orig_w, orig_h = img.size
    if orig_w <= 0 or orig_h <= 0:
        return None

    scale = min(avail_w / orig_w, avail_h / orig_h, 1.0)

    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    bg = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
    x = (box_w - new_w) // 2
    y = (box_h - new_h) // 2
    bg.paste(resized, (x, y), resized)

    return bg

def _as_float_or_none(v: Any) -> Optional[float]:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(v)
    except Exception:
        return None


def _normalize_base_guid(g: str) -> str:
    g = (g or "").strip()
    if not g:
        return ""
    head, sep, tail = g.rpartition("-")
    if sep and tail.isdigit() and head:
        return head
    return g


def make_reference_bar_figure(
    title: str, value: float, lo: float, hi: float, unit: str
) -> Figure:
    if value < lo:
        status = "below"
        marker_color = "#f59e0b"
    elif value > hi:
        status = "above"
        marker_color = "#ef4444"
    else:
        status = "in-range"
        marker_color = "#22c55e"

    span = (hi - lo) if hi > lo else max(abs(value), 1.0)
    pad = 0.30 * span
    xmin = min(lo, value) - pad
    xmax = max(hi, value) + pad

    fig = Figure(figsize=(8.6, 1.35), dpi=100)
    ax = fig.add_subplot(111)

    fig.patch.set_facecolor("#111827")
    ax.set_facecolor("#111827")

    ax.axvspan(lo, hi, alpha=0.25)
    ax.hlines(0, xmin, xmax, linewidth=2, alpha=0.35)
    ax.plot([value], [0], marker="o", markersize=10, color=marker_color)

    ax.set_title(
        f"{title} • {value:.2f} {unit} ({status})",
        fontsize=10,
        pad=6,
        color="#e5e7eb",
    )

    ax.set_xlim(xmin, xmax)
    ax.set_yticks([])
    ax.tick_params(axis="x", colors="#e5e7eb", labelsize=8)

    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.tight_layout(pad=0.8)
    return fig


def make_trial_consistency_figure(
    metric_key: str, metric_title: str, unit: str, values: List[float]
) -> Figure:
    xs = list(range(1, len(values) + 1))
    mean_v = sum(values) / len(values) if values else 0.0

    fig = Figure(figsize=(8.6, 2.5), dpi=100)
    ax = fig.add_subplot(111)

    fig.patch.set_facecolor("#111827")
    ax.set_facecolor("#111827")

    ax.scatter(xs, values, s=40)
    ax.plot(xs, values, alpha=0.25)
    ax.axhline(mean_v, linestyle="--", alpha=0.6)

    if metric_key in RANGES:
        lo, hi, _unit = RANGES[metric_key]
        ax.axhspan(lo, hi, alpha=0.15)

    ax.set_title(
        f"{metric_title} trial-to-trial consistency",
        fontsize=10,
        color="#e5e7eb",
        pad=8,
    )
    ax.set_xlabel("Trial", color="#e5e7eb")
    ax.set_ylabel(unit, color="#e5e7eb")

    ax.tick_params(axis="x", colors="#e5e7eb")
    ax.tick_params(axis="y", colors="#e5e7eb")
    ax.set_xticks(xs)

    ax.margins(y=0.15)

    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.tight_layout(pad=1.0)
    return fig


def _format_created_at(iso_str: Any) -> str:
    if not isinstance(iso_str, str) or not iso_str.strip():
        return "Unknown date"
    try:
        s = iso_str.strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        return dt.strftime("%d %b %Y • %H:%M")
    except Exception:
        return "Unknown date"


def _load_trials_bundle_from_outputs(
    outputs_root: str, base_guid: str
) -> List[Dict[str, Any]]:
    base_guid = _normalize_base_guid(base_guid)

    if not base_guid:
        return []

    results: List[Tuple[int, Dict[str, Any]]] = []

    if not os.path.isdir(outputs_root):
        return []

    for name in os.listdir(outputs_root):
        if not name.startswith(base_guid + "-"):
            continue

        suffix = name[len(base_guid) + 1:]
        if not suffix.isdigit():
            continue

        idx = int(suffix)
        run_dir = os.path.join(outputs_root, name)

        hybrid_path = os.path.join(run_dir, "hybrid_metrics.json")
        feedback_path = os.path.join(run_dir, "feedback.json")

        if not os.path.exists(hybrid_path):
            continue

        try:
            with open(hybrid_path, "r", encoding="utf-8") as f:
                hybrid_data = json.load(f)
        except Exception:
            continue

        feedback_data = {}
        if os.path.exists(feedback_path):
            try:
                with open(feedback_path, "r", encoding="utf-8") as f:
                    feedback_data = json.load(f) or {}
            except Exception:
                feedback_data = {}

        results.append(
            (
                idx,
                {
                    "idx": idx,
                    "guid": name,
                    "hybrid": hybrid_data,
                    "feedback": feedback_data,
                },
            )
        )

    results.sort(key=lambda t: t[0])
    return [r for _, r in results]


def main():
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("green")

    app = ctk.CTk()
    app.title("Gait Analysis System")
    app.update_idletasks()
    app.after(0, lambda: app.state("zoomed"))

    ui_queue: queue.SimpleQueue = queue.SimpleQueue()
    is_closing = False

    frame = ctk.CTkFrame(app, corner_radius=18)
    frame.pack(padx=20, pady=20, fill="both", expand=True)

    explanation_card = ctk.CTkFrame(frame, corner_radius=16)
    explanation_card.pack(padx=30, pady=(0, 10), fill="x")

    ctk.CTkLabel(
        explanation_card,
        text=(
            "Input lower-leg and upper-leg lengths to help the camera estimate distance.\n"
            "Input a GUID that you may have used in the past to keep track of progress. If it is not found a new random one will be used.\n\n"
            "Disclaimer: This gait analysis tool is intended for educational and research purposes only. "
            "It does not provide medical diagnosis or treatment advice.\n If you have concerns about your "
            "gait, balance, pain, or overall health, please consult a qualified medical professional."
        ),
        font=("Segoe UI", 14, "bold"),
        text_color="#9c503d",
        anchor="center",
        justify="center",
    ).pack(fill="both", expand=True, padx=20, pady=12)

    inputs_frame = ctk.CTkFrame(frame, fg_color="transparent")
    inputs_frame.pack(padx=30, pady=(0, 10), fill="x")

    inputs_frame.grid_columnconfigure(0, weight=1)
    inputs_frame.grid_columnconfigure(1, weight=1)

    ctk.CTkLabel(
        inputs_frame,
        text="Knee to ankle (metres, e.g. 0.45) — required:",
        font=("Segoe UI", 14),
        anchor="w",
    ).grid(row=0, column=0, sticky="w", padx=(0, 10), pady=(0, 6))

    ctk.CTkLabel(
        inputs_frame,
        text="Hip to knee (metres, e.g. 0.45) — required:",
        font=("Segoe UI", 14),
        anchor="w",
    ).grid(row=0, column=1, sticky="w", padx=(10, 0), pady=(0, 6))

    knee_to_ankle_var = ctk.StringVar()
    hip_to_knee_var = ctk.StringVar()

    knee_to_ankle_entry = ctk.CTkEntry(
        inputs_frame,
        textvariable=knee_to_ankle_var,
        height=36,
        text_color="#e5e7eb",
    )
    knee_to_ankle_entry.grid(row=1, column=0, sticky="ew", padx=(0, 10), pady=(0, 8))

    hip_to_knee_entry = ctk.CTkEntry(
        inputs_frame,
        textvariable=hip_to_knee_var,
        height=36,
        text_color="#e5e7eb",
    )
    hip_to_knee_entry.grid(row=1, column=1, sticky="ew", padx=(10, 0), pady=(0, 8))

    guid_row = ctk.CTkFrame(frame, fg_color="transparent")
    guid_row.pack(padx=30, pady=(0, 10), fill="x")

    guid_row.grid_columnconfigure(0, weight=0)
    guid_row.grid_columnconfigure(1, weight=1)

    ctk.CTkLabel(
        guid_row,
        text="Previous session GUID - optional:",
        font=("Segoe UI", 14),
        anchor="w"
    ).grid(row=0, column=0, sticky="w", padx=(0, 10))

    base_guid_var = ctk.StringVar()

    base_guid_entry = ctk.CTkEntry(
        guid_row,
        textvariable=base_guid_var,
        height=36,
        text_color="#e5e7eb"
    )
    base_guid_entry.grid(row=0, column=1, sticky="ew")

    toggle_btn = ctk.CTkButton(
        frame,
        text="START GAIT ANALYSIS",
        height=40,
        corner_radius=18,
        font=("Segoe UI", 16, "bold"),
    )
    toggle_btn.pack(padx=30, pady=(0, 5), fill="x")

    toggle_btn.configure(state="disabled")

    default_fg = toggle_btn.cget("fg_color")
    default_hover = toggle_btn.cget("hover_color")

    def _is_valid_length_format(s: str) -> bool:
        s = s.strip()
        return bool(re.fullmatch(r"\d+(?:\.\d{1,2})?", s))

    tabview = ctk.CTkTabview(frame, corner_radius=16)
    tabview.pack(padx=30, pady=(5, 10), fill="both", expand=True)

    tab_feedback = tabview.add("Feedback")
    tab_trials = tabview.add("Past Results")

    feedback_area = ctk.CTkScrollableFrame(tab_feedback, corner_radius=16)
    feedback_area.pack(padx=10, pady=10, fill="both", expand=True)

    center_frame = ctk.CTkFrame(feedback_area, fg_color="transparent")
    center_frame.pack(fill="both", expand=True)

    center_frame.grid_rowconfigure(0, weight=1)
    center_frame.grid_columnconfigure(0, weight=1)

    ctk.CTkLabel(
        center_frame,
        text="Complete an analysis to see results here.",
        font=("Segoe UI", 16, "bold"),
        text_color="#9ca3af",
    ).grid(row=0, column=0, sticky="nsew")

    search_row = ctk.CTkFrame(tab_trials, fg_color="transparent")
    search_row.pack(fill="x", padx=14, pady=(10, 8))

    ctk.CTkLabel(
        search_row,
        text="Enter GUID to load previous results:",
        font=("Segoe UI", 13),
        text_color="#e5e7eb"
    ).pack(side="left")

    past_guid_var = ctk.StringVar()

    past_guid_entry = ctk.CTkEntry(
        search_row,
        textvariable=past_guid_var,
        height=34,
        text_color="#e5e7eb"
    )
    past_guid_entry.pack(side="left", fill="x", expand=True, padx=(10, 10))

    load_trials_btn = ctk.CTkButton(search_row, text="Load", height=34, corner_radius=12)
    load_trials_btn.pack(side="left")

    trials_area = ctk.CTkScrollableFrame(tab_trials, corner_radius=16)
    trials_area.pack(padx=10, pady=(0, 10), fill="both", expand=True)

    trials_center_frame = ctk.CTkFrame(trials_area, fg_color="transparent")
    trials_center_frame.pack(fill="both", expand=True)

    trials_center_frame.grid_rowconfigure(0, weight=1)
    trials_center_frame.grid_columnconfigure(0, weight=1)

    _mpl_canvases_feedback: List[FigureCanvasTkAgg] = []
    _mpl_canvases_trials: List[FigureCanvasTkAgg] = []

    camera_ready = False

    def is_valid_knee_to_ankle() -> bool:
        s = knee_to_ankle_var.get().strip()
        if not _is_valid_length_format(s):
            return False
        try:
            v = float(s)
            return 0.20 <= v <= 0.80
        except Exception:
            return False

    def is_valid_hip_to_knee() -> bool:
        s = hip_to_knee_var.get().strip()
        if not _is_valid_length_format(s):
            return False
        try:
            v = float(s)
            return 0.20 <= v <= 0.80
        except Exception:
            return False

    def are_inputs_valid() -> bool:
        return is_valid_knee_to_ankle() and is_valid_hip_to_knee()

    def recompute_start_state():
        if is_closing or not app.winfo_exists():
            return

        toggle_btn.configure(
            state=("normal" if (camera_ready and are_inputs_valid()) else "disabled")
        )

    knee_to_ankle_var.trace_add("write", lambda *_: recompute_start_state())
    hip_to_knee_var.trace_add("write", lambda *_: recompute_start_state())

    def _clear_area(area: ctk.CTkScrollableFrame, which: str):
        nonlocal _mpl_canvases_feedback, _mpl_canvases_trials
        if which == "feedback":
            _mpl_canvases_feedback = []
        else:
            _mpl_canvases_trials = []
        for child in area.winfo_children():
            child.destroy()

    def _add_feedback_columns_header():
        header_card = ctk.CTkFrame(feedback_area, corner_radius=16)
        header_card.pack(fill="x", pady=(0, 8), padx=8)

        header_inner = ctk.CTkFrame(header_card, fg_color="transparent")
        header_inner.pack(fill="x", padx=14, pady=10)

        header_inner.grid_columnconfigure(0, weight=3, uniform="feedback_cols")
        header_inner.grid_columnconfigure(1, weight=7, uniform="feedback_cols")

        ctk.CTkLabel(
            header_inner,
            text="Example",
            font=("Segoe UI", 14, "bold"),
            text_color="#9ca3af",
            anchor="center",
        ).grid(row=0, column=0, sticky="ew", padx=(0, 10))

        ctk.CTkLabel(
            header_inner,
            text="Results",
            font=("Segoe UI", 14, "bold"),
            text_color="#9ca3af",
            anchor="center",
        ).grid(row=0, column=1, sticky="ew")

    def _add_feedback_card(metric_key: str, title_text: str, value: Any, conf: Any, feedback_text: Any):
        v = _as_float_or_none(value)
        c = _as_float_or_none(conf) if conf is not None else 1.0
        if v is None or metric_key not in RANGES:
            return

        lo, hi, unit = RANGES[metric_key]
        conf_ok = (c is None) or (c >= 0.15)

        card = ctk.CTkFrame(feedback_area, corner_radius=16)
        card.pack(fill="x", pady=4, padx=8)

        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(fill="x", padx=14, pady=8)

        ROW_HEIGHT = 220

        content_row = ctk.CTkFrame(inner, fg_color="transparent", height=ROW_HEIGHT)
        content_row.pack(fill="x", expand=False)
        content_row.pack_propagate(False)

        content_row.grid_columnconfigure(0, weight=3, uniform="feedback_cols")
        content_row.grid_columnconfigure(1, weight=7, uniform="feedback_cols")
        content_row.grid_rowconfigure(0, minsize=ROW_HEIGHT, weight=0)

        left_col = ctk.CTkFrame(content_row, corner_radius=12, height=ROW_HEIGHT)
        left_col.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left_col.grid_propagate(False)

        right_col = ctk.CTkFrame(content_row, corner_radius=12, height=ROW_HEIGHT)
        right_col.grid(row=0, column=1, sticky="nsew")
        right_col.grid_propagate(False)

        example_holder = ctk.CTkFrame(left_col, fg_color="transparent", height=ROW_HEIGHT - 16)
        example_holder.pack(fill="both", expand=True, padx=8, pady=8)
        example_holder.pack_propagate(False)

        img_label = tk.Label(
            example_holder,
            text="",
            bd=0,
            highlightthickness=0,
            relief="flat",
            bg="#2b2b2b",
        )
        img_label.pack(fill="both", expand=True)

        fig = make_reference_bar_figure(title_text, float(v), float(lo), float(hi), unit)
        canvas = FigureCanvasTkAgg(fig, master=right_col)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="x", expand=True, padx=12, pady=(12, 10))
        _mpl_canvases_feedback.append(canvas)

        msg = feedback_text if isinstance(feedback_text, str) else "—"
        if not conf_ok:
            msg = "Low confidence result — please retest.\n" + msg

        ctk.CTkLabel(
            right_col,
            text=msg,
            font=("Segoe UI", 14),
            text_color="#e5e7eb",
            wraplength=950,
            justify="left",
            anchor="w",
        ).pack(fill="x", padx=12, pady=(0, 12))

        def _resize_example_image(event=None):
            box_w = example_holder.winfo_width()
            box_h = example_holder.winfo_height()

            if box_w < 20 or box_h < 20:
                return

            fitted_pil = _make_example_image_to_fit(metric_key, box_w, box_h, pad_x=8, pad_y=8)
            if fitted_pil is not None:
                photo = ImageTk.PhotoImage(fitted_pil)
                img_label.configure(image=photo, text="")
                img_label.image = photo
            else:
                img_label.configure(
                    image="",
                    text="No example figure available.",
                    fg="#9ca3af",
                )
                img_label.image = None

        example_holder.bind("<Configure>", _resize_example_image)
        left_col.after(50, _resize_example_image)

    def _show_trials_hint(msg: str):
        _clear_area(trials_area, "trials")

        center = ctk.CTkFrame(trials_area, fg_color="transparent")
        center.pack(fill="both", expand=True)

        center.grid_rowconfigure(0, weight=1)
        center.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            center,
            text=msg,
            font=("Segoe UI", 16, "bold"),
            text_color="#9ca3af",
        ).grid(row=0, column=0, sticky="nsew")

    _show_trials_hint("Enter a Session GUID above, then click Load to view previous results.")

    def _render_trials_tab(query_guid: str):
        _clear_area(trials_area, "trials")

        q = _normalize_base_guid(query_guid)
        if not q:
            _show_trials_hint("Enter a Session GUID above, then click Load to view previous results.")
            return

        outputs_root = os.path.join(".", "project", "outputs")
        bundles = _load_trials_bundle_from_outputs(outputs_root, q)

        if not bundles:
            _show_trials_hint("No results found for that GUID. Check it’s correct, then try again.")
            return

        ctk.CTkLabel(
            trials_area,
            text=f"Found {len(bundles)} result(s) for: {q}",
            font=("Segoe UI", 14, "bold"),
            text_color="#e5e7eb",
        ).pack(anchor="w", padx=8, pady=(8, 12))

        GRAPH_FIG_W = 6.2
        GRAPH_DPI = 100

        if len(bundles) >= 2:
            any_graph = False
            for metric_key, title_text, _fb_key in FEEDBACK_ORDER:
                vals: List[float] = []
                unit = RANGES[metric_key][2] if metric_key in RANGES else ""
                for b in bundles:
                    hyb = b.get("hybrid", {}) or {}
                    v = _as_float_or_none(hyb.get(metric_key))
                    if v is not None:
                        vals.append(float(v))

                if len(vals) < 2:
                    continue

                any_graph = True
                card = ctk.CTkFrame(trials_area, corner_radius=16)
                card.pack(fill="x", pady=4, padx=8)

                inner = ctk.CTkFrame(card, fg_color="transparent")
                inner.pack(fill="x", padx=14, pady=8)

                graph_row = ctk.CTkFrame(inner, fg_color="transparent")
                graph_row.pack(fill="x")
                graph_row.grid_columnconfigure(0, weight=1)
                graph_row.grid_columnconfigure(1, weight=0)
                graph_row.grid_columnconfigure(2, weight=1)

                fig = make_trial_consistency_figure(metric_key, title_text, unit, vals)
                fig.set_size_inches(GRAPH_FIG_W, fig.get_size_inches()[1], forward=True)
                fig.set_dpi(GRAPH_DPI)

                canvas = FigureCanvasTkAgg(fig, master=graph_row)
                canvas.draw()

                w = canvas.get_tk_widget()
                w.grid(row=0, column=1, pady=(0, 0), sticky="n")

                _mpl_canvases_trials.append(canvas)

                mean_v = statistics.mean(vals)
                std_v = statistics.stdev(vals) if len(vals) > 1 else 0
                cv_pct = (std_v / mean_v * 100.0) if mean_v != 0 else 0.0

                stats_row = ctk.CTkFrame(inner, fg_color="transparent")
                stats_row.pack(fill="x", pady=(10, 0))

                stats_row.grid_columnconfigure((0, 1, 2, 3), weight=1, uniform="stats")

                ctk.CTkLabel(
                    stats_row,
                    text=f"Trials\n{len(vals)}",
                    font=("Segoe UI", 13, "bold"),
                    text_color="#e5e7eb",
                    justify="center",
                ).grid(row=0, column=0, sticky="nsew", padx=6)

                ctk.CTkLabel(
                    stats_row,
                    text=f"Average\n{mean_v:.2f} {unit}",
                    font=("Segoe UI", 13, "bold"),
                    text_color="#e5e7eb",
                    justify="center",
                ).grid(row=0, column=1, sticky="nsew", padx=6)

                ctk.CTkLabel(
                    stats_row,
                    text=f"Variation (SD)\n{std_v:.2f} {unit}",
                    font=("Segoe UI", 13, "bold"),
                    text_color="#e5e7eb",
                    justify="center",
                ).grid(row=0, column=2, sticky="nsew", padx=6)

                ctk.CTkLabel(
                    stats_row,
                    text=f"Relative Variation (%)\n{cv_pct:.1f}%",
                    font=("Segoe UI", 13, "bold"),
                    text_color="#e5e7eb",
                    justify="center",
                ).grid(row=0, column=3, sticky="nsew", padx=6)

            if any_graph:
                ctk.CTkLabel(
                    trials_area,
                    text="Past trial outputs",
                    font=("Segoe UI", 16, "bold"),
                    text_color="#e5e7eb",
                ).pack(anchor="w", padx=8, pady=(18, 8))

        for b in bundles:
            idx = b.get("idx")
            fb = b.get("feedback", {}) or {}

            result_card = ctk.CTkFrame(trials_area, corner_radius=16)
            result_card.pack(fill="x", pady=10, padx=8)

            inner = ctk.CTkFrame(result_card, fg_color="transparent")
            inner.pack(fill="x", padx=14, pady=14)

            header = f"Result - {idx}" if idx is not None else "Result"
            created_at = _format_created_at(fb.get("created_at_iso"))
            sub = created_at

            ctk.CTkLabel(
                inner,
                text=header,
                font=("Segoe UI", 16, "bold"),
                text_color="#e5e7eb",
                anchor="w",
            ).pack(fill="x")

            ctk.CTkLabel(
                inner,
                text=sub,
                font=("Segoe UI", 12),
                text_color="#9ca3af",
                anchor="w",
            ).pack(fill="x", pady=(2, 10))

            any_msg = False
            for _metric_key, title_text, fb_key in FEEDBACK_ORDER:
                msg = fb.get(fb_key)
                if isinstance(msg, str) and msg.strip():
                    any_msg = True
                    ctk.CTkLabel(
                        inner,
                        text=f"{title_text}: {msg}",
                        font=("Segoe UI", 13),
                        text_color="#e5e7eb",
                        wraplength=1300,
                        justify="left",
                        anchor="w",
                    ).pack(fill="x", pady=(0, 6))

            if not any_msg:
                ctk.CTkLabel(
                    inner,
                    text="No saved feedback.json found for this result.",
                    font=("Segoe UI", 13),
                    text_color="#9ca3af",
                    anchor="w",
                ).pack(fill="x")

    def apply_button_style(mode: str):
        if mode == "idle":
            toggle_btn.configure(fg_color=default_fg, hover_color=default_hover)
        elif mode == "waiting":
            toggle_btn.configure(fg_color="#f59e0b", hover_color="#d97706")
        elif mode == "running":
            toggle_btn.configure(fg_color="#d32f2f", hover_color="#b71c1c")
        elif mode == "processing":
            toggle_btn.configure(fg_color="#2563eb", hover_color="#1d4ed8")
        elif mode == "calculating":
            toggle_btn.configure(fg_color="#7c3aed", hover_color="#6d28d9")
        elif mode == "error":
            toggle_btn.configure(fg_color="#6b7280", hover_color="#4b5563")

    def _apply_button_update(text: str, mode: str, enabled: bool | None = None):
        nonlocal camera_ready

        if is_closing or not app.winfo_exists():
            return

        toggle_btn.configure(text=text)
        apply_button_style(mode)

        if enabled is not None:
            camera_ready = bool(enabled)

        recompute_start_state()

    def _apply_stats_update(payload: Any):
        if is_closing or not app.winfo_exists():
            return

        _clear_area(feedback_area, "feedback")

        if not isinstance(payload, dict):
            ctk.CTkLabel(
                feedback_area,
                text="Invalid payload received.",
                font=("Segoe UI", 14),
            ).pack(pady=20)
            return

        hyb = payload.get("hybrid")
        fb = payload.get("feedback")

        if not isinstance(hyb, dict) or not isinstance(fb, dict):
            ctk.CTkLabel(
                feedback_area,
                text="No feedback data available.",
                font=("Segoe UI", 14),
            ).pack(pady=20)
            return

        if fb.get("error"):
            ctk.CTkLabel(
                feedback_area,
                text=f"Error: {fb.get('error')}",
                font=("Segoe UI", 14, "bold"),
                text_color="#ef4444",
                wraplength=1000,
                justify="left",
            ).pack(pady=20, padx=20)
            return

        guid_text = fb.get("guid", "")
        guid_base = _normalize_base_guid(guid_text)

        guid_row = ctk.CTkFrame(feedback_area, fg_color="transparent")
        guid_row.pack(fill="x", pady=(0, 10))

        guid_center = ctk.CTkFrame(guid_row, fg_color="transparent")
        guid_center.pack(anchor="center")

        guid_label = ctk.CTkLabel(
            guid_center,
            text=f"GUID: {guid_base}",
            font=("Segoe UI", 14, "bold"),
            text_color="#22c55e"
        )
        guid_label.pack(side="left", padx=(0, 10))

        def copy_guid():
            if is_closing or not app.winfo_exists():
                return
            app.clipboard_clear()
            app.clipboard_append(guid_base)
            copy_btn.configure(text="Copied ✓")
            app.after(
                2000,
                lambda: copy_btn.configure(text="Copy")
                if (not is_closing and app.winfo_exists())
                else None
            )

        copy_btn = ctk.CTkButton(
            guid_center,
            text="Copy",
            width=80,
            command=copy_guid
        )
        copy_btn.pack(side="left")

        ctk.CTkLabel(
            feedback_area,
            text="Save this ID to view results later and add more results to it.",
            font=("Segoe UI", 13),
            text_color="#22c55e",
            justify="center"
        ).pack(fill="x", pady=(0, 14))

        _add_feedback_columns_header()

        for metric_key, title_text, fb_key in FEEDBACK_ORDER:
            _add_feedback_card(
                metric_key=metric_key,
                title_text=title_text,
                value=hyb.get(metric_key),
                conf=hyb.get(f"{metric_key}_conf", 1.0),
                feedback_text=fb.get(fb_key, "—"),
            )

        q = past_guid_var.get().strip()
        if q:
            _render_trials_tab(q)

    def process_ui_queue():
        if is_closing or not app.winfo_exists():
            return

        try:
            while True:
                item = ui_queue.get_nowait()
                kind = item[0]

                if kind == "button":
                    _, text, mode, enabled = item
                    _apply_button_update(text, mode, enabled)

                elif kind == "stats":
                    _, payload = item
                    _apply_stats_update(payload)

        except queue.Empty:
            pass

        if not is_closing and app.winfo_exists():
            app.after(30, process_ui_queue)

    def ui_update_button(text: str, mode: str, enabled: bool | None = None):
        ui_queue.put(("button", text, mode, enabled))

    def ui_update_stats(payload: Any):
        ui_queue.put(("stats", payload))

    backend = Backend(ui_update_button, ui_update_stats)

    def start_pressed():
        if not are_inputs_valid():
            ui_update_stats({
                "hybrid": {},
                "feedback": {
                    "error": (
                        "Please enter valid segment lengths in metres, "
                        "e.g. knee to ankle 0.45 and hip to knee 0.45"
                    )
                }
            })
            return

        backend.set_subject_leg_lengths_m(
            knee_to_ankle_m=float(knee_to_ankle_var.get().strip()),
            hip_to_knee_m=float(hip_to_knee_var.get().strip()),
        )

        g = base_guid_var.get().strip()
        bg = _normalize_base_guid(g)
        backend.set_base_guid(bg if bg else None)

        backend.toggle()

    toggle_btn.configure(command=start_pressed)

    def load_past_results():
        g = past_guid_var.get().strip()
        _render_trials_tab(g)
        tabview.set("Past Results")

    load_trials_btn.configure(command=load_past_results)

    def on_close():
        nonlocal is_closing
        is_closing = True
        try:
            backend.shutdown()
        finally:
            if app.winfo_exists():
                app.destroy()

    app.protocol("WM_DELETE_WINDOW", on_close)
    app.after(30, process_ui_queue)
    app.mainloop()


if __name__ == "__main__":
    main()