import threading
import time
import os
import json
import uuid
from datetime import datetime, timezone
from statistics import median

from typing import Optional

import firebase_admin  # type: ignore
from firebase_admin import credentials, firestore  # type: ignore
import cv2  # type: ignore

from easy_ViTPose.easy_ViTPose import VitInference
from easy_ViTPose.easy_ViTPose.vit_utils.visualization import joints_dict

from .vision_gait_metrics import VisionGaitMetrics
from .sensor_gait_metrics import SensorGaitMetrics
from .hybrid_gait_metrics import HybridGaitMetrics 

from .feedback import GaitFeedbackGenerator 


class Backend:
    def __init__(self, ui_update_button, ui_update_stats, service_key_path="serviceAccountKey.json"):
        self.ui_update_button = ui_update_button
        self.ui_update_stats = ui_update_stats

        if not firebase_admin._apps:
            cred = credentials.Certificate(service_key_path)
            firebase_admin.initialize_app(cred)

        self.db = firestore.client()
        self.phone_doc = self.db.collection("flags").document("phone")
        self.pc_doc = self.db.collection("flags").document("pc")

        self.phone_active_local = False
        self.phone_doc.on_snapshot(self._on_phone_update)

        self.model_path = "./models/vitpose-b-coco_25.pth"
        self.yolo_path = "./models/yolov8s.pt"
        self.dataset_name = "coco_25"

        self.data_root = "./project/data"
        self.outputs_root = os.path.join(".", "project", "outputs")
        os.makedirs(self.outputs_root, exist_ok=True)

        self.raw_video_dir = os.path.join(self.data_root, "raw")

        self.processed_dir = os.path.join(self.data_root, "processed")
        self.processed_phone_dir = os.path.join(self.processed_dir, "phone_data")
        self.processed_camera_dir = os.path.join(self.processed_dir, "camera_data")

        self._scale_lock = threading.Lock()
        self._calibrated_meters_per_pixel: Optional[float] = None

        self.calibration_thread = None
        self.calibration_stop_event = threading.Event()
        self.calibration_running = False
        self.calibration_samples_lock = threading.Lock()
        self.calibration_samples: list[float] = []

        os.makedirs(self.raw_video_dir, exist_ok=True)
        os.makedirs(self.processed_phone_dir, exist_ok=True)
        os.makedirs(self.processed_camera_dir, exist_ok=True)

        self.camera_index = 0
        self.target_fps = 30.0

        self.shutdown_event = threading.Event()

        self.run_active = False

        self.is_recording = False
        self.is_processing = False

        self.cap = None
        self.cap_lock = threading.Lock()
        self.latest_frame = None
        self.latest_frame_lock = threading.Lock()

        self.camera_ready_event = threading.Event()

        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.capture_thread.start()

        self.monitor_thread = None
        self.current_guid = None
        self.current_video_path = None

        self.phone_session_id_local = None
        self.phone_start_ns_local = None
        self.phone_start_wall_ms_local = None

        self.session_id_for_current_recording = None

        self.video_start_wall_ms = None
        self.video_start_perf_ns = None
        self.video_fps_used = None
        self.cv_created_at_iso = None
        self.cv_server_stamp_doc = None

        self.is_calculating = False

        self.phone_armed_local = False

        self.calc_lock = threading.Lock()

        self._anthro_lock = threading.Lock()
        self._knee_to_ankle_m: Optional[float] = None
        self._hip_to_knee_m: Optional[float] = None

        self.video_frame_w: Optional[int] = None
        self.video_frame_h: Optional[int] = None

        self.set_pc_start(False)

        self.ui_update_button("CAMERA NOT READY", "error", False)

        self._base_guid: Optional[str] = None
        self._trial_index_by_base: dict[str, int] = {}

    def _on_phone_update(self, doc_snapshot, changes, read_time):
        for doc in doc_snapshot:
            data = doc.to_dict() or {}
            self.phone_armed_local = bool(data.get("phone_armed", False))
            self.phone_active_local = bool(data.get("phone_start", False))

            self.phone_session_id_local = data.get("session_id")
            self.phone_start_ns_local = data.get("phone_start_ns")
            self.phone_start_wall_ms_local = data.get("phone_start_wall_ms")

    def _json_default(self, obj):
        if isinstance(obj, datetime):
            if obj.tzinfo is None:
                obj = obj.replace(tzinfo=timezone.utc)
            return obj.isoformat()

        to_dt = getattr(obj, "to_datetime", None)
        if callable(to_dt):
            dt = to_dt()
            if isinstance(dt, datetime):
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt.isoformat()

        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    def _download_phone_session_to_json(self, session_id: str, out_path: str):
        session_ref = self.db.collection("gait_sessions").document(session_id)
        session_snap = session_ref.get()

        session_meta = session_snap.to_dict() or {}

        chunks_ref = session_ref.collection("chunks").order_by("index")
        chunks = {}

        for chunk_snap in chunks_ref.stream():
            chunk_id = chunk_snap.id
            chunk_data = chunk_snap.to_dict() or {}
            chunks[chunk_id] = chunk_data

        payload = {
            "gait_sessions": {
                session_id: session_meta
            },
            "chunks": chunks
        }

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False, default=self._json_default)

    def _delete_gait_session(self, session_id: str):
        session_ref = self.db.collection("gait_sessions").document(session_id)
        chunks_ref = session_ref.collection("chunks")

        batch = self.db.batch()
        ops = 0

        for chunk_snap in chunks_ref.stream():
            batch.delete(chunk_snap.reference)
            ops += 1

            if ops >= 450:
                batch.commit()
                batch = self.db.batch()
                ops = 0

        batch.delete(session_ref)
        batch.commit()

    def set_pc_start(self, value: bool):
        self.pc_doc.set({"pc_start": value}, merge=True)

    def set_calibrated_meters_per_pixel(self, value: Optional[float]) -> None:
        with self._scale_lock:
            self._calibrated_meters_per_pixel = value

    def get_calibrated_meters_per_pixel(self) -> Optional[float]:
        with self._scale_lock:
            return self._calibrated_meters_per_pixel

    def _strip_private_fields(self, d: dict) -> dict:
        out = dict(d)
        for k in (
            "user_mass_kg",
            "subject_mass_kg",
            "weight_kg",
            "mass_kg",
            "vgrf_peak_N",
            "vgrf_peak_N_conf",
        ):
            out.pop(k, None)
        return out

    def _capture_loop(self):
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FPS, 30)

        with self.cap_lock:
            self.cap = cap

        if not cap.isOpened():
            self.ui_update_button("CAMERA FAILED TO OPEN", "error", enabled=False)
            self.camera_ready_event.clear()
            return

        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        first_frame = None
        for _ in range(200):
            if self.shutdown_event.is_set():
                break
            ret, frame = cap.read()
            if ret and frame is not None:
                first_frame = frame
                break
            time.sleep(0.005)

        if first_frame is None:
            self.ui_update_button("NO FRAMES FROM CAMERA", "error")
            self.camera_ready_event.clear()
            cap.release()
            with self.cap_lock:
                if self.cap is cap:
                    self.cap = None
            return

        with self.latest_frame_lock:
            self.latest_frame = first_frame

        self.camera_ready_event.set()
        self.ui_update_button("START GAIT ANALYSIS", "idle", enabled=True)

        while not self.shutdown_event.is_set():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.005)
                continue

            with self.latest_frame_lock:
                self.latest_frame = frame

            time.sleep(0.001)

        cap.release()

        self.camera_ready_event.clear()
        with self.cap_lock:
            if self.cap is cap:
                self.cap = None

    def _get_latest_frame_fast(self):
        with self.latest_frame_lock:
            frame = self.latest_frame.copy() if self.latest_frame is not None else None

        if frame is not None:
            return frame

        for _ in range(20):
            with self.latest_frame_lock:
                if self.latest_frame is not None:
                    return self.latest_frame.copy()
            time.sleep(0.002)

        return None

    def _stamp_server_time_for_run_async(self, guid: str, phone_session_id: str | None):
        try:
            doc_ref = self.db.collection("pc_recordings").document(guid)
            doc_ref.set(
                {
                    "guid": guid,
                    "phone_session_id": phone_session_id,
                    "createdAt": firestore.SERVER_TIMESTAMP,
                },
                merge=True,
            )
        except Exception as e:
            print("Failed to stamp server time for run:", e)

    def _start_recording(self):
        if self.is_recording or self.is_processing:
            return

        if not self.run_active or not self.phone_active_local:
            return

        with self.cap_lock:
            cap = self.cap
            if cap is None or not cap.isOpened():
                self.ui_update_button("CAMERA NOT READY", "error")
                return

        frame0 = self._get_latest_frame_fast()
        if frame0 is None:
            self.ui_update_button("NO FRAMES FROM CAMERA", "error")
            return

        h, w = frame0.shape[:2]
        self.video_frame_w = int(w)
        self.video_frame_h = int(h)

        self.is_recording = True
        guid = self._next_run_guid()
        self.current_guid = guid
        self.current_video_path = os.path.join(self.raw_video_dir, f"{guid}.mp4")

        self.session_id_for_current_recording = None
        session_id_for_this_recording = self.phone_session_id_local

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            self.current_video_path,
            fourcc,
            self.target_fps,
            (w, h),
        )

        if not writer.isOpened():
            self.is_recording = False
            self.ui_update_button("FAILED TO OPEN VIDEO WRITER", "error")
            return

        self.cv_created_at_iso = datetime.now(timezone.utc).isoformat()
        self.cv_server_stamp_doc = f"pc_recordings/{guid}"

        threading.Thread(
            target=self._stamp_server_time_for_run_async,
            args=(guid, session_id_for_this_recording),
            daemon=True,
        ).start()

        self.video_start_wall_ms = int(time.time() * 1000)
        self.video_start_perf_ns = time.perf_counter_ns()
        self.video_fps_used = float(self.target_fps)

        self.ui_update_button("RECORDING... CLICK TO STOP ⏹", "running")

        frame_interval = 1.0 / self.target_fps
        wrote_any = False

        try:
            while (
                not self.shutdown_event.is_set()
                and self.run_active
                and self.phone_active_local
            ):
                loop_start = time.perf_counter()

                with self.latest_frame_lock:
                    frame = self.latest_frame.copy() if self.latest_frame is not None else None

                if frame is not None and (frame.shape[1], frame.shape[0]) == (w, h):
                    writer.write(frame)
                    wrote_any = True

                elapsed = time.perf_counter() - loop_start
                sleep_time = frame_interval - elapsed

                if sleep_time > 0:
                    end_sleep = time.perf_counter() + sleep_time
                    while time.perf_counter() < end_sleep:
                        if (
                            self.shutdown_event.is_set()
                            or not self.run_active
                            or not self.phone_active_local
                        ):
                            break
                        time.sleep(0.001)

        finally:
            writer.release()
            self.is_recording = False

            if wrote_any:
                if session_id_for_this_recording:
                    self.session_id_for_current_recording = session_id_for_this_recording

                    sensors_out = os.path.join(self.processed_phone_dir, f"{guid}.json")
                    try:
                        self._download_phone_session_to_json(session_id_for_this_recording, sensors_out)
                    except Exception as e:
                        print("Failed to download sensor session:", e)

                threading.Thread(
                    target=self._process_recording,
                    args=(guid, self.current_video_path),
                    daemon=True,
                ).start()
            else:
                if self.current_video_path and os.path.exists(self.current_video_path):
                    os.remove(self.current_video_path)
                self.run_active = False
                self.set_pc_start(False)
                self.ui_update_button("START GAIT ANALYSIS", "idle", enabled=True)

    def _start_background_calibration(self):
        if self.calibration_running:
            return

        self.calibration_stop_event.clear()
        with self.calibration_samples_lock:
            self.calibration_samples = []

        self.calibration_thread = threading.Thread(
            target=self._background_calibration_loop,
            daemon=True
        )
        self.calibration_running = True
        self.calibration_thread.start()

    def _stop_background_calibration(self, join_timeout: float = 0.0):
        self.calibration_stop_event.set()

        t = self.calibration_thread
        if join_timeout > 0 and t and t.is_alive():
            t.join(timeout=join_timeout)

        self.calibration_running = False
        self.calibration_thread = None

    def _finalize_background_calibration(self):
        with self.calibration_samples_lock:
            samples = list(self.calibration_samples)

        if samples:
            self.set_calibrated_meters_per_pixel(float(median(samples)))
        else:
            self.set_calibrated_meters_per_pixel(None)

    def _background_calibration_loop(self):
        calib_model: Optional[VitInference] = None

        try:
            knee_to_ankle_m, hip_to_knee_m = self.get_subject_leg_lengths_m()
            if knee_to_ankle_m is None and hip_to_knee_m is None:
                return

            try:
                calib_model = VitInference(
                    self.model_path,
                    self.yolo_path,
                    model_name="b",
                    yolo_size=320,
                    is_video=False,
                    device=None,
                    dataset=self.dataset_name,
                )
            except Exception as e:
                print("Failed to initialize calibration model:", e)
                return

            while (
                self.run_active
                and self.phone_armed_local
                and not self.phone_active_local
                and not self.shutdown_event.is_set()
                and not self.calibration_stop_event.is_set()
            ):
                samples = self._collect_standing_calibration_samples_with_model(
                    calib_model,
                    duration_s=0.20,
                )

                if samples:
                    with self.calibration_samples_lock:
                        self.calibration_samples.extend(samples)

                time.sleep(0.01)

        finally:
            if calib_model is not None:
                try:
                    calib_model.reset()
                except Exception:
                    pass

            self.calibration_running = False

    def _collect_standing_calibration_samples_with_model(
        self,
        model: VitInference,
        duration_s: float = 1.0,
    ) -> list[float]:
        knee_to_ankle_m, hip_to_knee_m = self.get_subject_leg_lengths_m()
        if knee_to_ankle_m is None and hip_to_knee_m is None:
            return []

        vision = VisionGaitMetrics(dataset_name=self.dataset_name)
        scales: list[float] = []

        t_end = time.perf_counter() + duration_s

        while (
            time.perf_counter() < t_end
            and not self.shutdown_event.is_set()
            and not self.calibration_stop_event.is_set()
        ):
            with self.latest_frame_lock:
                frame = self.latest_frame.copy() if self.latest_frame is not None else None

            if frame is None:
                time.sleep(0.01)
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            keypoints = model.inference(rgb)

            if isinstance(keypoints, dict):
                kp_block = {
                    str(p_id): [
                        kp.tolist() if hasattr(kp, "tolist") else kp for kp in kp_arr
                    ]
                    for p_id, kp_arr in keypoints.items()
                }
            elif isinstance(keypoints, list):
                kp_block = {
                    "0": [kp.tolist() if hasattr(kp, "tolist") else kp for kp in keypoints]
                }
            else:
                kp_block = {}

            pid = vision.pick_person_id(kp_block)
            joints = kp_block.get(pid)
            if not joints or not isinstance(joints, list):
                time.sleep(0.01)
                continue

            min_conf = 0.35

            if knee_to_ankle_m is not None:
                l_shank_px = vision._segment_length_px(
                    joints, vision.left_knee_idx, vision.left_ankle_idx, min_conf
                )
                r_shank_px = vision._segment_length_px(
                    joints, vision.right_knee_idx, vision.right_ankle_idx, min_conf
                )

                if l_shank_px is not None and l_shank_px > 10.0:
                    scales.append(float(knee_to_ankle_m) / float(l_shank_px))
                if r_shank_px is not None and r_shank_px > 10.0:
                    scales.append(float(knee_to_ankle_m) / float(r_shank_px))

            if hip_to_knee_m is not None:
                l_thigh_px = vision._segment_length_px(
                    joints, vision.left_hip_idx, vision.left_knee_idx, min_conf
                )
                r_thigh_px = vision._segment_length_px(
                    joints, vision.right_hip_idx, vision.right_knee_idx, min_conf
                )

                if l_thigh_px is not None and l_thigh_px > 10.0:
                    scales.append(float(hip_to_knee_m) / float(l_thigh_px))
                if r_thigh_px is not None and r_thigh_px > 10.0:
                    scales.append(float(hip_to_knee_m) / float(r_thigh_px))

            time.sleep(0.02)

        return scales

    def _monitor_flags(self):
        countdown_started = False

        while self.run_active and not self.shutdown_event.is_set():
            if self.phone_active_local and not self.is_recording and not self.is_processing:
                self._stop_background_calibration(join_timeout=0.0)
                self._finalize_background_calibration()

                self.ui_update_button("RECORDING... CLICK TO STOP ⏹", "running")
                self._start_recording()
                countdown_started = False

            elif self.phone_armed_local and not countdown_started and not self.is_recording and not self.is_processing:
                countdown_started = True

                self.set_calibrated_meters_per_pixel(None)
                self._start_background_calibration()

                for i in range(10, 0, -1):
                    if (not self.run_active) or (not self.phone_armed_local) or self.shutdown_event.is_set():
                        countdown_started = False
                        self._stop_background_calibration(join_timeout=0.0)
                        self.set_calibrated_meters_per_pixel(None)
                        break

                    if self.phone_active_local:
                        break

                    self.ui_update_button(f"STARTING IN {i}...", "waiting")

                    end_t = time.perf_counter() + 1.0
                    while time.perf_counter() < end_t:
                        if (
                            (not self.run_active)
                            or (not self.phone_armed_local)
                            or self.shutdown_event.is_set()
                            or self.phone_active_local
                        ):
                            break
                        time.sleep(0.01)

            elif self.phone_armed_local and not self.is_recording and not self.is_processing:
                self.ui_update_button("WAITING FOR PHONE START...", "waiting")

            elif not self.phone_armed_local and not self.is_recording and not self.is_processing:
                self._stop_background_calibration(join_timeout=0.0)
                self.ui_update_button("WAITING FOR PHONE", "waiting")

            time.sleep(0.005)

    def _process_recording(self, guid: str, video_path: str):
        self.set_pc_start(False)
        self.is_processing = True

        try:
            self.ui_update_button("PROCESSING...", "processing", enabled=False)

            model = VitInference(
                self.model_path,
                self.yolo_path,
                model_name="b",
                yolo_size=320,
                is_video=True,
                device=None,
                dataset=self.dataset_name,
            )

            cap = cv2.VideoCapture(video_path)

            file_fps = cap.get(cv2.CAP_PROP_FPS)
            fps = float(file_fps) if file_fps and file_fps > 1 else float(self.video_fps_used or self.target_fps)

            start_wall_ms = int(self.video_start_wall_ms or (time.time() * 1000))
            start_perf_ns = int(self.video_start_perf_ns or time.perf_counter_ns())

            frames_out = []
            frame_i = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                keypoints = model.inference(rgb_frame)

                frame_dict = {}
                if isinstance(keypoints, dict):
                    for p_id, kp_arr in keypoints.items():
                        frame_dict[str(p_id)] = [
                            kp.tolist() if hasattr(kp, "tolist") else kp for kp in kp_arr
                        ]
                elif isinstance(keypoints, list):
                    frame_dict["0"] = [
                        kp.tolist() if hasattr(kp, "tolist") else kp for kp in keypoints
                    ]
                else:
                    frame_dict["0"] = [[0, 0, 0] for _ in range(17)]

                t_ms = (frame_i / fps) * 1000.0
                wall_ms = start_wall_ms + int(round(t_ms))

                frames_out.append(
                    {
                        "i": frame_i,
                        "t_ms": t_ms,
                        "wall_ms": wall_ms,
                        "keypoints": frame_dict
                    }
                )

                frame_i += 1

            cap.release()
            model.reset()

            all_joints = joints_dict()
            skeleton_dict = all_joints.get(self.dataset_name, {}).get("keypoints", {})

            out_json_path = os.path.join(self.processed_camera_dir, f"{guid}.json")
            with open(out_json_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "guid": guid,
                        "video": os.path.basename(video_path),
                        "createdAt": self.cv_created_at_iso,
                        "serverStampDoc": self.cv_server_stamp_doc,
                        "timing": {
                            "start_wall_ms": start_wall_ms,
                            "start_perf_ns": start_perf_ns,
                            "fps": fps,
                            "frame_count": len(frames_out),
                        },
                        "frames": frames_out,
                        "skeleton": skeleton_dict,
                    },
                    f,
                    indent=2,
                    ensure_ascii=False
                )

        finally:
            sid = self.session_id_for_current_recording
            if sid:
                try:
                    self._delete_gait_session(sid)
                except Exception as e:
                    print("Failed to delete gait session:", e)

            threading.Thread(
                target=self._calculate_metrics_for_run,
                args=(guid,),
                daemon=True
            ).start()

            self._delete_pc_recording(guid)

            self.run_active = False
            self.set_pc_start(False)

            self.is_processing = False
            self.ui_update_button("START GAIT ANALYSIS", "idle", enabled=True)

    def toggle(self):
        if self.run_active:
            self.run_active = False
            self.set_pc_start(False)
            self._stop_background_calibration(join_timeout=0.5)
            self.ui_update_button("START GAIT ANALYSIS", "idle", enabled=True)

            if self.monitor_thread and self.monitor_thread.is_alive():
                self.monitor_thread.join(timeout=0.5)
            return

        self.run_active = True
        self.set_pc_start(False)

        if not self.camera_ready_event.wait(timeout=3.0):
            self.ui_update_button("CAMERA NOT READY", "error")
            self.run_active = False
            self.set_pc_start(False)
            return

        self.set_pc_start(True)

        self.monitor_thread = threading.Thread(target=self._monitor_flags, daemon=True)
        self.monitor_thread.start()

    def shutdown(self):
        self.run_active = False
        self.set_pc_start(False)
        self._stop_background_calibration(join_timeout=0.5)

        self.shutdown_event.set()

        if self.monitor_thread and self.monitor_thread.is_alive():
            self.monitor_thread.join(timeout=0.5)
        if self.capture_thread and self.capture_thread.is_alive():
            self.capture_thread.join(timeout=0.5)

        with self.cap_lock:
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None

    def _delete_pc_recording(self, guid: str) -> None:
        try:
            self.db.collection("pc_recordings").document(guid).delete()
        except Exception as e:
            print("Failed to delete pc_recording doc:", e)

    def _calculate_metrics_for_run(self, guid: str):
        with self.calc_lock:
            if self.is_calculating:
                return
            self.is_calculating = True

        self.ui_update_button("CALCULATING METRICS...", "calculating", enabled=False)

        try:
            phone_json_path = os.path.join(self.processed_phone_dir, f"{guid}.json")
            cv_json_path = os.path.join(self.processed_camera_dir, f"{guid}.json")

            if not os.path.exists(phone_json_path):
                raise FileNotFoundError(f"Missing phone json: {phone_json_path}")
            if not os.path.exists(cv_json_path):
                raise FileNotFoundError(f"Missing cv json: {cv_json_path}")

            with open(cv_json_path, "r", encoding="utf-8") as f:
                cv_data = json.load(f)
            with open(phone_json_path, "r", encoding="utf-8") as f:
                phone_data = json.load(f)

            phone_start_wall_ms = self._get_phone_start_wall_ms_from_processed_json(phone_data)
            if phone_start_wall_ms is None:
                raise ValueError("Phone json missing phone_start_wall_ms inside gait_sessions -> <session_id>.")

            cv_data.setdefault("timing", {})
            cv_data["timing"]["phone_start_wall_ms"] = int(phone_start_wall_ms)

            vision = VisionGaitMetrics(dataset_name=self.dataset_name)
            knee_to_ankle_m, hip_to_knee_m = self.get_subject_leg_lengths_m()
            meters_per_pixel = self.get_calibrated_meters_per_pixel()

            vision_stats = vision.calculate_stats(
                cv_data,
                phone_data,
                known_knee_to_ankle_m=knee_to_ankle_m,
                known_hip_to_knee_m=hip_to_knee_m,
                meters_per_pixel=meters_per_pixel,
                axis="x",
                frame_width=self.video_frame_w,
                frame_height=self.video_frame_h,
            )

            camera_distance_m = vision_stats.get("estimated_distance_m")
            camera_step_count = int(vision_stats.get("step_count", 0) or 0)
            camera_step_length_conf = float(vision_stats.get("step_length_conf", 0.0) or 0.0)

            use_sensor_calibration_distance = (
                isinstance(camera_distance_m, (int, float))
                and float(camera_distance_m) > 0.5
                and camera_step_count >= 4
                and camera_step_length_conf >= 0.20
            )

            sensor = SensorGaitMetrics(accel_sensor_name="ACCEL")
            sensor_stats = sensor.calculate_stats(
                phone_data,
                subtract_gravity=False,
                smooth_window=7,
                min_step_interval_ms=250,
                peak_prominence=None,
                window_ms=400,
                k=None,
                true_distance_m=float(camera_distance_m) if use_sensor_calibration_distance else None,
            )

            sensor_stats["camera_distance_calibration_used"] = bool(use_sensor_calibration_distance)
            sensor_stats["camera_distance_for_calibration_m"] = (
                float(camera_distance_m) if use_sensor_calibration_distance else None
            )

            run_dir = os.path.join(self.outputs_root, guid)
            os.makedirs(run_dir, exist_ok=True)

            now_iso = datetime.now(timezone.utc).isoformat()

            camera_payload = {
                "guid": guid,
                "source": "camera",
                "created_at_iso": now_iso,
                **vision_stats,
            }

            sensor_payload = {
                "guid": guid,
                "source": "mobile_sensor",
                "created_at_iso": now_iso,
                **sensor_stats,
            }

            hybrid = HybridGaitMetrics(
                event_match_tolerance_ms=500,
                cluster_gap_frames=2,
            )
            hybrid_stats = hybrid.fuse(camera_payload, sensor_payload)

            hybrid_payload = {
                "guid": guid,
                "source": "hybrid",
                "created_at_iso": now_iso,
                **hybrid_stats,
            }

            feedback_payload = {
                "guid": guid,
                "source": "feedback",
                "created_at_iso": now_iso,
                **GaitFeedbackGenerator.generate_feedback(hybrid_payload),
            }

            camera_payload_out = self._strip_private_fields(camera_payload)
            sensor_payload_out = self._strip_private_fields(sensor_payload)
            hybrid_payload_out = self._strip_private_fields(hybrid_payload)
            feedback_payload_out = self._strip_private_fields(feedback_payload)

            camera_out = os.path.join(run_dir, "camera_metrics.json")
            sensor_out = os.path.join(run_dir, "sensor_metrics.json")
            hybrid_out = os.path.join(run_dir, "hybrid_metrics.json")
            feedback_out = os.path.join(run_dir, "feedback.json")

            with open(camera_out, "w", encoding="utf-8") as f:
                json.dump(camera_payload_out, f, indent=2, ensure_ascii=False)
            with open(sensor_out, "w", encoding="utf-8") as f:
                json.dump(sensor_payload_out, f, indent=2, ensure_ascii=False)
            with open(hybrid_out, "w", encoding="utf-8") as f:
                json.dump(hybrid_payload_out, f, indent=2, ensure_ascii=False)
            with open(feedback_out, "w", encoding="utf-8") as f:
                json.dump(feedback_payload_out, f, indent=2, ensure_ascii=False)

            self.ui_update_stats({
                "sensor": sensor_payload_out,
                "camera": camera_payload_out,
                "hybrid": hybrid_payload_out,
                "feedback": feedback_payload_out,
            })

        except Exception as e:
            print("Metric calculation failed:", e)
            self.ui_update_stats({
                "sensor": {"error": str(e)},
                "camera": {"error": str(e)},
                "hybrid": {"error": str(e)},
                "feedback": {"error": str(e)},
            })
            self.ui_update_button("CALCULATION FAILED", "error", enabled=True)

        finally:
            try:
                raw_path = os.path.join(self.raw_video_dir, f"{guid}.mp4")
                if os.path.exists(raw_path):
                    os.remove(raw_path)
            except Exception as e:
                print("Failed to delete raw video:", e)

            with self.calc_lock:
                self.is_calculating = False

            self.ui_update_button("START GAIT ANALYSIS", "idle", enabled=True)

    def _normalize_base_guid(self, g: str) -> str:
        g = (g or "").strip()
        if not g:
            return ""
        head, sep, tail = g.rpartition("-")
        if sep and tail.isdigit() and head:
            return head
        return g

    def set_base_guid(self, base_guid: Optional[str]) -> None:
        bg = self._normalize_base_guid(base_guid or "")
        if not bg:
            self._base_guid = None
            return

        if not self._base_guid_exists_on_disk(bg):
            self._base_guid = None
            return

        self._base_guid = bg

    def get_base_guid(self) -> Optional[str]:
        return self._base_guid

    def _base_guid_exists_on_disk(self, base_guid: str) -> bool:
        base_guid = self._normalize_base_guid(base_guid or "")
        if not base_guid:
            return False
        if not os.path.isdir(self.outputs_root):
            return False

        prefix = base_guid + "-"
        try:
            for name in os.listdir(self.outputs_root):
                if not name.startswith(prefix):
                    continue
                suffix = name[len(prefix):]
                if suffix.isdigit():
                    return True
        except Exception:
            return False

        return False

    def _next_run_guid(self) -> str:
        if not self._base_guid:
            self._base_guid = str(uuid.uuid4())

        base = self._base_guid

        last_used_mem = self._trial_index_by_base.get(base, 0)
        last_used_disk = 0

        try:
            if os.path.isdir(self.outputs_root):
                prefix = base + "-"
                for name in os.listdir(self.outputs_root):
                    if not name.startswith(prefix):
                        continue
                    suffix = name[len(prefix):]
                    if suffix.isdigit():
                        last_used_disk = max(last_used_disk, int(suffix))
        except Exception:
            pass

        next_idx = max(last_used_mem, last_used_disk) + 1
        self._trial_index_by_base[base] = next_idx

        return f"{base}-{next_idx}"

    def set_subject_leg_lengths_m(self, knee_to_ankle_m: float, hip_to_knee_m: float) -> None:
        with self._anthro_lock:
            self._knee_to_ankle_m = float(knee_to_ankle_m)
            self._hip_to_knee_m = float(hip_to_knee_m)

    def get_subject_leg_lengths_m(self) -> tuple[Optional[float], Optional[float]]:
        with self._anthro_lock:
            return self._knee_to_ankle_m, self._hip_to_knee_m

    def _get_phone_start_wall_ms_from_processed_json(self, phone_data: dict) -> Optional[int]:
        sessions = phone_data.get("gait_sessions", {}) or {}
        if not isinstance(sessions, dict) or not sessions:
            return None

        if self.session_id_for_current_recording and self.session_id_for_current_recording in sessions:
            meta = sessions.get(self.session_id_for_current_recording) or {}
            v = meta.get("phone_start_wall_ms")
            return int(v) if v is not None else None

        meta = next(iter(sessions.values()), {}) or {}
        v = meta.get("phone_start_wall_ms")
        return int(v) if v is not None else None