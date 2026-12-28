import tempfile
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from scipy.spatial.distance import cdist
from ultralytics import YOLO

st.set_page_config(page_title="Universal Fish Tracker", layout="wide")
st.title("🐟 Universal Underwater Fish Tracker (YOLO26m + BoT-SORT)")

def apply_underwater_wb(frame: np.ndarray) -> np.ndarray:
    """Simple gray-world white balance to reduce blue/green water cast."""
    result = frame.astype(np.float32)
    avg_b, avg_g, avg_r = np.mean(result, axis=(0, 1))
    avg_gray = (avg_b + avg_g + avg_r) / 3.0
    if avg_b > 1 and avg_g > 1 and avg_r > 1:
        result[:, :, 0] *= avg_gray / avg_b
        result[:, :, 1] *= avg_gray / avg_g
        result[:, :, 2] *= avg_gray / avg_r
    return np.clip(result, 0, 255).astype(np.uint8)

def apply_clahe(frame: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Adaptive histogram equalization on the L channel in LAB space."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)

def compute_mean_nnd(centroids: list[tuple[float, float]]) -> float | None:
    """Mean Nearest Neighbor Distance in pixels for the current frame."""
    if len(centroids) < 2:
        return None
    pts = np.array(centroids, dtype=np.float32)
    dist_matrix = cdist(pts, pts)
    np.fill_diagonal(dist_matrix, np.inf)
    return float(np.mean(np.min(dist_matrix, axis=1)))

@st.cache_resource
def load_model(weights_path: str) -> YOLO:
    return YOLO(weights_path)

st.sidebar.header("Model & Tracker")
weights_path = st.sidebar.text_input("Weights Path", value="universal_fish_yolo26m_best.pt")
conf_thresh = st.sidebar.slider("Confidence Threshold", 0.10, 0.90, 0.30, 0.05)
iou_thresh = st.sidebar.slider("NMS IoU Threshold", 0.20, 0.90, 0.50, 0.05)
tracker_cfg = st.sidebar.selectbox(
    "Tracker",
    ["botsort_reid.yaml", "botsort.yaml", "bytetrack.yaml"],
    index=0,
)

st.sidebar.header("Pre-processing")
use_wb = st.sidebar.checkbox("Underwater White Balance", value=False)
use_clahe = st.sidebar.checkbox("CLAHE Contrast Enhancement", value=False)
clahe_clip = st.sidebar.slider("CLAHE Clip Limit", 1.0, 5.0, 2.0, 0.5, disabled=not use_clahe)

st.sidebar.header("Visualization")
show_trails = st.sidebar.checkbox("Draw Trajectory Trails", value=True)
trail_len = st.sidebar.slider("Trail Length (frames)", 5, 100, 30, 5, disabled=not show_trails)

uploaded_video = st.file_uploader("Upload an underwater video", type=["mp4", "mov", "avi", "mkv"])

if uploaded_video is not None:
    if not Path(weights_path).exists():
        st.error(f"Weights file not found at `{weights_path}`. Place `universal_fish_yolo26m_best.pt` in this folder or update the path.")
        st.stop()

    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_video.name).suffix)
    tfile.write(uploaded_video.read())
    video_path = tfile.name

    col1, col2 = st.columns([3, 1])
    with col1:
        frame_placeholder = st.empty()
    with col2:
        kpi_count = st.empty()
        kpi_nnd = st.empty()
        kpi_unique = st.empty()
        progress_bar = st.progress(0)

    if st.button("▶ Run Tracking", type="primary"):
        model = load_model(weights_path)
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

        # Create temporary output MP4 for download
        out_tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        out_video_path = out_tfile.name
        out_tfile.close()
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_video_path, fourcc, fps, (width, height))

        track_history = defaultdict(lambda: deque(maxlen=trail_len))
        seen_ids = set()
        telemetry_rows = []

        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            proc_frame = frame
            if use_wb:
                proc_frame = apply_underwater_wb(proc_frame)
            if use_clahe:
                proc_frame = apply_clahe(proc_frame, clip_limit=clahe_clip)

            results = model.track(
                proc_frame,
                persist=True,
                tracker=tracker_cfg,
                conf=conf_thresh,
                iou=iou_thresh,
                verbose=False,
            )

            annotated = proc_frame.copy()
            centroids = []
            frame_records = []

            boxes = results[0].boxes
            if boxes is not None and boxes.id is not None:
                xyxy = boxes.xyxy.cpu().numpy()
                ids = boxes.id.int().cpu().numpy()
                confs = boxes.conf.cpu().numpy()

                for box, tid, conf in zip(xyxy, ids, confs):
                    x1, y1, x2, y2 = box
                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    centroids.append((cx, cy))
                    seen_ids.add(int(tid))
                    track_history[int(tid)].append((int(cx), int(cy)))

                    cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), (0, 220, 130), 2)
                    cv2.putText(
                        annotated,
                        f"ID {tid} ({conf:.2f})",
                        (int(x1), max(15, int(y1) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 220, 130),
                        1,
                        cv2.LINE_AA,
                    )

                    if show_trails and len(track_history[int(tid)]) > 1:
                        pts = np.array(track_history[int(tid)], dtype=np.int32).reshape((-1, 1, 2))
                        cv2.polylines(annotated, [pts], isClosed=False, color=(255, 190, 0), thickness=2)

                    frame_records.append({
                        "frame": frame_idx,
                        "time_s": round(frame_idx / fps, 3),
                        "track_id": int(tid),
                        "conf": round(float(conf), 4),
                        "x1": round(float(x1), 1),
                        "y1": round(float(y1), 1),
                        "x2": round(float(x2), 1),
                        "y2": round(float(y2), 1),
                        "cx": round(float(cx), 1),
                        "cy": round(float(cy), 1),
                    })

            mean_nnd = compute_mean_nnd(centroids)
            for rec in frame_records:
                rec["active_count"] = len(centroids)
                rec["mean_nnd_px"] = round(mean_nnd, 2) if mean_nnd is not None else None
                telemetry_rows.append(rec)

            writer.write(annotated)
            frame_placeholder.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
            kpi_count.metric("Active Fish (Frame)", len(centroids))
            kpi_nnd.metric("Mean NND (px)", f"{mean_nnd:.1f}" if mean_nnd is not None else "—")
            kpi_unique.metric("Unique IDs Seen", len(seen_ids))
            progress_bar.progress(min(1.0, (frame_idx + 1) / total_frames))

            frame_idx += 1

        cap.release()
        writer.release()
        st.success(f"Done! Processed {frame_idx} frames and tracked {len(seen_ids)} unique fish.")

        if Path(out_video_path).exists():
            with open(out_video_path, "rb") as f:
                video_bytes = f.read()
            st.download_button(
                label="⬇ Download Tracked Video (MP4)",
                data=video_bytes,
                file_name=f"{Path(uploaded_video.name).stem}_tracked.mp4",
                mime="video/mp4",
            )

        if telemetry_rows:
            df = pd.DataFrame(telemetry_rows)
            st.dataframe(df.head(50), use_container_width=True)
            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇ Download Telemetry CSV",
                data=csv_bytes,
                file_name=f"{Path(uploaded_video.name).stem}_telemetry.csv",
                mime="text/csv",
            )
        else:
            st.info("No fish tracks were recorded with the current confidence threshold.")
