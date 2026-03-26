"""
Baseball Detection & Pitch Analytics
YOLOv11-powered real-time baseball detection demo
ECON 8310 Semester Project — UNO
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os
import time
import math
from collections import deque

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Baseball Detection & Pitch Analytics",
    page_icon="+",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    html, body, [data-testid="stAppViewContainer"] {
        background-color: #0f1117;
        color: #e8eaf0;
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }
    [data-testid="stSidebar"] {
        background-color: #161b27;
        border-right: 1px solid #2a2f3e;
    }
    [data-testid="metric-container"] {
        background: #1a1f2e;
        border: 1px solid #2a2f3e;
        border-radius: 10px;
        padding: 16px;
    }
    [data-testid="metric-container"] label {
        color: #8b92a5 !important;
        font-size: 0.78rem !important;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    [data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-size: 1.7rem !important;
        font-weight: 700;
    }
    .section-header {
        font-size: 1.3rem;
        font-weight: 700;
        color: #ffffff;
        margin: 1rem 0 0.5rem 0;
        padding-bottom: 0.4rem;
        border-bottom: 2px solid #2563eb;
    }
    .info-card {
        background: #1a1f2e;
        border: 1px solid #2a2f3e;
        border-left: 4px solid #2563eb;
        border-radius: 8px;
        padding: 14px 18px;
        margin: 8px 0;
        color: #e8eaf0;
    }
    .detection-badge {
        background: #14532d;
        color: #86efac;
        padding: 4px 12px;
        border-radius: 12px;
        font-size: 0.82rem;
        font-weight: 600;
        display: inline-block;
    }
    .no-detection-badge {
        background: #7f1d1d;
        color: #fca5a5;
        padding: 4px 12px;
        border-radius: 12px;
        font-size: 0.82rem;
        font-weight: 600;
        display: inline-block;
    }
    .stButton > button {
        background: #2563eb;
        color: #ffffff;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.5rem 1.4rem;
    }
    .stButton > button:hover { background: #1d4ed8; }
    hr { border-color: #2a2f3e; }
</style>
""", unsafe_allow_html=True)

# ── MODEL LOADING ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    from ultralytics import YOLO
    model_path = os.path.join(os.path.dirname(__file__), 'best.pt')
    return YOLO(model_path)

# ── HELPERS ───────────────────────────────────────────────────────────────────
def estimate_velocity(positions, fps=30, px_per_meter=None):
    """Estimate pitch velocity from bounding box center positions."""
    if len(positions) < 2:
        return None
    p1 = positions[0]
    p2 = positions[-1]
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    dist_px = math.sqrt(dx**2 + dy**2)
    if px_per_meter is None:
        px_per_meter = 15.0  # rough calibration: ~15px per meter at typical camera distance
    dist_m = dist_px / px_per_meter
    time_s = len(positions) / fps
    if time_s == 0:
        return None
    speed_ms = dist_m / time_s
    speed_mph = speed_ms * 2.237
    return round(speed_mph, 1)

def estimate_trajectory_angle(positions):
    """Estimate trajectory angle in degrees from position history."""
    if len(positions) < 2:
        return None
    p1 = positions[0]
    p2 = positions[-1]
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    angle = math.degrees(math.atan2(-dy, dx))  # negative dy because y increases downward
    return round(angle, 1)

def draw_detections(frame, results, positions, conf_threshold=0.25):
    """Draw bounding boxes, trajectory trail, and labels on frame."""
    annotated = frame.copy()
    detected = False
    cx, cy = None, None
    conf_val = 0.0

    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue
        for box in boxes:
            conf = float(box.conf[0])
            if conf < conf_threshold:
                continue
            detected = True
            conf_val = conf
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            # Bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (37, 99, 235), 2)
            # Label
            label = f"baseball {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 6, y1), (37, 99, 235), -1)
            cv2.putText(annotated, label, (x1 + 3, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    # Draw trajectory trail
    if len(positions) > 1:
        for i in range(1, len(positions)):
            alpha = i / len(positions)
            color = (int(255 * alpha), int(165 * alpha), 0)
            cv2.line(annotated, positions[i-1], positions[i], color, 2)

    # Draw current center dot
    if cx is not None:
        cv2.circle(annotated, (cx, cy), 5, (0, 255, 100), -1)

    return annotated, detected, cx, cy, conf_val

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Baseball Detection")
    st.markdown("*YOLOv11 Pitch Analytics*")
    st.markdown("---")

    st.markdown("**Detection Settings**")
    conf_threshold = st.slider("Confidence Threshold", 0.10, 0.90, 0.25, 0.05)
    max_frames     = st.slider("Max Frames to Process", 30, 300, 120, 10)
    show_trail     = st.checkbox("Show Trajectory Trail", value=True)
    fps_setting    = st.slider("Video FPS (for velocity calc)", 24, 120, 30, 1)

    st.markdown("---")
    st.markdown("**About**")
    st.markdown("""
    <div style='color:#8b92a5; font-size:0.82rem; line-height:1.6'>
    YOLOv11-XLarge model fine-tuned on custom CVAT-annotated baseball pitch videos.<br><br>
    Computes: pitch velocity, trajectory angle, detection confidence.<br><br>
    ECON 8310 Semester Project — UNO
    </div>
    """, unsafe_allow_html=True)

# ── MAIN ──────────────────────────────────────────────────────────────────────
st.markdown("# Baseball Detection & Pitch Analytics")
st.markdown("Upload a baseball pitch image or video to detect the ball and compute pitch metrics using a fine-tuned YOLOv11 model.")

# Load model
with st.spinner("Loading YOLOv11 model..."):
    model = load_model()
st.success("Model loaded — YOLOv11 | Class: baseball | Input: 640px")

st.markdown("---")

# ── TABS ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["Image Detection", "Video Analysis", "Model Info"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — IMAGE DETECTION
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">Image Detection</div>', unsafe_allow_html=True)
    st.markdown("Upload a single frame or photo containing a baseball.")

    uploaded_img = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png", "bmp", "webp"], key="img_upload")

    if uploaded_img:
        img_pil = Image.open(uploaded_img).convert("RGB")
        img_np  = np.array(img_pil)
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Original Image**")
            st.image(img_pil, use_container_width=True)

        with st.spinner("Running detection..."):
            results = model(img_bgr, conf=conf_threshold, verbose=False)

        annotated_bgr, detected, cx, cy, conf_val = draw_detections(img_bgr, results, [], conf_threshold)
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        with col2:
            st.markdown("**Detection Result**")
            st.image(annotated_rgb, use_container_width=True)

        st.markdown("---")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Baseball Detected", "Yes" if detected else "No")
        c2.metric("Confidence",        f"{conf_val*100:.1f}%" if detected else "—")
        c3.metric("Ball Position X",   f"{cx}px" if cx else "—")
        c4.metric("Ball Position Y",   f"{cy}px" if cy else "—")

        if detected:
            st.markdown('<div class="detection-badge">Baseball Detected</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="no-detection-badge">No Baseball Detected — try lowering the confidence threshold</div>', unsafe_allow_html=True)

        # Raw detection data
        with st.expander("View Raw Detection Data"):
            for result in results:
                if result.boxes is not None and len(result.boxes) > 0:
                    import pandas as pd
                    boxes_data = []
                    for box in result.boxes:
                        x1, y1, x2, y2 = map(float, box.xyxy[0])
                        boxes_data.append({
                            'x1': round(x1), 'y1': round(y1),
                            'x2': round(x2), 'y2': round(y2),
                            'width':  round(x2-x1),
                            'height': round(y2-y1),
                            'confidence': round(float(box.conf[0]), 4),
                            'class': model.names[int(box.cls[0])]
                        })
                    st.dataframe(pd.DataFrame(boxes_data), use_container_width=True, hide_index=True)
                else:
                    st.info("No detections above confidence threshold.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — VIDEO ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">Video Pitch Analysis</div>', unsafe_allow_html=True)
    st.markdown("Upload a pitch video to track the baseball across frames and compute velocity and trajectory metrics.")

    uploaded_vid = st.file_uploader("Upload Video", type=["mp4", "mov", "avi", "mkv"], key="vid_upload")

    if uploaded_vid:
        # Save to temp file
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(uploaded_vid.read())
        tfile.flush()

        cap = cv2.VideoCapture(tfile.name)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        vid_fps      = cap.get(cv2.CAP_PROP_FPS) or fps_setting
        width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        st.markdown(f"""
        <div class="info-card">
        Video: <b>{uploaded_vid.name}</b> &nbsp;|&nbsp;
        Frames: <b>{total_frames}</b> &nbsp;|&nbsp;
        FPS: <b>{vid_fps:.0f}</b> &nbsp;|&nbsp;
        Resolution: <b>{width}x{height}</b> &nbsp;|&nbsp;
        Processing: <b>first {min(max_frames, total_frames)} frames</b>
        </div>
        """, unsafe_allow_html=True)

        if st.button("Run Video Analysis", type="primary"):
            cap = cv2.VideoCapture(tfile.name)
            positions   = deque(maxlen=30)
            all_positions = []
            frame_data  = []
            processed_frames = []
            frame_idx   = 0
            detections  = 0

            progress_bar = st.progress(0, text="Analyzing frames...")
            frame_placeholder = st.empty()

            while frame_idx < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break

                results = model(frame, conf=conf_threshold, verbose=False)
                trail   = list(positions) if show_trail else []
                annotated, detected, cx, cy, conf_val = draw_detections(frame, results, trail, conf_threshold)

                if detected and cx is not None:
                    positions.append((cx, cy))
                    all_positions.append((cx, cy))
                    detections += 1

                frame_data.append({
                    'frame': frame_idx,
                    'detected': detected,
                    'confidence': round(conf_val, 3),
                    'cx': cx,
                    'cy': cy
                })

                # Show every 5th frame in the UI
                if frame_idx % 5 == 0:
                    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                    frame_placeholder.image(annotated_rgb, caption=f"Frame {frame_idx}", use_container_width=True)
                    processed_frames.append(annotated_rgb)

                progress_bar.progress(
                    min((frame_idx + 1) / max_frames, 1.0),
                    text=f"Processing frame {frame_idx + 1}/{min(max_frames, total_frames)}..."
                )
                frame_idx += 1

            cap.release()
            progress_bar.empty()

            st.markdown("---")
            st.markdown('<div class="section-header">Pitch Analytics Results</div>', unsafe_allow_html=True)

            # Compute metrics
            velocity = estimate_velocity(all_positions, fps=vid_fps)
            angle    = estimate_trajectory_angle(all_positions)
            det_rate = (detections / frame_idx * 100) if frame_idx > 0 else 0

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Frames Analyzed",   f"{frame_idx}")
            c2.metric("Detections",        f"{detections}")
            c3.metric("Detection Rate",    f"{det_rate:.1f}%")
            c4.metric("Est. Velocity",     f"{velocity} mph" if velocity else "—")
            c5.metric("Trajectory Angle",  f"{angle}°" if angle else "—")

            # Frame-by-frame chart
            if frame_data:
                import pandas as pd
                import plotly.graph_objects as go
                import plotly.express as px

                df_frames = pd.DataFrame(frame_data)

                st.markdown("---")
                col1, col2 = st.columns(2)

                with col1:
                    st.markdown('<div class="section-header">Detection Confidence per Frame</div>', unsafe_allow_html=True)
                    fig_conf = px.line(
                        df_frames[df_frames['detected']==True],
                        x='frame', y='confidence',
                        markers=True, color_discrete_sequence=['#3b82f6']
                    )
                    fig_conf.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                        font_color='#e8eaf0', xaxis=dict(gridcolor='#2a2f3e'),
                        yaxis=dict(gridcolor='#2a2f3e', range=[0, 1]),
                        margin=dict(t=20, b=20)
                    )
                    st.plotly_chart(fig_conf, use_container_width=True)

                with col2:
                    st.markdown('<div class="section-header">Ball Trajectory (X vs Y)</div>', unsafe_allow_html=True)
                    df_traj = df_frames[df_frames['detected']==True].dropna(subset=['cx','cy'])
                    if not df_traj.empty:
                        fig_traj = go.Figure()
                        fig_traj.add_trace(go.Scatter(
                            x=df_traj['cx'], y=df_traj['cy'],
                            mode='lines+markers',
                            marker=dict(color=df_traj['frame'], colorscale='Blues', size=6),
                            line=dict(color='#3b82f6', width=2)
                        ))
                        fig_traj.update_layout(
                            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                            font_color='#e8eaf0',
                            xaxis=dict(title='X Position (px)', gridcolor='#2a2f3e'),
                            yaxis=dict(title='Y Position (px)', gridcolor='#2a2f3e', autorange='reversed'),
                            margin=dict(t=20, b=20)
                        )
                        st.plotly_chart(fig_traj, use_container_width=True)
                    else:
                        st.info("No trajectory data — no detections found.")

                # Frame-by-frame table
                with st.expander("View Frame-by-Frame Data"):
                    st.dataframe(df_frames, use_container_width=True, hide_index=True)

                # Velocity note
                st.markdown(f"""
                <div class="info-card">
                <b>Velocity Estimation Note:</b> Estimated velocity is based on pixel displacement across frames
                using a calibration factor of ~15 pixels/meter at typical broadcast camera distance.
                For precise measurements, camera calibration data is required.
                Estimated: <b>{velocity} mph</b> | Trajectory angle: <b>{angle}°</b>
                </div>
                """, unsafe_allow_html=True)

        os.unlink(tfile.name)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — MODEL INFO
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">Model Architecture & Training</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="info-card">
        <b>Model:</b> YOLOv11-XLarge (Ultralytics)<br>
        <b>Task:</b> Object Detection<br>
        <b>Classes:</b> 1 (baseball)<br>
        <b>Input Size:</b> 640 x 640 px<br>
        <b>Weights:</b> best.pt (5.3 MB)<br>
        <b>Training Hardware:</b> Google Colab (Tesla T4 GPU)
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-card">
        <b>Training Data:</b><br>
        - Baseball pitch videos annotated using CVAT<br>
        - Bounding box annotations for each baseball frame<br>
        - Multiple pitch types: fastball, curveball, slider<br>
        - Multiple camera angles and lighting conditions
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
        <b>Pipeline:</b><br>
        1. Raw video (.mp4/.mov) + CVAT XML annotations<br>
        2. CVAT to YOLO format converter (bounding box normalization)<br>
        3. Train/val/test split (80/10/10)<br>
        4. YOLOv11-XLarge fine-tuning (150 epochs, batch 8)<br>
        5. Best weights saved as best.pt<br>
        6. Inference via Ultralytics Python API
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-card">
        <b>Metrics Computed:</b><br>
        - Detection confidence per frame<br>
        - Ball position (x, y) in pixels<br>
        - Estimated pitch velocity (mph)<br>
        - Trajectory angle (degrees)<br>
        - Per-frame detection rate
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div class="section-header">Project Team</div>', unsafe_allow_html=True)
    st.markdown("""
    | Member | Role |
    |---|---|
    | Indhusree Katlakanti | Model training, Streamlit dashboard, pipeline integration |
    | Deveshi Jakhar | Data annotation (CVAT), preprocessing |
    | Amarnath Chaudhari | Data collection, evaluation |

    **Course:** ECON 8310 — Tools for Data Science  
    **Institution:** University of Nebraska at Omaha
    """)

    # Model parameters
    with st.expander("View Model Parameters"):
        try:
            info = model.info(verbose=False)
            st.text(str(info))
        except Exception:
            st.markdown("""
            | Parameter | Value |
            |---|---|
            | Architecture | YOLOv11-XLarge |
            | Parameters | ~56M |
            | Input | 640x640 RGB |
            | Output | Bounding boxes + confidence |
            | Format | PyTorch (.pt) |
            """)
