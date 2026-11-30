from pathlib import Path
import json
import tempfile
import time

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

# ---------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Apex | F1 Video Intelligence",
    page_icon="🏁",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "runs" / "yolov8n-e10-img416" / "weights" / "best.pt"
METRICS_FILE = ROOT / "outputs" / "metrics.json"

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');
    :root { --red:#e10600; --panel:#151a22; --muted:#9aa4b2; }
    .stApp { background: radial-gradient(circle at 80% 0%, #25202a 0, #0b0e13 42%); color:#f4f6f8; }
    [data-testid="stSidebar"] { background:#10151d; border-right:1px solid #252d39; }
    .block-container { padding-top:1.6rem; padding-bottom:3rem; max-width:1450px; }
    h1,h2,h3 { font-family:'Barlow Condensed',sans-serif !important; letter-spacing:.5px; }
    .eyebrow { color:#ff514b; text-transform:uppercase; letter-spacing:3px; font-size:.72rem; font-weight:800; }
    .hero { padding:1.4rem 1.6rem; border:1px solid #303846; border-left:5px solid var(--red);
            border-radius:14px; background:linear-gradient(110deg,#191f29 0%,#11151c 65%,#241416 100%); }
    .hero h1 { font-size:3.1rem; line-height:1; margin:.35rem 0; }
    .hero p { color:#aeb7c4; margin:.45rem 0 0; }
    .section-label { color:#ff625c; font-size:.72rem; font-weight:800; letter-spacing:2px; text-transform:uppercase; }
    div[data-testid="stMetric"] { background:#151b24; border:1px solid #2b3543; padding:15px 17px; border-radius:12px; }
    div[data-testid="stMetric"] label { color:#aab4c2 !important; }
    div[data-testid="stMetricValue"] { font-family:'Barlow Condensed',sans-serif; }
    div.stButton > button[kind="primary"] { background:#e10600; border:0; font-weight:800; }
    div.stButton > button[kind="primary"]:hover { background:#b90000; border:0; }
    .small-muted { color:#9aa4b2; font-size:.86rem; }
    [data-testid="stFileUploader"] { background:#131923; border:1px dashed #465263; border-radius:12px; padding:10px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_model(model_path: str):
    return YOLO(model_path)


def read_metrics():
    if METRICS_FILE.exists():
        try:
            return json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def format_metric(value, digits=3):
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "N/A"


# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🏁 APEX")
    st.caption("F1 VIDEO INTELLIGENCE")
    st.divider()

    page = st.radio(
        "WORKSPACE",
        ["Race Analyzer", "Model Performance", "Project Info"],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("#### INFERENCE SETTINGS")
    model_path_text = st.text_input("Model weights", value=str(DEFAULT_MODEL))
    confidence = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    image_size = st.select_slider("Image size", options=[320, 416, 512, 640], value=416)
    max_frames = st.number_input(
        "Frame limit (0 = full video)", min_value=0, max_value=100000,
        value=0, step=100,
    )
    st.divider()
    st.markdown(
        '<div class="small-muted">Pipeline<br><b>YOLO detection</b> → <b>ByteTrack</b> → '
        '<b>Video analytics</b></div>',
        unsafe_allow_html=True,
    )

model_path = Path(model_path_text).expanduser()


# ---------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Motorsport computer vision · MLOps project</div>
      <h1>APEX <span style="color:#e10600">RACE INTELLIGENCE</span></h1>
      <p>Detect, track and analyze F1 cars from race footage using YOLO and ByteTrack.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.write("")


# ---------------------------------------------------------------------
# Race analyzer
# ---------------------------------------------------------------------
if page == "Race Analyzer":
    st.markdown('<div class="section-label">01 / Video analysis</div>', unsafe_allow_html=True)
    st.subheader("Upload race footage")

    upload_col, info_col = st.columns([1.7, 1])
    with upload_col:
        uploaded_video = st.file_uploader(
            "Choose a race video",
            type=["mp4", "avi", "mov", "mkv"],
            help="Supported formats: MP4, AVI, MOV and MKV.",
        )
    with info_col:
        st.markdown("#### Current configuration")
        st.write(f"**Model:** `{model_path.name}`")
        st.write(f"**Confidence:** `{confidence:.2f}`")
        st.write(f"**Inference size:** `{image_size}px`")
        st.write(f"**Device:** `CPU`")

    if not model_path.is_file():
        st.error(f"Model weights were not found at: {model_path}")
        st.caption("Expected default: runs/yolov8n-e10-img416/weights/best.pt")
    elif uploaded_video is None:
        st.info("Upload a race clip to activate the analysis pipeline.")
        st.markdown(
            """
            <div class="small-muted">
            The analyzer will generate an annotated video, track IDs, detection counts,
            average processing FPS and inference latency.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.video(uploaded_video)
        run_col, clear_col = st.columns([1, 5])
        with run_col:
            run_clicked = st.button("▶ ANALYZE VIDEO", type="primary", use_container_width=True)
        if run_clicked:
            work_dir = Path(tempfile.mkdtemp(prefix="apex_f1_"))
            safe_name = Path(uploaded_video.name).name
            input_path = work_dir / safe_name
            output_path = work_dir / "apex_annotated.mp4"
            input_path.write_bytes(uploaded_video.getvalue())

            progress = st.progress(0, text="Initializing video pipeline...")
            preview = st.empty()
            status = st.empty()

            cap = None
            writer = None
            try:
                model = load_model(str(model_path.resolve()))
                cap = cv2.VideoCapture(str(input_path))
                if not cap.isOpened():
                    raise RuntimeError("OpenCV could not open this video file.")

                src_fps = cap.get(cv2.CAP_PROP_FPS)
                src_fps = src_fps if src_fps and src_fps > 0 else 25.0
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
                if width <= 0 or height <= 0:
                    raise RuntimeError("The uploaded video has invalid dimensions.")

                writer = cv2.VideoWriter(
                    str(output_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    src_fps,
                    (width, height),
                )
                if not writer.isOpened():
                    raise RuntimeError("OpenCV could not initialize the output video writer.")

                frame_count = 0
                inference_seconds = 0.0
                unique_ids = set()
                detection_counts = {}
                confidence_values = []
                sample_frames = []
                started = time.perf_counter()

                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break

                    t0 = time.perf_counter()
                    result = model.track(
                        frame,
                        persist=True,
                        tracker="bytetrack.yaml",
                        conf=confidence,
                        imgsz=image_size,
                        device="cpu",
                        verbose=False,
                    )[0]
                    inference_seconds += time.perf_counter() - t0

                    boxes = result.boxes
                    if boxes is not None and len(boxes) > 0:
                        if boxes.id is not None:
                            unique_ids.update(int(track_id) for track_id in boxes.id.cpu().numpy())
                        for class_id in boxes.cls.cpu().numpy().astype(int):
                            class_name = result.names.get(int(class_id), str(class_id))
                            detection_counts[class_name] = detection_counts.get(class_name, 0) + 1
                        confidence_values.extend(float(x) for x in boxes.conf.cpu().numpy())

                    annotated = result.plot()
                    writer.write(annotated)
                    frame_count += 1

                    if frame_count == 1 or frame_count % 15 == 0:
                        preview.image(
                            cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                            channels="RGB",
                            use_container_width=True,
                        )
                        if total_frames:
                            progress.progress(
                                min(frame_count / total_frames, 1.0),
                                text=f"Processing frame {frame_count:,} / {total_frames:,}",
                            )
                        else:
                            progress.progress(0, text=f"Processing frame {frame_count:,}")
                        status.caption(
                            f"Frames: {frame_count:,}  |  Tracked IDs: {len(unique_ids):,}"
                        )

                    if max_frames and frame_count >= max_frames:
                        break

                cap.release()
                cap = None
                writer.release()
                writer = None
                total_seconds = time.perf_counter() - started

                if frame_count == 0 or not output_path.exists() or output_path.stat().st_size == 0:
                    raise RuntimeError("No output frames were generated.")

                avg_fps = frame_count / total_seconds if total_seconds else 0.0
                avg_latency = inference_seconds * 1000 / frame_count
                avg_conf = float(np.mean(confidence_values)) if confidence_values else 0.0

                st.session_state["apex_result"] = {
                    "output_path": str(output_path),
                    "frames": frame_count,
                    "unique_ids": len(unique_ids),
                    "fps": avg_fps,
                    "latency": avg_latency,
                    "avg_conf": avg_conf,
                    "detections": detection_counts,
                    "elapsed": total_seconds,
                    "model_names": model.names,
                }
                progress.progress(1.0, text="Analysis complete.")
                st.success("Race video processed successfully.")

            except Exception as exc:
                st.error(f"Video processing failed: {exc}")
            finally:
                if cap is not None:
                    cap.release()
                if writer is not None:
                    writer.release()

    result_data = st.session_state.get("apex_result")
    if result_data and Path(result_data["output_path"]).exists():
        st.divider()
        st.markdown('<div class="section-label">02 / Analysis results</div>', unsafe_allow_html=True)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Frames processed", f'{result_data["frames"]:,}')
        k2.metric("Unique track IDs", f'{result_data["unique_ids"]:,}')
        k3.metric("Processing FPS", f'{result_data["fps"]:.2f}')
        k4.metric("Inference latency", f'{result_data["latency"]:.1f} ms')

        video_col, stats_col = st.columns([1.7, 1])
        with video_col:
            st.subheader("Annotated race footage")
            st.video(result_data["output_path"])
            st.download_button(
                "⬇ Download annotated video",
                data=Path(result_data["output_path"]).read_bytes(),
                file_name="apex_annotated_f1.mp4",
                mime="video/mp4",
                use_container_width=True,
            )
        with stats_col:
            st.subheader("Constructor detections")
            if result_data["detections"]:
                st.bar_chart(result_data["detections"])
            else:
                st.warning("No detections found. Try lowering the confidence threshold.")
            st.metric("Average detection confidence", f'{result_data["avg_conf"]:.3f}')
            st.metric("Total processing time", f'{result_data["elapsed"]:.1f} s')
            st.caption("Class counts represent detections across frames, not unique cars.")


# ---------------------------------------------------------------------
# Model performance
# ---------------------------------------------------------------------
elif page == "Model Performance":
    st.markdown('<div class="section-label">02 / Model monitoring</div>', unsafe_allow_html=True)
    st.subheader("Training and evaluation metrics")
    metrics = read_metrics()
    finetuned = metrics.get("finetuned", {}) if isinstance(metrics, dict) else {}

    if finetuned:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Precision", format_metric(finetuned.get("precision")))
        m2.metric("Recall", format_metric(finetuned.get("recall")))
        m3.metric("mAP @ 0.5", format_metric(finetuned.get("mAP50")))
        m4.metric("mAP @ 0.5:0.95", format_metric(finetuned.get("mAP50_95")))
        st.json(metrics)
    else:
        st.warning("No outputs/metrics.json found, or it does not contain evaluation metrics.")
        st.caption("Run your training/evaluation pipeline to populate this section.")

    st.divider()
    st.subheader("MLflow experiment tracking")
    st.write("Start MLflow from your project terminal:")
    st.code("mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000", language="powershell")
    st.link_button("Open MLflow dashboard", "http://127.0.0.1:5000")


# ---------------------------------------------------------------------
# Project info
# ---------------------------------------------------------------------
else:
    st.markdown('<div class="section-label">03 / System overview</div>', unsafe_allow_html=True)
    st.subheader("F1 real-time video analytics with MLOps")
    a, b = st.columns(2)
    with a:
        st.markdown("#### Computer vision pipeline")
        st.markdown(
            """
            1. **YOLOv8** detects F1 constructor classes in each frame.
            2. **ByteTrack** associates detections across consecutive frames.
            3. **OpenCV** reads video, draws annotations and writes the output.
            4. **Streamlit** provides the interactive analysis interface.
            """
        )
    with b:
        st.markdown("#### MLOps components")
        st.markdown(
            """
            - **MLflow:** experiment tracking and model metrics.
            - **DVC:** dataset and pipeline versioning.
            - **Docker:** application containerization.
            - **Kubernetes:** deployment orchestration.
            - **Prometheus + Grafana:** service monitoring.
            """
        )

    st.divider()
    st.markdown("#### Current detector classes")
    if model_path.is_file():
        try:
            current_model = load_model(str(model_path.resolve()))
            st.write(current_model.names)
        except Exception as exc:
            st.error(f"Could not read model metadata: {exc}")
    else:
        st.warning("Model file not found. Check the weights path in the sidebar.")

    st.caption("Current detector: three classes from the existing trained checkpoint. The separate eight-constructor classification model is not integrated yet.")
