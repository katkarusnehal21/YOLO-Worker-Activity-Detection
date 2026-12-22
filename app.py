import streamlit as st
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from ultralytics import YOLO
import io

st.set_page_config(
    page_title="Pose Studio | Human Pose Analysis",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------- Beige & brown theme ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #f5f0e8; color: #35271f; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1380px; }
.hero {
  background: linear-gradient(120deg,#4a3328 0%,#6b4937 58%,#8a654d 100%);
  border-radius: 22px; padding: 30px 34px; color: #fffaf3; margin-bottom: 24px;
  box-shadow: 0 12px 30px rgba(74,51,40,.13);
}
.eyebrow { color:#e8cdb4; text-transform:uppercase; letter-spacing:2px; font-size:11px; font-weight:700; }
.hero h1 { font-family:'Manrope',sans-serif; font-size:32px; margin:7px 0 5px; color:#fffaf3; }
.hero p { color:#f0e2d4; margin:0; font-size:14px; }
.section-title { font-family:'Manrope',sans-serif; font-size:19px; font-weight:800; color:#493328; margin: 8px 0 14px; }
.metric-card {
 background:#fffdf9; border:1px solid #e8ded1; border-radius:16px; padding:17px 19px;
 box-shadow:0 4px 14px rgba(74,51,40,.045); min-height:100px;
}
.metric-label { color:#8a7565; font-size:12px; font-weight:600; }
.metric-value { color:#493328; font-family:'Manrope',sans-serif; font-size:27px; font-weight:800; margin-top:5px; }
.metric-note { color:#9a8879; font-size:11px; margin-top:2px; }
.panel {
 background:#fffdf9; border:1px solid #e8ded1; border-radius:18px; padding:20px;
 box-shadow:0 4px 14px rgba(74,51,40,.035);
}
.pill { display:inline-block; padding:5px 10px; border-radius:20px; background:#efe3d5; color:#704d38; font-size:11px; font-weight:700; }
.muted { color:#8a796c; font-size:13px; }
div.stButton > button[kind="primary"] { background:#79563f; color:#fffaf3; border:0; border-radius:10px; font-weight:700; padding:.65rem 1rem; }
div.stButton > button[kind="primary"]:hover { background:#5e402f; color:white; }
div[data-testid="stFileUploader"] { background:#faf6ef; border:1.5px dashed #cbb49e; border-radius:14px; padding:12px; }
[data-testid="stTabs"] button { color:#6b4937; }
[data-testid="stDataFrame"] { background:#fffdf9; }
hr { border-color:#e5d9cb; }
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle"
]
CONF_THRESHOLD = 0.35

@st.cache_resource
def load_model(model_name):
    return YOLO(model_name)

def posture_hint(kpts, conf_threshold=CONF_THRESHOLD):
    """
    Estimate visible body pose from a single image.
    These are heuristic labels, not reliable action recognition.
    """
    if kpts is None or len(kpts) < 17:
        return "Pose unclear"

    def point(i):
        x, y = kpts[i][0], kpts[i][1]
        c = kpts[i][2] if kpts.shape[1] > 2 else 1.0
        return np.array([float(x), float(y)]) if c >= conf_threshold else None

    ls, rs = point(5), point(6)
    lw, rw = point(9), point(10)
    lh, rh = point(11), point(12)
    lk, rk = point(13), point(14)
    la, ra = point(15), point(16)

    def mid(a, b):
        if a is not None and b is not None:
            return (a + b) / 2.0
        return a if a is not None else b

    shoulder, hip = mid(ls, rs), mid(lh, rh)
    knee, ankle = mid(lk, rk), mid(la, ra)

    if shoulder is None or hip is None:
        return "Pose unclear"

    torso = shoulder - hip
    torso_tilt = float(np.degrees(np.arctan2(abs(torso[0]), abs(torso[1]) + 1e-6)))

    # A nearly horizontal torso may indicate lying down, but does not prove a fall.
    if torso_tilt >= 62:
        return "Lying down / possible fall"

    # Arms raised asymmetrically can be a dance-like pose.
    if lw is not None and rw is not None:
        left_arm_raised = lw[1] < shoulder[1] - 0.08 * max(1.0, abs(hip[1]-shoulder[1]))
        right_arm_raised = rw[1] < shoulder[1] - 0.08 * max(1.0, abs(hip[1]-shoulder[1]))
        if left_arm_raised != right_arm_raised:
            return "Possible dancing pose"

    # A forward-tilted torso is a possible bending posture.
    if torso_tilt >= 25:
        return "Bending"

    # Sitting estimate from torso and hip-to-knee geometry.
    if knee is not None:
        v1 = shoulder - hip
        v2 = knee - hip
        denom = (np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-6
        hip_angle = float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))))
        if 55 <= hip_angle <= 125 and torso_tilt < 35:
            return "Sitting"

    # A single frame can only suggest walking from an asymmetric leg position.
    if lk is not None and rk is not None and la is not None and ra is not None:
        body_height = max(1.0, abs(float(hip[1] - (ankle[1] if ankle is not None else hip[1]))))
        knee_difference = abs(float(lk[1] - rk[1]))
        ankle_difference = abs(float(la[1] - ra[1]))
        if knee_difference > 0.12 * body_height or ankle_difference > 0.12 * body_height:
            return "Possible walking pose"

    return "Standing"

def analyse(image, model):
    rgb = np.array(image.convert("RGB"))
    result = model.predict(source=rgb, conf=0.25, verbose=False)[0]
    annotated = result.plot()
    people, rows = [], []
    if result.keypoints is not None and result.keypoints.xy is not None:
        xy = result.keypoints.xy.cpu().numpy()
        confs = result.keypoints.conf.cpu().numpy() if result.keypoints.conf is not None else np.ones((len(xy),17))
        for person_idx, person in enumerate(xy):
            points = np.concatenate([person, confs[person_idx][:,None]], axis=1)
            visible = int(np.sum(confs[person_idx] >= CONF_THRESHOLD))
            people.append({"id": person_idx+1, "visible": visible, "hint": posture_hint(points)})
            for i, (x,y,c) in enumerate(points):
                rows.append({
                    "Person ID": person_idx+1, "Keypoint": KEYPOINT_NAMES[i],
                    "X": round(float(x),2), "Y": round(float(y),2),
                    "Confidence": round(float(c),3),
                    "Status": "Visible" if c >= CONF_THRESHOLD else "Low confidence"
                })
    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), people, pd.DataFrame(rows)

# ---------- Header ----------
st.markdown("""
<div class="hero">
  
  <h1>Human Pose Estimation</h1>
  
</div>
""", unsafe_allow_html=True)

left, right = st.columns([1.05, 1.95], gap="large")
with left:
    st.markdown('<div class="section-title">01 &nbsp; Upload image</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    uploaded = st.file_uploader("Choose a JPG, PNG or WEBP image", type=["jpg","jpeg","png","webp","bmp"], label_visibility="visible")
    st.markdown('', unsafe_allow_html=True)
    analyse_btn = st.button("✦  Analyse pose", type="primary", use_container_width=True, disabled=uploaded is None)
    st.markdown('</div>', unsafe_allow_html=True)
    st.write("")

with right:
    st.markdown('<div class="section-title">02 &nbsp; Pose visualisation</div>', unsafe_allow_html=True)
    if uploaded is None:
        st.markdown('<div class="panel" style="min-height:300px;display:flex;align-items:center;justify-content:center;text-align:center;"><div><div style="font-size:46px;color:#9a7962">◎</div><h3 style="color:#493328">Your analysis preview</h3><p class="muted">Upload an image and select <b>Analyse pose</b> to view the detected skeleton.</p></div></div>', unsafe_allow_html=True)
    else:
        source_image = Image.open(uploaded).convert("RGB")
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<div style="text-align:center">', unsafe_allow_html=True)
        st.image(source_image, caption="Uploaded image", width=500)
        st.markdown('</div></div>', unsafe_allow_html=True)
        if analyse_btn:
            with st.spinner("Loading pose model and analysing image..."):
                try:
                    model = load_model("yolo26n-pose.pt")
                    annotated, people, keypoint_df = analyse(source_image, model)
                    st.session_state["pose_result"] = (annotated, people, keypoint_df, uploaded.name)
                except Exception as e:
                    st.error(f"Analysis failed: {e}")
                    st.info("Check your internet connection for the first model download, then try again.")
        if "pose_result" in st.session_state:
            annotated, people, keypoint_df, filename = st.session_state["pose_result"]
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown('<div style="text-align:center">', unsafe_allow_html=True)
            st.image(annotated, caption="Detected pose with keypoints and skeleton", width=500)
            st.markdown('</div></div>', unsafe_allow_html=True)

if "pose_result" in st.session_state:
    annotated, people, keypoint_df, filename = st.session_state["pose_result"]
    st.write("")
    st.markdown('<div class="section-title">03 &nbsp; Analysis summary</div>', unsafe_allow_html=True)
    detected = len(people)
    visible_avg = round(np.mean([p["visible"] for p in people]),1) if people else 0
    m1,m2,m3 = st.columns(3)
    for col, label, value, note in [
        (m1,"People detected",detected,"Persons found in image"),
        (m2,"Keypoints per person","17","COCO pose landmark format"),
        (m3,"Average visible points",visible_avg,f"Based on confidence ≥ {CONF_THRESHOLD:.2f}"),
    ]:
        with col:
            st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)
    st.write("")
    tab1, tab2 = st.tabs(["Person-wise results", "Keypoint details"])
    with tab1:
        if people:
            cards = st.columns(min(3,len(people)))
            for i,p in enumerate(people):
                with cards[i % len(cards)]:
                    st.markdown(f'<div class="panel"><span class="pill">PERSON {p["id"]}</span><h3 style="color:#493328;margin:12px 0 2px">{p["visible"]} / 17</h3><p class="muted">Visible keypoints</p><div style="font-size:16px;font-weight:800;color:#79563f;margin-top:6px">{p["hint"]}</div></div>', unsafe_allow_html=True)
        else:
            st.warning("No person pose was detected. Try a clearer, full-body image.")
        st.caption("Labels such as walking and dancing are only possible pose estimates from one image. Reliable action recognition needs multiple video frames and a trained activity model.")
    with tab2:
        if not keypoint_df.empty:
            st.dataframe(keypoint_df, use_container_width=True, hide_index=True)
            csv = keypoint_df.to_csv(index=False).encode("utf-8")
            st.download_button("↓ Download keypoints CSV", csv, "pose_keypoints.csv", "text/csv")
        else:
            st.info("No keypoint data available.")
    output = Image.fromarray(annotated)
    buffer = io.BytesIO()
    output.save(buffer, format="JPEG", quality=95)
    st.download_button("↓ Download annotated image", buffer.getvalue(), "pose_analysis.jpg", "image/jpeg")
    st.caption(f"Source image: {filename}")

st.markdown("---")
st.markdown('<p style="text-align:center;color:#9a8879;font-size:11px">HUMAN POSE ESTIMATION • YOLO26 POSE</p>', unsafe_allow_html=True)
