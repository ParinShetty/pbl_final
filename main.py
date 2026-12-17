"""
╔══════════════════════════════════════════════════════════╗
║          FACE API CONNECT  —  Smart Attendance           ║
║  Mode: Photo Capture · Room Polygon · Altitude Check     ║
╚══════════════════════════════════════════════════════════╝
"""

import streamlit as st

st.set_page_config(
    page_title="Face API Connect",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg:      #080b12;
    --surface: #0f1420;
    --border:  #1c2436;
    --accent:  #3b82f6;
    --green:   #10b981;
    --amber:   #f59e0b;
    --red:     #ef4444;
    --text:    #e2e8f0;
    --muted:   #64748b;
}
html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'Space Grotesk', sans-serif;
}
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text) !important; }
h1,h2,h3,h4 { font-family: 'Space Grotesk', sans-serif !important; }
.stButton > button {
    background: var(--accent) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 6px !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 600 !important;
    padding: .5rem 1.4rem !important;
}
.stButton > button:hover { opacity: .85 !important; }
.stTextInput input {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: 6px !important;
    font-family: 'JetBrains Mono', monospace !important;
}
.metric-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.1rem 1.4rem;
    margin-bottom: .8rem;
}
.metric-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: .68rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 2px;
}
.metric-value {
    font-size: 1.8rem;
    font-weight: 700;
    margin-top: .15rem;
}
.banner {
    padding: .85rem 1.1rem;
    border-radius: 8px;
    font-family: 'JetBrains Mono', monospace;
    font-size: .82rem;
    margin: .5rem 0;
    border-left: 3px solid;
}
.b-ok    { background:#10b98118; border-color:var(--green); color:var(--green); }
.b-warn  { background:#f59e0b18; border-color:var(--amber); color:var(--amber); }
.b-err   { background:#ef444418; border-color:var(--red);   color:var(--red); }
.b-info  { background:#3b82f618; border-color:var(--accent); color:var(--accent); }
.sec-title {
    font-size: .75rem;
    font-weight: 600;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: var(--muted);
    border-bottom: 1px solid var(--border);
    padding-bottom: .4rem;
    margin: 1.4rem 0 .9rem;
}
.check-row {
    display:flex; align-items:center; gap:.6rem;
    font-family:'JetBrains Mono',monospace;
    font-size:.8rem; padding:.3rem 0;
}
.ck-ok  { color:var(--green); }
.ck-bad { color:var(--red); }
.ck-neu { color:var(--muted); }
.dot { width:7px; height:7px; border-radius:50%; background:currentColor; flex-shrink:0; }
</style>
""", unsafe_allow_html=True)

# ── IMPORTS ───────────────────────────────────────────────────────────────────
import cv2
import numpy as np
import pandas as pd
from datetime import datetime, date
import sqlite3, json, math
from PIL import Image
import requests

# ── LAZY / SAFE IMPORTS ───────────────────────────────────────────────────────
try:
    from deepface import DeepFace
    DEEPFACE_OK = True
except ImportError:
    DEEPFACE_OK = False

try:
    from streamlit_js_eval import get_geolocation
    GEO_OK = True
except ImportError:
    GEO_OK = False

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG  ← edit this section for your room
# ══════════════════════════════════════════════════════════════════════════════

DB_PATH = "attendance.db"

# Four GPS corners of your room (lat, lon).
# Stand at each corner inside the room, get coordinates from Google Maps,
# and list them in clockwise or anti-clockwise order.
ROOM_POLYGON = [
    (26.841400, 75.562200),   # corner SW
    (26.841400, 75.565200),   # corner SE
    (26.843000, 75.565200),   # corner NE
    (26.843000, 75.562200),   # corner NW
]

# Altitude range (metres above sea level).
# Get your floor's elevation from whatismyelevation.com while standing in the room.
# Set MIN a few metres below and MAX a few metres above to cover GPS drift.
ROOM_ALT_MIN = 0    # floor elevation − buffer
ROOM_ALT_MAX = 390.0    # floor elevation + ceiling height + buffer

# Face recognition — higher = stricter match required
COSINE_THRESH = 0.55

# ══════════════════════════════════════════════════════════════════════════════
#  DATABASE
# ══════════════════════════════════════════════════════════════════════════════
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS faces(
        name TEXT PRIMARY KEY, embedding TEXT
    )""")
    c.execute("""CREATE TABLE IF NOT EXISTS attendance(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT, date TEXT, time TEXT,
        latitude REAL, longitude REAL, altitude REAL,
        location TEXT, similarity REAL,
        UNIQUE(name, date)
    )""")
    # safe migration — add columns if missing from an older DB
    existing = {row[1] for row in c.execute("PRAGMA table_info(attendance)")}
    for col, typ in [("altitude","REAL"), ("location","TEXT"), ("similarity","REAL")]:
        if col not in existing:
            c.execute(f"ALTER TABLE attendance ADD COLUMN {col} {typ}")
    conn.commit(); conn.close()

def save_face(name: str, emb: np.ndarray):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("INSERT OR REPLACE INTO faces VALUES(?,?)",
                 (name, json.dumps(emb.tolist())))
    conn.commit(); conn.close()

def load_faces() -> dict:
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT name, embedding FROM faces").fetchall()
    conn.close()
    return {r[0]: np.array(json.loads(r[1])) for r in rows}

def mark_attendance_db(name, lat, lon, alt, loc, similarity) -> bool:
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute(
            "INSERT INTO attendance"
            "(name,date,time,latitude,longitude,altitude,location,similarity)"
            " VALUES(?,?,?,?,?,?,?,?)",
            (name, str(date.today()), datetime.now().strftime("%H:%M:%S"),
             lat, lon, alt, loc, round(similarity, 3))
        )
        conn.commit(); return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()

# ══════════════════════════════════════════════════════════════════════════════
#  LOCATION UTILS
# ══════════════════════════════════════════════════════════════════════════════
def point_in_polygon(lat: float, lon: float, polygon: list) -> bool:
    """
    Ray-casting algorithm — works for any convex or concave polygon.
    polygon = [(lat1,lon1), (lat2,lon2), ...]
    """
    x, y = lon, lat          # lon → x-axis, lat → y-axis
    inside = False
    px, py = polygon[-1][1], polygon[-1][0]
    for corner in polygon:
        cx, cy = corner[1], corner[0]
        if ((cy > y) != (py > y)) and (x < (px - cx) * (y - cy) / (py - cy) + cx):
            inside = not inside
        px, py = cx, cy
    return inside

def reverse_geocode(lat, lon) -> str:
    try:
        r = requests.get(
            "https://nominatim.openstreetmap.org/reverse",
            params={"format": "jsonv2", "lat": lat, "lon": lon},
            headers={"User-Agent": "FaceAPIConnect/3.0"},
            timeout=5,
        )
        return r.json().get("display_name", "Unknown")
    except Exception:
        return "Unknown"

@st.cache_data(ttl=3600)
def get_elevation(lat, lon):
    try:
        r = requests.get(
            f"https://api.open-elevation.com/api/v1/lookup?locations={lat},{lon}",
            timeout=3,   # ← reduced from 5 to 3 so fallback kicks in faster
        )
        return r.json()["results"][0]["elevation"]
    except Exception:
        return None 

# ══════════════════════════════════════════════════════════════════════════════
#  FACE UTILS
# ══════════════════════════════════════════════════════════════════════════════
def preprocess(img: np.ndarray) -> np.ndarray:
    img = cv2.convertScaleAbs(img, alpha=1.3, beta=10)
    kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    return cv2.filter2D(img, -1, kernel)

def get_embedding(img: np.ndarray):
    """Extract Facenet512 embedding from a BGR numpy array."""
    if not DEEPFACE_OK:
        return None
    img_p = preprocess(img)
    rgb   = cv2.cvtColor(img_p, cv2.COLOR_BGR2RGB)
    for backend in ["retinaface", "opencv", "mtcnn"]:
        try:
            objs = DeepFace.represent(
                img_path=rgb,
                model_name="Facenet512",
                detector_backend=backend,
                enforce_detection=False,
                align=True,
            )
            if objs and len(objs[0].get("embedding", [])) > 0:
                return np.array(objs[0]["embedding"])
        except Exception:
            continue
    return None

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

def match_face(emb: np.ndarray, db: dict):
    best, score = None, -1.0
    for name, ref in db.items():
        s = cosine_sim(emb, ref)
        if s > score:
            best, score = name, s
    return (best, score) if score >= COSINE_THRESH else (None, score)

# ══════════════════════════════════════════════════════════════════════════════
#  UI HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def banner(msg, kind="info"):
    cls  = {"ok":"b-ok","warn":"b-warn","error":"b-err","info":"b-info"}.get(kind,"b-info")
    icon = {"ok":"✓","warn":"⚠","error":"✕","info":"ℹ"}.get(kind,"ℹ")
    st.markdown(f'<div class="banner {cls}">{icon} &nbsp; {msg}</div>',
                unsafe_allow_html=True)

def section(t):
    st.markdown(f'<div class="sec-title">{t}</div>', unsafe_allow_html=True)

def metric_card(label, value, color="#3b82f6"):
    st.markdown(f"""
    <div class="metric-card">
      <div class="metric-label">{label}</div>
      <div class="metric-value" style="color:{color};">{value}</div>
    </div>""", unsafe_allow_html=True)

def check_row_html(label, val_str, ok):
    cls = "ck-ok" if ok else "ck-bad"
    sym = "✓" if ok else "✕"
    return (f'<div class="check-row {cls}">'
            f'<span class="dot"></span>{sym} {label}: {val_str}</div>')

# ══════════════════════════════════════════════════════════════════════════════
#  INIT
# ══════════════════════════════════════════════════════════════════════════════
init_db()

st.markdown("""
<div style="display:flex;align-items:center;gap:.8rem;margin-bottom:1.8rem;">
  <div style="width:42px;height:42px;background:#3b82f6;border-radius:8px;
              display:flex;align-items:center;justify-content:center;font-size:1.3rem;">🔬</div>
  <div>
    <div style="font-size:1.5rem;font-weight:700;letter-spacing:-0.5px;">Face API Connect</div>
    <div style="font-size:.65rem;color:#64748b;font-family:'JetBrains Mono',monospace;
                letter-spacing:2.5px;text-transform:uppercase;">Smart Attendance System</div>
  </div>
</div>
""", unsafe_allow_html=True)

page = st.sidebar.radio("Navigation",
    ["🏠 Dashboard", "👤 Register", "👁 Mark Attendance", "📋 Records"])
page = page.split(" ", 1)[1]

# ══════════════════════════════════════════════════════════════════════════════
#  DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
if page == "Dashboard":
    conn = sqlite3.connect(DB_PATH)
    n_reg   = conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
    n_today = conn.execute("SELECT COUNT(*) FROM attendance WHERE date=?",
                           (str(date.today()),)).fetchone()[0]
    n_total = conn.execute("SELECT COUNT(*) FROM attendance").fetchone()[0]
    conn.close()

    c1, c2, c3 = st.columns(3)
    with c1: metric_card("Registered",    n_reg,   "#3b82f6")
    with c2: metric_card("Present Today", n_today, "#10b981")
    with c3: metric_card("Total Records", n_total, "#8b5cf6")

    section("Today's Attendance")
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql(
        "SELECT name, time, location FROM attendance WHERE date=? ORDER BY time",
        conn, params=(str(date.today()),)
    )
    conn.close()
    if df.empty:
        banner("No attendance marked today yet.", "info")
    else:
        st.dataframe(df, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
#  REGISTER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Register":
    section("Register New Student")

    if not DEEPFACE_OK:
        banner("deepface not installed — run: pip install deepface", "error")
        st.stop()

    col_form, col_tip = st.columns([3, 2])

    with col_form:
        name     = st.text_input("Full Name", placeholder="e.g. Arjun Sharma")
        img_data = st.camera_input("📷  Look straight at camera, good lighting")

        if st.button("Register") and name and img_data:
            with st.spinner("Detecting face…"):
                frame = cv2.cvtColor(np.array(Image.open(img_data)), cv2.COLOR_RGB2BGR)
                emb   = get_embedding(frame)
            if emb is not None:
                save_face(name.strip(), emb)
                banner(f"✓ {name.strip()} registered successfully!", "ok")
            else:
                banner("No face found. Use good lighting and face the camera directly.", "error")

    with col_tip:
        st.markdown("""
        <div class="metric-card" style="margin-top:2.5rem;">
          <div class="metric-label">Tips for best results</div><br>
          <div class="check-row ck-ok"><span class="dot"></span>Face centred, 40–60 cm away</div>
          <div class="check-row ck-ok"><span class="dot"></span>Bright, even front lighting</div>
          <div class="check-row ck-ok"><span class="dot"></span>Both eyes fully visible</div>
          <div class="check-row ck-bad"><span class="dot"></span>Avoid backlit windows</div>
          <div class="check-row ck-bad"><span class="dot"></span>No strong shadows</div>
          <div class="check-row ck-bad"><span class="dot"></span>No glasses glare</div>
        </div>""", unsafe_allow_html=True)

    db_now = load_faces()
    if db_now:
        section(f"Registered Students ({len(db_now)})")
        st.markdown(" · ".join(f"`{n}`" for n in sorted(db_now)))

# ══════════════════════════════════════════════════════════════════════════════
#  MARK ATTENDANCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Mark Attendance":

    if not DEEPFACE_OK:
        banner("deepface not installed — run: pip install deepface", "error")
        st.stop()

    # ── Location verification ─────────────────────────────────────────────────
    section("Location Verification")

    if not GEO_OK:
        banner("streamlit-js-eval not installed — location check skipped.", "warn")
        lat  = sum(c[0] for c in ROOM_POLYGON) / len(ROOM_POLYGON)
        lon  = sum(c[1] for c in ROOM_POLYGON) / len(ROOM_POLYGON)
        alt  = None
        location_name = "Unknown (geo disabled)"

    else:
        loc = get_geolocation()
        if not loc or "coords" not in loc:
            banner("Allow location access in browser, then refresh.", "warn")
            st.stop()

        lat           = loc["coords"]["latitude"]
        lon           = loc["coords"]["longitude"]
        location_name = reverse_geocode(lat, lon)

        # Try open-elevation API first, fall back to browser GPS altitude
        alt = get_elevation(lat, lon)
        if alt is None:
          alt = loc["coords"].get("altitude")

        # ── Evaluate all checks ───────────────────────────────────────────────
        in_polygon  = point_in_polygon(lat, lon, ROOM_POLYGON)
        alt_unknown = alt is None
        alt_ok      = (not alt_unknown) and (ROOM_ALT_MIN <= alt <= ROOM_ALT_MAX)

        # ── Show live check card ──────────────────────────────────────────────
        alt_display = (f"{alt:.1f} m  (allowed {ROOM_ALT_MIN}–{ROOM_ALT_MAX} m)"
                       if alt is not None else "unavailable")

        st.markdown(f"""
        <div class="metric-card">
          {check_row_html("Inside room boundary",
                          "Yes" if in_polygon else "No — outside polygon",
                          in_polygon)}
          {check_row_html("Altitude / floor",
                          alt_display,
                          alt_ok if not alt_unknown else True)}
          {check_row_html("Latitude",  f"{lat:.6f}°", True)}
          {check_row_html("Longitude", f"{lon:.6f}°", True)}
        </div>
        """, unsafe_allow_html=True)

        # ── Gate 1: polygon ───────────────────────────────────────────────────
        if not in_polygon:
            banner("You are outside the room boundary. Move inside and refresh.", "error")
            st.stop()

        # ── Gate 2: altitude ──────────────────────────────────────────────────
        if alt_unknown:
            banner("Could not fetch altitude — floor check skipped. Polygon OK.", "warn")
        elif not alt_ok:
            banner(
                f"Wrong floor — your altitude is {alt:.1f} m "
                f"(room requires {ROOM_ALT_MIN}–{ROOM_ALT_MAX} m).",
                "error"
            )
            st.stop()

        banner(
            "Location verified — inside room"
            + (f", floor OK ({alt:.1f} m)" if not alt_unknown else "")
            + ".",
            "ok"
        )

    # ── Load registered faces ─────────────────────────────────────────────────
    face_db = load_faces()
    if not face_db:
        banner("No students registered. Go to Register first.", "warn")
        st.stop()

    # ── Photo capture & recognition ───────────────────────────────────────────
    section("Take Photo to Mark Attendance")
    banner("📷  Position your face clearly in frame, then click the capture button.", "info")

    col_cam, col_result = st.columns([3, 2])

    with col_cam:
        photo = st.camera_input("Capture your face")

    with col_result:
        st.markdown("#### Result")

        if photo is None:
            st.markdown("""
            <div class="banner b-info">
              ℹ Take a photo to begin recognition.
            </div>""", unsafe_allow_html=True)

        else:
            with st.spinner("Recognising face…"):
                frame = cv2.cvtColor(np.array(Image.open(photo)), cv2.COLOR_RGB2BGR)
                emb   = get_embedding(frame)

            if emb is None:
                st.markdown("""
                <div class="banner b-err">
                  ✕ No face detected in photo.<br>
                  <span style="font-size:.75rem;opacity:.8;">
                    Try better lighting or move closer.
                  </span>
                </div>""", unsafe_allow_html=True)

            else:
                name, sim = match_face(emb, face_db)

                if name is None:
                    st.markdown(f"""
                    <div class="banner b-err">
                      ✕ Face not recognised.<br>
                      <span style="font-size:.75rem;opacity:.8;">
                        Best similarity: {sim:.1%} (threshold {COSINE_THRESH:.0%}).<br>
                        Register first or retake in better light.
                      </span>
                    </div>""", unsafe_allow_html=True)

                else:
                    ok = mark_attendance_db(name, lat, lon, alt, location_name, sim)

                    if ok:
                        alt_str = f" · Alt {alt:.1f} m" if alt is not None else ""
                        st.markdown(f"""
                        <div class="banner b-ok" style="font-size:1rem;padding:.9rem 1.2rem;">
                          ✓ Attendance marked!<br>
                          <strong style="font-size:1.15rem;">{name}</strong><br>
                          <span style="font-size:.75rem;opacity:.8;">
                            Similarity {sim:.1%} · {datetime.now().strftime("%H:%M:%S")}{alt_str}
                          </span>
                        </div>""", unsafe_allow_html=True)
                        st.balloons()
                    else:
                        st.markdown(f"""
                        <div class="banner b-warn">
                          ⚠ Already marked today.<br>
                          <strong>{name}</strong> — attendance already recorded for {date.today()}.
                        </div>""", unsafe_allow_html=True)

                # ── Similarity progress bar ───────────────────────────────────
                bar_pct   = int(sim * 100)
                bar_color = "#10b981" if sim >= COSINE_THRESH else "#ef4444"
                st.markdown(f"""
                <div style="margin-top:.8rem;">
                  <div class="metric-label" style="margin-bottom:.3rem;">Face Similarity</div>
                  <div style="background:#1c2436;border-radius:6px;height:12px;overflow:hidden;">
                    <div style="width:{bar_pct}%;height:100%;background:{bar_color};
                                border-radius:6px;transition:width .4s;"></div>
                  </div>
                  <div style="font-family:'JetBrains Mono',monospace;font-size:.75rem;
                              color:#64748b;margin-top:.3rem;">
                    {sim:.1%} / threshold {COSINE_THRESH:.0%}
                  </div>
                </div>""", unsafe_allow_html=True)

    st.markdown("""
    <div class="metric-card" style="margin-top:1rem;">
      <div class="metric-label">Tips for accurate recognition</div><br>
      <div class="check-row ck-ok"><span class="dot"></span>Same lighting as when you registered</div>
      <div class="check-row ck-ok"><span class="dot"></span>Face centred, looking straight at camera</div>
      <div class="check-row ck-ok"><span class="dot"></span>Retake photo if first attempt fails</div>
      <div class="check-row ck-bad"><span class="dot"></span>Avoid harsh shadows or backlight</div>
    </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  RECORDS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Records":
    section("Attendance Records")

    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql(
        "SELECT name, date, time, latitude, longitude, altitude, location, similarity "
        "FROM attendance ORDER BY date DESC, time DESC",
        conn
    )
    conn.close()

    if df.empty:
        banner("No records yet.", "info")
    else:
        cf1, cf2 = st.columns(2)
        with cf1:
            sel_name = st.selectbox("Student",
                                    ["All"] + sorted(df["name"].unique().tolist()))
        with cf2:
            sel_date = st.selectbox("Date",
                                    ["All"] + sorted(df["date"].unique().tolist(), reverse=True))

        filt = df.copy()
        if sel_name != "All": filt = filt[filt["name"] == sel_name]
        if sel_date != "All": filt = filt[filt["date"] == sel_date]

        st.dataframe(filt, use_container_width=True)

        cc1, cc2 = st.columns(2)
        cc1.download_button("⬇ Download CSV", filt.to_csv(index=False),
                            "attendance.csv", mime="text/csv")
        cc2.metric("Records shown", len(filt))
