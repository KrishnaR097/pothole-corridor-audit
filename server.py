import base64
import hashlib
import hmac
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import torch
from fastapi import Cookie, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from ultralytics import YOLO

APP_ROOT = Path(__file__).resolve().parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from analytics.analytics import generate_analytics_charts
from geometry.geometry import (
    compute_metric_dimensions,
    compute_severity_score,
    estimate_gps_point,
    is_vehicle_hazard,
)

OUTPUT_DIR = Path(os.environ.get("AUDIT_OUT_DIR", APP_ROOT / "outputs"))
COMPLAINTS_DIR = Path(os.environ.get("COMPLAINTS_DIR", APP_ROOT / "complaints"))
MODELS_DIR = APP_ROOT / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
COMPLAINTS_DIR.mkdir(parents=True, exist_ok=True)

SECRET_KEY = os.environ.get("PORTAL_SECRET", "pothole-corridor-audit-secret-key")

USERS_DB = {
    "admin": {"password": "pwd", "role": "admin", "name": "Municipal Chief Engineer"},
    "user": {"password": "user123", "role": "user", "name": "Field Inspector / Citizen"},
}

COLS = [
    "ID", "Severity", "Severity Score", "Depth (cm)", "Width (cm)",
    "Length (cm)", "Distance (m)", "Latitude", "Longitude",
    "In Ego Lane", "Source Video", "Timestamp"
]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BEST_WEIGHTS = MODELS_DIR / "best.pt"
if not BEST_WEIGHTS.exists() or BEST_WEIGHTS.stat().st_size < 100_000:
    alt = [p for p in APP_ROOT.rglob("best.pt") if p.stat().st_size >= 100_000]
    if alt:
        BEST_WEIGHTS = alt[0]

print(f"Compute Backend: {DEVICE.upper()} | Weights: {BEST_WEIGHTS}")
pothole_model = YOLO(str(BEST_WEIGHTS)).to(DEVICE) if BEST_WEIGHTS.exists() else YOLO("yolov8n.pt").to(DEVICE)
vehicle_model = YOLO("yolov8n.pt").to(DEVICE)
VEHICLE_CLASSES = [2, 5, 7]

app = FastAPI(title="Pothole Corridor Audit Portal")
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")
app.mount("/complaints", StaticFiles(directory=str(COMPLAINTS_DIR)), name="complaints")
app.mount("/static", StaticFiles(directory=str(APP_ROOT / "static")), name="static")


def sign_token(username: str, role: str) -> str:
    payload = base64.urlsafe_b64encode(json.dumps({"u": username, "r": role}).encode()).decode()
    sig = hmac.new(SECRET_KEY.encode(), payload.encode(), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def verify_token(token: Optional[str]) -> Optional[dict]:
    if not token or "." not in token:
        return None
    payload, sig = token.split(".", 1)
    expected = hmac.new(SECRET_KEY.encode(), payload.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        return None
    try:
        data = json.loads(base64.urlsafe_b64decode(payload.encode()).decode())
        if data.get("u") in USERS_DB:
            return {"username": data["u"], "role": data.get("r", USERS_DB[data["u"]]["role"])}
    except Exception:
        return None
    return None


def get_session(request: Request, audit_session: Optional[str] = Cookie(default=None)) -> Optional[dict]:
    auth = request.headers.get("Authorization", "")
    if auth.startswith("Bearer "):
        sess = verify_token(auth.split(" ", 1)[1].strip())
        if sess:
            return sess
    return verify_token(audit_session)


def safe_slug(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "route").strip().lower()).strip("_")
    return slug or "route"


def estimate_coldmix_bags(records: list) -> dict:
    total_vol_m3 = 0.0
    for r in records or []:
        try:
            l_m = max(0.05, float(r.get("Length (cm)", 25.0)) / 100.0)
            w_m = max(0.05, float(r.get("Width (cm)", 25.0)) / 100.0)
            d_m = max(0.02, float(r.get("Depth (cm)", 5.0)) / 100.0)
            total_vol_m3 += l_m * w_m * d_m * 1.15
        except Exception:
            continue
    kg = round(total_vol_m3 * 2100.0, 1)
    bags = int(np.ceil(kg / 25.0)) if kg > 0 else 0
    return {"volume_m3": round(total_vol_m3, 4), "coldmix_kg": kg, "bags_25kg": bags}


def transcode_h264(src: Path, dst: Path) -> Path:
    if not src.exists():
        return src
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(src), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        return dst if dst.exists() and dst.stat().st_size > 0 else src
    except Exception:
        return src


def verify_after_proof(media_path: Path, out_image_path: Path) -> dict:
    ext = media_path.suffix.lower()
    remaining_detections = 0
    annotated = None

    if ext in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        cap = cv2.VideoCapture(str(media_path))
        sampled = 0
        while cap.isOpened() and sampled < 25:
            ok, frame = cap.read()
            if not ok:
                break
            if sampled % 3 == 0:
                res = pothole_model.predict(frame, conf=0.30, device=DEVICE, verbose=False)
                cnt = sum(len(r.boxes) for r in res if r.boxes is not None)
                remaining_detections = max(remaining_detections, cnt)
                if annotated is None:
                    annotated = frame.copy()
                    for r in res:
                        if r.boxes is not None:
                            for b in r.boxes.xyxy.cpu().numpy():
                                x1, y1, x2, y2 = [int(v) for v in b]
                                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 230), 2)
            sampled += 1
        cap.release()
    else:
        img = cv2.imread(str(media_path))
        if img is not None:
            res = pothole_model.predict(img, conf=0.30, device=DEVICE, verbose=False)
            remaining_detections = sum(len(r.boxes) for r in res if r.boxes is not None)
            annotated = img.copy()
            for r in res:
                if r.boxes is not None:
                    for b in r.boxes.xyxy.cpu().numpy():
                        x1, y1, x2, y2 = [int(v) for v in b]
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 230), 2)

    if annotated is not None:
        cv2.imwrite(str(out_image_path), annotated)

    verified = remaining_detections == 0
    return {
        "remaining_detections": int(remaining_detections),
        "verdict": "Verified Repaired" if verified else "Potholes Still Detected",
        "proof_image_url": f"/complaints/{out_image_path.parent.name}/{out_image_path.name}?t={int(time.time())}" if out_image_path.exists() else None,
        "checked_at": datetime.now().isoformat(),
    }


def run_pothole_pipeline(video_path: Path, cam_h: float, cam_fov: float, cam_pitch: float, route_name: str, ward: str, route_km: float):
    pothole_model.predictor = None
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Unable to open uploaded video file.")

    fps = max(1, min(60, int(cap.get(cv2.CAP_PROP_FPS)) or 30))
    total_frames = max(1.0, float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1.0))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720

    raw_out = OUTPUT_DIR / "annotated_raw.mp4"
    clean_out = OUTPUT_DIR / "annotated_clean.mp4"
    writer = cv2.VideoWriter(str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    ROAD_HALF_WIDTH = 3.6
    EGO_LANE_HALF_WIDTH = 1.75
    HORIZON_Y = int(height * 0.48)
    MIN_DETECTION_Y = int(height * 0.54)

    cx, cy = width / 2.0, height / 2.0
    fx = (width / 2.0) / np.tan(np.radians(max(20.0, float(cam_fov)) / 2.0))
    fy = fx
    theta = np.radians(float(cam_pitch))

    base_lat, base_lon = 12.9716, 77.5946
    base_name = video_path.name
    smooth_tracks = {}
    seen_track_records = {}

    alert_msg = ""
    alert_color_text = (255, 255, 255)
    alert_frames_left = 0
    frame_idx = 0
    current_speed = 52.0

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        frame_idx += 1
        sec_stamp = round(frame_idx / float(fps), 2)
        progress_frac = min(1.0, frame_idx / total_frames)

        if frame.shape[1] != width or frame.shape[0] != height:
            frame = cv2.resize(frame, (width, height))

        frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        veh_res = vehicle_model.predict(frame, conf=0.22, classes=VEHICLE_CLASSES, device=DEVICE, verbose=False)
        vehicle_boxes = (
            veh_res[0].boxes.xyxy.cpu().numpy()
            if (veh_res and veh_res[0].boxes is not None and len(veh_res[0].boxes) > 0)
            else []
        )

        results = pothole_model.track(
            frame, persist=True, tracker="bytetrack.yaml",
            conf=0.35, iou=0.45, imgsz=640, device=DEVICE, classes=[0], verbose=False
        )

        frame_has_severe_7m = False
        frame_has_mod_7m = False
        frame_has_severe_30m = False
        closest_severe_7m = 999.0
        closest_mod_7m = 999.0
        closest_severe_30m = 999.0

        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            has_masks = results[0].masks is not None and len(results[0].masks.data) > 0
            masks = results[0].masks.data.cpu().numpy() if has_masks else [None] * len(boxes)

            for box, track_id, mask_tensor in zip(boxes, track_ids, masks):
                bx1, by1, bx2, by2 = box
                bw, bh = bx2 - bx1, by2 - by1
                if by2 < MIN_DETECTION_Y or by1 < (HORIZON_Y - 15):
                    continue
                if is_vehicle_hazard(box, vehicle_boxes):
                    continue
                if bw > (width * 0.55) or bh > (height * 0.35) or (bw * bh) < 150:
                    continue

                if mask_tensor is not None:
                    mask_resized = cv2.resize(mask_tensor, (width, height), interpolation=cv2.INTER_NEAREST)
                    binary_mask = (mask_resized > 0.5).astype(np.uint8)
                else:
                    binary_mask = np.zeros((height, width), dtype=np.uint8)
                    binary_mask[max(0, int(by1)):min(height, int(by2)), max(0, int(bx1)):min(width, int(bx2))] = 1
                binary_mask[:HORIZON_Y, :] = 0

                v_coords, u_coords = np.where(binary_mask > 0)
                if len(v_coords) < 20:
                    continue

                v_bottom = float(np.max(v_coords))
                u_center = float(np.mean(u_coords))
                alpha_bottom = np.arctan((v_bottom - cy) / fy)
                total_angle = max(theta + alpha_bottom, np.radians(1.2))
                raw_dist = float(np.clip(float(cam_h) / np.tan(total_angle), 0.5, 75.0))

                curr_box = np.array(box, dtype=np.float32)
                if track_id in smooth_tracks:
                    prev_b = np.array(smooth_tracks[track_id][:4], dtype=np.float32)
                    prev_dist = float(smooth_tracks[track_id][4])
                    sb = 0.65 * curr_box + 0.35 * prev_b
                    s_dist = 0.65 * raw_dist + 0.35 * prev_dist
                else:
                    sb, s_dist = curr_box, raw_dist

                smooth_tracks[track_id] = [float(sb[0]), float(sb[1]), float(sb[2]), float(sb[3]), float(s_dist)]
                x1, y1, x2, y2 = sb.astype(int)

                lateral_offset_m = float((u_center - cx) * s_dist / fx)
                if abs(lateral_offset_m) > ROAD_HALF_WIDTH:
                    continue

                w_cm, l_cm, depth_cm, severity = compute_metric_dimensions(
                    frame_gray, binary_mask, s_dist, fx, fy, [x1, y1, x2, y2]
                )
                is_ego_lane = abs(lateral_offset_m) <= EGO_LANE_HALF_WIDTH
                sev_score = compute_severity_score(depth_cm, w_cm, l_cm, is_ego_lane, s_dist)
                lat_pt, lon_pt = estimate_gps_point(
                    base_lat, base_lon, s_dist, lateral_offset_m,
                    step_fraction=progress_frac * max(0.1, route_km)
                )

                seen_track_records[int(track_id)] = {
                    "ID": int(track_id),
                    "Severity": severity,
                    "Severity Score": sev_score,
                    "Depth (cm)": round(depth_cm, 1),
                    "Width (cm)": round(w_cm, 1),
                    "Length (cm)": round(l_cm, 1),
                    "Distance (m)": round(s_dist, 1),
                    "Latitude": lat_pt,
                    "Longitude": lon_pt,
                    "In Ego Lane": bool(is_ego_lane),
                    "Source Video": base_name,
                    "Timestamp": f"{sec_stamp}s",
                }

                if is_ego_lane:
                    if s_dist <= 7.0:
                        if severity == "Severe":
                            frame_has_severe_7m = True
                            closest_severe_7m = min(closest_severe_7m, s_dist)
                        elif severity == "Moderate":
                            frame_has_mod_7m = True
                            closest_mod_7m = min(closest_mod_7m, s_dist)
                    elif s_dist <= 30.0 and severity == "Severe":
                        frame_has_severe_30m = True
                        closest_severe_30m = min(closest_severe_30m, s_dist)

                color = (0, 0, 255) if severity == "Severe" else (0, 255, 255) if severity == "Moderate" else (0, 255, 0)
                colored_mask = np.zeros_like(frame, dtype=np.uint8)
                colored_mask[binary_mask > 0] = color
                frame = cv2.addWeighted(frame, 1.0, colored_mask, 0.35, 0)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                tag = f"ID:{track_id} | {severity} | D:{depth_cm:.1f}cm | W:{w_cm:.0f}cm L:{l_cm:.0f}cm | Dist:{s_dist:.1f}m"
                font_scale = max(0.32, min(0.45, width / 2600.0))
                (t_w, t_h), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                box_y1 = max(0, y1 - t_h - 8)
                box_y2 = max(0, y1)
                cv2.rectangle(frame, (x1, box_y1), (x1 + t_w + 8, box_y2), color, -1)
                text_fg = (255, 255, 255) if severity == "Severe" else (0, 0, 0)
                cv2.putText(frame, tag, (x1 + 4, box_y2 - 4), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_fg, 1, cv2.LINE_AA)

        if frame_has_severe_7m:
            alert_msg = f"ALERT: SEVERE POTHOLE AHEAD! ({closest_severe_7m:.1f}m)"
            alert_color_text = (0, 0, 255)
            alert_frames_left = fps
        elif frame_has_mod_7m and not frame_has_severe_7m:
            alert_msg = f"ALERT: MODERATE POTHOLE AHEAD! ({closest_mod_7m:.1f}m)"
            alert_color_text = (0, 165, 255)
            alert_frames_left = fps
        elif frame_has_severe_30m and alert_frames_left == 0:
            alert_msg = f"POTHOLE AHEAD IN {closest_severe_30m:.0f} METERS (SEVERE)"
            alert_color_text = (0, 140, 255)
            alert_frames_left = fps

        if alert_frames_left > 0:
            (a_w, _), _ = cv2.getTextSize(alert_msg, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            a_x = max(10, (width - a_w) // 2)
            cv2.putText(frame, alert_msg, (a_x, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(frame, alert_msg, (a_x, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.65, alert_color_text, 2, cv2.LINE_AA)
            alert_frames_left -= 1

        target_speed = 51.0 if (frame_has_severe_7m or frame_has_mod_7m or frame_has_severe_30m) else 57.0
        current_speed = float(np.clip(current_speed + (target_speed - current_speed) * 0.05, 50.0, 60.0))
        speed_text = f"SPD: {int(round(current_speed))} km/h"
        (s_w, _), _ = cv2.getTextSize(speed_text, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)
        spd_x = max(10, width - s_w - 25)
        cv2.putText(frame, speed_text, (spd_x, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.putText(frame, speed_text, (spd_x, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (180, 40, 0), 2, cv2.LINE_AA)

        writer.write(frame)

    cap.release()
    writer.release()

    final_video = transcode_h264(raw_out, clean_out)
    rows = list(seen_track_records.values())
    df = pd.DataFrame(rows, columns=COLS) if rows else pd.DataFrame(columns=COLS)
    csv_path = OUTPUT_DIR / "municipal_work_order.csv"
    df.to_csv(csv_path, index=False)

    chart_path = OUTPUT_DIR / "road_safety_analytics.png"
    generate_analytics_charts(df, out_path=str(chart_path))

    mat = estimate_coldmix_bags(rows)
    ts_q = int(time.time())
    summary = {
        "route_name": route_name,
        "ward": ward or "General Ward",
        "route_distance_km": route_km,
        "source_video": base_name,
        "total_potholes": int(len(df)),
        "severe": int((df["Severity"] == "Severe").sum()) if len(df) else 0,
        "moderate": int((df["Severity"] == "Moderate").sum()) if len(df) else 0,
        "mild": int((df["Severity"] == "Mild").sum()) if len(df) else 0,
        "severe_in_150m": int(((df["Severity"] == "Severe") & (df["Distance (m)"] <= 150.0)).sum()) if len(df) else 0,
        "avg_depth_cm": round(float(df["Depth (cm)"].mean()), 1) if len(df) else 0.0,
        "avg_severity_score": round(float(df["Severity Score"].mean()), 1) if len(df) else 0.0,
        "material": mat,
        "video_url": f"/outputs/{final_video.name}?t={ts_q}",
        "csv_url": f"/outputs/{csv_path.name}?t={ts_q}",
        "chart_url": f"/outputs/{chart_path.name}?t={ts_q}",
        "records": df.to_dict(orient="records"),
        "updated_at": datetime.now().isoformat(),
    }
    (OUTPUT_DIR / "latest_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


class LoginRequest(BaseModel):
    username: str
    password: str
    login_mode: str


class SignupRequest(BaseModel):
    username: str
    password: str
    name: Optional[str] = "Field Inspector"


class ComplaintCreateRequest(BaseModel):
    route_name: str
    ward: Optional[str] = "General Ward"
    route_distance_km: float = 2.5
    notes: Optional[str] = ""


class ComplaintStatusRequest(BaseModel):
    status: str
    contractor: Optional[str] = ""
    admin_remark: Optional[str] = ""


@app.get("/", response_class=HTMLResponse)
def home():
    html_file = APP_ROOT / "static" / "index.html"
    return HTMLResponse(html_file.read_text(encoding="utf-8"))


@app.post("/api/login")
def login(req: LoginRequest):
    user = USERS_DB.get(req.username.strip())
    if not user or user["password"] != req.password:
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    if req.login_mode == "admin" and user["role"] != "admin":
        raise HTTPException(status_code=403, detail="This account does not have Admin privileges.")
    if req.login_mode == "user" and user["role"] != "user":
        raise HTTPException(status_code=403, detail="Please use the Admin Login portal for admin accounts.")

    token = sign_token(req.username.strip(), user["role"])
    resp = JSONResponse({
        "ok": True,
        "token": token,
        "username": req.username.strip(),
        "role": user["role"],
        "name": user["name"],
    })
    resp.set_cookie("audit_session", token, httponly=True, samesite="lax")
    return resp


@app.post("/api/signup")
def signup(req: SignupRequest):
    uname = req.username.strip()
    if not uname or len(req.password) < 3:
        raise HTTPException(status_code=400, detail="Enter a username and password (min 3 chars).")
    if uname in USERS_DB:
        raise HTTPException(status_code=409, detail="Username already exists.")
    USERS_DB[uname] = {"password": req.password, "role": "user", "name": req.name or uname}
    return {"ok": True, "message": "User account created. Sign in using User Login."}


@app.get("/api/me")
def me(request: Request, audit_session: Optional[str] = Cookie(default=None)):
    sess = get_session(request, audit_session)
    if not sess:
        return {"authenticated": False}
    info = USERS_DB[sess["username"]]
    return {"authenticated": True, "username": sess["username"], "role": sess["role"], "name": info["name"]}


@app.get("/api/latest-audit")
def latest_audit():
    p = OUTPUT_DIR / "latest_audit.json"
    if not p.exists():
        empty_chart = OUTPUT_DIR / "road_safety_analytics.png"
        if not empty_chart.exists():
            generate_analytics_charts(pd.DataFrame(columns=COLS), out_path=str(empty_chart))
        return {
            "records": [], "total_potholes": 0, "severe": 0, "moderate": 0, "mild": 0,
            "severe_in_150m": 0, "avg_depth_cm": 0.0, "avg_severity_score": 0.0,
            "ward": "General Ward",
            "chart_url": "/outputs/road_safety_analytics.png",
            "material": {"volume_m3": 0.0, "coldmix_kg": 0.0, "bags_25kg": 0}
        }
    return json.loads(p.read_text(encoding="utf-8"))


@app.post("/api/audit")
async def run_audit(
    request: Request,
    video: UploadFile = File(...),
    route_name: str = Form(...),
    ward: str = Form("General Ward"),
    route_distance_km: float = Form(2.5),
    cam_height: float = Form(1.2),
    cam_fov: float = Form(65.0),
    cam_pitch: float = Form(10.0),
    audit_session: Optional[str] = Cookie(default=None),
):
    sess = get_session(request, audit_session)
    if not sess:
        raise HTTPException(status_code=401, detail="Please log in first.")
    if not route_name or len(route_name.strip()) < 4:
        raise HTTPException(status_code=400, detail="Please enter a valid route name.")

    tmp_in = OUTPUT_DIR / f"upload_{int(time.time())}_{Path(video.filename or 'clip.mp4').name}"
    with tmp_in.open("wb") as f:
        shutil.copyfileobj(video.file, f)

    summary = run_pothole_pipeline(
        tmp_in, cam_height, cam_fov, cam_pitch,
        route_name.strip(), (ward or "General Ward").strip(), float(route_distance_km)
    )
    summary["submitted_by"] = sess["username"]
    return summary


@app.post("/api/complaints")
def create_complaint(req: ComplaintCreateRequest, request: Request, audit_session: Optional[str] = Cookie(default=None)):
    sess = get_session(request, audit_session)
    if not sess:
        raise HTTPException(status_code=401, detail="Please log in first.")
    if not req.route_name or len(req.route_name.strip()) < 4:
        raise HTTPException(status_code=400, detail="Enter a valid route name.")

    slug = safe_slug(req.route_name)
    rdir = COMPLAINTS_DIR / slug
    rdir.mkdir(parents=True, exist_ok=True)

    prev_file = rdir / "complaint.json"
    prev_data = json.loads(prev_file.read_text(encoding="utf-8")) if prev_file.exists() else {}
    prev_submissions = int(prev_data.get("submission_count", 0))
    was_resolved_before = prev_data.get("status") == "Resolved"
    dlp_flag = bool(was_resolved_before or prev_submissions >= 1)

    latest_p = OUTPUT_DIR / "latest_audit.json"
    latest_data = json.loads(latest_p.read_text(encoding="utf-8")) if latest_p.exists() else {}
    records = latest_data.get("records") or []
    df = pd.DataFrame(records, columns=COLS) if records else pd.DataFrame(columns=COLS)

    csv_dest = rdir / f"{slug}_work_order.csv"
    df.to_csv(csv_dest, index=False)

    chart_dest = rdir / f"{slug}_analytics_pie.png"
    generate_analytics_charts(df, out_path=str(chart_dest))

    vid_src = OUTPUT_DIR / "annotated_clean.mp4"
    vid_dest = rdir / f"{slug}_annotated_video.mp4"
    has_video = False
    if vid_src.exists():
        shutil.copy2(vid_src, vid_dest)
        has_video = True

    severe_cnt = int((df["Severity"] == "Severe").sum()) if len(df) else 0
    mod_cnt = int((df["Severity"] == "Moderate").sum()) if len(df) else 0
    mild_cnt = int((df["Severity"] == "Mild").sum()) if len(df) else 0
    severe_150 = int(((df["Severity"] == "Severe") & (df["Distance (m)"] <= 150.0)).sum()) if len(df) else 0
    avg_sev_score = round(float(df["Severity Score"].mean()), 1) if len(df) else 0.0
    mat = estimate_coldmix_bags(records)
    chosen_ward = (req.ward or latest_data.get("ward") or prev_data.get("ward") or "General Ward").strip()
    source_video = latest_data.get("source_video") or "dashcam_clip.mp4"

    record = {
        "slug": slug,
        "route_name": req.route_name.strip(),
        "ward": chosen_ward,
        "route_distance_km": float(req.route_distance_km),
        "source_video": source_video,
        "notes": req.notes or "",
        "status": "Open",
        "contractor": prev_data.get("contractor", "Unassigned"),
        "admin_remark": prev_data.get("admin_remark", ""),
        "after_proof": prev_data.get("after_proof"),
        "dlp_repeat_flag": dlp_flag,
        "submission_count": prev_submissions + 1,
        "raised_by": sess["username"],
        "raised_at": datetime.now().isoformat(),
        "saved_folder": str(rdir),
        "records": records,
        "record_count": len(records),
        "severe_count": severe_cnt,
        "moderate_count": mod_cnt,
        "mild_count": mild_cnt,
        "severe_in_150m": severe_150,
        "avg_severity_score": avg_sev_score,
        "material": mat,
        "csv_url": f"/complaints/{slug}/{csv_dest.name}",
        "csv_filename": csv_dest.name,
        "chart_url": f"/complaints/{slug}/{chart_dest.name}",
        "video_url": f"/complaints/{slug}/{vid_dest.name}" if has_video else None,
    }
    prev_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return {"ok": True, "complaint": record}


@app.post("/api/complaints/{slug}/after-proof")
async def upload_after_proof(
    slug: str,
    proof: UploadFile = File(...),
    request: Request = None,
    audit_session: Optional[str] = Cookie(default=None),
):
    sess = get_session(request, audit_session)
    if not sess:
        raise HTTPException(status_code=401, detail="Please log in first.")

    rdir = COMPLAINTS_DIR / safe_slug(slug)
    cfile = rdir / "complaint.json"
    if not cfile.exists():
        raise HTTPException(status_code=404, detail="Complaint not found.")

    suffix = Path(proof.filename or "after.jpg").suffix.lower() or ".jpg"
    raw_proof = rdir / f"after_proof_raw{suffix}"
    out_img = rdir / "after_proof_verified.jpg"
    with raw_proof.open("wb") as f:
        shutil.copyfileobj(proof.file, f)

    proof_info = verify_after_proof(raw_proof, out_img)
    proof_info["uploaded_by"] = sess["username"]

    data = json.loads(cfile.read_text(encoding="utf-8"))
    data["after_proof"] = proof_info
    cfile.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return {"ok": True, "complaint": data}


@app.get("/api/complaints")
def list_complaints(request: Request, audit_session: Optional[str] = Cookie(default=None)):
    sess = get_session(request, audit_session)
    if not sess:
        raise HTTPException(status_code=401, detail="Please log in first.")

    items = []
    for sub in sorted(COMPLAINTS_DIR.iterdir()):
        if not sub.is_dir():
            continue
        cfile = sub / "complaint.json"
        if cfile.exists():
            data = json.loads(cfile.read_text(encoding="utf-8"))
            if sess["role"] == "admin" or data.get("raised_by") == sess["username"]:
                items.append(data)

    users_summary = [
        {"username": u, "role": info["role"], "name": info["name"]}
        for u, info in USERS_DB.items()
    ] if sess["role"] == "admin" else []

    return {"role": sess["role"], "complaints": items, "users": users_summary}


@app.patch("/api/complaints/{slug}/status")
def update_complaint_status(slug: str, req: ComplaintStatusRequest, request: Request, audit_session: Optional[str] = Cookie(default=None)):
    sess = get_session(request, audit_session)
    if not sess:
        raise HTTPException(status_code=401, detail="Please log in first.")
    if sess["role"] != "admin":
        raise HTTPException(status_code=403, detail="Admin privileges required to update complaint status.")

    cfile = COMPLAINTS_DIR / safe_slug(slug) / "complaint.json"
    if not cfile.exists():
        raise HTTPException(status_code=404, detail="Complaint not found.")

    data = json.loads(cfile.read_text(encoding="utf-8"))
    data["status"] = req.status
    if req.contractor is not None and req.contractor.strip():
        data["contractor"] = req.contractor.strip()
    data["admin_remark"] = req.admin_remark or ""
    data["updated_by"] = sess["username"]
    data["updated_at"] = datetime.now().isoformat()
    cfile.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return {"ok": True, "complaint": data}
