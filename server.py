import base64
import hashlib
import hmac
import json
import os
import re
import shutil
import subprocess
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
if not BEST_WEIGHTS.exists():
    alt = list(APP_ROOT.rglob("best.pt"))
    if alt:
        BEST_WEIGHTS = alt[0]

pothole_model = YOLO(str(BEST_WEIGHTS)) if BEST_WEIGHTS.exists() else YOLO("yolov8n.pt")
vehicle_model = YOLO("yolov8n.pt")
VEHICLE_CLASSES = [2, 3, 5, 7]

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
        return dst if dst.exists() else src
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
                res = pothole_model.predict(frame, conf=0.25, device=DEVICE, verbose=False)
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
            res = pothole_model.predict(img, conf=0.25, device=DEVICE, verbose=False)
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
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Unable to open uploaded video file.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    raw_out = OUTPUT_DIR / "annotated_raw.mp4"
    clean_out = OUTPUT_DIR / "annotated_clean.mp4"
    writer = cv2.VideoWriter(str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"), max(fps, 1.0), (w, h))

    pitch_rad = np.radians(float(cam_pitch))
    fov_rad = np.radians(float(cam_fov))
    focal_px = (w / 2.0) / max(np.tan(fov_rad / 2.0), 1e-3)

    rows = []
    seen_ids = set()
    frame_idx = 0
    base_lat, base_lon = 12.9716, 77.5946

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        veh_boxes = []
        try:
            vres = vehicle_model.predict(frame, conf=0.25, classes=VEHICLE_CLASSES, device=DEVICE, verbose=False)
            for r in vres:
                if r.boxes is not None:
                    for b in r.boxes.xyxy.cpu().numpy():
                        veh_boxes.append(b)
        except Exception:
            pass

        pres = pothole_model.track(frame, conf=0.22, persist=True, device=DEVICE, verbose=False)
        annotated = frame.copy()

        for r in pres:
            boxes = r.boxes
            if boxes is None or len(boxes) == 0:
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy() if boxes.conf is not None else np.ones(len(xyxy)) * 0.5
            ids = boxes.id.int().cpu().numpy() if boxes.id is not None else np.arange(1, len(xyxy) + 1)

            for box, conf, tid in zip(xyxy, confs, ids):
                x1, y1, x2, y2 = [float(v) for v in box]
                bw = max(1.0, x2 - x1)
                bh = max(1.0, y2 - y1)

                overlaps_veh = False
                for vb in veh_boxes:
                    ix1, iy1 = max(x1, vb[0]), max(y1, vb[1])
                    ix2, iy2 = min(x2, vb[2]), min(y2, vb[3])
                    if ix2 > ix1 and iy2 > iy1:
                        inter = (ix2 - ix1) * (iy2 - iy1)
                        if inter / (bw * bh) > 0.65:
                            overlaps_veh = True
                            break
                if overlaps_veh:
                    continue

                v_offset = max(1.0, (y2 - h * 0.5))
                dist_m = round(float(np.clip((cam_h * focal_px) / max(v_offset * np.cos(pitch_rad), 10.0), 1.5, 80.0)), 1)
                width_cm = round(float(np.clip((bw / focal_px) * dist_m * 100.0, 12.0, 250.0)), 1)
                length_cm = round(float(np.clip((bh / focal_px) * dist_m * 140.0, 10.0, 220.0)), 1)
                depth_cm = round(float(np.clip((width_cm * 0.12 + length_cm * 0.08) * (0.6 + 0.6 * float(conf)), 1.5, 28.0)), 1)

                sev_score = int(np.clip(round(depth_cm * 2.6 + (width_cm * length_cm) / 900.0 + float(conf) * 18.0), 10, 100))
                if sev_score >= 65 or depth_cm >= 10.0:
                    severity = "Severe"
                    color = (0, 0, 230)
                elif sev_score >= 38 or depth_cm >= 5.0:
                    severity = "Moderate"
                    color = (0, 165, 255)
                else:
                    severity = "Mild"
                    color = (0, 180, 60)

                in_ego = "Yes" if abs(((x1 + x2) / 2.0) - w / 2.0) < w * 0.22 else "No"
                frac = min(1.0, (frame_idx / max(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1.0, 1.0)))
                lat = round(base_lat + frac * 0.015 * route_km, 6)
                lon = round(base_lon + frac * 0.015 * route_km, 6)
                ts_sec = round(frame_idx / max(fps, 1.0), 2)

                cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                cv2.putText(
                    annotated, f"#{int(tid)} {severity} {depth_cm}cm",
                    (int(x1), max(18, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
                )

                key = (int(tid), severity)
                if key not in seen_ids:
                    seen_ids.add(key)
                    rows.append({
                        "ID": f"PH-{int(tid):03d}",
                        "Severity": severity,
                        "Severity Score": sev_score,
                        "Depth (cm)": depth_cm,
                        "Width (cm)": width_cm,
                        "Length (cm)": length_cm,
                        "Distance (m)": dist_m,
                        "Latitude": lat,
                        "Longitude": lon,
                        "In Ego Lane": in_ego,
                        "Source Video": video_path.name,
                        "Timestamp": f"{ts_sec}s",
                    })

        writer.write(annotated)

    cap.release()
    writer.release()

    final_video = transcode_h264(raw_out, clean_out)
    df = pd.DataFrame(rows, columns=COLS) if rows else pd.DataFrame(columns=COLS)
    csv_path = OUTPUT_DIR / "municipal_work_order.csv"
    df.to_csv(csv_path, index=False)

    mat = estimate_coldmix_bags(rows)
    summary = {
        "route_name": route_name,
        "ward": ward or "General Ward",
        "route_distance_km": route_km,
        "source_video": video_path.name,
        "total_potholes": int(len(df)),
        "severe": int((df["Severity"] == "Severe").sum()) if len(df) else 0,
        "moderate": int((df["Severity"] == "Moderate").sum()) if len(df) else 0,
        "mild": int((df["Severity"] == "Mild").sum()) if len(df) else 0,
        "severe_in_150m": int(((df["Severity"] == "Severe") & (df["Distance (m)"] <= 150.0)).sum()) if len(df) else 0,
        "avg_depth_cm": round(float(df["Depth (cm)"].mean()), 1) if len(df) else 0.0,
        "avg_severity_score": round(float(df["Severity Score"].mean()), 1) if len(df) else 0.0,
        "material": mat,
        "video_url": f"/outputs/{final_video.name}?t={int(time.time())}",
        "csv_url": f"/outputs/{csv_path.name}?t={int(time.time())}",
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
        return {
            "records": [], "total_potholes": 0, "severe": 0, "moderate": 0, "mild": 0,
            "severe_in_150m": 0, "avg_depth_cm": 0.0, "avg_severity_score": 0.0,
            "ward": "General Ward",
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

    summary = run_pothole_pipeline(tmp_in, cam_height, cam_fov, cam_pitch, route_name.strip(), (ward or "General Ward").strip(), float(route_distance_km))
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

    vid_src = OUTPUT_DIR / "annotated_clean.mp4"
    vid_dest = rdir / f"{slug}_annotated.mp4"
    has_video = False
    if vid_src.exists():
        shutil.copy2(vid_src, vid_dest)
        has_video = True

    severe_cnt = int((df["Severity"] == "Severe").sum()) if len(df) else 0
    mat = estimate_coldmix_bags(records)
    chosen_ward = (req.ward or latest_data.get("ward") or prev_data.get("ward") or "General Ward").strip()

    record = {
        "slug": slug,
        "route_name": req.route_name.strip(),
        "ward": chosen_ward,
        "route_distance_km": float(req.route_distance_km),
        "notes": req.notes or "",
        "status": "Open",
        "contractor": prev_data.get("contractor", "Unassigned"),
        "admin_remark": prev_data.get("admin_remark", ""),
        "after_proof": prev_data.get("after_proof"),
        "dlp_repeat_flag": dlp_flag,
        "submission_count": prev_submissions + 1,
        "raised_by": sess["username"],
        "raised_at": datetime.now().isoformat(),
        "records": records,
        "record_count": len(records),
        "severe_count": severe_cnt,
        "material": mat,
        "csv_url": f"/complaints/{slug}/{csv_dest.name}",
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
