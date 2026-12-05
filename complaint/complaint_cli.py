import argparse
from datetime import datetime
import json
import os
import re
import shutil
import pandas as pd


def safe_slug(name_str):
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", (name_str or "route").strip()).strip("_")
    return slug or "route"


def create_complaint(route_name, distance_km, audit_dir="outputs", complaints_dir="complaints"):
    slug = safe_slug(route_name)
    bundle_dir = os.path.join(complaints_dir, slug)
    os.makedirs(bundle_dir, exist_ok=True)

    src_csv = os.path.join(audit_dir, "municipal_work_order.csv")
    src_chart = os.path.join(audit_dir, "road_safety_analytics.png")
    src_video = os.path.join(audit_dir, "annotated_output.mp4")

    records = []
    if os.path.exists(src_csv):
        df = pd.read_csv(src_csv)
        records = df.to_dict(orient="records")
        shutil.copy2(src_csv, os.path.join(bundle_dir, f"{slug}_work_order.csv"))

    if os.path.exists(src_chart):
        shutil.copy2(src_chart, os.path.join(bundle_dir, f"{slug}_analytics_pie.png"))

    copied_video = None
    if os.path.exists(src_video):
        copied_video = os.path.join(bundle_dir, f"{slug}_annotated_video.mp4")
        shutil.copy2(src_video, copied_video)

    payload = {
        "complaint_name": route_name,
        "route_slug": slug,
        "route_distance_km": float(distance_km),
        "raised_at": datetime.now().isoformat(),
        "total_potholes": len(records),
        "artifacts": {
            "csv_work_order": os.path.join(bundle_dir, f"{slug}_work_order.csv") if os.path.exists(src_csv) else None,
            "analytics_chart": os.path.join(bundle_dir, f"{slug}_analytics_pie.png") if os.path.exists(src_chart) else None,
            "annotated_video": copied_video,
        },
        "pothole_records": records,
    }

    json_path = os.path.join(bundle_dir, f"{slug}_complaint.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved complaint bundle to: {bundle_dir}")
    print(f"Saved complaint manifest: {json_path}")


def main():
    parser = argparse.ArgumentParser(description="Package audit outputs into a municipal complaint bundle.")
    parser.add_argument("--route", required=True, help="Route name (e.g., 'RVCE to KR Market, Bengaluru')")
    parser.add_argument("--distance-km", type=float, default=4.5, help="Route distance in km")
    parser.add_argument("--audit-dir", default="outputs", help="Directory containing audit outputs")
    parser.add_argument("--complaints-dir", default="complaints", help="Output directory for complaint bundles")
    args = parser.parse_args()

    create_complaint(
        route_name=args.route,
        distance_km=args.distance_km,
        audit_dir=args.audit_dir,
        complaints_dir=args.complaints_dir,
    )


if __name__ == "__main__":
    main()
