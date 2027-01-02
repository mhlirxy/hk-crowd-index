from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path

import pandas as pd
import requests

HKT = timezone(timedelta(hours=8))
NOW_HKT = datetime.now(HKT)
TODAY_STR = NOW_HKT.strftime("%Y-%m-%d")

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
MASTER_DIR = DATA_DIR / "master"
CACHE_DIR = DATA_DIR / "static_cache"
META_DIR = DATA_DIR / "meta"
HASH_PATH = META_DIR / "static_hashes.json"
STATUS_PATH = META_DIR / "daily_status.json"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; HKCrowdIndexDaily/1.0)",
    "Accept": "application/json, text/csv, */*;q=0.8",
}

IMMD_URL = "https://www.immd.gov.hk/opendata/hkt/transport/immigration_clearance/statistics_on_daily_passenger_traffic.csv"
CARPARK_INFO_URL = "https://api.data.gov.hk/v1/carpark-info-vacancy?data=info&lang=zh_TW"
DET_INFO_URL = "https://static.data.gov.hk/td/traffic-data-strategic-major-roads/info/traffic_speed_volume_occ_info.csv"
METER_INFO_URL = "https://resource.data.one.gov.hk/td/psiparkingspaces/spaceinfo/parkingspaces.csv"

EN_TO_TC_DISTRICT = {
    "central and western": "中西區",
    "central & western": "中西區",
    "wan chai": "灣仔區",
    "eastern": "東區",
    "southern": "南區",
    "yau tsim mong": "油尖旺區",
    "sham shui po": "深水埗區",
    "kowloon city": "九龍城區",
    "wong tai sin": "黃大仙區",
    "kwun tong": "觀塘區",
    "kwai tsing": "葵青區",
    "tsuen wan": "荃灣區",
    "tuen mun": "屯門區",
    "yuen long": "元朗區",
    "north": "北區",
    "tai po": "大埔區",
    "sha tin": "沙田區",
    "sai kung": "西貢區",
    "islands": "離島區",
}


def norm_dist(s: str) -> str:
    return str(s or "").strip().rstrip("區")


def http_get(url: str, timeout: int = 35) -> requests.Response:
    r = requests.get(url, headers=HEADERS, timeout=timeout)
    r.raise_for_status()
    return r


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_hashes() -> dict[str, str]:
    if HASH_PATH.exists():
        return json.loads(HASH_PATH.read_text(encoding="utf-8"))
    return {}


def save_hashes(hashes: dict[str, str]) -> None:
    META_DIR.mkdir(parents=True, exist_ok=True)
    HASH_PATH.write_text(json.dumps(hashes, ensure_ascii=False, indent=2), encoding="utf-8")


def update_immd_daily() -> dict:
    raw = http_get(IMMD_URL, timeout=45).content
    df = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig", dtype=str)
    df.columns = df.columns.astype(str).str.strip()

    col_map = {
        "日期": "date_raw",
        "管制站": "checkpoint",
        "入境 / 出境": "direction",
        "香港居民": "hk_residents",
        "內地訪客": "mainland_visitors",
        "其他訪客": "other_visitors",
        "總計": "total",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    df["date"] = pd.to_datetime(df["date_raw"], format="%d-%m-%Y", errors="coerce").dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["date"]).copy()
    for c in ["hk_residents", "mainland_visitors", "other_visitors", "total"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", "", regex=False), errors="coerce").fillna(0).astype("int64")
    df["checkpoint"] = df["checkpoint"].astype(str).str.strip()
    df["direction"] = df["direction"].astype(str).str.strip()
    df_new = df[["date", "checkpoint", "direction", "hk_residents", "mainland_visitors", "other_visitors", "total"]]

    out_path = MASTER_DIR / "immd_daily.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        df_old = pd.read_parquet(out_path)
        df_all = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_all = df_new

    df_all = (
        df_all.drop_duplicates(subset=["date", "checkpoint", "direction"], keep="last")
        .sort_values(["date", "checkpoint", "direction"])
        .reset_index(drop=True)
    )
    df_all.to_parquet(out_path, index=False, compression="zstd")
    return {"status": "OK", "rows": int(len(df_all)), "latest_date": str(df_all["date"].max())}


def target_months() -> list[tuple[int, int]]:
    months = {(NOW_HKT.year, NOW_HKT.month)}
    soon = NOW_HKT + timedelta(days=3)
    months.add((soon.year, soon.month))
    return sorted(months)


def update_hko_srs(force: bool = False) -> dict:
    out_dir = MASTER_DIR / "hko_srs"
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for y, m in target_months():
        out_path = out_dir / f"{y:04d}-{m:02d}.parquet"
        if out_path.exists() and not force:
            continue
        url = f"https://data.weather.gov.hk/weatherAPI/opendata/opendata.php?dataType=SRS&rformat=json&year={y}&month={m}"
        data = http_get(url, timeout=25).json()
        rows = data.get("data", [])
        if not rows:
            continue
        df = pd.DataFrame(rows, columns=["date", "sunrise", "transit", "sunset"])
        df.to_parquet(out_path, index=False, compression="zstd")
        saved.append(out_path.name)
    return {"status": "OK", "saved": saved}


def update_hko_tide(force: bool = False) -> dict:
    out_dir = MASTER_DIR / "hko_tide_qub"
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    cols = [
        "month", "day",
        "time_1", "height_1_m",
        "time_2", "height_2_m",
        "time_3", "height_3_m",
        "time_4", "height_4_m",
    ]
    for y, m in target_months():
        out_path = out_dir / f"{y:04d}-{m:02d}.parquet"
        if out_path.exists() and not force:
            continue
        url = f"https://data.weather.gov.hk/weatherAPI/opendata/opendata.php?dataType=HLT&rformat=json&station=QUB&year={y}&month={m}"
        data = http_get(url, timeout=25).json()
        raw_rows = data.get("data", [])
        if not raw_rows:
            continue
        norm_rows = [(list(r) + [""] * 10)[:10] for r in raw_rows]
        df = pd.DataFrame(norm_rows, columns=cols)
        df.insert(0, "date", [f"{y:04d}-{str(mo).zfill(2)}-{str(dy).zfill(2)}" for mo, dy in zip(df["month"], df["day"])])
        for i in range(1, 5):
            df[f"height_{i}_m"] = pd.to_numeric(df[f"height_{i}_m"], errors="coerce")
        df.to_parquet(out_path, index=False, compression="zstd")
        saved.append(out_path.name)
    return {"status": "OK", "saved": saved}


def save_static_if_changed(name: str, df: pd.DataFrame, hashes: dict[str, str], cache_filename: str) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ver_dir = MASTER_DIR / "static_versions" / name
    ver_dir.mkdir(parents=True, exist_ok=True)

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    digest = sha256_bytes(csv_bytes)
    cache_path = CACHE_DIR / cache_filename

    changed = (hashes.get(name) != digest) or (not cache_path.exists())
    if changed:
        cache_path.write_bytes(csv_bytes)
        df.to_parquet(ver_dir / f"{TODAY_STR}.parquet", index=False, compression="zstd")
        hashes[name] = digest
    return {"status": "OK", "rows": int(len(df)), "changed": changed, "sha256_8": digest[:8]}


def update_carpark_info(hashes: dict[str, str]) -> dict:
    results = http_get(CARPARK_INFO_URL, timeout=30).json().get("results", [])
    rows = [
        {
            "park_Id": str(r.get("park_Id", "")).strip(),
            "name": str(r.get("name", "")).strip(),
            "district": str(r.get("district", "")).strip(),
            "latitude": r.get("latitude"),
            "longitude": r.get("longitude"),
            "nature": str(r.get("nature") or "").strip(),
        }
        for r in results
    ]
    df = pd.DataFrame(rows).sort_values("park_Id").reset_index(drop=True)
    return save_static_if_changed("carpark_info", df, hashes, "carpark_info.csv")


def update_det_info(hashes: dict[str, str]) -> dict:
    raw = http_get(DET_INFO_URL, timeout=30).content
    df = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
    df.columns = df.columns.astype(str).str.strip()
    id_col = next((c for c in df.columns if c.lower() in ("aid_id_number", "aid_id")), df.columns[0])
    df = df.rename(columns={id_col: "AID_ID_Number"})
    df["AID_ID_Number"] = df["AID_ID_Number"].astype(str).str.strip()
    df["dist_key"] = (
        df["District"].astype(str).str.strip().str.lower()
        .map(EN_TO_TC_DISTRICT).fillna("").apply(norm_dist)
    )
    keep = ["AID_ID_Number", "District", "dist_key", "Latitude", "Longitude"] + (["Road_TC"] if "Road_TC" in df.columns else [])
    df = df[[c for c in keep if c in df.columns]].drop_duplicates("AID_ID_Number").sort_values("AID_ID_Number").reset_index(drop=True)
    return save_static_if_changed("det_info", df, hashes, "det_info.csv")


def update_meter_info(hashes: dict[str, str]) -> dict:
    lines = http_get(METER_INFO_URL, timeout=35).content.decode("utf-8-sig", errors="replace").splitlines()
    hdr_idx = next(
        (i for i, ln in enumerate(lines[:20]) if "parkingspaceid" in ln.lower() and "latitude" in ln.lower()),
        0,
    )
    df = pd.read_csv(io.StringIO("\n".join(lines[hdr_idx:])), dtype=str, on_bad_lines="skip")
    df.columns = df.columns.astype(str).str.strip()
    keep = ["PoleId", "ParkingSpaceId", "District_tc", "SubDistrict_tc", "Latitude", "Longitude", "VehicleType", "LPP"]
    df = df[[c for c in keep if c in df.columns]].drop_duplicates("ParkingSpaceId").sort_values("ParkingSpaceId").reset_index(drop=True)
    # 剔除第 0 行更新日期後計算內容雜湊，避免每日無意義重複提交
    return save_static_if_changed("meter_info", df, hashes, "meter_info.csv")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-monthly", action="store_true")
    args = parser.parse_args()

    META_DIR.mkdir(parents=True, exist_ok=True)
    hashes = load_hashes()
    status: dict[str, dict] = {}

    tasks = [
        ("immd_daily", update_immd_daily),
        ("hko_srs", lambda: update_hko_srs(force=args.force_monthly)),
        ("hko_tide_qub", lambda: update_hko_tide(force=args.force_monthly)),
        ("carpark_info", lambda: update_carpark_info(hashes)),
        ("det_info", lambda: update_det_info(hashes)),
        ("meter_info", lambda: update_meter_info(hashes)),
    ]

    for name, fn in tasks:
        try:
            status[name] = fn()
        except Exception as exc:
            status[name] = {"status": "FAIL", "error": str(exc)[:200]}

    save_hashes(hashes)
    STATUS_PATH.write_text(
        json.dumps({"updated_at_hkt": NOW_HKT.isoformat(timespec="seconds"), "tasks": status}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(status, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
