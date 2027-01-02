from __future__ import annotations

import argparse
from datetime import date as date_cls, datetime, timedelta, timezone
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
CAL_META_PATH = META_DIR / "calendar_meta.json"
SEED_CAL_PATH = REPO_ROOT / "config" / "calendar_holidays.csv"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; HKCrowdIndexDaily/1.0)",
    "Accept": "application/json, text/csv, */*;q=0.8",
}

IMMD_URL = "https://www.immd.gov.hk/opendata/hkt/transport/immigration_clearance/statistics_on_daily_passenger_traffic.csv"
CARPARK_INFO_URL = "https://api.data.gov.hk/v1/carpark-info-vacancy?data=info&lang=zh_TW"
DET_INFO_URL = "https://static.data.gov.hk/td/traffic-data-strategic-major-roads/info/traffic_speed_volume_occ_info.csv"
METER_INFO_URL = "https://resource.data.one.gov.hk/td/psiparkingspaces/spaceinfo/parkingspaces.csv"
HK_HOLIDAY_URL = "https://www.1823.gov.hk/common/ical/tc.json"
CN_HOLIDAY_TMPL = "https://raw.githubusercontent.com/NateScarlet/holiday-cn/master/{year}.json"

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

SC_TO_TC_CN = {
    "元旦": "元旦",
    "春节": "春節",
    "清明节": "清明節",
    "劳动节": "勞動節",
    "端午节": "端午節",
    "中秋节": "中秋節",
    "国庆节": "國慶節",
}
DOW_MAP = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def norm_dist(s: str) -> str:
    return str(s or "").strip().rstrip("區")


def _to_int(val) -> int:
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return 0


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
            df[c] = (
                pd.to_numeric(df[c].astype(str).str.replace(",", "", regex=False), errors="coerce")
                .fillna(0)
                .astype("int64")
            )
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
        df.insert(
            0,
            "date",
            [f"{y:04d}-{str(mo).zfill(2)}-{str(dy).zfill(2)}" for mo, dy in zip(df["month"], df["day"])],
        )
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
    keep = ["AID_ID_Number", "District", "dist_key", "Latitude", "Longitude"] + (
        ["Road_TC"] if "Road_TC" in df.columns else []
    )
    df = (
        df[[c for c in keep if c in df.columns]]
        .drop_duplicates("AID_ID_Number")
        .sort_values("AID_ID_Number")
        .reset_index(drop=True)
    )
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
    df = (
        df[[c for c in keep if c in df.columns]]
        .drop_duplicates("ParkingSpaceId")
        .sort_values("ParkingSpaceId")
        .reset_index(drop=True)
    )
    return save_static_if_changed("meter_info", df, hashes, "meter_info.csv")


def _parse_ical_date(val) -> date_cls | None:
    raw = val[0] if isinstance(val, list) and val else val
    if not raw:
        return None
    s = str(raw).strip()[:8]
    return datetime.strptime(s, "%Y%m%d").date() if (len(s) == 8 and s.isdigit()) else None


def fetch_hk_holidays_auto(target_years: set[int]) -> dict[str, str]:
    r = http_get(HK_HOLIDAY_URL, timeout=25)
    data = json.loads(r.content.decode("utf-8-sig"))
    out: dict[str, str] = {}
    for cal in data.get("vcalendar", []):
        for ev in cal.get("vevent", []):
            summary = str(ev.get("summary", "")).strip()
            d_start = _parse_ical_date(ev.get("dtstart"))
            d_end = _parse_ical_date(ev.get("dtend"))
            if not d_start:
                continue
            stop = d_end if (d_end and d_end > d_start) else (d_start + timedelta(days=1))
            cur = d_start
            while cur < stop:
                if cur.year in target_years:
                    out[cur.strftime("%Y-%m-%d")] = summary
                cur += timedelta(days=1)
    return out


def fetch_cn_holidays_auto(year: int) -> dict[str, tuple[str, bool]] | None:
    url = CN_HOLIDAY_TMPL.format(year=year)
    r = requests.get(url, headers=HEADERS, timeout=25)
    if r.status_code == 404:
        return None  # 翌年尚未公告，屬正常情況
    r.raise_for_status()
    out: dict[str, tuple[str, bool]] = {}
    for item in r.json().get("days", []):
        d_str = str(item.get("date", "")).strip()
        if not d_str:
            continue
        raw_name = str(item.get("name", "")).strip()
        name_tc = SC_TO_TC_CN.get(raw_name, raw_name)
        is_off = bool(item.get("isOffDay", True))
        out[d_str] = (name_tc, is_off)
    return out


def infer_season_tag(hk_name: str, cn_name: str) -> str:
    txt = f"{hk_name} {cn_name}"
    if any(k in txt for k in ["元旦", "一月一日", "除夕夜"]):
        return "new_year"
    if any(k in txt for k in ["年初", "春節", "除夕"]):
        return "cny"
    if any(k in txt for k in ["受難節", "復活節"]) and "清明" in txt:
        return "easter_ching_ming"
    if any(k in txt for k in ["受難節", "復活節"]):
        return "easter"
    if "清明" in txt:
        return "ching_ming"
    if "勞動節" in txt:
        return "labour_day"
    if "佛誕" in txt:
        return "buddha_birthday"
    if "端午" in txt:
        return "dragon_boat"
    if "成立紀念日" in txt:
        return "hksar_day"
    if "中秋" in txt:
        return "mid_autumn"
    if "國慶" in txt:
        return "national_day"
    if "重陽" in txt:
        return "chung_yeung"
    if any(k in txt for k in ["聖誕", "平安夜"]):
        return "christmas"
    return ""


def update_calendar_holidays(force: bool = False) -> dict:
    out_pq = MASTER_DIR / "calendar_holidays.parquet"
    out_csv = MASTER_DIR / "calendar_holidays.csv"
    MASTER_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)

    # 預設每 7 天最多向外部來源檢查一次（若上次缺當年資料則隔日自動重試）
    if not force and out_pq.exists() and CAL_META_PATH.exists():
        meta = json.loads(CAL_META_PATH.read_text(encoding="utf-8"))
        last_dt = datetime.fromisoformat(meta.get("last_checked_hkt", "2000-01-01T00:00:00+08:00"))
        prev_ok = bool(meta.get("hk_ok")) and (NOW_HKT.year in meta.get("cn_years_fetched", []))
        if prev_ok and (NOW_HKT - last_dt).days < 7:
            return {"status": "OK", "skipped": True, "reason": "checked_within_7d"}

    target_years = {NOW_HKT.year - 1, NOW_HKT.year, NOW_HKT.year + 1}

    hk_auto: dict[str, str] = {}
    hk_ok = False
    try:
        hk_auto = fetch_hk_holidays_auto(target_years)
        hk_ok = bool(hk_auto)
    except Exception:
        hk_ok = False

    cn_auto_by_year: dict[int, dict[str, tuple[str, bool]]] = {}
    for y in sorted(target_years):
        try:
            res = fetch_cn_holidays_auto(y)
            if res:
                cn_auto_by_year[y] = res
        except Exception:
            continue

    seed_df = pd.read_csv(SEED_CAL_PATH, dtype={"date": str}).fillna("") if SEED_CAL_PATH.exists() else pd.DataFrame()
    seed_map = {r["date"]: r for r in seed_df.to_dict("records")} if not seed_df.empty else {}

    hk_years = {int(d[:4]) for d in hk_auto}
    seed_years = {int(d[:4]) for d in seed_map}
    valid_years = sorted((hk_years | set(cn_auto_by_year.keys()) | seed_years) & target_years)
    if not valid_years:
        return {"status": "FAIL", "error": "no calendar sources available"}

    all_dates = pd.date_range(f"{valid_years[0]}-01-01", f"{valid_years[-1]}-12-31")
    rows = []
    for ts in all_dates:
        d_str = ts.strftime("%Y-%m-%d")
        y = ts.year
        mmdd = ts.strftime("%m-%d")
        seed = seed_map.get(d_str, {})

        if y in hk_years:
            hk_name = hk_auto.get(d_str, "")
            is_hk_hol = 1 if hk_name else 0
            hk_src = "hk_auto"
        else:
            hk_name = str(seed.get("hk_holiday_name", ""))
            is_hk_hol = _to_int(seed.get("is_hk_holiday", 0))
            hk_src = "seed" if seed else ""

        if not hk_name and mmdd == "12-24":
            hk_name = "平安夜(非公眾假)"
        elif not hk_name and mmdd == "12-31":
            hk_name = "除夕夜(非公眾假)"

        if y in cn_auto_by_year:
            cn_hit = cn_auto_by_year[y].get(d_str)
            if cn_hit is not None:
                c_name, is_off = cn_hit
                if is_off:
                    cn_name, is_cn_hol, is_cn_mk = c_name, 1, 0
                else:
                    cn_name, is_cn_hol, is_cn_mk = f"{c_name}補班", 0, 1
            else:
                cn_name, is_cn_hol, is_cn_mk = "", 0, 0
            cn_src = "cn_auto"
        else:
            cn_name = str(seed.get("cn_holiday_name", ""))
            is_cn_hol = _to_int(seed.get("is_cn_holiday", 0))
            is_cn_mk = _to_int(seed.get("is_cn_makeup_workday", 0))
            cn_src = "seed" if seed else ""

        note_val = str(seed.get("notes", "")) if (seed and (hk_src == "seed" or cn_src == "seed")) else ""

        rows.append({
            "date": d_str,
            "dow": DOW_MAP[ts.weekday()],
            "is_weekend": 1 if ts.weekday() >= 5 else 0,
            "hk_holiday_name": hk_name,
            "is_hk_holiday": is_hk_hol,
            "cn_holiday_name": cn_name,
            "is_cn_holiday": is_cn_hol,
            "is_cn_makeup_workday": is_cn_mk,
            "season_tag": infer_season_tag(hk_name, cn_name),
            "source_status": "+".join(x for x in [hk_src, cn_src] if x) or "none",
            "notes": note_val,
        })

    df = pd.DataFrame(rows)

    df["is_hk_off"] = ((df["is_weekend"] == 1) | (df["is_hk_holiday"] == 1)).astype(int)
    hk_grp = (df["is_hk_off"] != df["is_hk_off"].shift()).cumsum()
    hk_run = df.groupby(hk_grp)["is_hk_off"].transform("sum")
    df["is_hk_long_weekend"] = ((df["is_hk_off"] == 1) & (hk_run >= 3)).astype(int)

    cn_grp = (df["is_cn_holiday"] != df["is_cn_holiday"].shift()).cumsum()
    cn_run = df.groupby(cn_grp)["is_cn_holiday"].transform("sum")
    df["is_cn_golden_week"] = ((df["is_cn_holiday"] == 1) & (cn_run >= 5)).astype(int)

    special = df[
        (df["hk_holiday_name"] != "")
        | (df["cn_holiday_name"] != "")
        | (df["is_hk_long_weekend"] == 1)
        | (df["is_cn_holiday"] == 1)
        | (df["is_cn_makeup_workday"] == 1)
    ].copy()
    keep_cols = [
        "date", "dow", "hk_holiday_name", "is_hk_holiday", "is_hk_long_weekend",
        "cn_holiday_name", "is_cn_holiday", "is_cn_makeup_workday", "is_cn_golden_week",
        "season_tag", "source_status", "notes",
    ]
    df_new = special[keep_cols].reset_index(drop=True)

    if out_pq.exists():
        df_old = pd.read_parquet(out_pq)
        min_ref = f"{valid_years[0]}-01-01"
        df_hist = df_old[df_old["date"] < min_ref]
        df_all = pd.concat([df_hist, df_new], ignore_index=True)
    else:
        df_all = df_new

    df_all = df_all.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
    df_all.to_parquet(out_pq, index=False, compression="zstd")
    df_all.to_csv(out_csv, index=False, encoding="utf-8-sig")

    CAL_META_PATH.write_text(
        json.dumps(
            {
                "last_checked_hkt": NOW_HKT.isoformat(timespec="seconds"),
                "hk_ok": hk_ok,
                "cn_years_fetched": sorted(cn_auto_by_year.keys()),
                "valid_years": valid_years,
                "rows": int(len(df_all)),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "status": "OK",
        "hk_ok": hk_ok,
        "cn_years": sorted(cn_auto_by_year.keys()),
        "rows": int(len(df_all)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-monthly", action="store_true")
    parser.add_argument("--force-calendar", action="store_true")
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
        ("calendar_holidays", lambda: update_calendar_holidays(force=args.force_calendar)),
    ]

    for name, fn in tasks:
        try:
            status[name] = fn()
        except Exception as exc:
            status[name] = {"status": "FAIL", "error": str(exc)[:200]}

    save_hashes(hashes)
    STATUS_PATH.write_text(
        json.dumps(
            {"updated_at_hkt": NOW_HKT.isoformat(timespec="seconds"), "tasks": status},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(status, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()