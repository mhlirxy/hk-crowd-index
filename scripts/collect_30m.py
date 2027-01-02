from __future__ import annotations

from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import requests

HKT = timezone(timedelta(hours=8))
NOW_HKT = datetime.now(HKT)
TS_ISO = NOW_HKT.isoformat(timespec="seconds")
DT_STR = NOW_HKT.strftime("%Y-%m-%d")
HOUR_HKT = NOW_HKT.hour
IS_WEEKEND = NOW_HKT.weekday() >= 5

REPO_ROOT = Path(__file__).resolve().parent.parent
PLACES_PATH = REPO_ROOT / "config" / "places.json"
DATA_DIR = REPO_ROOT / "data"
CACHE_DIR = DATA_DIR / "static_cache"
STAGING_DIR = DATA_DIR / "staging" / f"dt={DT_STR}"
LATEST_PATH = DATA_DIR / "latest.json"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; HKCrowdIndexBot/1.0)",
    "Accept": "application/json, application/xml, text/xml, text/csv, */*;q=0.8",
}

URLS = {
    "carpark_info": "https://api.data.gov.hk/v1/carpark-info-vacancy?data=info&lang=zh_TW",
    "carpark_vac": "https://api.data.gov.hk/v1/carpark-info-vacancy?data=vacancy&vehicleTypes=privateCar&lang=zh_TW",
    "det_info": "https://static.data.gov.hk/td/traffic-data-strategic-major-roads/info/traffic_speed_volume_occ_info.csv",
    "det_raw": "https://resource.data.one.gov.hk/td/traffic-detectors/rawSpeedVol-all.xml",
    "meter_info": "https://resource.data.one.gov.hk/td/psiparkingspaces/spaceinfo/parkingspaces.csv",
    "meter_occ": "https://resource.data.one.gov.hk/td/psiparkingspaces/occupancystatus/occupancystatus.csv",
    "hko_rhrread": "https://data.weather.gov.hk/weatherAPI/opendata/weather.php?dataType=rhrread&lang=tc",
    "hko_flw": "https://data.weather.gov.hk/weatherAPI/opendata/weather.php?dataType=flw&lang=tc",
    "hko_fnd": "https://data.weather.gov.hk/weatherAPI/opendata/weather.php?dataType=fnd&lang=tc",
    "hko_warnsum": "https://data.weather.gov.hk/weatherAPI/opendata/weather.php?dataType=warnsum&lang=tc",
    "hko_warningInfo": "https://data.weather.gov.hk/weatherAPI/opendata/weather.php?dataType=warningInfo&lang=tc",
    "hko_swt": "https://data.weather.gov.hk/weatherAPI/opendata/weather.php?dataType=swt&lang=tc",
    "td_special_traffic_news": "https://resource.data.one.gov.hk/td/tc/specialtrafficnews.xml",
    "epd_aqhi": "https://www.aqhi.gov.hk/epd/ddata/html/out/aqhi_ind_rss_ChT.xml",
}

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

# proxy_mode -> (停車場, 交通探測器, 路旁咪錶)
MODE_WEIGHTS = {
    "urban_full": (0.45, 0.30, 0.25),
    "urban_meter_heavy": (0.25, 0.35, 0.40),
    "waterfront_low_park": (0.20, 0.45, 0.35),
    "suburban_park_first": (0.65, 0.20, 0.15),
    "suburban_park_meter": (0.55, 0.05, 0.40),
    "meter_weather_first": (0.10, 0.10, 0.80),
}

HOUR_CURVES = {
    "mall": [0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.12, 0.25, 0.35, 0.60, 0.72, 0.90, 0.92, 1.00, 1.00, 1.00, 0.98, 0.95, 0.92, 0.85, 0.65, 0.35, 0.20],
    "street": [0.18, 0.15, 0.12, 0.10, 0.10, 0.12, 0.18, 0.30, 0.38, 0.42, 0.58, 0.65, 0.85, 0.85, 0.85, 0.90, 0.92, 0.95, 1.00, 1.00, 1.00, 0.95, 0.80, 0.45],
    "promenade": [0.12, 0.10, 0.08, 0.08, 0.08, 0.10, 0.15, 0.32, 0.40, 0.45, 0.52, 0.58, 0.62, 0.65, 0.68, 0.78, 0.96, 1.00, 0.95, 0.90, 0.85, 0.72, 0.45, 0.22],
    "museum": [0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.08, 0.10, 0.25, 0.68, 0.78, 0.95, 1.00, 1.00, 1.00, 1.00, 0.92, 0.55, 0.42, 0.28, 0.20, 0.12, 0.10],
}


def norm_dist(s: str) -> str:
    return str(s or "").strip().rstrip("區")


def strip_tag(tag: str) -> str:
    return tag.split("}", 1)[-1].lower()


def haversine_m(lat1: float, lon1: float, lat2_arr: np.ndarray, lon2_arr: np.ndarray) -> np.ndarray:
    r_earth = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2_arr)
    dlat = np.radians(lat2_arr - lat1)
    dlon = np.radians(lon2_arr - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2) ** 2
    return 2 * r_earth * np.arcsin(np.sqrt(a))


def http_get(url: str, timeout: int = 25, retries: int = 2) -> requests.Response:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            r.raise_for_status()
            return r
        except Exception as exc:
            last_err = exc
            if attempt < retries - 1:
                time.sleep(2)
    raise RuntimeError(f"GET failed for {url}: {last_err}")


def append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str) + "\n")


def calc_occ_proxy(row: pd.Series) -> float:
    vt = str(row["vacancy_type"]).upper()
    vac = row["vac_num"]
    pid = str(row["park_Id"])
    if pd.isna(vac) or vac < 0 or vt == "C":
        return np.nan
    if vt == "B":
        return 0.95 if vac == 0 else 0.50
    if pid.startswith("tdc14p") and vac >= 30:
        return 0.38
    if vac == 0:
        return 0.95
    if vac < 15:
        return 0.82
    if vac < 50:
        return 0.62
    return 0.38


def get_carpark_type_weight(row: pd.Series) -> float:
    s = str(row.get("name", ""))
    pid = str(row.get("park_Id", ""))
    if re.search(
        r"廣場|商場|圓方|東薈城|新城市|希慎|利園|禮頓|時代|太古|朗豪坊|又一城|MOKO|戲曲|博物館|藝術公園|站停車場|數碼港|科學園|黃金海岸|赤柱|Pulse|紗廠|黃埔",
        s,
        re.I,
    ):
        return 1.5
    if re.search(r"工業|工貿|科技中心|達利|邨|苑|居屋|屋邨|公屋|富東|逸東|瀝源|沙角|禾輋|海富", s) or pid.startswith("tdc14p"):
        return 0.4
    return 1.0


def load_carpark_info_cached() -> pd.DataFrame:
    cache_path = CACHE_DIR / "carpark_info.csv"
    if cache_path.exists():
        return pd.read_csv(cache_path, dtype={"park_Id": str})
    results = http_get(URLS["carpark_info"], timeout=25).json().get("results", [])
    rows = [
        {
            "park_Id": str(r.get("park_Id", "")).strip(),
            "name": r.get("name", ""),
            "district": r.get("district", ""),
            "latitude": r.get("latitude"),
            "longitude": r.get("longitude"),
            "nature": r.get("nature", ""),
        }
        for r in results
    ]
    return pd.DataFrame(rows)


def load_det_info_cached() -> pd.DataFrame:
    cache_path = CACHE_DIR / "det_info.csv"
    if cache_path.exists():
        df = pd.read_csv(cache_path, dtype={"AID_ID_Number": str})
    else:
        raw = http_get(URLS["det_info"], timeout=25).content
        df = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig")
        df.columns = df.columns.astype(str).str.strip()
        id_col = next((c for c in df.columns if c.lower() in ("aid_id_number", "aid_id")), df.columns[0])
        df = df.rename(columns={id_col: "AID_ID_Number"})
        df["AID_ID_Number"] = df["AID_ID_Number"].astype(str).str.strip()
        df["dist_key"] = (
            df["District"].astype(str).str.strip().str.lower()
            .map(EN_TO_TC_DISTRICT).fillna("").apply(norm_dist)
        )
        road_col = "Road_TC" if "Road_TC" in df.columns else None
        keep = ["AID_ID_Number", "dist_key", "Latitude", "Longitude"] + ([road_col] if road_col else [])
        df = df[keep].drop_duplicates("AID_ID_Number")
    if "dist_key" not in df.columns and "District" in df.columns:
        df["dist_key"] = (
            df["District"].astype(str).str.strip().str.lower()
            .map(EN_TO_TC_DISTRICT).fillna("").apply(norm_dist)
        )
    df["lat"] = pd.to_numeric(df["Latitude"], errors="coerce")
    df["lon"] = pd.to_numeric(df["Longitude"], errors="coerce")
    return df.dropna(subset=["lat", "lon"]).copy()


def load_meter_info_cached() -> pd.DataFrame:
    cache_path = CACHE_DIR / "meter_info.csv"
    if cache_path.exists():
        return pd.read_csv(cache_path, dtype=str)
    lines = http_get(URLS["meter_info"], timeout=30).content.decode("utf-8-sig", errors="replace").splitlines()
    hdr_idx = next(
        (i for i, ln in enumerate(lines[:20]) if "parkingspaceid" in ln.lower() and "latitude" in ln.lower()),
        0,
    )
    df = pd.read_csv(io.StringIO("\n".join(lines[hdr_idx:])), dtype=str, on_bad_lines="skip")
    df.columns = df.columns.astype(str).str.strip()
    keep = ["PoleId", "ParkingSpaceId", "District_tc", "SubDistrict_tc", "Latitude", "Longitude", "VehicleType", "LPP"]
    return df[[c for c in keep if c in df.columns]].copy()


def fetch_carparks() -> tuple[pd.DataFrame, list[dict]]:
    df_info = load_carpark_info_cached()
    vac_results = http_get(URLS["carpark_vac"], timeout=25).json().get("results", [])

    pc_rows = []
    compact_rows = []
    for row in vac_results:
        pid = str(row.get("park_Id", "")).strip()
        pc = row.get("privateCar")
        if isinstance(pc, list):
            pc = pc[0] if pc else None
        if not isinstance(pc, dict):
            continue
        vac_num = pd.to_numeric(pc.get("vacancy"), errors="coerce")
        vt = str(pc.get("vacancy_type") or "").strip().upper()
        vac_val = int(vac_num) if pd.notna(vac_num) else None
        pc_rows.append({"park_Id": pid, "vac_num": vac_num, "vacancy_type": vt})
        compact_rows.append({"p": pid, "t": vt, "v": vac_val})

    df_pc = pd.DataFrame(pc_rows)
    if df_pc.empty:
        return pd.DataFrame(), compact_rows

    df_info["park_Id"] = df_info["park_Id"].astype(str).str.strip()
    df_p = df_pc.merge(
        df_info[["park_Id", "name", "district", "latitude", "longitude"]].drop_duplicates("park_Id"),
        on="park_Id",
        how="left",
    )
    df_p["lat"] = pd.to_numeric(df_p["latitude"], errors="coerce")
    df_p["lon"] = pd.to_numeric(df_p["longitude"], errors="coerce")
    df_p["dist_key"] = df_p["district"].apply(norm_dist)
    df_p["occ_proxy"] = df_p.apply(calc_occ_proxy, axis=1)
    df_p["type_weight"] = df_p.apply(get_carpark_type_weight, axis=1)
    return df_p.dropna(subset=["lat", "lon", "occ_proxy"]).copy(), compact_rows


def fetch_traffic() -> tuple[pd.DataFrame, list[dict]]:
    df_info = load_det_info_cached()
    raw_xml = http_get(URLS["det_raw"], timeout=30).content
    root = ET.fromstring(raw_xml)

    recs = []
    for det in root.iter():
        if strip_tag(det.tag) != "detector":
            continue
        det_id = None
        lanes = []
        for child in det:
            t = strip_tag(child.tag)
            if t == "detector_id":
                det_id = (child.text or "").strip()
            elif t == "lanes":
                lanes = list(child)
        if not det_id:
            continue
        for lane in lanes:
            if strip_tag(lane.tag) != "lane":
                continue
            vals = {strip_tag(c.tag): (c.text or "").strip() for c in lane}
            if vals.get("valid", "Y").upper() != "Y":
                continue
            spd = pd.to_numeric(vals.get("speed"), errors="coerce")
            occ = pd.to_numeric(vals.get("occupancy"), errors="coerce")
            vol = pd.to_numeric(vals.get("volume"), errors="coerce")
            if pd.notna(spd) and spd >= 0:
                recs.append({"AID_ID_Number": det_id, "speed": spd, "occ": occ, "vol": vol})

    if not recs:
        return pd.DataFrame(), []

    df_live = (
        pd.DataFrame(recs)
        .groupby("AID_ID_Number", as_index=False)
        .agg(speed_kmh=("speed", "mean"), road_occ=("occ", "mean"), volume=("vol", "mean"))
    )
    compact_rows = [
        {
            "d": str(r.AID_ID_Number),
            "s": round(float(r.speed_kmh), 1),
            "o": round(float(r.road_occ), 1) if pd.notna(r.road_occ) else None,
            "v": round(float(r.volume), 1) if pd.notna(r.volume) else None,
        }
        for r in df_live.itertuples(index=False)
    ]

    keep_cols = ["AID_ID_Number", "dist_key", "lat", "lon"] + (["Road_TC"] if "Road_TC" in df_info.columns else [])
    df_t = df_live.merge(df_info[keep_cols].drop_duplicates("AID_ID_Number"), on="AID_ID_Number", how="inner")
    road_series = df_t["Road_TC"].fillna("").astype(str) if "Road_TC" in df_t.columns else pd.Series("", index=df_t.index)
    is_highway = road_series.str.contains(r"公路|幹線|走廊|大橋|隧道", regex=True)
    ref_spd = np.where(is_highway, 85.0, 50.0)
    min_spd = np.where(is_highway, 20.0, 10.0)
    speed_cong = np.clip((ref_spd - df_t["speed_kmh"]) / (ref_spd - min_spd), 0.0, 1.0) * 100.0
    occ_cong = np.clip(df_t["road_occ"].fillna(0.0) / 35.0, 0.0, 1.0) * 100.0
    df_t["det_traffic_idx"] = np.where(df_t["road_occ"].notna(), 0.65 * speed_cong + 0.35 * occ_cong, speed_cong)
    return df_t.dropna(subset=["lat", "lon"]).copy(), compact_rows


def fetch_meters() -> tuple[pd.DataFrame, list[dict]]:
    df_i = load_meter_info_cached()
    pole_num = pd.to_numeric(df_i["PoleId"], errors="coerce")
    df_i = df_i[
        ~(pole_num > 90000)
        & (df_i["VehicleType"].astype(str).str.strip().str.upper() == "A")
    ].copy()
    df_i["_ps"] = df_i["ParkingSpaceId"].astype(str).str.strip()

    raw_occ = http_get(URLS["meter_occ"], timeout=30).content
    df_o = pd.read_csv(io.BytesIO(raw_occ), encoding="utf-8-sig", dtype=str)
    df_o.columns = df_o.columns.astype(str).str.strip()
    df_o = df_o[
        (df_o["ParkingMeterStatus"].astype(str).str.strip().str.upper() == "N")
        & (df_o["OccupancyStatus"].astype(str).str.strip().str.upper().isin(["O", "V"]))
    ].copy()
    df_o["_ps"] = df_o["ParkingSpaceId"].astype(str).str.strip()

    df_m = df_o.merge(df_i.drop_duplicates("_ps"), on="_ps", how="inner")
    df_m["lat"] = pd.to_numeric(df_m["Latitude"], errors="coerce")
    df_m["lon"] = pd.to_numeric(df_m["Longitude"], errors="coerce")
    df_m["is_occupied"] = (df_m["OccupancyStatus"].str.strip().str.upper() == "O").astype(int)
    df_m["District_tc"] = df_m.get("District_tc", pd.Series("", index=df_m.index)).fillna("未知").astype(str).str.strip()
    df_m["SubDistrict_tc"] = df_m.get("SubDistrict_tc", pd.Series("", index=df_m.index)).fillna("未知").astype(str).str.strip()
    df_m["LPP"] = df_m.get("LPP", pd.Series("", index=df_m.index)).fillna("NA").astype(str).str.strip()
    df_m["dist_key"] = df_m["District_tc"].apply(norm_dist)
    df_m = df_m.dropna(subset=["lat", "lon"]).copy()

    agg_df = (
        df_m.groupby(["District_tc", "SubDistrict_tc", "LPP"], as_index=False)
        .agg(
            n=("is_occupied", "size"),
            o=("is_occupied", "sum"),
            lat=("lat", "mean"),
            lon=("lon", "mean"),
        )
    )
    agg_df["v"] = agg_df["n"] - agg_df["o"]
    agg_df["occ"] = (agg_df["o"] / agg_df["n"]).round(4)

    compact_agg = [
        {
            "dist": str(r.District_tc),
            "sub": str(r.SubDistrict_tc),
            "lpp": str(r.LPP),
            "n": int(r.n),
            "o": int(r.o),
            "v": int(r.v),
            "occ": float(r.occ),
            "lat": round(float(r.lat), 5),
            "lon": round(float(r.lon), 5),
        }
        for r in agg_df.itertuples(index=False)
    ]
    return df_m, compact_agg


def fetch_epd_aqhi() -> tuple[pd.DataFrame, list[dict]]:
    raw = http_get(URLS["epd_aqhi"], timeout=20).content
    root = ET.fromstring(raw)
    rows = []
    for el in root.iter():
        if strip_tag(el.tag) != "item":
            continue
        vals = {strip_tag(c.tag): (c.text or "").strip() for c in el}
        title = vals.get("title", "").strip()
        desc = vals.get("description", "")
        m_val = re.search(r"(?:指數|AQHI)\s*[:：]?\s*(10\+|[1-9]|10)", desc, re.I)
        if not m_val:
            m_val = re.search(r"\b(10\+|[1-9]|10)\b", desc)
        m_risk = re.search(r"(甚高|嚴重|高|中|低)", desc)
        aqhi_val = m_val.group(1) if m_val else None
        aqhi_num = 11 if aqhi_val == "10+" else (int(aqhi_val) if aqhi_val and aqhi_val.isdigit() else None)
        rows.append({
            "station": title,
            "dist_key": norm_dist(title),
            "aqhi_val": aqhi_val,
            "aqhi_num": aqhi_num,
            "aqhi_risk": m_risk.group(1) if m_risk else None,
            "pub_date": vals.get("pubdate", ""),
        })
    return pd.DataFrame(rows), rows


def fetch_special_traffic_news() -> tuple[list[dict], int]:
    raw = http_get(URLS["td_special_traffic_news"], timeout=20).content
    root = ET.fromstring(raw)
    msgs = []
    active_cnt = 0
    for el in root.iter():
        if strip_tag(el.tag) != "message":
            continue
        vals = {strip_tag(c.tag): (c.text or "").strip() for c in el}
        status = vals.get("currentstatus", "")
        chin_short = vals.get("chinshort", "")
        # CurrentStatus == "3" 通常代表交通已恢復正常
        is_active = (status != "3") and ("現已恢復正常" not in chin_short)
        if is_active:
            active_cnt += 1
        msgs.append({
            "msgID": vals.get("msgid", ""),
            "status": status,
            "is_active": is_active,
            "chin_short": chin_short,
            "districts": vals.get("listofdistrict", ""),
            "ref_date": vals.get("referencedate", ""),
        })
    return msgs, active_cnt


def match_station(df_st: pd.DataFrame, candidates: list[str]) -> pd.Series | None:
    if df_st.empty:
        return None
    for cand in candidates:
        hit = df_st[df_st["dist_key"] == norm_dist(cand)]
        if not hit.empty:
            return hit.iloc[0]
    return None


def score_places(
    places: list[dict],
    df_park: pd.DataFrame,
    df_traf: pd.DataFrame,
    df_meter: pd.DataFrame,
    df_rain: pd.DataFrame,
    df_aqhi: pd.DataFrame,
) -> list[dict]:
    if 10 <= HOUR_HKT <= 20:
        meter_time_mult = 1.0
    elif HOUR_HKT in (9, 21):
        meter_time_mult = 0.5
    else:
        meter_time_mult = 0.0

    results = []
    for p in places:
        pid = p["place_id"]
        allowed_keys = [norm_dist(d) for d in p["allowed_districts"]]
        p_rad = float(p["radius_m"])
        d_rad = float(p.get("det_radius_m", p_rad))
        pmode = p.get("proxy_mode", "urban_full")
        vtype = p.get("venue_type", "mall")
        is_indoor = int(p.get("is_indoor", 0))
        base = float(p.get("baseline_score", 50))
        ev_boost = float(p.get("event_boost", 0))

        # 1. 停車場
        park_occ, park_cnt, park_vac = np.nan, 0, 0
        if not df_park.empty:
            pool = df_park[df_park["dist_key"].isin(allowed_keys)]
            if not pool.empty:
                dists = haversine_m(p["lat"], p["lon"], pool["lat"].values, pool["lon"].values)
                mask = dists <= p_rad
                sub = pool[mask].assign(_d=dists[mask]).sort_values("_d")
                if len(sub) < 2:
                    fb_mask = dists <= 2200
                    sub_fb = pool[fb_mask].assign(_d=dists[fb_mask]).sort_values("_d").head(3)
                    if not sub_fb.empty:
                        sub = sub_fb
                if not sub.empty:
                    w = sub["type_weight"].values / (1.0 + sub["_d"].values / 400.0)
                    park_occ = float(np.average(sub["occ_proxy"], weights=w))
                    park_cnt = int(len(sub))
                    park_vac = int(sub.loc[sub["vacancy_type"] == "A", "vac_num"].sum())

         # 2. 交通探測器
        traffic_idx, det_cnt, avg_spd = np.nan, 0, np.nan
        if not df_traf.empty:
            pool = df_traf[df_traf["dist_key"].isin(allowed_keys)]
            if not pool.empty:
                dists = haversine_m(p["lat"], p["lon"], pool["lat"].values, pool["lon"].values)
                mask = dists <= d_rad
                sub = pool[mask].assign(_d=dists[mask]).sort_values("_d")
                if len(sub) < 2:
                    fb_mask = dists <= 2500
                    sub_fb = pool[fb_mask].assign(_d=dists[fb_mask]).sort_values("_d").head(3)
                    if not sub_fb.empty:
                        sub = sub_fb
                if not sub.empty:
                    w = 1.0 / (1.0 + sub["_d"].values / 500.0)
                    traffic_idx = float(np.average(sub["det_traffic_idx"], weights=w))
                    det_cnt = int(len(sub))
                    avg_spd = float(np.average(sub["speed_kmh"], weights=w))

        # 3. 路旁咪錶
        meter_occ, meter_cnt, meter_vac = np.nan, 0, 0
        if not df_meter.empty:
            pool = df_meter[df_meter["dist_key"].isin(allowed_keys)]
            if not pool.empty:
                dists = haversine_m(p["lat"], p["lon"], pool["lat"].values, pool["lon"].values)
                mask = dists <= p_rad
                sub = pool[mask].assign(_d=dists[mask]).sort_values("_d")
                if len(sub) < 10:
                    fb_mask = dists <= 1500
                    sub_fb = pool[fb_mask].assign(_d=dists[fb_mask]).sort_values("_d").head(30)
                    if not sub_fb.empty:
                        sub = sub_fb
                if not sub.empty:
                    w = 1.0 / (1.0 + sub["_d"].values / 400.0)
                    meter_occ = float(np.average(sub["is_occupied"], weights=w))
                    meter_cnt = int(len(sub))
                    meter_vac = int((sub["is_occupied"] == 0).sum())

        # 4. 天氣與空氣質素
        r_hit = match_station(df_rain, p.get("hko_rain_candidates", []))
        a_hit = match_station(df_aqhi, p.get("aqhi_candidates", []))
        rain_mm = float(r_hit["rain_mm"]) if (r_hit is not None and pd.notna(r_hit["rain_mm"])) else 0.0
        aqhi_val = str(a_hit["aqhi_val"]) if (a_hit is not None and a_hit["aqhi_val"] is not None) else None
        aqhi_risk = str(a_hit["aqhi_risk"]) if (a_hit is not None and a_hit["aqhi_risk"] is not None) else None

        # 5. 融合分數
        w_p0, w_t0, w_m0 = MODE_WEIGHTS.get(pmode, (0.45, 0.30, 0.25))
        p_idx = np.clip(park_occ * 100.0, 0.0, 100.0) if pd.notna(park_occ) else np.nan
        t_idx = np.clip(traffic_idx, 0.0, 100.0) if pd.notna(traffic_idx) else np.nan
        m_idx = np.clip((meter_occ - 0.55) / 0.40, 0.0, 1.0) * 100.0 if pd.notna(meter_occ) else np.nan

        wp = w_p0 if pd.notna(p_idx) else 0.0
        wt = w_t0 if pd.notna(t_idx) else 0.0
        wm = (w_m0 * meter_time_mult) if pd.notna(m_idx) else 0.0
        w_sum = wp + wt + wm

        if w_sum > 0:
            proxy_score = (
                wp * (0.0 if pd.isna(p_idx) else p_idx)
                + wt * (0.0 if pd.isna(t_idx) else t_idx)
                + wm * (0.0 if pd.isna(m_idx) else m_idx)
            ) / w_sum
        else:
            proxy_score = base

        curve = HOUR_CURVES.get(vtype, HOUR_CURVES["mall"])
        hour_mult = curve[HOUR_HKT]
        if IS_WEEKEND and vtype in ("mall", "promenade", "museum"):
            hour_mult = min(1.05, hour_mult * 1.10)

        rain_adj = 0.0
        if rain_mm >= 20:
            rain_adj = 8.0 if is_indoor else -22.0
        elif rain_mm >= 5:
            rain_adj = 5.0 if is_indoor else -12.0
        elif rain_mm >= 1:
            rain_adj = 2.0 if is_indoor else -5.0

        expected_base = (base + ev_boost * 0.5) * hour_mult
        raw_score = 0.55 * (proxy_score * (0.45 + 0.55 * hour_mult)) + 0.45 * expected_base + rain_adj
        score = round(float(np.clip(raw_score, 0.0, 100.0)), 1)
        level = "green" if score < 35 else ("yellow" if score < 65 else "red")

        results.append({
            "place_id": pid,
            "name": p["name"],
            "category": p.get("category", ""),
            "venue_type": vtype,
            "proxy_mode": pmode,
            "lat": p["lat"],
            "lon": p["lon"],
            "drive_friendly": bool(p.get("drive_friendly", False)),
            "is_indoor": is_indoor,
            "crowd_score": score,
            "level": level,
            "proxy_score": round(float(proxy_score), 1),
            "hour_mult": round(float(hour_mult), 3),
            "park_count": park_cnt,
            "park_vac": park_vac,
            "parking_occ": round(float(park_occ), 3) if pd.notna(park_occ) else None,
            "det_count": det_cnt,
            "avg_speed_kmh": round(float(avg_spd), 1) if pd.notna(avg_spd) else None,
            "traffic_idx": round(float(traffic_idx), 1) if pd.notna(traffic_idx) else None,
            "meter_count": meter_cnt,
            "meter_vacant": meter_vac,
            "meter_occ": round(float(meter_occ), 3) if pd.notna(meter_occ) else None,
            "meter_idx": round(float(m_idx), 1) if pd.notna(m_idx) else None,
            "rain_mm": round(rain_mm, 1),
            "aqhi_val": aqhi_val,
            "aqhi_risk": aqhi_risk,
            "alt_place_ids": p.get("alt_place_ids", []),
        })
    return results

def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    STAGING_DIR.mkdir(parents=True, exist_ok=True)

    places_cfg = json.loads(PLACES_PATH.read_text(encoding="utf-8"))
    places = places_cfg["places"] if isinstance(places_cfg, dict) else places_cfg

    source_status: dict[str, dict] = {}

    def run_step(key: str, fn, default):
        t0 = time.perf_counter()
        try:
            res = fn()
            elapsed = int((time.perf_counter() - t0) * 1000)
            source_status[key] = {"status": "OK", "elapsed_ms": elapsed}
            return res
        except Exception as exc:
            elapsed = int((time.perf_counter() - t0) * 1000)
            source_status[key] = {"status": "FAIL", "elapsed_ms": elapsed, "error": str(exc)[:180]}
            return default

    # 1. 四大主代理數據
    df_park, compact_parks = run_step("carparks", fetch_carparks, (pd.DataFrame(), []))
    source_status["carparks"]["count"] = len(compact_parks)

    df_traf, compact_traf = run_step("traffic", fetch_traffic, (pd.DataFrame(), []))
    source_status["traffic"]["count"] = len(compact_traf)

    df_meter, compact_meters = run_step("meters", fetch_meters, (pd.DataFrame(), []))
    source_status["meters"]["count"] = len(compact_meters)

    # 2. HKO 全系列即時與預報 JSON
    hko_payloads = {}
    for key in ["hko_rhrread", "hko_flw", "hko_fnd", "hko_warnsum", "hko_warningInfo", "hko_swt"]:
        hko_payloads[key] = run_step(key, lambda k=key: http_get(URLS[k], timeout=20).json(), {})

    rhr = hko_payloads.get("hko_rhrread") or {}
    rain_rows = [
        {"dist_key": norm_dist(item.get("place", "")), "rain_mm": pd.to_numeric(item.get("max"), errors="coerce")}
        for item in rhr.get("rainfall", {}).get("data", [])
    ]
    df_rain = pd.DataFrame(rain_rows)
    temps = [
        float(t)
        for item in rhr.get("temperature", {}).get("data", [])
        if pd.notna(t := pd.to_numeric(item.get("value"), errors="coerce"))
    ]
    max_rain_mm = float(df_rain["rain_mm"].max()) if (not df_rain.empty and df_rain["rain_mm"].notna().any()) else 0.0
    avg_temp_c = round(float(np.mean(temps)), 1) if temps else None

    warnsum = hko_payloads.get("hko_warnsum") or {}
    active_warn_cnt = len(warnsum) if isinstance(warnsum, dict) else 0

    # 3. 環保署 AQHI & 運輸署特別交通消息
    df_aqhi, aqhi_rows = run_step("epd_aqhi", fetch_epd_aqhi, (pd.DataFrame(), []))
    source_status["epd_aqhi"]["count"] = len(aqhi_rows)
    aqhi_nums = [r["aqhi_num"] for r in aqhi_rows if r.get("aqhi_num") is not None]
    max_aqhi = max(aqhi_nums) if aqhi_nums else None

    news_rows, active_news_cnt = run_step("td_special_traffic_news", fetch_special_traffic_news, ([], 0))
    source_status["td_special_traffic_news"]["count"] = len(news_rows)
    source_status["td_special_traffic_news"]["active_count"] = active_news_cnt

    # 4. 計算 20 個景點擁擠度
    scored_places = score_places(places, df_park, df_traf, df_meter, df_rain, df_aqhi)

    # 5. 追加當日純文字 JSONL（日間高壓縮率、避免覆蓋大二進位檔）
    append_jsonl(STAGING_DIR / "places.jsonl", {"ts_hkt": TS_ISO, "dt": DT_STR, "rows": scored_places})
    if compact_parks:
        append_jsonl(STAGING_DIR / "carparks.jsonl", {"ts_hkt": TS_ISO, "dt": DT_STR, "rows": compact_parks})
    if compact_traf:
        append_jsonl(STAGING_DIR / "traffic.jsonl", {"ts_hkt": TS_ISO, "dt": DT_STR, "rows": compact_traf})
    if compact_meters:
        append_jsonl(STAGING_DIR / "meters_agg.jsonl", {"ts_hkt": TS_ISO, "dt": DT_STR, "rows": compact_meters})

    append_jsonl(STAGING_DIR / "context.jsonl", {
        "ts_hkt": TS_ISO,
        "dt": DT_STR,
        "active_warning_count": active_warn_cnt,
        "active_traffic_news_count": active_news_cnt,
        "max_rain_mm": max_rain_mm,
        "avg_temp_c": avg_temp_c,
        "max_aqhi": max_aqhi,
        "rhrread_json": json.dumps(hko_payloads.get("hko_rhrread", {}), ensure_ascii=False, separators=(",", ":")),
        "flw_json": json.dumps(hko_payloads.get("hko_flw", {}), ensure_ascii=False, separators=(",", ":")),
        "fnd_json": json.dumps(hko_payloads.get("hko_fnd", {}), ensure_ascii=False, separators=(",", ":")),
        "warnsum_json": json.dumps(warnsum, ensure_ascii=False, separators=(",", ":")),
        "warning_info_json": json.dumps(hko_payloads.get("hko_warningInfo", {}), ensure_ascii=False, separators=(",", ":")),
        "swt_json": json.dumps(hko_payloads.get("hko_swt", {}), ensure_ascii=False, separators=(",", ":")),
        "aqhi_json": json.dumps(aqhi_rows, ensure_ascii=False, separators=(",", ":")),
        "traffic_news_json": json.dumps(news_rows, ensure_ascii=False, separators=(",", ":")),
        "source_status_json": json.dumps(source_status, ensure_ascii=False, separators=(",", ":")),
    })

    # 6. 輸出網站前端讀取的最新快照 JSON
    latest_payload = {
        "updated_at_hkt": TS_ISO,
        "dt": DT_STR,
        "hour_hkt": HOUR_HKT,
        "is_weekend": IS_WEEKEND,
        "weather_summary": {
            "avg_temp_c": avg_temp_c,
            "max_rain_mm": max_rain_mm,
            "max_aqhi": max_aqhi,
            "active_warning_codes": list(warnsum.keys()) if isinstance(warnsum, dict) else [],
            "active_traffic_news_count": active_news_cnt,
        },
        "source_status": source_status,
        "places": scored_places,
    }
    LATEST_PATH.write_text(json.dumps(latest_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    ok_cnt = sum(1 for v in source_status.values() if v["status"] == "OK")
    print(f"[{TS_ISO}] 採集完成：{ok_cnt}/{len(source_status)} 來源正常 | 景點={len(scored_places)}")


if __name__ == "__main__":
    main()