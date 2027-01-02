from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import time

import pandas as pd
import requests

HKT = timezone(timedelta(hours=8))
NOW_HKT = datetime.now(HKT)
TODAY_STR = NOW_HKT.strftime("%Y-%m-%d")
YM_STR = NOW_HKT.strftime("%Y-%m")

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
LATEST_PATH = DATA_DIR / "latest.json"
MASTER_DIR = DATA_DIR / "master"
META_DIR = DATA_DIR / "meta"
PARK_SCH_CACHE = META_DIR / "park_schedules.json"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; HKCrowdEnrich/1.0)",
    "Accept": "application/json",
}

MTR_URL = "https://rt.data.gov.hk/v1/transport/mtr/getSchedule.php"
MTR_PROBES = [
    ("AEL", "HOK", "機場快綫", "#00888A"),
    ("TCL", "TUC", "東涌綫", "#F7943E"),
    ("TML", "HUH", "屯馬綫", "#923011"),
    ("TKL", "TKO", "將軍澳綫", "#7D499D"),
    ("EAL", "SHT", "東鐵綫", "#53B7E8"),
    ("SIL", "WCH", "南港島綫", "#BAC429"),
    ("TWL", "MOK", "荃灣綫", "#ED1D24"),
    ("ISL", "ADM", "港島綫", "#007DC5"),
    ("KTL", "KWT", "觀塘綫", "#00AB4E"),
    ("DRL", "SUN", "迪士尼綫", "#F173AC"),
]

TPW_HKDL_ID = "bd0eb47b-2f02-4d4d-90fa-cb3a68988e3b"
TPW_OP_ID = "1c6cf709-2157-443d-9c4b-d443dd53c0de"
QT_HKDL_URL = "https://queue-times.com/parks/31/queue_times.json"

HKDL_ZH_MAP = {
    "Meet LinaBell at Duffy and Friends Play House": "Duffy與好友遊玩屋（LinaBell）",
    "Meet CookieAnn at Duffy and Friends Play House": "Duffy與好友遊玩屋（CookieAnn）",
    "Meet 'Olu Mel at Duffy and Friends Play House": "Duffy與好友遊玩屋（'Olu Mel）",
    "The Royal Reception Hall": "皇室禮賓庭",
    "Wandering Oaken's Sliding Sleighs": "雪嶺滑雪橇",
    "Frozen Ever After": "魔雪奇幻之旅",
    "Main Street Vehicles": "小鎮大街古董車",
    "RC Racer": "沖天遙控車",
    "Mystic Manor": "迷離大宅",
    "Big Grizzly Mountain Runaway Mine Cars": "灰熊山極速礦車",
    "Toy Soldier Parachute Drop": "玩具兵團跳降傘",
    "Orbitron": "太空飛碟",
    "Mickey's PhilharMagic": "米奇幻想曲",
    "Iron Man Experience": "鐵甲奇俠飛行之旅",
    "The Many Adventures of Winnie the Pooh": "小熊維尼歷險之旅",
    "Slinky Dog Spin": "轉轉彈弓狗",
    "Jungle River Cruise": "森林河流之旅",
    "Mad Hatter Tea Cups": "瘋帽子旋轉杯",
    "Hyperspace Mountain": "星戰極速穿梭",
    "Dumbo the Flying Elephant": "小飛象旋轉世界",
    "Cinderella Carousel": "灰姑娘旋轉木馬",
    "Ant-Man and The Wasp: Nano Battle!": "蟻俠與黃蜂女：擊戰特攻！",
    "it's a small world": "小小世界",
    "Tarzan's Treehouse": "泰山樹屋",
    "Rafts to Tarzan's Treehouse": "前往泰山樹屋之木筏",
    "Hong Kong Disneyland Railroad - Main Street Station": "香港迪士尼樂園鐵路（小鎮大街站）",
}


def norm_park_name(raw: str) -> str:
    s = (raw or "").replace("’", "'").replace("‘", "'").replace("–", "-").replace("—", "-")
    s = s.strip().strip('"').strip()
    s = re.sub(r"\s*-\s*Presented by\s+.*$", "", s, flags=re.I)
    return re.sub(r"\s+", " ", s).strip()


def is_meet_and_greet(norm_name: str) -> bool:
    return bool(
        re.match(r"^Meet\b", norm_name, re.I)
        or "Play House" in norm_name
        or "Royal Reception Hall" in norm_name
    )


def translate_hkdl(raw: str) -> tuple[str, bool]:
    key = norm_park_name(raw)
    return HKDL_ZH_MAP.get(key, key), is_meet_and_greet(key)


def extract_context_detail(dt_str: str) -> dict:
    """從當日 staging/context.jsonl 最後一筆抽出分區天氣、9 天預報、警告與進行中交通消息。"""
    out = {"weather_detail": {}, "traffic_news_active": []}
    ctx_path = DATA_DIR / "staging" / f"dt={dt_str}" / "context.jsonl"
    if not ctx_path.exists():
        return out

    lines = [ln for ln in ctx_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return out
    last = json.loads(lines[-1])

    def _loads(key: str):
        raw = last.get(key)
        if not raw:
            return None
        return json.loads(raw) if isinstance(raw, str) else raw

    rhr = _loads("rhrread_json") or {}
    temps = {
        t.get("place"): t.get("value")
        for t in (rhr.get("temperature") or {}).get("data", [])
        if t.get("place") is not None
    }
    hum_arr = (rhr.get("humidity") or {}).get("data", [])
    uv_arr = (rhr.get("uvindex") or {}).get("data", []) if isinstance(rhr.get("uvindex"), dict) else []

    flw = _loads("flw_json") or {}
    warnsum = _loads("warnsum_json") or {}
    warnings = [
        {"code": k, "name": v.get("name", k), "issue_time": v.get("issueTime", "")}
        for k, v in warnsum.items()
        if isinstance(v, dict)
    ]

    swt_obj = _loads("swt_json") or {}
    swt_list = [s.get("desc", "") for s in (swt_obj.get("swt") or []) if isinstance(s, dict) and s.get("desc")]

    fnd = _loads("fnd_json") or {}
    forecast_5d = [
        {
            "date": f.get("forecastDate", ""),
            "week": f.get("week", ""),
            "weather": f.get("forecastWeather", ""),
            "min_c": (f.get("forecastMintemp") or {}).get("value"),
            "max_c": (f.get("forecastMaxtemp") or {}).get("value"),
            "psr": f.get("PSR", ""),
        }
        for f in (fnd.get("weatherForecast") or [])[:5]
    ]

    out["weather_detail"] = {
        "humidity_pct": hum_arr[0].get("value") if hum_arr else None,
        "uv_index": uv_arr[0].get("value") if uv_arr else None,
        "uv_desc": uv_arr[0].get("desc") if uv_arr else None,
        "station_temps": temps,
        "forecast_desc": flw.get("forecastDesc", ""),
        "outlook": flw.get("outlook", ""),
        "warnings": warnings,
        "swt": swt_list[:3],
        "forecast_5d": forecast_5d,
    }

    tn = _loads("traffic_news_json")
    items = tn if isinstance(tn, list) else (tn.get("items") if isinstance(tn, dict) else [])
    active_news = []
    for it in items or []:
        if not isinstance(it, dict):
            continue
        if it.get("is_active") is False:
            continue
        txt = it.get("ChinText") or it.get("text") or it.get("desc") or it.get("EngText") or ""
        if txt:
            active_news.append({
                "district": it.get("ListOfDistrict") or it.get("district") or "",
                "text": str(txt).strip()[:180],
                "time": it.get("ReferenceDate") or it.get("time") or "",
            })
    out["traffic_news_active"] = active_news[:8]
    return out


def load_astro_and_tides(dt_str: str) -> tuple[dict, list[dict]]:
    ym = dt_str[:7]
    astro, tides = {}, []
    srs_p = MASTER_DIR / "hko_srs" / f"{ym}.parquet"
    if srs_p.exists():
        df = pd.read_parquet(srs_p)
        hit = df[df["date"] == dt_str]
        if not hit.empty:
            r = hit.iloc[0]
            astro = {"sunrise": str(r["sunrise"]), "transit": str(r["transit"]), "sunset": str(r["sunset"])}

    tide_p = MASTER_DIR / "hko_tide_qub" / f"{ym}.parquet"
    if tide_p.exists():
        df = pd.read_parquet(tide_p)
        hit = df[df["date"] == dt_str]
        if not hit.empty:
            r = hit.iloc[0]
            for i in range(1, 5):
                tm = str(r.get(f"time_{i}", "") or "").strip()
                ht = r.get(f"height_{i}_m")
                if tm and pd.notna(ht):
                    fmt_t = f"{tm[:2]}:{tm[2:]}" if len(tm) == 4 and tm.isdigit() else tm
                    tides.append({"time": fmt_t, "height_m": round(float(ht), 2)})
    return astro, tides


def load_holiday_and_immd(dt_str: str) -> tuple[dict, list[dict]]:
    hol = {}
    cal_p = MASTER_DIR / "calendar_holidays.parquet"
    if cal_p.exists():
        df = pd.read_parquet(cal_p)
        hit = df[df["date"] == dt_str]
        if not hit.empty:
            r = hit.iloc[0]
            hol = {
                "hk_name": str(r.get("hk_holiday_name") or ""),
                "cn_name": str(r.get("cn_holiday_name") or ""),
                "is_hk_holiday": bool(r.get("is_hk_holiday", 0)),
                "is_hk_long_weekend": bool(r.get("is_hk_long_weekend", 0)),
                "is_cn_holiday": bool(r.get("is_cn_holiday", 0)),
                "is_cn_makeup_workday": bool(r.get("is_cn_makeup_workday", 0)),
                "is_cn_golden_week": bool(r.get("is_cn_golden_week", 0)),
            }

    immd_7d = []
    immd_p = MASTER_DIR / "immd_daily.parquet"
    if immd_p.exists():
        df = pd.read_parquet(immd_p)
        recent = sorted(df["date"].unique())[-7:]
        sub = df[df["date"].isin(recent)]
        piv = sub.groupby(["date", "direction"])[["hk_residents", "mainland_visitors"]].sum().unstack(fill_value=0)
        for d in recent:
            hk_out = int(piv.loc[d, ("hk_residents", "出境")] - piv.loc[d, ("hk_residents", "入境")])
            cn_in = int(piv.loc[d, ("mainland_visitors", "入境")])
            immd_7d.append({"date": str(d), "hk_net_out": hk_out, "cn_inbound": cn_in})
    return hol, immd_7d


def fetch_mtr_status() -> dict:
    # 凌晨 01:15 - 05:30 屬一般收車時段，不誤報紅燈
    mins = NOW_HKT.hour * 60 + NOW_HKT.minute
    in_service_hours = not (75 <= mins <= 330)
    session = requests.Session()
    session.headers.update(HEADERS)

    lines_out = []
    delay_cnt = 0
    for code, sta, name, color in MTR_PROBES:
        item = {
            "line": code, "sta": sta, "name": name, "color": color,
            "state": "ok", "isdelay": "N", "message": "", "url": "",
        }
        try:
            r = session.get(MTR_URL, params={"line": code, "sta": sta, "lang": "TC"}, timeout=10)
            if r.status_code != 200:
                item["state"] = "unknown"
                item["message"] = f"HTTP {r.status_code}"
            else:
                p = r.json()
                isd = str(p.get("isdelay") or "N").upper()
                st = p.get("status")
                msg = str(p.get("message") or "")
                item["isdelay"] = isd
                item["url"] = str(p.get("url") or "")
                if isd == "Y":
                    item["state"] = "delay"
                    item["message"] = msg or "列車服務延誤"
                    delay_cnt += 1
                elif st == 0:
                    if in_service_hours:
                        item["state"] = "alert"
                        item["message"] = msg or "特別列車服務安排"
                        delay_cnt += 1
                    else:
                        item["state"] = "closed"
                        item["message"] = "非服務時段"
        except Exception as exc:
            item["state"] = "unknown"
            item["message"] = str(exc)[:60]
        lines_out.append(item)
        time.sleep(0.05)

    return {
        "checked_at_hkt": NOW_HKT.isoformat(timespec="seconds"),
        "in_service_hours": in_service_hours,
        "delay_count": delay_cnt,
        "lines": lines_out,
    }


def get_park_today_hours(park_key: str, park_id: str) -> dict:
    """每日快取一次當日開放時間，避免每 30 分鐘重複抓 /schedule。"""
    META_DIR.mkdir(parents=True, exist_ok=True)
    cache = json.loads(PARK_SCH_CACHE.read_text(encoding="utf-8")) if PARK_SCH_CACHE.exists() else {}
    if cache.get("date") == TODAY_STR and park_key in cache.get("parks", {}):
        return cache["parks"][park_key]

    info = {}
    try:
        url = f"https://api.themeparks.wiki/v1/entity/{park_id}/schedule/{NOW_HKT.year}/{NOW_HKT.month:02d}"
        r = requests.get(url, headers=HEADERS, timeout=15)
        if r.status_code == 200:
            for s in r.json().get("schedule", []):
                if s.get("date") == TODAY_STR and s.get("type") == "OPERATING":
                    op = str(s.get("openingTime") or "")
                    cl = str(s.get("closingTime") or "")
                    info = {"open": op[11:16] if len(op) >= 16 else "", "close": cl[11:16] if len(cl) >= 16 else ""}
                    break
    except Exception:
        pass

    if cache.get("date") != TODAY_STR:
        cache = {"date": TODAY_STR, "parks": {}}
    cache["parks"][park_key] = info
    PARK_SCH_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


def is_within_hours(hours: dict) -> bool:
    op, cl = hours.get("open"), hours.get("close")
    if not op or not cl:
        return 10 <= NOW_HKT.hour <= 21
    now_hm = NOW_HKT.strftime("%H:%M")
    return op <= now_hm <= cl


def fetch_theme_parks() -> dict:
    # 1. 香港迪士尼（ThemeParks.wiki 主源 + Queue-Times 備援）
    dl_hours = get_park_today_hours("hk_disneyland", TPW_HKDL_ID)
    dl_open_now = is_within_hours(dl_hours)
    dl_out = {
        "name": "香港迪士尼樂園",
        "hours": dl_hours,
        "is_open_now": dl_open_now,
        "source": "themeparks_wiki",
        "operating_attractions": 0,
        "ride_avg_wait": None,
        "ride_max_wait": None,
        "top_rides": [],
        "top_meets": [],
        "refurbishments": [],
    }

    rides, meets, refurbs = [], [], []
    tpw_ok = False
    try:
        r = requests.get(f"https://api.themeparks.wiki/v1/entity/{TPW_HKDL_ID}/live", headers=HEADERS, timeout=18)
        if r.status_code == 200:
            items = r.json().get("liveData", [])
            tpw_ok = True
            for it in items:
                if it.get("entityType") != "ATTRACTION":
                    continue
                st = it.get("status")
                zh, is_mg = translate_hkdl(it.get("name", ""))
                if st == "REFURBISHMENT":
                    refurbs.append(zh)
                elif st == "OPERATING":
                    dl_out["operating_attractions"] += 1
                    wt = ((it.get("queue") or {}).get("STANDBY") or {}).get("waitTime")
                    if isinstance(wt, (int, float)) and wt > 0:
                        (meets if is_mg else rides).append({"name": zh, "wait": int(wt)})
    except Exception:
        tpw_ok = False

    # 開園中若主源失敗或無排隊讀數，自動切 Queue-Times 備援
    if dl_open_now and (not tpw_ok or (not rides and not meets)):
        try:
            rq = requests.get(QT_HKDL_URL, headers=HEADERS, timeout=15)
            if rq.status_code == 200:
                qt_rides = rq.json().get("rides", [])
                rides, meets = [], []
                dl_out["source"] = "queue_times"
                dl_out["operating_attractions"] = sum(1 for x in qt_rides if x.get("is_open"))
                for x in qt_rides:
                    if x.get("is_open") and (x.get("wait_time") or 0) > 0:
                        zh, is_mg = translate_hkdl(x.get("name", ""))
                        (meets if is_mg else rides).append({"name": zh, "wait": int(x["wait_time"])})
        except Exception:
            pass

    rides.sort(key=lambda x: x["wait"], reverse=True)
    meets.sort(key=lambda x: x["wait"], reverse=True)
    if rides:
        dl_out["ride_avg_wait"] = round(sum(x["wait"] for x in rides) / len(rides), 1)
        dl_out["ride_max_wait"] = rides[0]["wait"]
    dl_out["top_rides"] = rides[:6]
    dl_out["top_meets"] = meets[:4]
    dl_out["refurbishments"] = refurbs[:6]

    # 2. 海洋公園（只顯示開放時間與營業項目數，不報假 0m）
    op_hours = get_park_today_hours("hk_ocean_park", TPW_OP_ID)
    op_out = {
        "name": "海洋公園",
        "hours": op_hours,
        "is_open_now": is_within_hours(op_hours),
        "source": "themeparks_wiki",
        "operating_attractions": 0,
        "note": "官方未公開實時排隊分鐘數，僅提供開放時間與營運狀態",
    }
    try:
        r_op = requests.get(f"https://api.themeparks.wiki/v1/entity/{TPW_OP_ID}/live", headers=HEADERS, timeout=18)
        if r_op.status_code == 200:
            op_out["operating_attractions"] = sum(
                1 for it in r_op.json().get("liveData", [])
                if it.get("entityType") == "ATTRACTION" and it.get("status") == "OPERATING"
            )
    except Exception:
        pass

    return {"hk_disneyland": dl_out, "hk_ocean_park": op_out}


def main() -> None:
    if not LATEST_PATH.exists():
        print("找不到 data/latest.json，跳過 enrich。")
        return

    latest = json.loads(LATEST_PATH.read_text(encoding="utf-8"))
    dt_str = latest.get("dt", TODAY_STR)

    ctx = extract_context_detail(dt_str)
    astro, tides = load_astro_and_tides(dt_str)
    holiday_today, immd_7d = load_holiday_and_immd(dt_str)

    latest["weather_detail"] = ctx["weather_detail"]
    latest["traffic_news_active"] = ctx["traffic_news_active"]
    latest["astro"] = astro
    latest["tides"] = tides
    latest["holiday_today"] = holiday_today
    latest["immd_7d"] = immd_7d
    latest["mtr_status"] = fetch_mtr_status()
    latest["theme_parks"] = fetch_theme_parks()

    LATEST_PATH.write_text(json.dumps(latest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[enrich_latest] 完成 | mtr_delays={latest['mtr_status']['delay_count']} | "
        f"hkdl_src={latest['theme_parks']['hk_disneyland']['source']} "
        f"rides={len(latest['theme_parks']['hk_disneyland']['top_rides'])}"
    )


if __name__ == "__main__":
    main()
