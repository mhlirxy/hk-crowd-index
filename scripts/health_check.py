from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import pandas as pd

HKT = timezone(timedelta(hours=8))
NOW_HKT = datetime.now(HKT)
TODAY_STR = NOW_HKT.strftime("%Y-%m-%d")
YDAY_STR = (NOW_HKT - timedelta(days=1)).strftime("%Y-%m-%d")
YM_STR = NOW_HKT.strftime("%Y-%m")

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PLACES = REPO_ROOT / "config" / "places.json"
DATA_DIR = REPO_ROOT / "data"
LATEST_PATH = DATA_DIR / "latest.json"
DAILY_STATUS_PATH = DATA_DIR / "meta" / "daily_status.json"
CAL_META_PATH = DATA_DIR / "meta" / "calendar_meta.json"
OUT_PATH = DATA_DIR / "health.json"

STREAMS = ["places", "carparks", "traffic", "meters_agg", "context"]
CORE_LIVE_SOURCES = {"carparks", "traffic", "meters"}
RANK = {"ok": 0, "warn": 1, "error": 2}
CALIBRATION_TARGET_DAYS = 14


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def make_check(cid: str, label: str, status: str, value: str, detail: str = "") -> dict:
    return {
        "id": cid,
        "label": label,
        "status": status,
        "value": value,
        "detail": detail,
    }


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def check_latest(expected_places: int) -> tuple[list[dict], dict]:
    checks: list[dict] = []
    summary = {"live_ok": "0/0", "latest_age_min": None}
    if not LATEST_PATH.exists():
        checks.append(make_check("latest_file", "即時快照檔", "error", "缺失", "找不到 data/latest.json"))
        return checks, summary

    try:
        latest = load_json(LATEST_PATH)
    except Exception as exc:
        checks.append(make_check("latest_file", "即時快照檔", "error", "損壞", str(exc)[:120]))
        return checks, summary

    # 1. 新鮮度（凌晨每 2 小時採集，門檻設 150 分鐘避免 04:15 體檢誤報）
    try:
        dt_latest = datetime.fromisoformat(latest["updated_at_hkt"])
        age_min = max(0, int((NOW_HKT - dt_latest).total_seconds() // 60))
        summary["latest_age_min"] = age_min
        if age_min <= 150:
            st = "ok"
        elif age_min <= 240:
            st = "warn"
        else:
            st = "error"
        checks.append(make_check("latest_freshness", "即時快照新鮮度", st, f"{age_min} 分鐘前", latest["updated_at_hkt"]))
    except Exception as exc:
        checks.append(make_check("latest_freshness", "即時快照新鮮度", "error", "解析失敗", str(exc)[:120]))

    # 2. 11 個高頻來源狀態
    ss = latest.get("source_status", {})
    total_src = len(ss)
    bad_src = [k for k, v in ss.items() if v.get("status") != "OK"]
    ok_src = total_src - len(bad_src)
    summary["live_ok"] = f"{ok_src}/{total_src}"
    if total_src == 0:
        checks.append(make_check("live_sources", "高頻端點狀態", "error", "0/0", "source_status 為空"))
    elif not bad_src:
        checks.append(make_check("live_sources", "高頻端點狀態", "ok", f"{ok_src}/{total_src} 正常"))
    else:
        core_bad = [k for k in bad_src if k in CORE_LIVE_SOURCES]
        st = "error" if (core_bad or ok_src < 8) else "warn"
        checks.append(make_check("live_sources", "高頻端點狀態", st, f"{ok_src}/{total_src} 正常", f"異常：{', '.join(bad_src)}"))

    # 3. 景點評分完整性
    places = latest.get("places", [])
    df_p = pd.DataFrame(places) if places else pd.DataFrame()
    issues = []
    if len(df_p) != expected_places:
        issues.append(f"景點數 {len(df_p)}/{expected_places}")
    if not df_p.empty:
        sc = pd.to_numeric(df_p.get("crowd_score"), errors="coerce")
        if sc.isna().any() or (~sc.between(0, 100)).any():
            issues.append("分數含空值或超界")
        if "rain_mm" in df_p.columns and df_p["rain_mm"].isna().any():
            issues.append("缺雨量")
        if "aqhi_val" in df_p.columns and df_p["aqhi_val"].isna().any():
            issues.append("缺 AQHI")
        if "meter_occ" in df_p.columns:
            mo = pd.to_numeric(df_p["meter_occ"], errors="coerce").dropna()
            if ((mo < 0) | (mo > 1)).any():
                issues.append("咪錶佔用率超界")
    if issues:
        st = "error" if len(df_p) != expected_places else "warn"
        checks.append(make_check("places_quality", "景點評分品質", st, f"{len(df_p)}/{expected_places}", "；".join(issues)))
    else:
        checks.append(make_check("places_quality", "景點評分品質", "ok", f"{len(df_p)}/{expected_places} 完整"))

    return checks, summary


def check_daily_tasks() -> list[dict]:
    if not DAILY_STATUS_PATH.exists():
        return [make_check("daily_tasks", "每日低頻任務", "error", "缺失", "找不到 daily_status.json")]

    try:
        ds = load_json(DAILY_STATUS_PATH)
        upd_dt = datetime.fromisoformat(ds["updated_at_hkt"])
        age_hr = (NOW_HKT - upd_dt).total_seconds() / 3600.0
        tasks = ds.get("tasks", {})
        bad = [k for k, v in tasks.items() if v.get("status") != "OK"]
        ok_cnt = len(tasks) - len(bad)

        if age_hr > 26:
            return [make_check("daily_tasks", "每日低頻任務", "error", f"{age_hr:.1f} 小時未更新", f"最後成功紀錄：{ds['updated_at_hkt']}")]
        if bad:
            return [make_check("daily_tasks", "每日低頻任務", "error", f"{ok_cnt}/{len(tasks)} 正常", f"失敗：{', '.join(bad)}")]
        return [make_check("daily_tasks", "每日低頻任務", "ok", f"{ok_cnt}/{len(tasks)} 正常", ds["updated_at_hkt"])]
    except Exception as exc:
        return [make_check("daily_tasks", "每日低頻任務", "error", "解析失敗", str(exc)[:120])]


def check_parquet_history() -> tuple[list[dict], dict]:
    checks: list[dict] = []
    ctx_root = DATA_DIR / "parquet" / "context"
    dt_dirs = sorted(p.name.replace("dt=", "", 1) for p in ctx_root.glob("dt=*") if p.is_dir()) if ctx_root.exists() else []
    n_days = len(dt_dirs)
    snaps_yday = 0

    # 4. 昨日轉檔檢查
    yday_missing = [s for s in STREAMS if not (DATA_DIR / "parquet" / s / f"dt={YDAY_STR}" / "data.parquet").exists()]
    yday_staging_left = (DATA_DIR / "staging" / f"dt={YDAY_STR}").exists()

    if n_days == 0 and yday_missing and not yday_staging_left:
        checks.append(make_check("compact_yday", "昨日 Parquet 轉檔", "ok", "待首日累積", f"尚無 {YDAY_STR} 歷史檔"))
    elif yday_missing or yday_staging_left:
        notes = []
        if yday_missing:
            notes.append(f"缺：{', '.join(yday_missing)}")
        if yday_staging_left:
            notes.append("staging 未清除")
        checks.append(make_check("compact_yday", "昨日 Parquet 轉檔", "error", f"{len(STREAMS) - len(yday_missing)}/{len(STREAMS)}", "；".join(notes)))
    else:
        checks.append(make_check("compact_yday", "昨日 Parquet 轉檔", "ok", f"5/5 完成 ({YDAY_STR})"))

    # 5. 昨日快照完整度與咪錶總數
    ctx_yday = ctx_root / f"dt={YDAY_STR}" / "data.parquet"
    if ctx_yday.exists():
        try:
            df_c = pd.read_parquet(ctx_yday)
            snaps_yday = int(len(df_c))
            json.loads(df_c["source_status_json"].iloc[-1])

            detail_parts = []
            m_yday = DATA_DIR / "parquet" / "meters_agg" / f"dt={YDAY_STR}" / "data.parquet"
            if m_yday.exists():
                df_m = pd.read_parquet(m_yday)
                if not df_m.empty and "ts_hkt" in df_m.columns and "n" in df_m.columns:
                    last_ts = df_m["ts_hkt"].max()
                    tot_m = int(pd.to_numeric(df_m.loc[df_m["ts_hkt"] == last_ts, "n"], errors="coerce").fillna(0).sum())
                    detail_parts.append(f"咪錶總數 {tot_m}")
                    if tot_m < 15000:
                        checks.append(make_check("meters_total", "昨日咪錶覆蓋", "warn", f"{tot_m} 格", "低於常見 15,000 格"))

            if snaps_yday >= 30:
                st = "ok"
            elif snaps_yday >= 12:
                st = "warn"
                detail_parts.append("常態每日應約 38 筆（首日偏少屬正常）")
            else:
                st = "error"
                detail_parts.append("快照筆數過低")
            checks.append(make_check("yday_snaps", "昨日採集筆數", st, f"{snaps_yday} 筆", "；".join(detail_parts)))
        except Exception as exc:
            checks.append(make_check("yday_snaps", "昨日採集筆數", "error", "讀取失敗", str(exc)[:120]))

    return checks, {"compacted_days": n_days, "snaps_yday": snaps_yday}


def check_master_assets() -> tuple[list[dict], dict]:
    checks: list[dict] = []
    extra = {"immd_latest_date": None, "cn_years": []}

    # 6. 入境處客流表
    immd_path = DATA_DIR / "master" / "immd_daily.parquet"
    if not immd_path.exists():
        checks.append(make_check("immd_daily", "入境處每日客流", "error", "缺失", "找不到 immd_daily.parquet"))
    else:
        try:
            df_i = pd.read_parquet(immd_path)
            latest_d = str(df_i["date"].max())
            extra["immd_latest_date"] = latest_d
            lag_days = (NOW_HKT.date() - pd.to_datetime(latest_d).date()).days
            dup_cnt = int(df_i.duplicated(subset=["date", "checkpoint", "direction"]).sum())
            num_cols = [c for c in ["hk_residents", "mainland_visitors", "other_visitors", "total"] if c in df_i.columns]
            neg_cnt = int((df_i[num_cols] < 0).any(axis=1).sum()) if num_cols else 0

            notes = []
            if dup_cnt > 0:
                notes.append(f"重複鍵 {dup_cnt}")
            if neg_cnt > 0:
                notes.append(f"負數 {neg_cnt}")
            if dup_cnt > 0 or neg_cnt > 0 or lag_days > 6:
                st = "error"
            elif lag_days > 3:
                st = "warn"
            else:
                st = "ok"
            notes.append(f"最新 {latest_d}（落後 {lag_days} 天）")
            checks.append(make_check("immd_daily", "入境處每日客流", st, f"{len(df_i):,} 列", "；".join(notes)))
        except Exception as exc:
            checks.append(make_check("immd_daily", "入境處每日客流", "error", "讀取失敗", str(exc)[:120]))

    # 7. 自動假期表
    if not CAL_META_PATH.exists():
        checks.append(make_check("calendar_auto", "兩地假期表", "warn", "未初始化", "找不到 calendar_meta.json"))
    else:
        try:
            cm = load_json(CAL_META_PATH)
            cn_years = cm.get("cn_years_fetched", [])
            extra["cn_years"] = cn_years
            hk_ok = bool(cm.get("hk_ok"))
            cur_y = NOW_HKT.year
            if not hk_ok or cur_y not in cn_years:
                checks.append(make_check("calendar_auto", "兩地假期表", "warn", f"CN={cn_years}", "香港或當年內地資料未齊全"))
            elif NOW_HKT.month >= 12 and (cur_y + 1) not in cn_years:
                checks.append(make_check("calendar_auto", "兩地假期表", "warn", f"缺 {cur_y + 1} 內地", "12 月後仍未抓到翌年調休"))
            else:
                checks.append(make_check("calendar_auto", "兩地假期表", "ok", f"{cm.get('rows', 0)} 特殊日", f"CN 已涵蓋 {cn_years}"))
        except Exception as exc:
            checks.append(make_check("calendar_auto", "兩地假期表", "error", "解析失敗", str(exc)[:120]))

    # 8. 當月天文／潮汐檔
    srs_ok = (DATA_DIR / "master" / "hko_srs" / f"{YM_STR}.parquet").exists()
    tide_ok = (DATA_DIR / "master" / "hko_tide_qub" / f"{YM_STR}.parquet").exists()
    if srs_ok and tide_ok:
        checks.append(make_check("monthly_astro", "日出日落／潮汐", "ok", f"{YM_STR} 就緒"))
    else:
        miss = [n for n, ok in [("SRS", srs_ok), ("潮汐", tide_ok)] if not ok]
        checks.append(make_check("monthly_astro", "日出日落／潮汐", "warn", f"缺 {', '.join(miss)}", f"月份 {YM_STR}"))

    # 9. 靜態主檔快取座標檢查
    bad_static = []
    for fname in ["carpark_info.csv", "det_info.csv", "meter_info.csv"]:
        p = DATA_DIR / "static_cache" / fname
        if not p.exists():
            bad_static.append(f"{fname} 缺失")
            continue
        try:
            df_s = pd.read_csv(p, dtype=str)
            lat_c = "latitude" if "latitude" in df_s.columns else "Latitude"
            lon_c = "longitude" if "longitude" in df_s.columns else "Longitude"
            bad_c = int((pd.to_numeric(df_s[lat_c], errors="coerce").isna() | pd.to_numeric(df_s[lon_c], errors="coerce").isna()).sum())
            if bad_c > 0:
                bad_static.append(f"{fname} 無效座標 {bad_c}")
        except Exception:
            bad_static.append(f"{fname} 讀取異常")

    if bad_static:
        checks.append(make_check("static_cache", "靜態位置快取", "warn", "需留意", "；".join(bad_static)))
    else:
        checks.append(make_check("static_cache", "靜態位置快取", "ok", "3/3 座標完整"))

    return checks, extra


def check_storage(compacted_days: int) -> tuple[list[dict], dict]:
    data_mb = dir_size_bytes(DATA_DIR) / (1024 * 1024)
    pq_mb = dir_size_bytes(DATA_DIR / "parquet") / (1024 * 1024)
    master_mb = dir_size_bytes(DATA_DIR / "master") / (1024 * 1024)
    static_mb = dir_size_bytes(DATA_DIR / "static_cache") / (1024 * 1024)
    avg_day_mb = (pq_mb / compacted_days) if compacted_days > 0 else None
    est_month_mb = (avg_day_mb * 30.0) if avg_day_mb is not None else None

    if data_mb > 900:
        st = "error"
    elif data_mb > 500 or (est_month_mb is not None and est_month_mb > 60):
        st = "warn"
    else:
        st = "ok"

    val = f"{data_mb:.2f} MB"
    detail = f"Parquet {pq_mb:.2f} / Master {master_mb:.2f} / Cache {static_mb:.2f} MB"
    if est_month_mb is not None:
        detail += f"｜推估約 {est_month_mb:.1f} MB/月"
    return (
        [make_check("storage", "Repo 數據體積", st, val, detail)],
        {
            "data_mb": round(data_mb, 2),
            "parquet_mb": round(pq_mb, 2),
            "avg_mb_per_day": round(avg_day_mb, 3) if avg_day_mb is not None else None,
            "est_month_mb": round(est_month_mb, 1) if est_month_mb is not None else None,
        },
    )


def main() -> None:
    expected_places = 20
    if CONFIG_PLACES.exists():
        cfg = load_json(CONFIG_PLACES)
        arr = cfg["places"] if isinstance(cfg, dict) else cfg
        expected_places = len(arr)

    prev_history: list[dict] = []
    if OUT_PATH.exists():
        try:
            prev_history = load_json(OUT_PATH).get("history", [])
        except Exception:
            prev_history = []

    checks: list[dict] = []
    c_latest, s_latest = check_latest(expected_places)
    checks.extend(c_latest)
    checks.extend(check_daily_tasks())
    c_pq, s_pq = check_parquet_history()
    checks.extend(c_pq)
    c_master, s_master = check_master_assets()
    checks.extend(c_master)
    c_store, s_store = check_storage(s_pq["compacted_days"])
    checks.extend(c_store)

    overall = "ok"
    for c in checks:
        if RANK[c["status"]] > RANK[overall]:
            overall = c["status"]

    # 更新最近 30 天每日健康點（同日重跑直接覆蓋）
    history_map = {h["dt"]: h for h in prev_history if isinstance(h, dict) and "dt" in h}
    history_map[TODAY_STR] = {
        "dt": TODAY_STR,
        "status": overall,
        "snaps_yday": s_pq["snaps_yday"],
        "live_ok": s_latest["live_ok"],
        "data_mb": s_store["data_mb"],
    }
    history = [history_map[k] for k in sorted(history_map.keys())][-30:]

    payload = {
        "generated_at_hkt": NOW_HKT.isoformat(timespec="seconds"),
        "dt": TODAY_STR,
        "overall_status": overall,
        "counts": {
            "ok": sum(1 for c in checks if c["status"] == "ok"),
            "warn": sum(1 for c in checks if c["status"] == "warn"),
            "error": sum(1 for c in checks if c["status"] == "error"),
        },
        "metrics": {
            **s_latest,
            **s_pq,
            "calibration_target_days": CALIBRATION_TARGET_DAYS,
            **s_master,
            **s_store,
        },
        "checks": checks,
        "history": history,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{TODAY_STR}] health_check 完成：{overall.upper()} | {payload['counts']} | data={s_store['data_mb']} MB")


if __name__ == "__main__":
    main()
