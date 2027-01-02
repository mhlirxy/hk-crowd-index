from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil

import pandas as pd

HKT = timezone(timedelta(hours=8))
TODAY_HKT = datetime.now(HKT).strftime("%Y-%m-%d")

REPO_ROOT = Path(__file__).resolve().parent.parent
STAGING_ROOT = REPO_ROOT / "data" / "staging"
PARQUET_ROOT = REPO_ROOT / "data" / "parquet"

ARRAY_STREAMS = {
    "places": ["ts_hkt", "place_id"],
    "carparks": ["ts_hkt", "p"],
    "traffic": ["ts_hkt", "d"],
    "meters_agg": ["ts_hkt", "dist", "sub", "lpp"],
}


def read_jsonl(path: Path) -> list[dict]:
    records = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def write_dedup_parquet(stream: str, dt_str: str, df_new: pd.DataFrame, dedup_keys: list[str]) -> int:
    if df_new.empty:
        return 0
    out_path = PARQUET_ROOT / stream / f"dt={dt_str}" / "data.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        df_old = pd.read_parquet(out_path)
        df_all = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_all = df_new

    valid_keys = [k for k in dedup_keys if k in df_all.columns]
    if valid_keys:
        df_all = df_all.drop_duplicates(subset=valid_keys, keep="last")
    df_all = df_all.reset_index(drop=True)
    df_all.to_parquet(out_path, index=False, compression="zstd")
    return int(len(df_all))


def compact_date_dir(dt_dir: Path) -> None:
    dt_str = dt_dir.name.replace("dt=", "", 1)
    print(f"開始壓縮 dt={dt_str} ...")

    for stream, dedup_keys in ARRAY_STREAMS.items():
        items = read_jsonl(dt_dir / f"{stream}.jsonl")
        flat_rows = []
        for snap in items:
            ts_hkt = snap.get("ts_hkt")
            for row in snap.get("rows", []):
                rec = dict(row)
                rec["ts_hkt"] = ts_hkt
                if stream == "places" and isinstance(rec.get("alt_place_ids"), list):
                    rec["alt_place_ids"] = ",".join(str(x) for x in rec["alt_place_ids"])
                flat_rows.append(rec)
        if flat_rows:
            cnt = write_dedup_parquet(stream, dt_str, pd.DataFrame(flat_rows), dedup_keys)
            print(f"  - {stream}: {cnt} rows")

    ctx_items = read_jsonl(dt_dir / "context.jsonl")
    if ctx_items:
        cnt = write_dedup_parquet("context", dt_str, pd.DataFrame(ctx_items), ["ts_hkt"])
        print(f"  - context: {cnt} rows")

    shutil.rmtree(dt_dir)
    print(f"已壓縮並清理 staging/{dt_dir.name}")


def main() -> None:
    if not STAGING_ROOT.exists():
        print("尚無 data/staging 目錄，略過壓縮。")
        return

    candidates = sorted(p for p in STAGING_ROOT.iterdir() if p.is_dir() and p.name.startswith("dt="))
    compacted = 0
    for dt_dir in candidates:
        dt_str = dt_dir.name.replace("dt=", "", 1)
        if dt_str < TODAY_HKT:
            compact_date_dir(dt_dir)
            compacted += 1

    print(f"壓縮完成，共處理 {compacted} 天（保留當日 dt={TODAY_HKT}）。")


if __name__ == "__main__":
    main()
