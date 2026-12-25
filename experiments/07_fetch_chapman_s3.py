"""
07_fetch_chapman_s3.py
----------------------
Fast parallel selective fetch of a stratified N=1,000 cohort from the public
Chapman-Shaoxing & Ningbo 12-lead ECG database (`ecg-arrhythmia/1.0.0`, CC BY 4.0)
hosted on AWS S3 (`https://physionet-open.s3.amazonaws.com/ecg-arrhythmia/1.0.0/`).

Strict compliance with MTIC/access.md:
- 100% public CC BY 4.0 external dataset (China), zero overlap with PTB-XL (Germany)
  or CODE-15% (Brazil).
- Saves compact downsampled 100 Hz signals outside the Git repository in
  `D:\\farhanhamzah\\chapman-shaoxing\\`.
- Exact SNOMED-CT clinical mapping to PTB-XL 5 diagnostic superclasses.
"""

from __future__ import annotations

import argparse
import http.client
import re
import ssl
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.signal import resample_poly
import truststore

# Thread-local keep-alive HTTPS connections using Windows OS trusted CA store
_SSL_CTX = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
_TLS = threading.local()

S3_HOST = "physionet-open.s3.amazonaws.com"
S3_PREFIX = "/ecg-arrhythmia/1.0.0"
S3_BASE = f"https://{S3_HOST}{S3_PREFIX}"
OUT_DIR = Path(r"D:\farhanhamzah\chapman-shaoxing")
CANONICAL_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]

# Exact clinical SNOMED-CT mapping aligned with ConditionNames_SNOMED-CT.csv
SNOMED_MI = {"164865005"}  # Myocardial infarction (AQW 164917005 recorded separately)
SNOMED_AQW = {"164917005"}
SNOMED_STTC = {
    "428750005",  # STTC: ST-T Change
    "429622005",  # STDD: ST drop down
    "164930006",  # STE: ST extension
    "164931005",  # STTU: ST tilt up
    "164934002",  # TWC: T wave Change
    "59931005",   # TWO: T wave opposite
}
SNOMED_CD = {
    "270492004",  # 1AVB
    "195042002",  # 2AVB
    "54016002",   # 2AVB1
    "28189009",   # 2AVB2
    "27885002",   # 3AVB
    "233917008",  # AVB
    "164909002",  # LBBB / LBBBB / LFBBB
    "59118001",   # RBBB
    "698252002",  # IDC / IVB
    "74390002",   # WPW
    "195060002",  # VPE
}
SNOMED_HYP = {
    "164873001",  # LVH
    "89792004",   # RVH
    "446358003",  # RAH
}
SNOMED_SR = "426783006"     # Sinus Rhythm
SNOMED_AFIB = "164889003"   # Atrial Fibrillation


def _get_conn(timeout: int = 20) -> http.client.HTTPSConnection:
    conn = getattr(_TLS, "conn", None)
    if conn is None:
        conn = http.client.HTTPSConnection(S3_HOST, context=_SSL_CTX, timeout=timeout)
        _TLS.conn = conn
    return conn


def _reset_conn() -> None:
    conn = getattr(_TLS, "conn", None)
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
        _TLS.conn = None


def fetch_bytes(url: str, retries: int = 4, timeout: int = 20) -> Optional[bytes]:
    path = url.replace(f"https://{S3_HOST}", "", 1)
    for attempt in range(retries):
        try:
            conn = _get_conn(timeout=timeout)
            conn.request("GET", path, headers={"User-Agent": "mtic-ecopia/1.0", "Connection": "keep-alive"})
            resp = conn.getresponse()
            data = resp.read()
            if resp.status == 200:
                return data
            if resp.status == 404:
                return None
            if resp.status in (500, 502, 503, 504):
                _reset_conn()
                time.sleep(0.3 * (2 ** attempt))
                continue
            return None
        except Exception:
            _reset_conn()
            if attempt == retries - 1:
                return None
            time.sleep(0.3 * (2 ** attempt))
    return None


def parse_hea(text: str, shard: str, rec_id: str) -> Optional[Dict]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 13:
        return None
    hdr = lines[0].split()
    if len(hdr) < 4:
        return None
    try:
        n_sig = int(hdr[1])
        fs = float(hdr[2])
        n_samp = int(hdr[3])
    except ValueError:
        return None
    if n_sig != 12 or abs(fs - 500.0) > 1e-3 or n_samp != 5000:
        return None

    leads: List[str] = []
    gains: List[float] = []
    baselines: List[float] = []
    adczeroes: List[float] = []
    mat_file = None

    for ln in lines[1:13]:
        parts = ln.split()
        if len(parts) < 9:
            return None
        mat_file = parts[0]
        gain_str = parts[2]
        # Format like "1000/mV", "1000(0)/mV", or "1000"
        m = re.match(r"^([+-]?\d+(?:\.\d+)?)(?:\(([+-]?\d+)\))?(?:/(\S+))?$", gain_str)
        if not m:
            return None
        gain = float(m.group(1))
        unit = (m.group(3) or "mV").lower()
        if unit in ("uv", "µv"):
            gain = gain * 1000.0  # convert ADC/uV -> ADC/mV
        elif unit != "mv":
            return None
        if gain <= 0:
            return None
        baseline = float(m.group(2)) if m.group(2) is not None else float(parts[4])
        adc_zero = float(parts[4])
        leads.append(parts[8])
        gains.append(gain)
        baselines.append(baseline)
        adczeroes.append(adc_zero)

    if leads != CANONICAL_LEADS:
        return None

    age = np.nan
    sex = "Unknown"
    dx_codes: List[str] = []
    for ln in lines[13:]:
        if ln.startswith("#Age:"):
            val = ln.split(":", 1)[1].strip()
            try:
                age = float(val)
            except ValueError:
                age = np.nan
        elif ln.startswith("#Sex:"):
            sex = ln.split(":", 1)[1].strip()
        elif ln.startswith("#Dx:"):
            val = ln.split(":", 1)[1].strip()
            dx_codes = [c.strip() for c in val.split(",") if c.strip() and c.strip().lower() != "unknown"]

    if not dx_codes:
        return None

    dx_set = set(dx_codes)
    y_norm = 1 if dx_set == {SNOMED_SR} else 0
    y_mi = 1 if bool(dx_set & SNOMED_MI) else 0
    y_sttc = 1 if bool(dx_set & SNOMED_STTC) else 0
    y_cd = 1 if bool(dx_set & SNOMED_CD) else 0
    y_hyp = 1 if bool(dx_set & SNOMED_HYP) else 0
    y_afib = 1 if SNOMED_AFIB in dx_set else 0
    y_aqw = 1 if bool(dx_set & SNOMED_AQW) else 0

    # Keep only records matching at least one target superclass (pure NORM or MI/STTC/CD/HYP)
    if (y_norm + y_mi + y_sttc + y_cd + y_hyp) == 0:
        return None

    return {
        "record_id": rec_id,
        "shard": shard.rstrip("/"),
        "mat_file": mat_file,
        "age": age,
        "sex": sex,
        "dx_codes": ",".join(dx_codes),
        "NORM": y_norm,
        "MI": y_mi,
        "STTC": y_sttc,
        "CD": y_cd,
        "HYP": y_hyp,
        "AFIB": y_afib,
        "AQW": y_aqw,
        "gains": gains,
        "baselines": baselines,
    }


def fetch_shard_records(shard: str) -> List[Tuple[str, str]]:
    shard_clean = shard.rstrip("/")
    b = fetch_bytes(f"{S3_BASE}/{shard_clean}/RECORDS", timeout=15)
    if not b:
        return []
    recs = [ln.strip() for ln in b.decode("utf-8", errors="ignore").splitlines() if ln.strip()]
    return [(shard_clean, r) for r in recs]


def fetch_and_parse_hea(item: Tuple[str, str]) -> Optional[Dict]:
    shard_clean, rec_id = item
    b = fetch_bytes(f"{S3_BASE}/{shard_clean}/{rec_id}.hea", timeout=15)
    if not b:
        return None
    return parse_hea(b.decode("utf-8", errors="ignore"), shard_clean, rec_id)


def select_stratified_cohort(df: pd.DataFrame, target_n: int = 1000, seed: int = 42) -> pd.DataFrame:
    """
    Build a balanced, multi-label stratified cohort of size `target_n` ensuring
    strong representation across all 5 PTB-XL superclasses (prioritizing rarer
    MI and HYP first, then CD, STTC, and pure NORM).
    """
    rng = np.random.default_rng(seed)
    selected: set[int] = set()

    # Step 1: prioritize rarer classes first (up to quota positives each)
    quotas = [
        ("MI", 220),
        ("HYP", 220),
        ("CD", 250),
        ("STTC", 250),
        ("NORM", 250),
    ]
    for cls_name, q in quotas:
        cur_cnt = int(df.loc[list(selected), cls_name].sum()) if selected else 0
        need = max(0, q - cur_cnt)
        if need <= 0:
            continue
        pool = df[(df[cls_name] == 1) & (~df.index.isin(selected))].index.to_numpy()
        if len(pool) == 0:
            continue
        take = min(need, len(pool))
        chosen = rng.choice(pool, size=take, replace=False)
        selected.update(int(x) for x in chosen)

    # Step 2: fill or trim to target_n
    if len(selected) < target_n:
        rem = df[~df.index.isin(selected)].index.to_numpy()
        take = min(target_n - len(selected), len(rem))
        if take > 0:
            chosen = rng.choice(rem, size=take, replace=False)
            selected.update(int(x) for x in chosen)
    elif len(selected) > target_n:
        # Trim excess NORM first, then largest class excess, keeping MI/HYP protected
        sel_list = list(selected)
        rng.shuffle(sel_list)
        sel_df = df.loc[sel_list]
        for cls_name in ["NORM", "STTC", "CD"]:
            while len(selected) > target_n:
                sub = df.loc[list(selected)]
                cands = sub[(sub[cls_name] == 1) & (sub["MI"] == 0) & (sub["HYP"] == 0)].index.to_numpy()
                if len(cands) == 0:
                    break
                if int(sub[cls_name].sum()) <= 200:
                    break
                selected.remove(int(rng.choice(cands)))
        while len(selected) > target_n:
            sel_arr = np.array(list(selected))
            selected.remove(int(rng.choice(sel_arr)))

    out = df.loc[sorted(selected)].reset_index(drop=True)
    return out


def download_and_convert_mat(row_dict: Dict, tmp_mat_dir: Path) -> Tuple[int, Optional[np.ndarray], float, float]:
    idx = int(row_dict["orig_idx"])
    shard = row_dict["shard"]
    mat_file = row_dict["mat_file"]
    url = f"{S3_BASE}/{shard}/{mat_file}"
    b = fetch_bytes(url, retries=4, timeout=25)
    if not b:
        return idx, None, np.nan, np.nan

    mat_path = tmp_mat_dir / f"{row_dict['record_id']}.mat"
    mat_path.write_bytes(b)
    try:
        m = sio.loadmat(str(mat_path))
        val = m["val"].astype(np.float64)  # expected (12, 5000)
        if val.shape == (5000, 12):
            val = val.T
        if val.shape != (12, 5000):
            return idx, None, np.nan, np.nan

        gains = np.asarray(row_dict["gains"], dtype=np.float64)[:, None]
        baselines = np.asarray(row_dict["baselines"], dtype=np.float64)[:, None]
        sig_mv = (val - baselines) / gains  # (12, 5000) in mV

        if not np.all(np.isfinite(sig_mv)):
            return idx, None, np.nan, np.nan

        # Reject extreme flatlines or corrupted rails (> 25 mV peak)
        if float(np.max(np.abs(sig_mv))) > 25.0 or float(np.std(sig_mv)) < 1e-4:
            return idx, None, np.nan, np.nan

        # Downsample 500 Hz -> 100 Hz (anti-aliased polyphase filter)
        sig_100 = resample_poly(sig_mv, up=1, down=5, axis=1).T.astype(np.float32)  # (1000, 12)
        if sig_100.shape != (1000, 12) or not np.all(np.isfinite(sig_100)):
            return idx, None, np.nan, np.nan

        # Verify Einthoven: II - (I + III) and Goldberger: aVR + aVL + aVF
        e_res = float(np.mean(np.abs(sig_100[:, 1] - (sig_100[:, 0] + sig_100[:, 2]))))
        g_res = float(np.mean(np.abs(sig_100[:, 3] + sig_100[:, 4] + sig_100[:, 5])))
        return idx, sig_100, e_res, g_res
    except Exception:
        return idx, None, np.nan, np.nan
    finally:
        if mat_path.exists():
            mat_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-n", type=int, default=1000)
    parser.add_argument("--max-shards", type=int, default=140)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_mat_dir = OUT_DIR / "_tmp_mat"
    tmp_mat_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fetch ConditionNames_SNOMED-CT.csv & top-level RECORDS
    snomed_csv = OUT_DIR / "ConditionNames_SNOMED-CT.csv"
    if not snomed_csv.exists():
        b = fetch_bytes(f"{S3_BASE}/ConditionNames_SNOMED-CT.csv")
        assert b is not None, "Failed to download ConditionNames_SNOMED-CT.csv"
        snomed_csv.write_bytes(b)

    rec_bytes = fetch_bytes(f"{S3_BASE}/RECORDS")
    assert rec_bytes is not None, "Failed to download top-level RECORDS"
    all_shards = [ln.strip() for ln in rec_bytes.decode("utf-8", errors="ignore").splitlines() if ln.strip()]
    print(f"Total Chapman-Shaoxing/Ningbo shards available on S3: {len(all_shards)}", flush=True)

    # Evenly spaced shards across the entire database (covers both JS Chapman & Ningbo shards!)
    rng = np.random.default_rng(args.seed)
    scanned_shards: set[str] = set()
    parsed_rows: List[Dict] = []

    round_plan = [min(args.max_shards, len(all_shards)), 150, len(all_shards)]
    for round_idx, batch_cap in enumerate(round_plan):
        if round_idx == 0:
            idxs = np.linspace(0, len(all_shards) - 1, num=batch_cap, dtype=int)
            batch_shards = [all_shards[i] for i in idxs if all_shards[i] not in scanned_shards]
        else:
            tmp_df = pd.DataFrame(parsed_rows) if parsed_rows else pd.DataFrame(columns=CLASSES)
            mi_c = int(tmp_df["MI"].sum()) if len(tmp_df) else 0
            hyp_c = int(tmp_df["HYP"].sum()) if len(tmp_df) else 0
            if mi_c >= 240 and hyp_c >= 240 and len(tmp_df) >= args.target_n * 2:
                break
            remaining = [s for s in all_shards if s not in scanned_shards]
            if not remaining:
                break
            rng.shuffle(remaining)
            batch_shards = remaining[:batch_cap]
            print(f"Expanding scan to {len(batch_shards)} more shards (current MI={mi_c}, HYP={hyp_c})...", flush=True)

        scanned_shards.update(batch_shards)
        print(f"Round {round_idx+1}: fetching RECORDS for {len(batch_shards)} shards...", flush=True)
        shard_items: List[Tuple[str, str]] = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for res in ex.map(fetch_shard_records, batch_shards):
                shard_items.extend(res)
        print(f"  Found {len(shard_items):,} record entries; fetching & parsing .hea files...", flush=True)

        t_hea = time.time()
        kept = 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(fetch_and_parse_hea, it) for it in shard_items]
            for i, fut in enumerate(as_completed(futs), 1):
                info = fut.result()
                if info is not None:
                    parsed_rows.append(info)
                    kept += 1
                if i % 1000 == 0 or i == len(futs):
                    print(f"    parsed {i:,}/{len(futs):,} .hea -> kept {kept:,} ({time.time()-t_hea:.1f}s)", flush=True)
        print(f"  Round {round_idx+1} complete: total valid metadata rows = {len(parsed_rows):,} ({time.time()-t_hea:.1f}s)", flush=True)

    cand_df = pd.DataFrame(parsed_rows).drop_duplicates(subset=["record_id"]).reset_index(drop=True)
    print("\nCandidate pool class counts:")
    for c in CLASSES + ["AFIB", "AQW"]:
        print(f"  {c:5s}: {int(cand_df[c].sum()):,}")
    print(f"  Total candidate records: {len(cand_df):,}", flush=True)

    # Oversample slightly (1.08x) so any rare corrupt/rail .mat drops still leave >= target_n
    sel_pool = select_stratified_cohort(cand_df, target_n=min(len(cand_df), int(round(args.target_n * 1.08))), seed=args.seed)
    sel_pool["orig_idx"] = np.arange(len(sel_pool))
    print(f"\nSelected oversampled download pool: {len(sel_pool):,} records; downloading .mat files from AWS S3...", flush=True)

    t_mat = time.time()
    good_items = []
    e_res_list, g_res_list = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(download_and_convert_mat, row, tmp_mat_dir) for row in sel_pool.to_dict(orient="records")]
        done = 0
        for fut in as_completed(futs):
            idx, sig, er, gr = fut.result()
            done += 1
            if sig is not None:
                good_items.append((idx, sig, er, gr))
                e_res_list.append(er)
                g_res_list.append(gr)
            if done % 200 == 0 or done == len(futs):
                print(f"  downloaded {done:,}/{len(futs):,} .mat -> valid {len(good_items):,} ({time.time()-t_mat:.1f}s)", flush=True)

    # Clean up temp directory
    if tmp_mat_dir.exists():
        for p in tmp_mat_dir.glob("*"):
            p.unlink(missing_ok=True)
        tmp_mat_dir.rmdir()

    good_items.sort(key=lambda x: x[0])
    valid_idxs = [x[0] for x in good_items]
    valid_df = sel_pool.loc[sel_pool["orig_idx"].isin(valid_idxs)].copy().reset_index(drop=True)
    idx_to_sig = {x[0]: x[1] for x in good_items}

    # Trim down to exact target_n keeping MI & HYP intact
    final_sel = select_stratified_cohort(valid_df, target_n=min(args.target_n, len(valid_df)), seed=args.seed + 1)
    X_out = np.stack([idx_to_sig[int(oi)] for oi in final_sel["orig_idx"].values], axis=0).astype(np.float32)

    meta_cols = ["record_id", "shard", "age", "sex", "dx_codes", "NORM", "MI", "STTC", "CD", "HYP", "AFIB", "AQW"]
    meta_out = final_sel[meta_cols].copy().reset_index(drop=True)
    meta_out.insert(0, "row_idx", np.arange(len(meta_out), dtype=np.int64))

    # Add Einthoven/Goldberger residuals on final array
    e_final = np.mean(np.abs(X_out[:, :, 1] - (X_out[:, :, 0] + X_out[:, :, 2])))
    g_final = np.mean(np.abs(X_out[:, :, 3] + X_out[:, :, 4] + X_out[:, :, 5]))

    x_path = OUT_DIR / "X_chapman_100hz.npy"
    m_path = OUT_DIR / "chapman_metadata.parquet"
    np.save(x_path, X_out)
    meta_out.to_parquet(m_path, index=False)

    print("\n=== FINAL CHAPMAN-SHAOXING / NINGBO COHORT SAVED ===")
    print(f"Signals:  {x_path} -> shape={X_out.shape}, dtype={X_out.dtype}, size={x_path.stat().st_size/1e6:.2f} MB")
    print(f"Metadata: {m_path} -> rows={len(meta_out)}, size={m_path.stat().st_size/1e3:.1f} KB")
    print(f"NaNs/Infs: {int(np.isnan(X_out).sum())} / {int(np.isinf(X_out).sum())}")
    print(f"Einthoven |II-(I+III)| mean residual: {e_final:.6f} mV")
    print(f"Goldberger |aVR+aVL+aVF| mean residual: {g_final:.6f} mV")
    print("Final class counts:")
    for c in CLASSES + ["AFIB", "AQW"]:
        cnt = int(meta_out[c].sum())
        print(f"  {c:5s}: {cnt:4d} ({100.0*cnt/len(meta_out):.1f}%)")
    print("Shard prefix breakdown (JS=Chapman-Shaoxing/Ningbo):")
    print(meta_out["record_id"].str[:2].value_counts().to_dict())
    print(f"Total elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
