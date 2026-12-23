from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
DATA_DIR.mkdir(exist_ok=True)

# --- 1. Rapikan zones.csv (hapus duplikat Zona + Tanggal) ---
zones_src = BASE / "laporan_coral_reef.csv"
if zones_src.exists():
    zdf = pd.read_csv(zones_src)
    zdf.columns = [c.strip() for c in zdf.columns]
    zdf = zdf.drop_duplicates(subset=["Zona", "Tanggal"], keep="last").reset_index(drop=True)
    zdf.to_csv(DATA_DIR / "zones.csv", index=False)
    print(f"[OK] zones.csv -> {len(zdf)} baris")
else:
    print("[SKIP] laporan_coral_reef.csv tidak ditemukan")

# --- 2. Rapikan temperature_change.csv ---
candidates = [
    p for p in DATA_DIR.glob("*.csv")
    if p.name not in {"zones.csv", "temperature_change.csv"}
    and ("temp" in p.name.lower() or "faostat" in p.name.lower())
]

if not candidates:
    print("[SKIP] File CSV suhu tidak ditemukan di folder data/")
else:
    src = candidates[0]
    tdf = pd.read_csv(src, encoding="latin1")
    tdf.columns = [c.strip() for c in tdf.columns]

    year_cols = [c for c in tdf.columns if c.startswith("Y") and c[1:].isdigit()]
    if year_cols:
        # Format wide FAOSTAT (Y1961, Y1962, ...)
        id_cols = [c for c in ["Area", "Element", "Months"] if c in tdf.columns]
        melted = tdf.melt(id_vars=id_cols, value_vars=year_cols, var_name="tahun_raw", value_name="perubahan_suhu_c")
        if "Element" in melted.columns:
            melted = melted[melted["Element"].astype(str).str.contains("Temperature change", case=False, na=False)]
        if "Months" in melted.columns:
            annual = melted[melted["Months"].astype(str).str.contains("Meteorological year|Year", case=False, na=False)]
            if not annual.empty:
                melted = annual
        melted["tahun"] = melted["tahun_raw"].str.lstrip("Y").astype(int)
        melted["perubahan_suhu_c"] = pd.to_numeric(melted["perubahan_suhu_c"], errors="coerce")
        out = melted.rename(columns={"Area": "wilayah"})[["wilayah", "tahun", "perubahan_suhu_c"]].dropna().drop_duplicates()
    else:
        # Format long
        rename_map = {}
        for c in tdf.columns:
            low = c.lower()
            if low in {"area", "country", "entity", "wilayah"}:
                rename_map[c] = "wilayah"
            elif low in {"year", "tahun"}:
                rename_map[c] = "tahun"
            elif "value" in low or "change" in low or "anomaly" in low:
                rename_map[c] = "perubahan_suhu_c"
        tdf = tdf.rename(columns=rename_map)
        out = tdf[["wilayah", "tahun", "perubahan_suhu_c"]].dropna().drop_duplicates()

    out = out.sort_values(["wilayah", "tahun"]).reset_index(drop=True)
    out.to_csv(DATA_DIR / "temperature_change.csv", index=False)
    print(f"[OK] temperature_change.csv -> {len(out)} baris (dari {src.name})")