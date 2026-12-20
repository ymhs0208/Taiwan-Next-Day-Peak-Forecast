"""把台電 #19995 原始 CSV（萬瓩）與人事行政總處辦公日曆整理成 data/daily_power.csv（MW）；並把 Open-Meteo 日氣溫原始 JSON（raw/openmeteo_*.json）整理成 data/daily_weather.csv。"""
import re, unicodedata, pandas as pd, numpy as np
RAW = "raw"
df = pd.read_csv(f"{RAW}/taipower_19995_001.csv", encoding="utf-8-sig", dtype=str)
df.columns = [re.sub(r"\s+", "", unicodedata.normalize("NFKC", c)) for c in df.columns]
num = lambda s: pd.to_numeric(s.str.replace(",", "", regex=False), errors="coerce")
out = pd.DataFrame({"date": pd.to_datetime(df["日期"], format="%Y%m%d")})
W = 10  # 1 萬瓩 = 10 MW
out["supply_mw"] = num(df["淨尖峰供電能力(萬瓩)"]) * W
out["peak_mw"] = num(df["尖峰負載(萬瓩)"]) * W
out["reserve_mw"] = num(df["備轉容量(萬瓩)"]) * W
out["reserve_pct"] = num(df["備轉容量率(%)"])
out["industrial_gwh"] = num(df["工業用電(百萬度)"])     # 百萬度 = GWh
out["residential_gwh"] = num(df["民生用電(百萬度)"])
out["solar_mw"] = num(df["太陽能發電(萬瓩)"]) * W
out["wind_mw"] = num(df["風力發電(萬瓩)"]) * W
nuc = [c for c in df.columns if c.startswith("核")]
out["nuclear_mw"] = df[nuc].apply(num).sum(axis=1) * W
out["n_unit_cols"] = len(df.columns) - 7
cal = []
for f, enc in [("dgpa_114_1141020.csv", "cp950"), ("dgpa_115.csv", "utf-8-sig")]:
    c = pd.read_csv(f"{RAW}/{f}", encoding=enc, dtype=str); cal.append(c)
cal = pd.concat(cal); cal["date"] = pd.to_datetime(cal["西元日期"], format="%Y%m%d")
cal = cal.rename(columns={"是否放假": "dgpa_off", "備註": "dgpa_note"})[["date", "dgpa_off", "dgpa_note"]]
cal["dgpa_off"] = (cal.dgpa_off == "2").astype(int)
out = out.merge(cal, on="date", how="left")
out["dgpa_note"] = out.dgpa_note.fillna("")
# 2025 年勞動節（5/1）不在行政機關日曆中，但依勞動基準法勞工放假；2026 年起已列入日曆
out["labor_day_2025"] = (out.date == "2025-05-01").astype(int)
out.to_csv("data/daily_power.csv", index=False, float_format="%.3f")
print(out.shape, out.date.min().date(), out.date.max().date())

# ── Open-Meteo 日氣溫（raw/openmeteo_*.json，由 scripts/fetch_weather.py 下載）→ data/daily_weather.csv ──
import json
CITY = {"taipei": "台北", "taichung": "台中", "kaohsiung": "高雄"}
w = pd.DataFrame({"date": out.date})
for c in CITY:
    js = json.load(open(f"{RAW}/openmeteo_{c}.json", encoding="utf-8"))
    t = pd.DataFrame(js["daily"]).rename(columns={"time": "date"}); t["date"] = pd.to_datetime(t.date)
    t = t.rename(columns={"temperature_2m_max": f"tmax_{c}", "temperature_2m_mean": f"tmean_{c}", "temperature_2m_min": f"tmin_{c}"})
    w = w.merge(t, on="date", how="left")
for k in ["tmax", "tmean", "tmin"]:
    w[f"{k}_tw"] = w[[f"{k}_{c}" for c in CITY]].mean(axis=1)   # 三都等權平均
assert len(w) == len(out) and w.isna().sum().sum() == 0, "氣溫資料有缺漏日"
w.to_csv("data/daily_weather.csv", index=False, float_format="%.2f")
print("daily_weather:", w.shape, w.date.min().date(), w.date.max().date(), "缺值", int(w.isna().sum().sum()))
