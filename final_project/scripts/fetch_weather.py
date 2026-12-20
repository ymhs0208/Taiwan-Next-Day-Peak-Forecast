"""從 Open-Meteo Historical Weather API 下載台北、台中、高雄 2025-01-01～2026-11-29 的日氣溫（°C），原始 JSON 存到 raw/。
只需在第一次（或要更新資料時）執行；notebook 與 build_data.py 只讀 raw/ 的檔案，可離線重跑。"""
import json, urllib.request, urllib.parse, datetime
API = "https://archive-api.open-meteo.com/v1/archive"
CITIES = {"taipei": (25.0330, 121.5654), "taichung": (24.1477, 120.6736), "kaohsiung": (22.6273, 120.3014)}
log = {}
for name, (lat, lon) in CITIES.items():
    q = {"latitude": lat, "longitude": lon, "start_date": "2025-01-01", "end_date": "2026-11-29",
         "daily": "temperature_2m_max,temperature_2m_mean,temperature_2m_min", "timezone": "Asia/Taipei"}
    url = API + "?" + urllib.parse.urlencode(q)
    js = json.load(urllib.request.urlopen(url, timeout=60))
    json.dump(js, open(f"raw/openmeteo_{name}.json", "w"), ensure_ascii=False)
    log[name] = {"url": url, "n_days": len(js["daily"]["time"]), "grid_lat": js["latitude"], "grid_lon": js["longitude"], "elevation": js.get("elevation")}
log["downloaded_at"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
json.dump(log, open("raw/openmeteo_download_log.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(log, ensure_ascii=False, indent=1))
