# 隔日尖峰用電預測與核電回歸情境分析（機器學習期末專題）

題目包含兩個部分：
1. **隔日尖峰用電預測**：用迴歸、KNN 迴歸、KNN 分類與 k-means 預測台灣隔日瞬時尖峰負載，並分析用電型態（報告第 1–7 節）。
2. **核電回歸情境分析**：結合隔日尖峰預測，在 2026 年測試期（333 天）做反事實情境試算，比較無核電、核三 1 部機（+951 MW）、核三 2 部機（+1,902 MW）、核二＋核三（+3,872 MW）下的備轉容量率、供電燈號天數與隔日低備轉預警表現（報告第 8 節）。這是一階靜態試算，假設其他條件不變；並以容量因數折扣（100%／90%／85%／80%）與 45 天大修視窗掃描做可用率敏感度分析，區分「靜態滿載上界」與「緩衝下界」（報告 8.6–8.7 節）。
3. **氣溫變數對照實驗**：加入 Open-Meteo 台北／台中／高雄日氣溫，比較無氣溫、W1（+今日已知氣溫）與 W2（+明日實際氣溫，完美預報上限），並以配對區塊 Bootstrap 與 Diebold–Mariano 檢定顯著性（報告 7.5 節）。

延伸自 GitHub 專案 [`ymhs0208/Taiwan-Next-Day-Peak-Forecast`](https://github.com/ymhs0208/Taiwan-Next-Day-Peak-Forecast)：預測目標相同（明日**瞬時尖峰負載 MW**），資料改用台電 #19995 開放資料（2025/01/01–2026/11/29，698 天，已逐日核對與 repo 的月報抄錄同口徑）。

- `台灣用電尖峰_機器學習期末專題.ipynb`：主要成果，已執行並保留輸出（49 個程式格、50 個說明格，無錯誤）。
- `台灣用電尖峰_機器學習期末專題_報告.html`／`.pdf`：報告版，隱藏程式碼（PDF 63 頁）。
- `figs/`：24 張圖（Noto Sans CJK TC），其中圖 18–21、24 為核電情境分析（圖 24：容量因數與 45 天大修敏感度），圖 22–23 為氣溫對照實驗（圖 22：氣溫與尖峰負載關係、CDD 門檻選擇；圖 23：三模型 × 三組特徵比較、Bootstrap 信賴區間、極端誤差日）。
- `cells.py`（程式碼）＋ `md_text.py`（說明文字）→ `build_nb.py` 組成 notebook；`make_report.sh` 輸出 HTML／PDF。
- `scripts/build_data.py`：把 `raw/` 的台電 CSV（萬瓩）與人事行政總處辦公日曆整理成 `data/daily_power.csv`（MW），並把 `raw/openmeteo_*.json` 整理成 `data/daily_weather.csv`（三都日最高／平均／最低溫與等權平均）。`scripts/fetch_weather.py`：從 Open-Meteo Historical Weather API 下載原始氣溫 JSON（只需執行一次；之後離線可重跑）。`scripts/dump_outputs.py`：列出 notebook 的文字輸出（檢查用）。
- `raw/`：`taipower_19995_001.csv`（台電 #19995 現行檔）、`taipower_19995_001_wayback20240703.csv`（Internet Archive 舊檔 2023/01–2024/05，僅參考、未建模）、`dgpa_114_1141020.csv`、`dgpa_115.csv`（辦公日曆）、`openmeteo_taipei／taichung／kaohsiung.json`（Open-Meteo 日氣溫原始檔）與 `openmeteo_download_log.json`（下載網址、網格座標與時間）。
- `data/`：`daily_power.csv`（整理後每日資料）、`features.csv`、`test_predictions_2026.csv`、`regression_results.csv`、`kmeans_clusters.csv`、`nuclear_scenarios.csv`、`nuclear_alert_results.csv`、`daily_weather.csv`、`weather_test_predictions_2026.csv`、`weather_experiment_results.csv`、`weather_significance_tests.csv`、`nuclear_capacity_factor.csv`、`nuclear_outage_scan.csv`、`nuclear_outage_cases.csv`。
- 依賴套件列於 `requirements.txt`。原 repo 的 3 個比對檔 `data/official_2025_aug_nov.csv`、`data/official_check.csv`、`results/validation.json` 位於本 repo 根目錄；notebook 在 `final_project/` 內執行時，會讀取 `../data/` 與 `../results/`。

資料來源：台灣電力公司〈過去電力供需資訊〉<https://data.gov.tw/dataset/19995>；行政院人事行政總處〈政府行政機關辦公日曆表〉<https://data.gov.tw/dataset/14718>（皆為政府資料開放授權條款第 1 版）。核電機組裝置容量依台電〈核電廠簡介〉。氣溫：Open-Meteo Historical Weather API <https://archive-api.open-meteo.com/v1/archive>（以 ERA5 等再分析資料為基礎的網格值，CC BY 4.0）。<br>

重新產生（需 Python 3.12 以上）：
```bash
python3 -m venv venv && ./venv/bin/pip install -r requirements.txt
# ./venv/bin/python scripts/fetch_weather.py   # 選用：重新下載 Open-Meteo 氣溫（raw/ 已附原始檔）
./venv/bin/python scripts/build_data.py
./venv/bin/python build_nb.py
./venv/bin/jupyter nbconvert --to notebook --execute --inplace 台灣用電尖峰_機器學習期末專題.ipynb
./make_report.sh
```

重新產生 PDF 需要系統已安裝 `Noto Sans CJK TC` 字型（圖表與報告中文字型）與 Google Chrome／Chromium（headless 列印 PDF）。
