# 主題一：研究加強版重算說明

## 官方瞬時尖峰補測（不依賴第三方逐日資料）
1. 建議 Python 3.11+；安裝 `python -m pip install -r requirements.txt`。
2. 執行 `python validate.py --out reproduced_official`。
3. 開啟 validation.json（方法、分月、MAE、MAPE、平均偏差與 ±5% 達標筆數）及 official_test_predictions.csv（逐日）。
4. data/official_2025_aug_nov.csv 是台電 2025/08–11 每日表 3-2 逐日抄錄的瞬時尖峰（kW）；程式轉 MW。來源及頁碼見 data/sources.md。
5. 此套件的固定模型只用 8–9 月擬合；滾動模型使用 28 日固定窗，每日僅用已發生的記錄。此重算套件只涵蓋這四個月。

## 原回測與延伸（整點代理值）
- results/validation.json 是既有資料實跑的彙總，含同日重做、完整基準、去除日曆的敏感度測試。這份 ZIP 不轉載 24TW 的逐日原始資料或能還原逐日值的預測表。
- 若自行合規取得原研究 24TW 整點日峰值，依前一版說明整理為 CSV。先跑 `python run_study.py --input 自備資料.csv --output own_base`；再執行 `python validate.py --proxy 自備資料.csv --base own_base/predictions.csv --out own_validation`。同日對照要求資料覆蓋 2025/08–11。若改用官方開放 CSV，須用相同資料口徑重新定義研究，勿期待重現代理值成績。
- results/season.png 和 results/ablation.png 是加強版報告的兩張模型比較圖。原始資料趨勢、逐日觀測與預測、備轉情境三圖見 Word/PPT。
- 0／450／900 MW 備轉情境另用台電 2025/10、11 月開頭共 12 個歷史日；與 122 日瞬時尖峰測試是兩個不同實驗。
