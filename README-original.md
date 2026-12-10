# 主題一：台灣隔日尖峰負載預測與核電回歸情境分析
## 繳交用程式碼與彙總結果
這版不附 24TW 逐日彙整資料及可還原其逐日數值的輸出。原始實驗所用來源為 https://24tw.de/daily/ ，報告數字不變。24TW 的使用規則允許非商業教學研究在標示來源時引用，但另有限制大量複製或重新散布：https://www.24tw.de/about/ 。
- run_study.py：按時間切分、訓練線性迴歸與 KNN、比較上週同日基準，以及核電出力假設試算。
- normalize_taipower.py：將台電官方日資料轉為研究格式。
- data/official_check.csv：台電 2025 年 10、11 月簡明月報 12 日同口徑的情境樣本，每個日期附報表網址。
- results/：本次報告的彙總評估，不含 24TW 逐日輸入及逐日預測。
## 用台電原始開放資料重跑
在 https://data.gov.tw/dataset/19995 下載官方 CSV 後，執行：
```sh
python -m pip install -r requirements.txt
python normalize_taipower.py taipower.csv official_daily.csv
python run_study.py --input official_daily.csv --output official_results
```
留意 #19995 為滾動資料；若檔案不足以支撐程式的預設時間切分，程式會停止，不會製造測試結果。使用官方瞬時尖峰時，資料口徑、涵蓋日期及成績均可能不同，不能把此版本重跑結果與原本整點最大負載結果視為同一實驗。
## 原報告的指標
整點最大負載代理，197 天留出測試；線性迴歸 MAE 1012.1 MW，MAPE 2.89%，誤差在 ±5% 內 173 天（87.8%）。以上不是瞬時尖峰或核電重啟成效。
