# 預測明天的最大用電負載

預測目標是台灣下一日的**瞬時尖峰負載（MW）**，也就是全日用電功率的最大值，不是當日總用電量。

## 執行

在本資料夾用 Python 3.11 以上執行：

```bash
python -m pip install -r requirements.txt
python forecast.py data/official_2025_aug_nov.csv --as-of 2025-11-29
python validate.py --out reproduced_official
```

第一個 Python 腳本以台電歷史資料示範預測 **2025-11-30**，不會讀取該日實際值；第二個程式重算 61 日歷史回測。輸出含預測日期、MW、前一日與上週同日基準。

要預測實際的「明天」，將最新的台電**已確認實績**整理成 `date,peak_mw`（或 `date,official_peak_kw`），再執行 `python forecast.py 最新實績.csv`。日期為台灣時間，必須有截至今天的連續 35 日資料。當日實績未公布、只有預估值或有缺日時，不應冒充當日實績；程式遇缺日會停止，不會把舊資料冒充當日，也不會自動抓取或辨認實績。原始官方 CSV 可先用 `python normalize_taipower.py 原始.csv 最新實績.csv` 轉換，再自行確認來源和公布狀態。

## 方法與結果

- 預測程式使用前一日、七日前的尖峰負載與星期幾；每次只使用目標日前最近 28 筆訓練目標。歷史資料分開比較前一日、上週同日、線性迴歸與 KNN（縮放器只在訓練資料擬合）。
- 台電 2025 年 10–11 月 **61 日回測**：28 日滾動線性 MAE 約 **1,335 MW**，前一日基準 **1,602 MW**，上週同日基準 **1,640 MW**。這是歷史回放，不是即時上線成效。
- 先前 **197 日整點最大值代理資料**（來源：[24TW 電力無雙](https://www.24tw.de/daily/)）上，另一個線性模型 MAE **1,012 MW**、MAPE **2.89%**。口徑與模型不同，不能當成上述程式對官方瞬時尖峰的成績。代理資料及可還原逐日值的預測不隨本分支發布。

![官方與代理口徑比較圖](results/season.png)

台電月報來源見 [data/sources.md](data/sources.md)，研究重算見 [REPRODUCE.md](REPRODUCE.md)；第三方來源、授權及重算方式見 [data/third_party.md](data/third_party.md)。
