# 第三方資料：24TW 電力無雙

資料來源：**24tw.de × 低碳力**（[每日彙整](https://www.24tw.de/daily/)；[使用條款](https://www.24tw.de/about/)）。

原研究使用 2024-07-01 至 2026-11-30 的每日整點取樣最大負載作為代理值。883 個日曆日中有 876 筆觀測，缺少的 7 日不補值；最終保留 197 日時間外測試。代理值不是台電的瞬時尖峰實績。

公開倉庫只提供本研究自行計算的彙總指標與比較圖。依資料方條款，未經同意不大量複製、擷取或鏡像轉載；本倉庫不附完整逐日彙整、可回推原始值的逐日輸出，也沒有批量下載腳本。

若已循資料方條款取得可使用的逐日資料，請整理成 UTF-8 CSV：`date,peak_mw,reserve_pct,source`。日期為台灣日曆日、負載為 MW、備轉率為百分數（例如 12.5% 填 12.5）。保留缺日，不要用瞬時尖峰補整點代理值。將資料存於 Git 工作區外，再執行：

```bash
python run_study.py --input /path/to/observed_daily.csv --output own_base
python validate.py --proxy /path/to/observed_daily.csv --base own_base/predictions.csv --out own_validation
```

請勿提交自行取得的輸入檔或可回推原始值的輸出。未取得資料也能使用倉庫內的台電實績完成官方回測（`python validate.py --out reproduced_official`）。
