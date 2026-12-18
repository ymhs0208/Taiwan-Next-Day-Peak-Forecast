# %% [code] setup
import json, warnings
import numpy as np, pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score, accuracy_score, f1_score,
                             confusion_matrix, classification_report, silhouette_score, adjusted_mutual_info_score)
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.pipeline import make_pipeline
warnings.filterwarnings("ignore")
plt.rcParams["font.family"] = ["Noto Sans CJK TC"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 30)
DATA = "data"; RAW = "raw"; FIG = "figs"; RS = 42
from pathlib import Path
from IPython.display import HTML
def repo_file(rel):
    """原 repo 的比對檔案：GitHub 版位於 repo 根目錄（final_project 的上一層 ../data、../results）；
    若單獨執行且 repo 根目錄沒有該檔，改讀本機參考副本 raw/repo/。"""
    gh = Path("..") / rel
    return gh if gh.exists() else Path(RAW) / "repo" / rel
def show_dash(df):
    """僅用於顯示表格：缺值／不適用的格子顯示為「—」，其他格子維持 pandas 原本的顯示格式；不影響 df 本身的數值與後續計算。"""
    return HTML(df.to_html(na_rep="—"))
TRAIN_END, TEST_START = "2025-12-31", "2026-01-01"
DOW = ["一", "二", "三", "四", "五", "六", "日"]
def savefig(name):
    plt.tight_layout(); plt.savefig(f"{FIG}/{name}.png", dpi=150, bbox_inches="tight"); plt.show()

# %% [code] load
src = pd.read_csv(f"{RAW}/taipower_19995_001.csv", encoding="utf-8-sig", dtype=str)
print("台電 #19995 原始檔：", src.shape, "｜日期：", src["日期"].iloc[0], "～", src["日期"].iloc[-1])
print("前 7 欄：", list(src.columns[:7]))
print(f"其餘 {src.shape[1]-7} 欄為各機組／電源在尖峰時段的出力（萬瓩），例如：", list(src.columns[7:10]), "…", list(src.columns[-2:]))
src.iloc[:5, :7]

# %% [code] units
d = pd.read_csv(f"{DATA}/daily_power.csv", parse_dates=["date"]).set_index("date")
d["dgpa_note"] = d.dgpa_note.fillna("")
chk_sum = (d.supply_mw - d.peak_mw - d.reserve_mw).abs().max()
chk_pct = (100 * d.reserve_mw / d.peak_mw - d.reserve_pct).abs().max()
print(f"單位換算：1 萬瓩 = 10 MW、1 百萬度 = 1 GWh")
print(f"恆等式檢查｜淨尖峰供電能力 − 尖峰負載 − 備轉容量 的最大誤差 = {chk_sum:.1f} MW（原始檔精度 0.1 萬瓩 = 1 MW）")
print(f"恆等式檢查｜備轉容量率 = 備轉容量 ÷ 尖峰負載 × 100 的最大誤差 = {chk_pct:.3f} 個百分點")
COLS = {"supply_mw": "淨尖峰供電能力(MW)", "peak_mw": "尖峰負載(MW)", "reserve_mw": "備轉容量(MW)", "reserve_pct": "備轉容量率(%)",
        "industrial_gwh": "工業用電(GWh)", "residential_gwh": "民生用電(GWh)", "solar_mw": "太陽能尖峰出力(MW)",
        "wind_mw": "風力尖峰出力(MW)", "nuclear_mw": "核能尖峰出力(MW)"}
# ── 衍生欄位（第 3 節會逐項說明與檢查）──
d["energy_gwh"] = d.industrial_gwh + d.residential_gwh
d["load_factor"] = d.energy_gwh * 1000 / (d.peak_mw * 24) * 100       # 日平均負載 ÷ 尖峰負載（%）
d["offday"] = ((d.dgpa_off == 1) | (d.labor_day_2025 == 1)).astype(int)
d["holiday_wkday"] = ((d.offday == 1) & (d.index.day_of_week < 5)).astype(int)   # 平日放假
run = (d.offday != d.offday.shift()).cumsum()
d["off_run_len"] = d.groupby(run).offday.transform("size") * d.offday
d["long_holiday"] = (d.off_run_len >= 3).astype(int) * (d.holiday_wkday.groupby(run).transform("max"))  # 含平日放假的 3 天以上連假
d["pre_off"] = ((d.offday == 0) & (d.offday.shift(-1) == 1)).astype(int)   # 放假前一個上班日
d["post_off"] = ((d.offday == 0) & (d.offday.shift(1) == 1)).astype(int)   # 收假後第一個上班日
d["day_type"] = np.select([d.long_holiday == 1, d.holiday_wkday == 1, d.offday == 1], ["連假", "單日國定假日", "一般週末"], "上班日")
s = d.peak_mw
F = pd.DataFrame(index=d.index)
F["y"] = s
F["lag1"] = s.shift(1); F["lag7"] = s.shift(7); F["lag14"] = s.shift(14)
F["mean7"] = s.shift(1).rolling(7).mean()
# 最近一個「同日型」（上班日／放假日）的尖峰負載：只用目標日之前的資料
last_work = s.where(d.offday == 0).shift(1).ffill(); last_off = s.where(d.offday == 1).shift(1).ffill()
F["last_same_type"] = np.where(d.offday == 1, last_off, last_work)
F["lag1_reserve_pct"] = d.reserve_pct.shift(1)
F["offday"] = d.offday; F["holiday_wkday"] = d.holiday_wkday; F["long_holiday"] = d.long_holiday
F["pre_off"] = d.pre_off; F["post_off"] = d.post_off; F["lag1_offday"] = d.offday.shift(1)
for i in range(1, 7): F[f"dow_{i}"] = (d.index.day_of_week == i).astype(int)
ph = 2 * np.pi * (d.index.day_of_year - 1) / 365.25
F["year_sin"] = np.sin(ph); F["year_cos"] = np.cos(ph)
F = F.dropna()
FEATS = [c for c in F.columns if c != "y"]
CONT = ["lag1", "lag7", "lag14", "mean7", "last_same_type", "lag1_reserve_pct", "year_sin", "year_cos"]
NAME = {"y": "明日尖峰", "lag1": "前一日尖峰", "lag7": "上週同日尖峰", "lag14": "兩週前同日", "mean7": "前 7 日平均", "last_same_type": "最近同日型尖峰",
        "lag1_reserve_pct": "前一日備轉率", "offday": "放假日", "holiday_wkday": "平日放假", "long_holiday": "連假", "pre_off": "放假前一日",
        "post_off": "收假首日", "lag1_offday": "前一日放假", "year_sin": "年週期sin", "year_cos": "年週期cos",
        **{f"dow_{i}": f"週{DOW[i]}" for i in range(1, 7)}}
d[list(COLS)].rename(columns=COLS).describe().T.round(1)

# %% [code] overview
fig, ax = plt.subplots(figsize=(14, 4.2))
ax.plot(d.index, d.peak_mw / 1000, lw=0.9, color="#33658A", label="尖峰負載")
ax.plot(d.index, d.supply_mw / 1000, lw=0.7, color="#86BBD8", alpha=0.9, label="淨尖峰供電能力")
off = d[d.dgpa_off == 1]
ax.scatter(off.index, off.peak_mw / 1000, s=6, color="#F26419", zorder=3, label="放假日（週末＋國定假日）")
ax.axvspan(d.index.min(), pd.Timestamp(TRAIN_END), color="#F6AE2D", alpha=0.10, label="訓練期 2025")
ax.axvspan(pd.Timestamp(TEST_START), d.index.max(), color="#2F9C95", alpha=0.10, label="測試期 2026/01–11")
ax.axvline(pd.Timestamp("2025-05-17"), color="#8F4556", ls="--", lw=1); ax.text(pd.Timestamp("2025-05-20"), 51.5, "核三 2 號機停機", color="#8F4556", fontsize=9)
ax.set_ylabel("GW（千 MW）"); ax.legend(ncol=5, fontsize=8.5, loc="upper left"); ax.set_ylim(20, 56)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax.set_title("圖 1　台灣每日瞬時尖峰負載與淨尖峰供電能力（2025/01/01–2026/11/29）"); savefig("01_overview")

# %% [code] season_box
t = d.assign(月=d.index.month, 星期=[DOW[i] for i in d.index.day_of_week], GW=d.peak_mw / 1000)
fig, axes = plt.subplots(1, 2, figsize=(14, 4), gridspec_kw={"width_ratios": [1.6, 1]})
sns.boxplot(data=t, x="月", y="GW", ax=axes[0], color="#86BBD8"); axes[0].set_title("各月份尖峰負載（GW）")
sns.boxplot(data=t, x="星期", y="GW", order=DOW, ax=axes[1], color="#F6AE2D"); axes[1].set_title("星期幾尖峰負載（GW）")
plt.suptitle("圖 2　尖峰負載的季節與星期型態"); savefig("02_season_box")
print("各月份尖峰負載平均（MW）："); print(d.peak_mw.groupby(d.index.month).mean().round(0).to_dict())

# %% [code] corr
Ftr = F.loc[:TRAIN_END]
cc = ["y", "lag1", "lag7", "lag14", "mean7", "last_same_type", "lag1_reserve_pct", "offday", "holiday_wkday", "pre_off", "post_off", "year_cos", "year_sin"]
C = Ftr[cc].corr().rename(index=NAME, columns=NAME)
fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), gridspec_kw={"width_ratios": [1.45, 1]})
sns.heatmap(C, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=axes[0], annot_kws={"size": 7.5}, cbar_kws={"shrink": .8})
axes[0].set_title("(a) 預測特徵與明日尖峰（訓練期 2025）")
CB_ = ["supply_mw", "peak_mw", "reserve_mw", "reserve_pct", "energy_gwh", "load_factor", "solar_mw", "wind_mw", "nuclear_mw"]
COLS2 = {**COLS, "energy_gwh": "日用電量(GWh)", "load_factor": "負載率(%)"}
dd = d.dropna(subset=["energy_gwh"])[CB_].rename(columns=COLS2)
sns.heatmap(dd.corr(), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=axes[1], annot_kws={"size": 7.5}, cbar=False)
axes[1].set_title("(b) 同日供需指標之間")
plt.suptitle("圖 3　Pearson 相關係數熱圖"); savefig("03_corr_heatmap")
Ftr[cc].corr()["y"].drop("y").rename(index=NAME).sort_values(key=abs, ascending=False).round(3).to_frame("與明日尖峰的 r")

# %% [code] scaling
X_demo = Ftr[["lag1", "mean7", "lag1_reserve_pct", "year_cos", "offday"]].rename(columns=NAME)
std = pd.DataFrame(StandardScaler().fit_transform(X_demo), columns=X_demo.columns)
mm = pd.DataFrame(MinMaxScaler().fit_transform(X_demo), columns=X_demo.columns)
print("縮放前的範圍與標準差："); display(X_demo.agg(["min", "max", "mean", "std"]).T.round(2))
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
for ax, dat, tl in [(axes[0], X_demo, "縮放前（原始單位，symlog 座標）"), (axes[1], std, "StandardScaler（平均 0、標準差 1）"), (axes[2], mm, "MinMaxScaler（0–1）")]:
    sns.boxplot(data=dat, ax=ax, palette="Set2"); ax.set_title(tl); ax.tick_params(axis="x", rotation=25)
axes[0].set_yscale("symlog")
plt.suptitle("圖 4　特徵縮放前後的分布比較（訓練期 2025）"); savefig("04_scaling_box")
# 縮放對距離的影響：兩天只差在「明天是否放假」
a = Ftr.iloc[[0]][FEATS].copy(); b = a.copy(); b["offday"] = 1 - a.offday.values; c2 = a.copy(); c2["lag1"] += 1000
sc = StandardScaler().fit(Ftr[FEATS])
dist = lambda u, v, f=lambda x: x: float(np.linalg.norm(f(u) - f(v)))
print("距離示範（KNN／k-means 都用歐氏距離）：")
print(f"  只差『放假/上班』：未縮放距離 = {dist(a.values, b.values):.2f}；標準化後 = {dist(a, b, sc.transform):.2f}")
print(f"  只差『前一日尖峰 +1,000 MW』：未縮放距離 = {dist(a.values, c2.values):.0f}；標準化後 = {dist(a, c2, sc.transform):.2f}")

# %% [code] quality
print("日期數：", len(d), "｜應有日曆日：", len(pd.date_range(d.index.min(), d.index.max())), "｜重複日期：", d.index.duplicated().sum())
print("各欄缺值數：", d[list(COLS)].isna().sum().to_dict())
miss = d[d.industrial_gwh.isna()].index
print(f"工業／民生用電缺值期間：{miss.min().date()}～{miss.max().date()}（{len(miss)} 天，台電尚未公布當月用電量）")
sh = d.residential_gwh / (d.industrial_gwh + d.residential_gwh) * 100
shm = sh.groupby(d.index.to_period("M")).agg(["min", "max"])
print(f"民生用電占比在同一個月內的最大變動：{(shm['max']-shm['min']).max():.4f} 個百分點（各月占比 {shm['min'].min():.1f}%–{shm['max'].max():.1f}%）")
print("→ 每日的工業／民生用電是『當日總用電量 × 當月固定比例』拆出來的，不是逐日實測的分類用電；以下改用兩者合計的『日用電量』與『負載率』。")
print("尖峰負載是否都在 10,000–70,000 MW 的合理範圍（repo 的檢查規則）：", d.peak_mw.between(10000, 70000).all())
cal = d[["dgpa_off", "dgpa_note", "labor_day_2025"]].copy()
cal["dow"] = d.index.day_of_week
print("週末卻要上班（補行上班）：", cal[(cal.dow >= 5) & (cal.dgpa_off == 0)].dgpa_note.to_dict())
light = pd.cut(d.reserve_pct, [-np.inf, 6, 10, np.inf], right=False, labels=["橘燈 <6%", "黃燈 6–10%", "綠燈 ≥10%"])
print("供電燈號（依備轉容量率；台電定義）：", light.value_counts().reindex(["綠燈 ≥10%", "黃燈 6–10%", "橘燈 <6%"]).to_dict(),
      f"｜備轉容量最低 {d.reserve_mw.min():,.0f} MW（> 紅燈門檻 900 MW）")
print("黃燈日：", ", ".join(f"{t:%Y/%m/%d}({DOW[t.day_of_week]}) {v:.2f}%" for t, v in d.reserve_pct[d.reserve_pct < 10].items()))
print("平日放假（國定假日／補假）：", ((cal.dow < 5) & (cal.dgpa_off == 1)).sum(), "天；另將 2025/05/01 勞動節標為放假（勞基法規定勞工放假，但不在行政機關日曆）")

# %% [code] calendar
lh = d[d.long_holiday == 1]
blocks = lh.groupby((lh.index.to_series().diff().dt.days != 1).cumsum()).apply(lambda g: f"{g.index.min():%Y/%m/%d}–{g.index.max():%m/%d}（{len(g)}天）")
print("日型分布：", d.day_type.value_counts().to_dict())
print("連假（3 天以上、含平日放假）：", "、".join(blocks))

# %% [code] anomaly
# 異常值：與「前後 7 天內、同為上班日或同為放假日」的中位數比較（僅用於資料檢查，不作為模型特徵）
ref = pd.Series(index=d.index, dtype=float)
for tt in d.index:
    w = d.loc[tt - pd.Timedelta(days=7): tt + pd.Timedelta(days=7)]
    w = w[(w.offday == d.at[tt, "offday"]) & (w.index != tt)]
    ref[tt] = w.peak_mw.median()
d["dev_pct"] = (d.peak_mw / ref - 1) * 100
z = (d.dev_pct - d.dev_pct.median()) / (1.4826 * (d.dev_pct - d.dev_pct.median()).abs().median())
d["anomaly"] = (z.abs() > 3.5).astype(int)
A = d[d.anomaly == 1][["peak_mw", "dev_pct", "day_type", "dgpa_note"]].rename(columns={"peak_mw": "尖峰負載MW", "dev_pct": "偏離同日型中位數%"})
print(f"穩健 z 分數 |z| > 3.5 的日子：{len(A)} 天（佔 {len(A)/len(d)*100:.1f}%）")
fig, ax = plt.subplots(figsize=(14, 3.6))
ax.plot(d.index, d.dev_pct, lw=0.7, color="#555"); ax.scatter(A.index, A["偏離同日型中位數%"], color="red", s=18, zorder=3, label="異常日（|穩健 z|>3.5）")
for tt, r in A.iterrows():
    if abs(r["偏離同日型中位數%"]) > 12: ax.annotate(f"{tt:%m/%d}", (tt, r["偏離同日型中位數%"]), fontsize=7.5, xytext=(2, -10 if r["偏離同日型中位數%"] < 0 else 4), textcoords="offset points")
ax.axhline(0, color="k", lw=0.5); ax.set_ylabel("偏離 %"); ax.legend(fontsize=9)
ax.set_title("圖 5　每日尖峰負載相對前後 7 天同日型中位數的偏離（異常值檢查）"); savefig("05_anomaly")
A.round(1)

# %% [code] repo_check
o = pd.read_csv(repo_file("data/official_2025_aug_nov.csv"), parse_dates=["date"]).set_index("date")
o["repo_peak_mw"] = o.official_peak_kw / 1000
cmp = o.join(d.peak_mw)
cmp["差異_MW"] = cmp.peak_mw - cmp.repo_peak_mw
print(f"repo 月報抄錄（kW）{len(o)} 天：{o.index.min().date()}～{o.index.max().date()}，全部對到 #19995：{cmp.peak_mw.notna().all()}")
print(f"差異（#19995 − repo）：平均 {cmp.差異_MW.mean():+.3f} MW｜絕對值最大 {cmp.差異_MW.abs().max():.1f} MW｜"
      f"相對誤差最大 {(cmp.差異_MW.abs()/cmp.repo_peak_mw).max()*100:.4f}%")
print("差異的分布（MW）：", cmp.差異_MW.round(1).value_counts().sort_index().to_dict())
print("※ #19995 以 0.1 萬瓩（1 MW）為最小單位，repo 月報抄錄到 0.1 kW；差異全部 ≤ 0.5 MW，就是四捨五入造成的。")
oc = pd.read_csv(repo_file("data/official_check.csv"), parse_dates=["date"]).set_index("date")
oc2 = oc.join(d[["supply_mw", "peak_mw", "reserve_mw", "reserve_pct"]])
print(f"\nrepo official_check.csv（{len(oc)} 天，含供電能力與備轉）比對：")
print({"供電能力最大差 MW": round((oc2.official_supply_mw - oc2.supply_mw).abs().max(), 3),
       "備轉容量最大差 MW": round((oc2.official_reserve_mw - oc2.reserve_mw).abs().max(), 3),
       "備轉容量率最大差 百分點": round((oc2.official_reserve_pct - oc2.reserve_pct).abs().max(), 3)})
cmp[["repo_peak_mw", "peak_mw", "差異_MW"]].head(6)

# %% [code] features
print(f"特徵表：{F.shape[0]} 天 × {len(FEATS)} 個特徵（{F.index.min().date()} 起；前 14 天因 lag14 沒有完整歷史而捨去）")
pd.DataFrame({"特徵": FEATS, "中文": [NAME[c] for c in FEATS],
              "類型": ["連續" if c in CONT else "0/1" for c in FEATS]}).T

# %% [code] split
pal = {"上班日": "#2F6690", "一般週末": "#F6AE2D", "單日國定假日": "#8F4556", "連假": "#D7263D"}
colr = lambda i: "#999999" if "基準" in i else ("#E2913F" if "KNN" in i else ("#8F4556" if "repo" in i else "#2F6690"))
tr, te = F.loc[:TRAIN_END], F.loc[TEST_START:]
print(f"訓練集：{tr.index.min().date()}～{tr.index.max().date()}，{len(tr)} 天")
print(f"測試集：{te.index.min().date()}～{te.index.max().date()}，{len(te)} 天（2026 年 1–11 月，完全在訓練期之後）")
print("測試期日型：", d.loc[te.index, "day_type"].value_counts().to_dict())
def metrics(y, p, name):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"模型": name, "MAE": mean_absolute_error(y, p), "RMSE": mean_squared_error(y, p) ** 0.5,
            "R²": r2_score(y, p), "MAPE(%)": np.mean(np.abs(p - y) / y) * 100, "偏差": np.mean(p - y),
            "±5%內天數比例(%)": np.mean(np.abs(p - y) / y <= .05) * 100}
results, P = [], pd.DataFrame({"實際": te.y})
tscv = TimeSeriesSplit(n_splits=5, test_size=30)
for i, (a_, b_) in enumerate(tscv.split(tr)):
    print(f"  CV 第 {i+1} 折：訓練 {tr.index[a_[0]]:%m/%d}–{tr.index[a_[-1]]:%m/%d}（{len(a_)} 天）→ 驗證 {tr.index[b_[0]]:%m/%d}–{tr.index[b_[-1]]:%m/%d}")

# %% [code] baselines
for k, col in [("基準：前一日", "lag1"), ("基準：上週同日", "lag7")]:
    P[k] = te[col]; results.append(metrics(te.y, P[k], k))
pd.DataFrame(results).set_index("模型").round(2)

# %% [code] lr
lr = LinearRegression().fit(tr[FEATS], tr.y)
P["線性迴歸"] = lr.predict(te[FEATS]); results.append(metrics(te.y, P["線性迴歸"], "線性迴歸"))
alphas = [0.01, 0.1, 1, 3, 10, 30, 100]
gr = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": alphas}, cv=tscv, scoring="neg_mean_absolute_error").fit(tr[FEATS], tr.y)
ridge = gr.best_estimator_
P["Ridge 迴歸"] = ridge.predict(te[FEATS]); results.append(metrics(te.y, P["Ridge 迴歸"], "Ridge 迴歸"))
print("Ridge：TimeSeriesSplit 選出 alpha =", gr.best_params_["ridge__alpha"])
coef = pd.Series(ridge[-1].coef_, index=[NAME[c] for c in FEATS]).sort_values(key=abs, ascending=False)
print("Ridge 標準化係數（特徵增加 1 個標準差，明日尖峰變化幾 MW）：")
coef.round(0).to_frame("係數 MW").T

# %% [code] knn_reg
KS = [1, 3, 5, 7, 10, 15, 20, 30, 50]
GRID = {"kneighborsregressor__n_neighbors": KS, "kneighborsregressor__weights": ["uniform", "distance"]}
def knn_cv(cols, scaled, X=tr, y=None, cv=tscv):
    pipe = make_pipeline(StandardScaler(), KNeighborsRegressor()) if scaled else make_pipeline(KNeighborsRegressor())
    return GridSearchCV(pipe, GRID, cv=cv, scoring="neg_mean_absolute_error").fit(X[cols], X.y if y is None else y)
# (1) 先用 CV 從幾組候選特徵中挑出 KNN 用的特徵（KNN 對不相關的維度很敏感）
CAND = {"全部 20 個特徵": FEATS,
        "精簡 4 個：前一日、最近同日型、放假日、前一日放假": ["lag1", "last_same_type", "offday", "lag1_offday"],
        "5 個：前一日、最近同日型、放假日、前一日放假、年週期cos": ["lag1", "last_same_type", "offday", "lag1_offday", "year_cos"],
        "6 個：前一日、最近同日型、前7日平均、放假日、年週期sin/cos": ["lag1", "last_same_type", "mean7", "offday", "year_cos", "year_sin"],
        "5 個：最近同日型、前7日平均、放假日、年週期sin/cos": ["last_same_type", "mean7", "offday", "year_cos", "year_sin"]}
sel = []
for nm, cols in CAND.items():
    g = knn_cv(cols, True); sel.append({"特徵組合": nm, "特徵數": len(cols), "最佳 K": g.best_params_["kneighborsregressor__n_neighbors"], "CV_MAE（標準化）": -g.best_score_})
SEL = pd.DataFrame(sel).set_index("特徵組合").sort_values("CV_MAE（標準化）")
KNN_FEATS = CAND[SEL.index[0]]
print("KNN 特徵用 CV 選出：", SEL.index[0], "→", [NAME[c] for c in KNN_FEATS]); display(SEL.round(1))
# (2) 同一組特徵：標準化 vs 未縮放；另外列出『全部 20 特徵』的對照
cv_rows = []
for cols, tag in [(KNN_FEATS, "精簡"), (FEATS, "全部20特徵")]:
    for scaled in [True, False]:
        g = knn_cv(cols, scaled)
        name = f"KNN 迴歸（{tag}、{'標準化' if scaled else '未縮放'}）"
        P[name] = g.best_estimator_.predict(te[cols]); results.append(metrics(te.y, P[name], name))
        bp = g.best_params_; print(f"{name}：K = {bp['kneighborsregressor__n_neighbors']}、weights = {bp['kneighborsregressor__weights']}，CV MAE = {-g.best_score_:.0f} MW")
        if tag == "精簡":
            for _, r in pd.DataFrame(g.cv_results_).iterrows():
                cv_rows.append({"縮放": "標準化" if scaled else "未縮放", "K": r.param_kneighborsregressor__n_neighbors, "權重": r.param_kneighborsregressor__weights, "CV_MAE": -r.mean_test_score})
            if scaled: K_REG, knn_reg = bp["kneighborsregressor__n_neighbors"], g.best_estimator_
KNN_BEST = "KNN 迴歸（精簡、標準化）"
CVK = pd.DataFrame(cv_rows)
fig, ax = plt.subplots(figsize=(8, 3.8))
for (sc_, w), g_ in CVK.groupby(["縮放", "權重"]):
    ax.plot(g_.K, g_.CV_MAE, marker="o", ls="-" if sc_ == "標準化" else "--", label=f"{sc_}／{w}")
ax.axvline(K_REG, color="red", ls=":", label=f"選出 K={K_REG}"); ax.set_xscale("log"); ax.set_xticks(KS); ax.set_xticklabels(KS)
ax.set_xlabel("K（鄰居數）"); ax.set_ylabel("時間序列 CV 的 MAE（MW）"); ax.legend(fontsize=8)
ax.set_title("圖 6　KNN 迴歸（精簡 4 特徵）：用 TimeSeriesSplit（5 折）選 K"); savefig("06_knn_reg_k")

# %% [code] walk_forward
# 實務作法：每天都用「到昨天為止」的全部資料重新訓練（擴展視窗），以及 repo 的 28 日滾動線性迴歸
REPO_COLS = ["lag1", "lag7"] + [f"dow_{i}" for i in range(1, 7)]
wf_r, wf_k, roll28 = [], [], []
a_r = gr.best_params_["ridge__alpha"]
for tt in te.index:
    hist = F.loc[F.index < tt]
    wf_r.append(make_pipeline(StandardScaler(), Ridge(alpha=a_r)).fit(hist[FEATS], hist.y).predict(F.loc[[tt], FEATS])[0])
    wf_k.append(make_pipeline(StandardScaler(), KNeighborsRegressor(K_REG, weights=knn_reg[-1].weights)).fit(hist[KNN_FEATS], hist.y).predict(F.loc[[tt], KNN_FEATS])[0])
    z28 = hist.tail(28); roll28.append(LinearRegression().fit(z28[REPO_COLS], z28.y).predict(F.loc[[tt], REPO_COLS])[0])
for k, v in [("Ridge（逐日擴展重訓）", wf_r), ("KNN 標準化（逐日擴展重訓）", wf_k), ("repo 方法：28 日滾動線性", roll28)]:
    P[k] = v; results.append(metrics(te.y, P[k], k))
R = pd.DataFrame(results).set_index("模型").sort_values("MAE")
R.round(2)

# %% [code] repo_backtest
# 1) 逐字重現 repo validate.py：資料 = repo 月報抄錄 2025/08–11（kW→MW），訓練 8–9 月、測試 10–11 月 61 天
def comp(series):
    a1 = pd.DataFrame({"y": series, "lag1": series.shift(1), "lag7": series.shift(7)})
    for i in range(6): a1["day" + str(i)] = (series.index.dayofweek == i).astype(int)
    f = a1.dropna(); train_, test_ = f.loc[:"2025-09-30"], f.loc["2025-10-01":]
    cols = list(f.columns[1:]); q = pd.DataFrame({"yesterday": test_.lag1, "weekly": test_.lag7}, index=test_.index)
    q["linear"] = LinearRegression().fit(train_[cols], train_.y).predict(test_[cols])
    q["knn5"] = make_pipeline(StandardScaler(), KNeighborsRegressor(5)).fit(train_[cols], train_.y).predict(test_[cols])
    q["linear_rolling28"] = [float(LinearRegression().fit(z[cols], z.y).predict(test_.loc[[t], cols])[0]) for t in test_.index for z in [f.loc[f.index < t].tail(28)]]
    return q, test_.y, len(train_)
repo_s = (o.official_peak_kw / 1000).asfreq("D")
q_repo, y_repo, ntr = comp(repo_s)
q_195, y_195, _ = comp(d.peak_mw.loc["2025-08-01":"2025-11-30"].asfreq("D"))
val = json.load(open(repo_file("results/validation.json")))["official"]["all"]
lab = {"yesterday": "前一日基準", "weekly": "上週同日基準", "linear": "固定線性（8–9 月擬合）", "knn5": "KNN K=5（8–9 月擬合）", "linear_rolling28": "28 日滾動線性"}
RB = pd.DataFrame({"方法": [lab[c] for c in q_repo],
                   "repo validation.json MAE": [val[c]["mae"] for c in q_repo],
                   "本專題重算（repo CSV）MAE": [mean_absolute_error(y_repo, q_repo[c]) for c in q_repo],
                   "本專題重算（#19995）MAE": [mean_absolute_error(y_195, q_195[c]) for c in q_195],
                   "MAPE(%)": [np.mean(np.abs(q_repo[c] - y_repo) / y_repo) * 100 for c in q_repo]}).set_index("方法")
print(f"repo 設定：訓練 {ntr} 天（2025/08/08–09/30）、測試 {len(y_repo)} 天（2025/10/01–11/30）")
print("與 repo validation.json 的最大差異：", round((RB.iloc[:, 0] - RB.iloc[:, 1]).abs().max(), 6), "MW")
RB.round(1)

# %% [code] repo_vs_ours
# 2) 同一段 61 天，用本專題的特徵與模型（只用 2025/09/30 以前的 #19995 資料訓練）
cut = "2025-09-30"; tr61, te61 = F.loc[:cut], F.loc["2025-10-01":"2025-11-30"]
g61 = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": alphas}, cv=TimeSeriesSplit(5, test_size=30), scoring="neg_mean_absolute_error").fit(tr61[FEATS], tr61.y)
k61 = knn_cv(KNN_FEATS, True, X=tr61)
Q = pd.DataFrame({"實際": te61.y, "前一日基準": te61.lag1, "上週同日基準": te61.lag7, "repo 28 日滾動線性": q_195.linear_rolling28,
                  "本專題 Ridge（2025/01–09 擬合）": g61.predict(te61[FEATS]), "本專題 KNN 標準化（2025/01–09 擬合）": k61.predict(te61[KNN_FEATS])})
R61 = pd.DataFrame([metrics(Q.實際, Q[c], c) for c in Q.columns[1:]]).set_index("模型")
print(f"本專題在 61 天的設定：Ridge alpha={g61.best_params_['ridge__alpha']}；KNN K={k61.best_params_['kneighborsregressor__n_neighbors']}")
fig, axes = plt.subplots(1, 2, figsize=(16, 4.3), gridspec_kw={"width_ratios": [2.2, 1]})
ax = axes[0]; ax.plot(Q.index, Q.實際 / 1000, "k-o", ms=3, lw=1.5, label="實際")
for c, col in [("前一日基準", "#999"), ("repo 28 日滾動線性", "#8F4556"), ("本專題 Ridge（2025/01–09 擬合）", "#2F6690"), ("本專題 KNN 標準化（2025/01–09 擬合）", "#E2913F")]:
    ax.plot(Q.index, Q[c] / 1000, lw=1, color=col, ls="--" if "基準" in c else "-", label=c)
ax.set_ylabel("GW"); ax.set_ylim(26, 44); ax.legend(fontsize=8, ncol=3, loc="upper right"); ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d")); ax.set_title("(a) 2025/10/01–11/30 逐日")
v = R61.MAE.sort_values(); axes[1].barh(v.index, v.values, color=[colr(i) for i in v.index]); axes[1].invert_yaxis()
for i, x in enumerate(v.values): axes[1].text(x, i, f" {x:,.0f}", va="center", fontsize=8)
axes[1].set_title("(b) MAE（MW）")
plt.suptitle("圖 7　與原 repo 61 日回測對照（同一段測試期）"); savefig("07_repo_backtest")
R61.round(2)

# %% [code] clf_target
q1, q2 = tr.y.quantile([1/3, 2/3])
LV = ["低", "中", "高"]
lev = lambda y: pd.Series(np.select([y < q1, y < q2], ["低", "中"], "高"), index=y.index)
ytr_c, yte_c = lev(tr.y), lev(te.y)
print(f"等級門檻（用訓練期 2025 的三分位數決定）：低 < {q1:,.0f} MW ≤ 中 < {q2:,.0f} MW ≤ 高")
pd.DataFrame({"訓練期 2025": ytr_c.value_counts(), "測試期 2026": yte_c.value_counts()}).reindex(LV)

# %% [code] knn_clf
CF = []; clf_best = {}
for scaled in [True, False]:
    pipe = make_pipeline(StandardScaler(), KNeighborsClassifier()) if scaled else make_pipeline(KNeighborsClassifier())
    g = GridSearchCV(pipe, {"kneighborsclassifier__n_neighbors": KS, "kneighborsclassifier__weights": ["uniform", "distance"]},
                     cv=tscv, scoring="f1_macro").fit(tr[KNN_FEATS], ytr_c)
    nm = "標準化" if scaled else "未縮放"; clf_best[nm] = g
    cr = pd.DataFrame(g.cv_results_)
    for _, r in cr.iterrows(): CF.append({"縮放": nm, "K": r.param_kneighborsclassifier__n_neighbors, "權重": r.param_kneighborsclassifier__weights, "CV macro-F1": r.mean_test_score})
CF = pd.DataFrame(CF)
rows = []
naive = lev(te.lag1)
rows.append({"模型": "基準：沿用前一日等級", "K": "-", "Accuracy": accuracy_score(yte_c, naive), "macro-F1": f1_score(yte_c, naive, average="macro")})
naive7 = lev(te.lag7)
rows.append({"模型": "基準：沿用上週同日等級", "K": "-", "Accuracy": accuracy_score(yte_c, naive7), "macro-F1": f1_score(yte_c, naive7, average="macro")})
for nm, g in clf_best.items():
    p = g.predict(te[KNN_FEATS]); clf_best[nm].pred = p
    rows.append({"模型": f"KNN 分類（{nm}）", "K": g.best_params_["kneighborsclassifier__n_neighbors"], "權重": g.best_params_["kneighborsclassifier__weights"],
                 "CV macro-F1": g.best_score_, "Accuracy": accuracy_score(yte_c, p), "macro-F1": f1_score(yte_c, p, average="macro")})
# 迴歸轉等級：用 Ridge 預測值套同一組門檻
pr = lev(P["Ridge 迴歸"]); rows.append({"模型": "對照：Ridge 迴歸預測值再分級", "K": "-", "Accuracy": accuracy_score(yte_c, pr), "macro-F1": f1_score(yte_c, pr, average="macro")})
RC = pd.DataFrame(rows).set_index("模型")
K_CLF = clf_best["標準化"].best_params_["kneighborsclassifier__n_neighbors"]
fig, axes = plt.subplots(1, 3, figsize=(17, 4.4), gridspec_kw={"width_ratios": [1.3, 1, 1]})
for (sc_, w), g_ in CF.groupby(["縮放", "權重"]):
    axes[0].plot(g_.K, g_["CV macro-F1"], marker="o", ls="-" if sc_ == "標準化" else "--", label=f"{sc_}／{w}")
axes[0].axvline(K_CLF, color="red", ls=":"); axes[0].set_xscale("log"); axes[0].set_xticks(KS); axes[0].set_xticklabels(KS)
axes[0].set_xlabel("K"); axes[0].set_ylabel("CV macro-F1"); axes[0].legend(fontsize=8); axes[0].set_title("(a) TimeSeriesSplit 選 K")
for ax, nm in zip(axes[1:], ["標準化", "未縮放"]):
    cm = confusion_matrix(yte_c, clf_best[nm].pred, labels=LV)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=LV, yticklabels=LV, ax=ax, cbar=False)
    ax.set_xlabel("預測等級"); ax.set_ylabel("實際等級")
    ax.set_title(f"({'b' if nm=='標準化' else 'c'}) {nm} K={clf_best[nm].best_params_['kneighborsclassifier__n_neighbors']}｜Acc {accuracy_score(yte_c, clf_best[nm].pred):.3f}")
plt.suptitle("圖 8　KNN 分類：預測明日尖峰負載等級（測試集 2026）"); savefig("08_knn_clf")
show_dash(RC.round(3))

# %% [code] clf_report
print(classification_report(yte_c, clf_best["標準化"].pred, labels=LV, digits=3))

# %% [code] offday_clf
# 5.3 只看「當天」的用電與供電指標，判斷這天是上班日還是放假日
# 相對指標：當天 ÷ 含當天在內最近 7 天的最大值（扣掉季節水準，只留「這天比這週高峰低多少」）
for c in ["peak_mw", "energy_gwh"]: d[c.split("_")[0] + "_rel7"] = d[c] / d[c].rolling(7, min_periods=7).max() * 100
DF = d.dropna(subset=["energy_gwh", "peak_rel7", "energy_rel7"]).copy()
OC = ["peak_mw", "energy_gwh", "load_factor", "peak_rel7", "energy_rel7"]
ONAME = {"peak_mw": "尖峰負載", "energy_gwh": "日用電量", "load_factor": "負載率%", "peak_rel7": "尖峰/近7日最高%", "energy_rel7": "用電/近7日最高%",
         "reserve_pct": "備轉容量率", "supply_mw": "淨尖峰供電能力"}
otr, ote = DF.loc[:TRAIN_END], DF.loc[TEST_START:]
rows2, oc_pred = [], {}
for scaled in [True, False]:
    pipe = make_pipeline(StandardScaler(), KNeighborsClassifier()) if scaled else make_pipeline(KNeighborsClassifier())
    g = GridSearchCV(pipe, {"kneighborsclassifier__n_neighbors": [1, 3, 5, 7, 11, 15, 21]}, cv=tscv, scoring="f1_macro").fit(otr[OC], otr.offday)
    nm = "標準化" if scaled else "未縮放"; p = g.predict(ote[OC]); oc_pred[nm] = p
    rows2.append({"模型": f"KNN（{nm}）", "K": g.best_params_["kneighborsclassifier__n_neighbors"], "CV macro-F1": g.best_score_,
                  "Accuracy": accuracy_score(ote.offday, p), "macro-F1": f1_score(ote.offday, p, average="macro")})
RO = pd.DataFrame(rows2).set_index("模型")
print("特徵：", [ONAME[c] for c in OC])
print(f"訓練 {otr.index.min().date()}～{otr.index.max().date()}（{len(otr)} 天）；測試 {ote.index.min().date()}～{ote.index.max().date()}（{len(ote)} 天，11 月尚無工業/民生用電）")
display(RO.round(3))
wrong = ote[oc_pred["標準化"] != ote.offday][OC + ["day_type", "dgpa_note"]]
print("標準化 KNN 判錯的日子："); wrong.round(1)

# %% [code] offday_plot
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for k, c in pal.items():
    m_ = DF.day_type == k; axes[0].scatter(DF.peak_rel7[m_], DF.load_factor[m_], s=9, alpha=.7, color=c, label=k)
axes[0].set_xlabel("尖峰負載 ÷ 近 7 日最高（%）"); axes[0].set_ylabel("負載率（%）"); axes[0].legend(fontsize=8); axes[0].set_title("(a) 相對尖峰 vs 負載率（2025/01–2026/10）")
cm = confusion_matrix(ote.offday, oc_pred["標準化"], labels=[0, 1])
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=["上班日", "放假日"], yticklabels=["上班日", "放假日"], ax=axes[1], cbar=False)
axes[1].set_xlabel("預測"); axes[1].set_ylabel("實際"); axes[1].set_title(f"(b) 標準化 KNN 混淆矩陣（測試 2026/01–10）")
plt.suptitle("圖 9　依當日用電與供電指標判斷上班日／放假日"); savefig("09_offday_clf")

# %% [code] kmeans_choose
DF["solar_share"] = DF.solar_mw / DF.peak_mw * 100      # 尖峰時刻太陽光電占比；≈0 代表尖峰出現在日落後（夜尖峰）
KM_COLS = ["peak_mw", "peak_rel7", "solar_share", "reserve_pct"]
KNAME = {**ONAME, "solar_share": "尖峰時太陽能占比%"}
print("夜尖峰（尖峰時太陽能 < 100 MW）比例，依月份：", (DF.solar_mw < 100).groupby(DF.index.month).mean().mul(100).round(0).to_dict())
Xk_raw = DF[KM_COLS].values; Xk = StandardScaler().fit_transform(Xk_raw)
rows3 = []
for k in range(2, 11):
    for nm, X_ in [("標準化", Xk), ("未縮放", Xk_raw)]:
        km_ = KMeans(k, n_init=20, random_state=RS).fit(X_)
        rows3.append({"縮放": nm, "k": k, "SSE（慣性）": km_.inertia_, "輪廓係數": silhouette_score(X_, km_.labels_)})
KC = pd.DataFrame(rows3)
ks_ = KC[KC.縮放 == "標準化"]
fig, axes = plt.subplots(1, 2, figsize=(13, 3.9))
axes[0].plot(ks_.k, ks_["SSE（慣性）"], "o-"); axes[0].set_title("(a) Elbow：組內平方和（標準化）"); axes[0].set_xlabel("k")
for nm, g_ in KC.groupby("縮放"): axes[1].plot(g_.k, g_.輪廓係數, "o-" if nm == "標準化" else "s--", label=nm)
axes[1].set_title("(b) 輪廓係數（越高越好）"); axes[1].set_xlabel("k"); axes[1].legend()
plt.suptitle(f"圖 10　k-means 選 k（{len(DF)} 天 × {len(KM_COLS)} 個每日供需特徵）"); savefig("10_kmeans_choose")
KC.pivot(index="k", columns="縮放", values="輪廓係數").round(3).T

# %% [code] kmeans_fit
K_KM = 4
km = KMeans(K_KM, n_init=50, random_state=RS).fit(Xk)
DF["cluster"] = km.labels_
# 依平均尖峰負載排序群號，讓 0→3 由低到高
order_ = DF.groupby("cluster").peak_mw.mean().sort_values().index
DF["cluster"] = DF.cluster.map({c: i for i, c in enumerate(order_)})
CNAME = {0: "放假日夜尖峰型", 1: "冷季上班日型", 2: "高備轉日間尖峰型", 3: "夏季上班日高峰型"}
prof = DF.groupby("cluster")[KM_COLS].mean().rename(columns=KNAME)
prof.insert(0, "天數", DF.cluster.value_counts().sort_index())
prof["放假日比例%"] = DF.groupby("cluster").offday.mean() * 100
prof["夜尖峰比例%"] = DF.groupby("cluster").solar_mw.apply(lambda x: (x < 100).mean() * 100)
prof["日用電量GWh"] = DF.groupby("cluster").energy_gwh.mean()
prof.insert(0, "名稱", [CNAME[c] for c in prof.index])
print(f"k = {K_KM}｜輪廓係數 = {silhouette_score(Xk, km.labels_):.3f}")
prof.round(1)

# %% [code] kmeans_profile
zp = pd.DataFrame(Xk, columns=[KNAME[c] for c in KM_COLS], index=DF.index).groupby(DF.cluster).mean()
CL = {0: "#2F6690", 1: "#2F9C95", 2: "#F6AE2D", 3: "#D7263D"}
fig, axes = plt.subplots(1, 3, figsize=(18, 4.4), gridspec_kw={"width_ratios": [1.5, 1, 1]})
zp.T.plot(kind="bar", ax=axes[0], color=[CL[c] for c in zp.index], width=.8, legend=False); axes[0].axhline(0, color="k", lw=.6)
axes[0].set_title("(a) 各群特徵剖面（標準化後平均，單位：標準差）"); axes[0].tick_params(axis="x", rotation=20); axes[0].legend(axes[0].containers, [f"群 {c} {CNAME[c]}" for c in zp.index], fontsize=8)
ct = pd.crosstab(DF.index.month, DF.cluster, normalize="index") * 100
ct.plot(kind="bar", stacked=True, ax=axes[1], color=[CL[c] for c in ct.columns], width=.85, legend=False); axes[1].set_title("(b) 各月份的群組成（%）"); axes[1].set_xlabel("月"); axes[1].tick_params(axis="x", rotation=0)
cw = pd.crosstab([DOW[i] for i in DF.index.day_of_week], DF.cluster, normalize="index").reindex(DOW) * 100
cw.plot(kind="bar", stacked=True, ax=axes[2], color=[CL[c] for c in cw.columns], width=.85); axes[2].set_title("(c) 星期幾的群組成（%）"); axes[2].set_xlabel("星期"); axes[2].tick_params(axis="x", rotation=0)
axes[2].legend(axes[2].containers, [f"群 {c}" for c in cw.columns], fontsize=8, loc="lower right")
plt.suptitle(f"圖 11　k-means（k={K_KM}）各群剖面與季節／星期分布"); savefig("11_kmeans_profile")

# %% [code] kmeans_calendar
fig, ax = plt.subplots(figsize=(15, 3.6))
for c in range(K_KM):
    m_ = DF.cluster == c; ax.scatter(DF.index[m_], DF.peak_mw[m_] / 1000, s=10, color=CL[c], label=f"群 {c} {CNAME[c]}")
ax.set_ylabel("尖峰負載 GW"); ax.legend(ncol=4, fontsize=9); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax.set_title("圖 12　每日群別在時間軸上的分布（2025/01–2026/10）"); savefig("12_kmeans_timeline")
pd.crosstab(DF.cluster, DF.day_type).reindex(columns=["上班日", "一般週末", "單日國定假日", "連假"])

# %% [code] kmeans_scaling
km_raw = KMeans(K_KM, n_init=50, random_state=RS).fit(Xk_raw)
raw_lab = pd.Series(km_raw.labels_, index=DF.index); raw_lab = raw_lab.map({c: i for i, c in enumerate(DF.peak_mw.groupby(raw_lab).mean().sort_values().index)})
print("未縮放 k-means 各群的尖峰負載範圍（MW）：", DF.peak_mw.groupby(raw_lab).agg(["min", "max"]).astype(int).to_dict("index"))
season = pd.Series(np.select([DF.index.month.isin([6, 7, 8, 9]), DF.index.month.isin([12, 1, 2])], ["夏", "冬"], "春秋"), index=DF.index)
cmpk = pd.DataFrame({"分群": ["標準化", "未縮放"],
                     "與『上班/放假』的 AMI": [adjusted_mutual_info_score(DF.offday, km.labels_), adjusted_mutual_info_score(DF.offday, km_raw.labels_)],
                     "與『季節』的 AMI": [adjusted_mutual_info_score(season, km.labels_), adjusted_mutual_info_score(season, km_raw.labels_)]}).set_index("分群")
# 未縮放時各特徵對總變異的貢獻
var_share = pd.Series(Xk_raw.var(axis=0) / Xk_raw.var(axis=0).sum() * 100, index=[KNAME[c] for c in KM_COLS])
print("未縮放時，各特徵占總變異（歐氏距離平方）的比例 %：", var_share.round(2).to_dict())
pc = PCA(2, random_state=RS).fit(Xk); Z = pc.transform(Xk)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharex=True, sharey=True)
for ax, lab_, t_ in [(axes[0], DF.cluster.values, "標準化後 k-means"), (axes[1], raw_lab.values, "未縮放 k-means（等於只依尖峰負載切 4 段）")]:
    for c in range(K_KM): ax.scatter(Z[lab_ == c, 0], Z[lab_ == c, 1], color=CL[c], s=10, alpha=.8, label=f"群 {c}")
    ax.set_title(t_); ax.legend(fontsize=8)
    ax.set_xlabel(f"PC1（{pc.explained_variance_ratio_[0]*100:.0f}%）")
axes[0].set_ylabel(f"PC2（{pc.explained_variance_ratio_[1]*100:.0f}%）")
plt.suptitle("圖 13　特徵縮放對 k-means 的影響（同一張標準化 PCA 平面上著色）"); savefig("13_kmeans_scaling")
display(cmpk.round(3))
pd.crosstab(DF.cluster.map(lambda c: f"{c} {CNAME[c]}"), raw_lab, rownames=["標準化群"], colnames=["未縮放群（依尖峰由低到高）"])

# %% [code] model_bar
show = R.copy()
fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
for ax, m in zip(axes, ["MAE", "MAPE(%)", "R²"]):
    v = show[m]; ax.barh(v.index, v.values, color=[colr(i) for i in v.index]); ax.invert_yaxis(); ax.set_title(m + ("（MW）" if m == "MAE" else ""))
    for i, x in enumerate(v.values): ax.text(x, i, f" {x:.3f}" if m == "R²" else (f" {x:,.0f}" if m == "MAE" else f" {x:.2f}"), va="center", fontsize=8)
    if m == "R²": ax.set_xlim(max(0, v.min() - 0.05), 1.0); ax.tick_params(labelleft=False)
    if m == "MAPE(%)": ax.tick_params(labelleft=False)
plt.suptitle(f"圖 14　測試集（2026/01/01–11/29，{len(te)} 天）各模型比較"); savefig("14_model_compare")

# %% [code] pred_scatter
SHOW = ["基準：前一日", "線性迴歸", "Ridge 迴歸", KNN_BEST]
dt_te = d.loc[te.index, "day_type"]
fig, axes = plt.subplots(1, 4, figsize=(18, 4.6), sharex=True, sharey=True)
for ax, m in zip(axes, SHOW):
    for k, c in pal.items():
        msk = dt_te == k; ax.scatter(P.實際[msk] / 1000, P[m][msk] / 1000, s=10, alpha=.7, color=c, label=k)
    lo, hi = P.實際.min() / 1000 - 1, P.實際.max() / 1000 + 1; ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_title(f"{m}\nMAE {R.at[m,'MAE']:,.0f} MW｜R² {R.at[m,'R²']:.3f}", fontsize=10); ax.set_xlabel("實際（GW）")
axes[0].set_ylabel("預測（GW）"); axes[0].legend(fontsize=8)
plt.suptitle("圖 15　預測 vs 實際（測試集，顏色＝日型）"); savefig("15_pred_vs_actual")

# %% [code] ts_plot
BEST = R.drop(index=[i for i in R.index if "基準" in i or "未縮放" in i or "repo" in i]).MAE.idxmin()
fig, axes = plt.subplots(2, 1, figsize=(15, 7.4))
ax = axes[0]
ax.plot(P.index, P.實際 / 1000, color="k", lw=1.4, label="實際")
ax.plot(P.index, P[BEST] / 1000, color="#E2913F", lw=1, label=BEST)
ax.plot(P.index, P["基準：前一日"] / 1000, color="#999", lw=.8, ls="--", label="基準：前一日")
for tt in te.index[d.loc[te.index, "long_holiday"] == 1]: ax.axvspan(tt - pd.Timedelta(hours=12), tt + pd.Timedelta(hours=12), color="#D7263D", alpha=.12, lw=0)
ax.set_ylabel("GW"); ax.legend(ncol=3, fontsize=9); ax.set_title("(a) 2026/01–11 全測試期（紅底＝連假）")
ax = axes[1]; w = P.loc["2026-07-01":"2026-08-31"]
for m, c in [("實際", "k"), ("基準：前一日", "#999"), ("Ridge 迴歸", "#2F6690"), (KNN_BEST, "#E2913F")]:
    ax.plot(w.index, w[m] / 1000, marker="o" if m == "實際" else None, ms=3, lw=1.5 if m == "實際" else 1, color=c, ls="--" if "基準" in m else "-", label=m)
ax.set_ylabel("GW"); ax.legend(ncol=4, fontsize=9); ax.set_title("(b) 放大 2026/07–08 夏季尖峰期")
for a_ in axes: a_.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
plt.suptitle("圖 16　測試期間預測與實際的時間序列走勢"); savefig("16_timeseries")

# %% [code] residuals
res = (P[BEST] - P.實際)
E = pd.DataFrame({"殘差": res, "絕對百分比誤差": res.abs() / P.實際 * 100, "日型": dt_te, "星期": [DOW[i] for i in te.index.day_of_week], "月": te.index.month})
fig, axes = plt.subplots(1, 3, figsize=(17, 4.2), gridspec_kw={"width_ratios": [1, 1.1, 1.3]})
sns.histplot(E.殘差, bins=40, kde=True, ax=axes[0], color="#E2913F"); axes[0].axvline(0, color="k", lw=1)
axes[0].set_title(f"殘差分布（預測−實際）｜平均 {res.mean():+.0f} MW"); axes[0].set_xlabel("MW")
sns.barplot(data=E, x="星期", y="絕對百分比誤差", order=DOW, ax=axes[1], color="#86BBD8", errorbar=None); axes[1].set_title("按星期的 MAPE（%）")
order = ["上班日", "一般週末", "單日國定假日", "連假"]
mm_ = E.groupby(["月", "日型"]).絕對百分比誤差.mean().reset_index()
sns.barplot(data=E, x="月", y="絕對百分比誤差", ax=axes[2], color="#2F9C95", errorbar=None); axes[2].set_title("按月份的 MAPE（%）")
plt.suptitle(f"圖 17　殘差分析（{BEST}）"); savefig("17_residuals")
by_type = E.groupby("日型").agg(天數=("殘差", "size"), MAE_MW=("殘差", lambda x: x.abs().mean()), MAPE=("絕對百分比誤差", "mean"), 平均偏差_MW=("殘差", "mean")).reindex(order)
print("各日型誤差："); display(by_type.round(1))
print("誤差最大的 8 天：")
top = E.reindex(E.殘差.abs().sort_values(ascending=False).index).head(8)
top.assign(實際MW=P.實際, 預測MW=P[BEST], 備註=d.dgpa_note).round(1)

# %% [code] weather_load
# 7.5 延伸實驗：氣溫資料（Open-Meteo Historical Weather API；raw/openmeteo_*.json → data/daily_weather.csv）
WX = pd.read_csv(f"{DATA}/daily_weather.csv", parse_dates=["date"]).set_index("date")
wlog = json.load(open(f"{RAW}/openmeteo_download_log.json", encoding="utf-8"))
print(f"氣溫資料：{len(WX)} 天（{WX.index.min().date()}～{WX.index.max().date()}），與 daily_power 日期完全對齊：{WX.index.equals(d.index)}｜缺值：{int(WX.isna().sum().sum())}")
for c, zh in [("taipei", "台北"), ("taichung", "台中"), ("kaohsiung", "高雄")]:
    print(f"  {zh}：Open-Meteo 網格點 ({wlog[c]['grid_lat']:.3f}, {wlog[c]['grid_lon']:.3f})、海拔 {wlog[c]['elevation']:.0f} m｜"
          f"日最高溫平均 {WX[f'tmax_{c}'].mean():.1f}°C（{WX[f'tmax_{c}'].min():.1f}～{WX[f'tmax_{c}'].max():.1f}°C）")
print(f"三都平均日最高溫 tmax_tw 與當日尖峰負載的相關係數 r = {WX.tmax_tw.corr(d.peak_mw):.3f}；日均溫 tmean_tw：r = {WX.tmean_tw.corr(d.peak_mw):.3f}")
tb_ = pd.cut(WX.tmax_tw, [-np.inf, 20, 25, 30, 33, np.inf], right=False, labels=["<20°C", "20–25°C", "25–30°C", "30–33°C", "≥33°C"])
TB = (d.peak_mw / 1000).groupby([tb_, np.where(d.offday == 1, "放假日", "上班日")]).agg(["mean", "size"]).unstack()
TB.columns = [f"{x}｜{"平均尖峰GW" if y == "mean" else "天數"}" for y, x in TB.columns]
print("依三都平均最高溫分組的平均尖峰負載（GW）："); display(TB.round(2))
def wfeat(thr):
    """CDD = max(tmean_tw − thr, 0)。F 的每一列是目標日 D（= 第 t+1 日），預測在前一天 D−1（= 第 t 日）做出。"""
    cdd = (WX.tmean_tw - thr).clip(lower=0); X = pd.DataFrame(index=WX.index)
    X["tmax_tw_t"] = WX.tmax_tw.shift(1)                           # W1：第 t 日（預測當天）已觀測的最高溫
    X["cdd_tw_t"] = cdd.shift(1)                                   # W1：第 t 日冷氣度日
    X["tmax_diff_1d"] = WX.tmax_tw.shift(1) - WX.tmax_tw.shift(2)  # W1：第 t 日相對第 t−1 日的升降溫
    X["tmax_tw_t1"] = WX.tmax_tw                                   # W2：第 t+1 日（目標日）實際最高溫 → 完美預報上限
    X["cdd_tw_t1"] = cdd                                           # W2：第 t+1 日冷氣度日
    X["tmax_chg_t1"] = WX.tmax_tw - WX.tmax_tw.shift(1)            # W2：tmax_tw_t1 − tmax_tw_t
    return X.loc[F.index]
WX1 = ["tmax_tw_t", "cdd_tw_t", "tmax_diff_1d"]; WX2 = WX1 + ["tmax_tw_t1", "cdd_tw_t1", "tmax_chg_t1"]
NAME.update({"tmax_tw_t": "今日最高溫", "cdd_tw_t": "今日冷氣度日", "tmax_diff_1d": "今日升降溫", "tmax_tw_t1": "明日最高溫(實際)",
             "cdd_tw_t1": "明日冷氣度日(實際)", "tmax_chg_t1": "明日−今日最高溫"})
# CDD 門檻只用 2025 訓練期、同一個 TimeSeriesSplit（5 折）選擇，測試集完全不參與
thr_rows = []
for thr in [18, 20, 22, 23, 24, 25, 26]:
    FX_ = F.join(wfeat(thr)).loc[:TRAIN_END]; r = {"CDD 門檻°C": thr}
    for en, ex in [("W1", WX1), ("W2", WX2)]:
        r[f"{en} Ridge CV_MAE"] = -GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": alphas}, cv=tscv,
                                               scoring="neg_mean_absolute_error").fit(FX_[FEATS + ex], FX_.y).best_score_
    thr_rows.append(r)
THR = pd.DataFrame(thr_rows).set_index("CDD 門檻°C"); THR["W1、W2 平均"] = THR.mean(axis=1)
CDD_T = int(THR["W1、W2 平均"].idxmin())
print(f"無氣溫 Ridge 的 CV MAE = {-gr.best_score_:.1f} MW；CDD 門檻依 W1、W2 的平均 CV MAE 選出 {CDD_T}°C"
      f"（W1 單獨最佳 {int(THR['W1 Ridge CV_MAE'].idxmin())}°C、W2 單獨最佳 {int(THR['W2 Ridge CV_MAE'].idxmin())}°C）")
FX = F.join(wfeat(CDD_T)); trx, tex = FX.loc[:TRAIN_END], FX.loc[TEST_START:]
assert len(tex) == len(te) == 333 and FX[WX2].isna().sum().sum() == 0
fig, axes = plt.subplots(1, 3, figsize=(18, 4.6), gridspec_kw={"width_ratios": [1.1, 0.9, 1.5]})
ax = axes[0]
for k, c in pal.items():
    m_ = d.day_type == k; ax.scatter(WX.tmax_tw[m_], d.peak_mw[m_] / 1000, s=8, alpha=.6, color=c, label=k)
ax.set_xlabel("三都平均日最高溫 tmax_tw（°C）"); ax.set_ylabel("當日尖峰負載（GW）"); ax.legend(fontsize=8)
ax.set_title(f"(a) 氣溫 vs 尖峰負載（698 天，r = {WX.tmax_tw.corr(d.peak_mw):.3f}）")
ax = axes[1]
ax.plot(THR.index, THR["W1 Ridge CV_MAE"], "o-", color="#2F6690", label="W1：+今日已知氣溫")
ax.plot(THR.index, THR["W2 Ridge CV_MAE"], "s-", color="#E2913F", label="W2：+明日實際氣溫")
ax.axhline(-gr.best_score_, color="#999", ls="--", label="無氣溫基準"); ax.axvline(CDD_T, color="red", ls=":", label=f"選出 {CDD_T}°C")
ax.set_xlabel("CDD 門檻（°C）"); ax.set_ylabel("2025 時間序列 CV 的 MAE（MW）"); ax.legend(fontsize=8); ax.set_title("(b) CDD 門檻選擇（只用訓練期）")
ax = axes[2]
ax.plot(d.index, d.peak_mw / 1000, color="#33658A", lw=.8, label="尖峰負載（左軸）"); ax.set_ylabel("GW")
ax2 = ax.twinx(); ax2.plot(WX.index, WX.tmax_tw, color="#D7263D", lw=.8, alpha=.8, label="tmax_tw（右軸）"); ax2.set_ylabel("°C")
ax.axvline(pd.Timestamp(TEST_START), color="k", ls="--", lw=.8)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="lower center", ncol=2)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m")); ax.set_title("(c) 尖峰負載與三都平均最高溫的時間走勢")
plt.suptitle("圖 22　氣溫與尖峰負載的關係（Open-Meteo 台北／台中／高雄日氣溫，2025/01/01–2026/11/29）"); savefig("22_temp_load_relation")
THR.round(1)

# %% [code] weather_exp
# 同一個 2026 測試集（333 天）、同一套選參方式（2025 TimeSeriesSplit 5 折），只差在有沒有加入氣溫特徵
EXPS = {"無氣溫基準": [], "W1：+今日已知氣溫": WX1, "W2：+明日實際氣溫（完美預報上限）": WX2}
WMODELS = ["Ridge（逐日擴展重訓）", "線性迴歸", "KNN 迴歸（精簡、標準化）"]
PX, rx, wx_par = {}, [], {}
for en, ex in EXPS.items():
    cols = FEATS + ex
    PX[("線性迴歸", en)] = pd.Series(LinearRegression().fit(trx[cols], trx.y).predict(tex[cols]), index=tex.index)
    g = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": alphas}, cv=tscv, scoring="neg_mean_absolute_error").fit(trx[cols], trx.y)
    a_w = g.best_params_["ridge__alpha"]; wf = []
    for tt in tex.index:
        hist = FX.loc[FX.index < tt]
        wf.append(make_pipeline(StandardScaler(), Ridge(alpha=a_w)).fit(hist[cols], hist.y).predict(FX.loc[[tt], cols])[0])
    PX[("Ridge（逐日擴展重訓）", en)] = pd.Series(wf, index=tex.index)
    kc = KNN_FEATS + ex   # KNN：沿用第 4 節 CV 選出的精簡 4 特徵，再加上同一組氣溫特徵（全部標準化）
    gk = GridSearchCV(make_pipeline(StandardScaler(), KNeighborsRegressor()), GRID, cv=tscv, scoring="neg_mean_absolute_error").fit(trx[kc], trx.y)
    PX[("KNN 迴歸（精簡、標準化）", en)] = pd.Series(gk.best_estimator_.predict(tex[kc]), index=tex.index)
    wx_par[en] = {"Ridge alpha": a_w, "KNN K": gk.best_params_["kneighborsregressor__n_neighbors"], "KNN weights": gk.best_params_["kneighborsregressor__weights"], "特徵數（線性）": len(cols)}
for m in WMODELS:
    for en in EXPS:
        r = metrics(tex.y, PX[(m, en)], m); r["實驗"] = en; rx.append(r)
RX = pd.DataFrame(rx).set_index(["模型", "實驗"])[["MAE", "RMSE", "R²", "MAPE(%)"]]
for m in WMODELS:
    for en in EXPS:
        b_ = RX.loc[(m, "無氣溫基準"), "MAE"]; RX.loc[(m, en), "MAE 變化(MW)"] = RX.loc[(m, en), "MAE"] - b_
        RX.loc[(m, en), "MAE 變化(%)"] = (RX.loc[(m, en), "MAE"] / b_ - 1) * 100
for m in WMODELS:   # 無氣溫基準必須和第 4 節的結果完全相同
    assert np.isclose(RX.loc[(m, "無氣溫基準"), "MAE"], R.at[m, "MAE"]), m
print("無氣溫基準與第 4 節總表一致（Ridge 逐日重訓、線性迴歸、KNN 精簡標準化）：True")
print("各實驗以 2025 TimeSeriesSplit 選出的超參數："); display(pd.DataFrame(wx_par).T.rename_axis("實驗"))
print(f"表 7-1　氣溫特徵對照實驗（測試集 {tex.index.min():%Y/%m/%d}–{tex.index.max():%m/%d}，{len(tex)} 天；CDD 門檻 {CDD_T}°C）")
RX.round(3)

# %% [code] weather_test
# 配對檢定：同一天、同一模型，比較「無氣溫基準」與 W1／W2 的絕對誤差差值 d_t = |e_base| − |e_W|（正值 = 加入氣溫後誤差變小）
# (1) 移動區塊 Bootstrap（circular block，區塊 7 天保留週內自相關，2,000 次）：95% CI 與雙尾 p 值
# (2) Diebold–Mariano 檢定（h = 1，Harvey–Leybourne–Newbold 小樣本修正，t 分配），絕對誤差與平方誤差兩種損失
from scipy import stats
rng_b = np.random.default_rng(RS); B_BOOT, BLK = 2000, 7
def block_boot_mean(dl):
    n = len(dl); nb = int(np.ceil(n / BLK)); out = np.empty(B_BOOT)
    for b in range(B_BOOT):
        st = rng_b.integers(0, n, nb); idx = ((st[:, None] + np.arange(BLK)[None, :]).ravel()[:n]) % n
        out[b] = dl[idx].mean()
    return out
def dm_test(e_base, e_new, power):
    dl = np.abs(e_base) ** power - np.abs(e_new) ** power; n = len(dl)
    s = dl.mean() / np.sqrt(dl.var(ddof=0) / n) * np.sqrt((n - 1) / n)
    return s, 2 * stats.t.sf(abs(s), n - 1)
tx = []
for m in WMODELS:
    eb = (PX[(m, "無氣溫基準")] - tex.y).values
    for en in list(EXPS)[1:]:
        ew = (PX[(m, en)] - tex.y).values; dl = np.abs(eb) - np.abs(ew); bs = block_boot_mean(dl)
        lo, hi = np.percentile(bs, [2.5, 97.5]); p_b = max(np.mean(np.abs(bs - bs.mean()) >= abs(dl.mean())), 1 / B_BOOT)
        s1, p1 = dm_test(eb, ew, 1); s2, p2 = dm_test(eb, ew, 2)
        tx.append({"模型": m, "比較": en.split("：")[0], "MAE 改善(MW)": dl.mean(), "95% CI 下限": lo, "95% CI 上限": hi,
                   "Bootstrap p": p_b, "DM 統計量(絕對誤差)": s1, "DM p(絕對誤差)": p1, "DM p(平方誤差)": p2,
                   "α=0.05 結論": ("顯著改善" if dl.mean() > 0 else "顯著變差") if (p_b < .05 and p1 < .05) else ("不顯著" if (p_b >= .05 and p1 >= .05) else "兩檢定不一致")})
TX = pd.DataFrame(tx).set_index(["模型", "比較"])
print(f"表 7-2　配對檢定：W1／W2 相對無氣溫基準（{len(tex)} 天；Bootstrap {B_BOOT:,} 次、區塊 {BLK} 天；p < 1/{B_BOOT} 時記為 {1/B_BOOT}）")
TX.round({"MAE 改善(MW)": 1, "95% CI 下限": 1, "95% CI 上限": 1, "Bootstrap p": 4, "DM 統計量(絕對誤差)": 2, "DM p(絕對誤差)": 4, "DM p(平方誤差)": 4})

# %% [code] weather_extreme
eb_r = PX[("Ridge（逐日擴展重訓）", "無氣溫基準")] - tex.y
TOP3 = eb_r.abs().nlargest(3).index
XD = pd.DataFrame({"實際尖峰MW": tex.y, **{f"{en.split('：')[0]} 誤差MW": PX[("Ridge（逐日擴展重訓）", en)] - tex.y for en in EXPS},
                   "第 t 日 tmax_tw": tex.tmax_tw_t, "第 t+1 日 tmax_tw": tex.tmax_tw_t1}).loc[TOP3]
XD.insert(0, "事件", [d.at[t_, "dgpa_note"] or {"2026-10-23": "薔琵颱風停班停課", "2026-07-11": "巴威颱風停班停課", "2026-07-12": "巴威颱風隔日"}.get(f"{t_:%Y-%m-%d}", "") for t_ in TOP3])
XD.index = [f"{t_:%Y/%m/%d}({DOW[t_.day_of_week]})" for t_ in TOP3]
print("表 7-3　Ridge（逐日擴展重訓）無氣溫基準誤差最大的 3 天，加入氣溫後的變化（誤差 = 預測 − 實際）")
display(XD.round(1))
ecol = {"無氣溫基準": "#9AA5B1", "W1：+今日已知氣溫": "#2F6690", "W2：+明日實際氣溫（完美預報上限）": "#E2913F"}
fig, axes = plt.subplots(1, 3, figsize=(18, 4.8), gridspec_kw={"width_ratios": [1.1, 1.1, 1]})
ax = axes[0]; yy = np.arange(len(WMODELS)); hgt = .26
for j, en in enumerate(EXPS):
    v = [RX.loc[(m, en), "MAE"] for m in WMODELS]
    ax.barh(yy + (j - 1) * hgt, v, height=hgt, color=ecol[en], label=en)
    for i, x in enumerate(v): ax.text(x, yy[i] + (j - 1) * hgt, f" {x:,.0f}", va="center", fontsize=8)
ax.set_yticks(yy); ax.set_yticklabels(WMODELS); ax.invert_yaxis(); ax.set_xlabel("測試集 MAE（MW）"); ax.set_xlim(0, max(RX.MAE) * 1.15)
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1); ax.set_title("(a) 三種模型 × 三組特徵的 MAE")
ax = axes[1]; lab_ = [f"{m.split('（')[0]}｜{c.split(' ')[0]}" for m, c in TX.index]; v = TX["MAE 改善(MW)"].values
err = np.vstack([v - TX["95% CI 下限"].values, TX["95% CI 上限"].values - v])
ax.errorbar(v, np.arange(len(v)), xerr=err, fmt="o", color="k", ecolor="#555", capsize=4)
for i, (vv, (m, c)) in enumerate(zip(v, TX.index)):
    ax.scatter(vv, i, s=70, zorder=3, color=ecol[[e for e in EXPS if e.startswith(c.split(' ')[0])][0]])
    ax.text(TX["95% CI 上限"].iloc[i] + 8, i, f"{vv:+.0f} MW｜p={TX.loc[(m, c), 'Bootstrap p']:.3f}", ha="left", va="center", fontsize=8)
ax.set_xlim(TX["95% CI 下限"].min() - 20, TX["95% CI 上限"].max() + 150); ax.axvline(0, color="red", ls="--", lw=1); ax.set_yticks(np.arange(len(v))); ax.set_yticklabels(lab_, fontsize=8.5); ax.invert_yaxis()
ax.set_xlabel("MAE 改善（MW，正值＝加入氣溫後變好）"); ax.set_title("(b) 配對區塊 Bootstrap 95% 信賴區間")
ax = axes[2]; xx = np.arange(len(TOP3))
for j, en in enumerate(EXPS):
    v = PX[("Ridge（逐日擴展重訓）", en)].loc[TOP3] - tex.y.loc[TOP3]
    ax.bar(xx + (j - 1) * .26, v, width=.26, color=ecol[en], label=en.split("：")[0])
    for i, x in enumerate(v): ax.text(xx[i] + (j - 1) * .26, x, f"{x:+,.0f}", ha="center", va="bottom" if x > 0 else "top", fontsize=7.5)
ax.axhline(0, color="k", lw=.8); ax.set_xticks(xx); ax.set_xticklabels([f"{t_:%m/%d}\n{e_}" for t_, e_ in zip(TOP3, XD.事件)], fontsize=8.5)
ax.set_ylabel("預測誤差（MW）"); ax.legend(fontsize=8); ax.set_title("(c) 極端誤差日（Ridge 逐日重訓）")
plt.suptitle(f"圖 23　加入氣溫特徵的對照實驗（2026 測試集 {len(tex)} 天；W2 為完美預報理論上限）"); savefig("23_weather_model_comparison")

# %% [code] nuc_history
src_n = pd.read_csv(f"{RAW}/taipower_19995_001.csv", encoding="utf-8-sig", dtype=str)
src_n["date"] = pd.to_datetime(src_n["日期"], format="%Y%m%d")
NUC = ["核一#1(萬瓩)", "核一#2(萬瓩)", "核二#1(萬瓩)", "核二#2(萬瓩)", "核三#1(萬瓩)", "核三#2(萬瓩)"]
NU = src_n.set_index("date")[NUC].apply(pd.to_numeric) * 10          # 萬瓩 → MW
print("核電機組欄位：", NUC)
print("各機組在 2025/01/01–2026/11/29 的最大出力（MW）：", NU.max().to_dict())
u2 = NU["核三#2(萬瓩)"]
pos = u2[u2 > 0]
NU_MEAN = pos.mean()
print(f"核三#2 有出力的日子：{pos.index.min().date()}～{pos.index.max().date()}，共 {len(pos)} 天")
print(f"  平均 {NU_MEAN:.1f} MW｜中位數 {pos.median():.0f} MW｜最大 {pos.max():.0f} MW｜最小 {pos.min():.0f} MW（{pos.idxmin().date()}，停機當天降載）")
print("  2025/05/13–05/20 逐日（MW）：", {f"{k:%m/%d}": v for k, v in u2.loc["2025-05-13":"2025-05-20"].items()})
print(f"  2025/05/18 起至 {u2.index.max().date()}，核三#2 出力全部為 0：{(u2.loc['2025-05-18':] == 0).all()}；其餘 5 部核電機組全期皆為 0")
mon = pd.DataFrame({"核電出力平均MW": d.nuclear_mw.groupby(d.index.to_period("M")).mean(),
                    "備轉容量率平均%": d.reserve_pct.groupby(d.index.to_period("M")).mean(),
                    "備轉容量率最低%": d.reserve_pct.groupby(d.index.to_period("M")).min()})
mon.index = mon.index.astype(str)
mt = pd.DataFrame({"核電出力 MW": [mon.loc[f"2025-{m:02d}", "核電出力平均MW"] for m in range(1, 13)],
                   "備轉率平均 %": [mon.loc[f"2025-{m:02d}", "備轉容量率平均%"] for m in range(1, 13)],
                   "備轉率最低 %": [mon.loc[f"2025-{m:02d}", "備轉容量率最低%"] for m in range(1, 13)],
                   "2026 核電出力 MW": [mon.loc[f"2026-{m:02d}", "核電出力平均MW"] if m <= 11 else np.nan for m in range(1, 13)],
                   "2026 備轉率平均 %": [mon.loc[f"2026-{m:02d}", "備轉容量率平均%"] if m <= 11 else np.nan for m in range(1, 13)],
                   "2026 備轉率最低 %": [mon.loc[f"2026-{m:02d}", "備轉容量率最低%"] if m <= 11 else np.nan for m in range(1, 13)]},
                  index=[f"{m} 月" for m in range(1, 13)])
mt.columns = pd.MultiIndex.from_tuples([("2025 年", "核電出力 MW"), ("2025 年", "備轉率平均 %"), ("2025 年", "備轉率最低 %"),
                                        ("2026 年", "核電出力 MW"), ("2026 年", "備轉率平均 %"), ("2026 年", "備轉率最低 %")])
mt.columns = ["2025 核電出力 MW", "2025 備轉率平均 %", "2025 備轉率最低 %", "2026 核電出力 MW", "2026 備轉率平均 %", "2026 備轉率最低 %"]
mt.index.name = "月份"
show_dash(mt.round(2))

# %% [code] nuc_history_plot
fig, ax = plt.subplots(figsize=(14, 4.4))
ax.fill_between(d.index, d.nuclear_mw, step="mid", color="#8E7DBE", alpha=.75, label="核能尖峰出力（MW，左軸）")
ax.set_ylabel("核能出力（MW）", color="#5B4B8A"); ax.set_ylim(0, 3000)
ax2 = ax.twinx()
ax2.plot(d.index, d.reserve_pct, color="#2F6690", lw=.7, alpha=.55, label="每日備轉容量率（右軸）")
ax2.plot(d.index, d.reserve_pct.rolling(30, center=True).mean(), color="#1B3A5C", lw=2, label="備轉容量率 30 日移動平均")
ax2.axhline(10, color="#D9A400", ls="--", lw=1.2); ax2.text(d.index[-1] - pd.Timedelta(days=95), 11.0, "黃燈門檻 10%", color="#A67C00", fontsize=9)
ax2.axhline(6, color="#E07B00", ls="--", lw=1.2); ax2.text(d.index[-1] - pd.Timedelta(days=95), 6.9, "橘燈門檻 6%", color="#B35F00", fontsize=9)
ax2.set_ylabel("備轉容量率（%）"); ax2.set_ylim(0, 60)
for tt, lab in [("2025-05-17", "2025/05/17\n核三 2 號機停機"), ]:
    ax.axvline(pd.Timestamp(tt), color="#8F4556", ls="--", lw=1.2); ax.text(pd.Timestamp(tt) + pd.Timedelta(days=6), 2500, lab, color="#8F4556", fontsize=9)
ax.axvspan(pd.Timestamp("2025-05-18"), d.index.max(), color="#DDDDDD", alpha=.25, lw=0)
ax.text(pd.Timestamp("2025-12-15"), 2200, "無核電期間（核能出力 0 MW）", color="#555", fontsize=10)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper right", ncol=3, fontsize=8.5)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax.set_title("圖 18　2025–2026 核電出力退場與備轉容量率走勢"); savefig("18_nuclear_history")
per = {"核三#2 運轉期 2025/01/01–05/17": d.loc[:"2025-05-17"], "停機後 2025/05/18–12/31": d.loc["2025-05-18":"2025-12-31"], "2026/01/01–11/29": d.loc["2026-01-01":]}
pd.DataFrame({k_: {"天數": len(v), "核能出力平均MW": v.nuclear_mw.mean(), "備轉容量率平均%": v.reserve_pct.mean(), "備轉容量率最低%": v.reserve_pct.min(),
                  "備轉率<10% 天數": (v.reserve_pct < 10).sum(), "淨尖峰供電能力平均MW": v.supply_mw.mean()} for k_, v in per.items()}).T.round(2)

# %% [code] nuc_scenarios
# 情境定義（裝置容量依台電〈核電廠簡介〉：核三每部 95.1 萬瓩 = 951 MW；核二每部 98.5 萬瓩 = 985 MW）
CAP3, CAP2 = 951.0, 985.0
SC = {"基準：2026 實際（無核電，+0 MW）": 0.0,
      "情境 A：核三 1 部機回歸（+951 MW）": CAP3,
      "情境 B：核三 2 部機回歸（+1,902 MW）": 2 * CAP3,
      "情境 C：核二＋核三 4 部機（+3,872 MW）": 2 * CAP2 + 2 * CAP3}
T = d.loc[te.index].copy()
T["pred"] = P["Ridge（逐日擴展重訓）"]
T["cluster"] = DF.cluster.reindex(T.index)
print(f"試算期間：{T.index.min().date()}～{T.index.max().date()}，{len(T)} 天｜核三#2 2025 年實際平均出力 {NU_MEAN:.1f} MW（作為裝置容量 951 MW 的對照）")
print(f"k-means 群 0（放假日夜尖峰型）：2026 年 {int((T.cluster == 0).sum())} 天（分群只用到 2026/10/31，11 月沒有日用電量，因此沒有群別）")
def light(res_mw, res_pct):
    # 台電供電燈號：綠 ≥10%；黃 6%–<10%；橘 <6% 且備轉容量 >900 MW；紅 備轉容量 ≤900 MW
    return pd.Series(np.select([res_mw <= 900, res_pct < 6, res_pct < 10], ["紅燈", "橘燈", "黃燈"], "綠燈"), index=res_mw.index)
rows, RP, LT = [], {}, {}
for nm, add in SC.items():
    for src, load in [("實際尖峰", T.peak_mw), ("隔日預測尖峰", T.pred)]:
        res = T.supply_mw + add - load; rp = res / load * 100; L = light(res, rp)
        RP[(nm, src)] = rp; LT[(nm, src)] = L
        r = {"情境": nm, "負載": src, "平均備轉率%": rp.mean(), "最低備轉率%": rp.min(),
             "最低備轉日": f"{rp.idxmin():%Y/%m/%d}", "最低備轉容量MW": res.min(),
             "夏季6–9月平均備轉率%": rp[rp.index.month.isin([6, 7, 8, 9])].mean(),
             "群0 平均備轉率%": rp[T.cluster == 0].mean()}
        for c in ["綠燈", "黃燈", "橘燈", "紅燈"]: r[c + "天數"] = int((L == c).sum())
        rows.append(r)
NS = pd.DataFrame(rows).set_index(["情境", "負載"])
base_a = NS.loc[("基準：2026 實際（無核電，+0 MW）", "實際尖峰")]
for c in ["夏季6–9月平均備轉率%", "群0 平均備轉率%", "平均備轉率%"]:
    NS[c.replace("%", "改善 百分點")] = [NS.loc[(s, l), c] - NS.loc[("基準：2026 實際（無核電，+0 MW）", l), c] for s, l in NS.index]
NSD = NS.copy()
NSD.index = pd.MultiIndex.from_tuples([(x.split("：")[0], l) for x, l in NS.index], names=["情境", "負載"])
NS1 = NSD[
    ["平均備轉率%", "最低備轉率%", "最低備轉日", "最低備轉容量MW", "夏季6–9月平均備轉率%", "群0 平均備轉率%", "平均備轉率改善 百分點", "夏季6–9月平均備轉率改善 百分點", "群0 平均備轉率改善 百分點"]]
NS1.columns = ["平均備轉率%", "最低備轉率%", "最低備轉日", "最低備轉MW", "夏季平均%", "群0 平均%", "平均改善(百分點)", "夏季改善(百分點)", "群0 改善(百分點)"]
NS2 = NSD[["綠燈天數", "黃燈天數", "橘燈天數", "紅燈天數"]]
print("表 8-1　各情境備轉容量率"); display(NS1.round(2))
print("表 8-2　各情境供電燈號天數（共 333 天）"); NS2

# %% [code] nuc_scenario_plot
names = list(SC); short = ["基準\n+0 MW", "情境 A\n+951 MW", "情境 B\n+1,902 MW", "情境 C\n+3,872 MW"]
scol = ["#9AA5B1", "#6BAED6", "#3182BD", "#08519C"]
lcol = {"綠燈": "#2E9E4F", "黃燈": "#F2C200", "橘燈": "#F28C28", "紅燈": "#D7263D"}
fig, axes = plt.subplots(1, 3, figsize=(18, 4.8), gridspec_kw={"width_ratios": [1.25, 1, 1]})
ax = axes[0]
data_ = [RP[(n, "實際尖峰")].values for n in names]
bp = ax.boxplot(data_, patch_artist=True, widths=.6, medianprops={"color": "k"})
for b_, c in zip(bp["boxes"], scol): b_.set_facecolor(c); b_.set_alpha(.75)
for i, n in enumerate(names):
    rp = RP[(n, "實際尖峰")]; im = rp.idxmin()
    ax.annotate(f"最低 {rp.min():.2f}%\n{im:%m/%d}", (i + 1, rp.min()), xytext=(10, -4), textcoords="offset points", fontsize=8, color="#8F1D2C")
ax.axhline(10, color="#D9A400", ls="--", lw=1.2, label="黃燈門檻 10%"); ax.axhline(6, color="#E07B00", ls="--", lw=1.2, label="橘燈門檻 6%")
ax.set_xticks(range(1, 5)); ax.set_xticklabels(short); ax.set_ylabel("備轉容量率（%）"); ax.legend(fontsize=8, loc="upper left")
ax.set_title("(a) 實際尖峰下各情境備轉容量率分布")
for j, src in enumerate(["實際尖峰", "隔日預測尖峰"]):
    ax = axes[1 + j]; bottom = np.zeros(4)
    for c in ["綠燈", "黃燈", "橘燈", "紅燈"]:
        v = np.array([NS.loc[(n, src), c + "天數"] for n in names], float)
        ax.bar(short, v, bottom=bottom, color=lcol[c], label=c, width=.65)
        for i, (vv, bb) in enumerate(zip(v, bottom)):
            if vv > 0 and c != "綠燈": ax.text(i, bb + vv / 2, f"{int(vv)}", ha="center", va="center", fontsize=9)
        bottom += v
    ax.set_title(f"({'bc'[j]}) 供電燈號天數（{src}）"); ax.set_ylabel("天數"); ax.set_ylim(0, 380)
axes[2].legend(ncol=4, fontsize=8, loc="upper center")
plt.suptitle("圖 19　2026 年各核電回歸情境之備轉容量率分布與供電燈號天數（333 天）"); savefig("19_nuclear_scenarios")

# %% [code] nuc_sensitivity
adds = np.arange(0, 3901, 50)
sens = []
for add in adds:
    for src, load in [("實際尖峰", T.peak_mw), ("隔日預測尖峰", T.pred)]:
        res = T.supply_mw + add - load; rp = res / load * 100; L = light(res, rp)
        sens.append({"加MW": add, "負載": src, "平均備轉率": rp.mean(), "最低備轉率": rp.min(),
                     "黃燈以下天數": int((L != "綠燈").sum()), "夏季平均": rp[rp.index.month.isin([6, 7, 8, 9])].mean(),
                     "群0平均": rp[T.cluster == 0].mean()})
SE = pd.DataFrame(sens)
marks = {0: "基準", NU_MEAN: f"2025 核三#2\n實際平均 {NU_MEAN:.0f}", CAP3: "A\n+951", 2 * CAP3: "B\n+1,902", 2 * CAP2 + 2 * CAP3: "C\n+3,872"}
fig, axes = plt.subplots(1, 2, figsize=(15, 4.4))
for src, ls in [("實際尖峰", "-"), ("隔日預測尖峰", "--")]:
    s_ = SE[SE.負載 == src]
    axes[0].plot(s_.加MW, s_.平均備轉率, ls, color="#2F6690", label=f"平均備轉率（{src}）")
    axes[0].plot(s_.加MW, s_.最低備轉率, ls, color="#D7263D", label=f"最低備轉率（{src}）")
    axes[1].plot(s_.加MW, s_.黃燈以下天數, ls + "o", ms=2.5, label=src)
axes[0].axhline(10, color="#D9A400", ls=":", lw=1.2)
for a_, lab in marks.items():
    for ax in axes: ax.axvline(a_, color="#888", lw=.7, alpha=.6)
    axes[0].text(a_ + 20, 5.2 if a_ == 0 else 29.5, lab, fontsize=8, color="#444")
axes[0].set_xlabel("假設增加的供電能力（MW）"); axes[0].set_ylabel("備轉容量率（%）"); axes[0].legend(fontsize=8); axes[0].set_title("(a) 平均與最低備轉容量率")
axes[1].set_xlabel("假設增加的供電能力（MW）"); axes[1].set_ylabel("備轉率 <10%（黃燈以下）天數"); axes[1].legend(fontsize=8); axes[1].set_title("(b) 低備轉（黃燈以下）天數")
plt.suptitle("圖 20　供電能力增加量的敏感度曲線（2026 年 333 天，+0～+3,900 MW）"); savefig("20_nuclear_sensitivity")
need = {}
for src in ["實際尖峰", "隔日預測尖峰"]:
    s_ = SE[(SE.負載 == src) & (SE.最低備轉率 >= 10)]
    need[src] = int(s_.加MW.min()) if len(s_) else None
    s2 = SE[(SE.負載 == src) & (SE.黃燈以下天數 == 0)]
    print(f"{src}：讓最低備轉率 ≥10% 所需的最小增加量 = {need[src]} MW；讓黃燈以下天數 = 0 的最小增加量 = {int(s2.加MW.min()) if len(s2) else None} MW")
SE[SE.加MW.isin([0, 500, 1000, 1500, 2000, 2500, 3000, 3500])].pivot(index="加MW", columns="負載", values=["平均備轉率", "最低備轉率", "黃燈以下天數"]).round(2)

# %% [code] nuc_alert
# 隔日預警：前一日用模型預測明日尖峰，搭配明日淨尖峰供電能力（加上情境增量），計算「預測備轉率」；<10% 視為發出低備轉預警
AL = []
alerts = {}
for nm, add in SC.items():
    act_rp = RP[(nm, "實際尖峰")]; pr_rp = RP[(nm, "隔日預測尖峰")]
    act = act_rp < 10; pr = pr_rp < 10
    tp, fp, fn, tn = int((act & pr).sum()), int((~act & pr).sum()), int((act & ~pr).sum()), int((~act & ~pr).sum())
    alerts[nm] = (act, pr)
    AL.append({"情境": nm, "實際低備轉天數": int(act.sum()), "預警天數": int(pr.sum()), "正確預警 TP": tp, "誤報 FP": fp, "漏報 FN": fn,
               "準確率": (tp + tn) / len(T), "召回率": tp / act.sum() if act.sum() else np.nan,
               "精確率": tp / pr.sum() if pr.sum() else np.nan, "F1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan})
# 對照：不建模，沿用前一日的實際備轉率
prev = d.reserve_pct.shift(1).loc[T.index]
act0 = T.reserve_pct < 10; pr0 = prev < 10
tp, fp, fn, tn = int((act0 & pr0).sum()), int((~act0 & pr0).sum()), int((act0 & ~pr0).sum()), int((~act0 & ~pr0).sum())
AL.append({"情境": "對照（基準情境）：沿用前一日備轉率", "實際低備轉天數": int(act0.sum()), "預警天數": int(pr0.sum()), "正確預警 TP": tp, "誤報 FP": fp, "漏報 FN": fn,
           "準確率": (tp + tn) / len(T), "召回率": tp / act0.sum(), "精確率": tp / pr0.sum(), "F1": 2 * tp / (2 * tp + fp + fn)})
ALT = pd.DataFrame(AL).set_index("情境")
print("預測備轉率與實際備轉率的平均絕對差（基準情境）：", round((RP[(names[0], '隔日預測尖峰')] - T.reserve_pct).abs().mean(), 2), "個百分點")
show_dash(ALT.round(3))

# %% [code] nuc_alert_plot
b0 = names[0]
fig, axes = plt.subplots(2, 1, figsize=(15, 7.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
ax = axes[0]
ax.plot(T.index, T.reserve_pct, color="#1B3A5C", lw=1.2, label="實際備轉容量率")
ax.plot(T.index, RP[(b0, "隔日預測尖峰")], color="#E2913F", lw=1, label="隔日預測備轉率（Ridge 預測尖峰）")
ax.axhline(10, color="#D9A400", ls="--", lw=1.2, label="低備轉門檻 10%")
act, pr = alerts[b0]
for tt in T.index[act & pr]: ax.axvline(tt, color="#2E9E4F", alpha=.35, lw=4)
for tt in T.index[act & ~pr]: ax.scatter(tt, T.reserve_pct[tt], marker="v", color="#D7263D", s=45, zorder=4)
for tt in T.index[~act & pr]: ax.scatter(tt, RP[(b0, "隔日預測尖峰")][tt], marker="^", color="#8F4556", s=40, zorder=4)
ax.scatter([], [], marker="v", color="#D7263D", label="漏報（實際 <10%，預測 ≥10%）"); ax.scatter([], [], marker="^", color="#8F4556", label="誤報（預測 <10%，實際 ≥10%）")
ax.plot([], [], color="#2E9E4F", lw=4, alpha=.5, label="正確預警")
ax.set_ylabel("備轉容量率（%）"); ax.set_ylim(0, 52); ax.legend(ncol=3, fontsize=8, loc="upper left")
ax.set_title("(a) 基準情境（無核電）：隔日預測備轉率 vs 實際備轉率")
ax = axes[1]
for i, (nm, add) in enumerate(SC.items()):
    act, pr = alerts[nm]
    ax.scatter(T.index[act], np.full(int(act.sum()), i + .15), marker="s", s=28, color="#1B3A5C", label="實際低備轉" if i == 0 else None)
    ax.scatter(T.index[pr], np.full(int(pr.sum()), i - .15), marker="o", s=28, facecolors="none", edgecolors="#E2913F", label="隔日預警" if i == 0 else None)
ax.set_yticks(range(4)); ax.set_yticklabels(short_ := ["基準 +0", "A +951", "B +1,902", "C +3,872"]); ax.set_ylim(-.6, 3.8)
ax.legend(fontsize=8, loc="upper right"); ax.set_title("(b) 各情境的實際低備轉日與隔日預警日")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
plt.suptitle("圖 21　隔日尖峰預測用於低備轉預警：預測 vs 實際（2026 年）"); savefig("21_nuclear_alert")
cmp_ = pd.DataFrame({"實際備轉率%": T.reserve_pct, "預測備轉率%": RP[(b0, "隔日預測尖峰")], "實際尖峰MW": T.peak_mw, "預測尖峰MW": T.pred,
                     "預測誤差MW": T.pred - T.peak_mw, "放假": T.offday, "星期": [DOW[i] for i in T.index.day_of_week]})
print("基準情境實際備轉率 <10% 的日子：")
cmp_[cmp_["實際備轉率%"] < 10].round(1)

# %% [code] nuc_alert_threshold
# 預警門檻敏感度：把「預測備轉率 < 門檻」當作發出預警，門檻從 10% 往上調（保守預警）
ths = [10, 10.5, 11, 11.5, 12, 12.5, 13, 14]
rows = []
for th in ths:
    act = T.reserve_pct < 10; pr = RP[(b0, "隔日預測尖峰")] < th
    tp, fp, fn = int((act & pr).sum()), int((~act & pr).sum()), int((act & ~pr).sum())
    rows.append({"預警門檻%": th, "預警天數": int(pr.sum()), "正確預警": tp, "誤報": fp, "漏報": fn,
                 "召回率": tp / act.sum(), "精確率": tp / pr.sum() if pr.sum() else np.nan})
TH = pd.DataFrame(rows).set_index("預警門檻%")
TH.round(3)

# %% [code] nuc_cf
# 8.6 容量因數（可用率）折扣：把情境增量乘上 100%／90%／85%／80%，代表「年平均可用出力」
CFS = [1.00, 0.90, 0.85, 0.80]
NEED_MW = float((1.10 * T.peak_mw - T.supply_mw).max())     # 讓 2026 年每天實際備轉率 ≥10% 所需的最小增量（精確值）
cf_rows = []
for nm in names[1:]:
    for cf in CFS:
        for src, load in [("實際尖峰", T.peak_mw), ("隔日預測尖峰", T.pred)]:
            add = SC[nm] * cf; res = T.supply_mw + add - load; rp = res / load * 100; Lc = light(res, rp)
            cf_rows.append({"情境": nm.split("：")[0], "容量因數": f"{cf:.0%}", "負載": src, "有效增量MW": add, "平均備轉率%": rp.mean(),
                            "最低備轉率%": rp.min(), "最低備轉日": f"{rp.idxmin():%Y/%m/%d}", "黃燈以下天數(<10%)": int((Lc != "綠燈").sum())})
CFD = pd.DataFrame(cf_rows)
print(f"實際尖峰下，讓 2026 年每天備轉率 ≥10% 的最小增量 = {NEED_MW:,.1f} MW（{T.index[(1.10 * T.peak_mw - T.supply_mw).argmax()]:%Y/%m/%d}）"
      f" → 情境 A 的臨界容量因數 = {NEED_MW / CAP3:.1%}；情境 B = {NEED_MW / (2 * CAP3):.1%}")
print("表 8-3　容量因數敏感度（實際尖峰；基準情境：平均 21.11%、最低 8.01%、黃燈 12 天）")
display(CFD[CFD.負載 == "實際尖峰"].drop(columns="負載").set_index(["情境", "容量因數"]).round(2))
print("表 8-4　容量因數敏感度（隔日預測尖峰）")
CFD[CFD.負載 == "隔日預測尖峰"].drop(columns="負載").set_index(["情境", "容量因數"]).round(2)

# %% [code] nuc_outage
# 8.7 45 天大修視窗掃描：核電機組約每 18 個月大修（換燃料）一次、每次約 45 天。
# 在 2026 測試期 333 天中，把 45 天視窗從 01/01 滑到 10/16（共 289 個起始日），視窗內少 1 部機（951 MW），其餘日子照情境滿載
OUT_LEN = 45; days = T.index
def outage_run(add, load=None):
    load = T.peak_mw if load is None else load
    res = T.supply_mw + add - load; rp = res / load * 100
    return rp, int((light(res, rp) != "綠燈").sum())
scan = []
for i in range(len(days) - OUT_LEN + 1):
    mask = pd.Series(0.0, index=days); mask.iloc[i:i + OUT_LEN] = 1.0
    rpA, yA = outage_run(CAP3 * (1 - mask)); rpB, yB = outage_run(2 * CAP3 - CAP3 * mask)
    _, yAp = outage_run(CAP3 * (1 - mask), T.pred)
    scan.append({"歲修開始": days[i], "歲修結束": days[i + OUT_LEN - 1], "A 黃燈天數": yA, "A 最低備轉率%": rpA.min(), "A 平均備轉率%": rpA.mean(),
                 "A 黃燈天數(預測尖峰)": yAp, "B 黃燈天數": yB, "B 最低備轉率%": rpB.min(), "B 平均備轉率%": rpB.mean()})
OSC = pd.DataFrame(scan).set_index("歲修開始")
MS = T.groupby(T.index.month).agg(淨尖峰供電能力MW=("supply_mw", "mean"), 尖峰負載MW=("peak_mw", "mean"), 平均備轉率=("reserve_pct", "mean"), 最低備轉率=("reserve_pct", "min"))
MS.index = [f"{m_} 月" for m_ in MS.index]
print("2026 年各月平均（基準情境、實際值）："); display(MS.round(1).T)
base_rp = RP[(names[0], "實際尖峰")]; base_yd = base_rp[base_rp < 10].index
print(f"掃描視窗數：{len(OSC)}（每個視窗 {OUT_LEN} 天）｜基準情境 12 個黃燈日：", "、".join(f"{t_:%m/%d}" for t_ in base_yd))
print(f"情境 A：黃燈天數 {OSC['A 黃燈天數'].min()}～{OSC['A 黃燈天數'].max()} 天；{int((OSC['A 黃燈天數'] == 0).sum())} 個視窗（{(OSC['A 黃燈天數'] == 0).mean():.1%}）仍為 0 黃燈；"
      f"最差視窗 {OSC['A 黃燈天數'].idxmax():%m/%d}–{OSC.loc[OSC['A 黃燈天數'].idxmax(), '歲修結束']:%m/%d}（{OSC['A 黃燈天數'].max()} 天黃燈）")
zz = OSC["A 黃燈天數"].eq(0); grp_ = (zz != zz.shift()).cumsum()
print("情境 A 歲修開始日區段：", "；".join(f"{g_.index.min():%m/%d}–{g_.index.max():%m/%d} 開始 → 黃燈 {g_['A 黃燈天數'].min()}–{g_['A 黃燈天數'].max()} 天" for _, g_ in OSC.groupby(grp_)))
print(f"情境 B（任一部機單獨歲修 45 天）：黃燈天數最多 {OSC['B 黃燈天數'].max()} 天，最低備轉率最低 {OSC['B 最低備轉率%'].min():.2f}%")
OSM = OSC.groupby(OSC.index.month).agg(視窗數=("A 黃燈天數", "size"), A_0黃燈視窗=("A 黃燈天數", lambda s: int((s == 0).sum())),
                                      A_黃燈最少=("A 黃燈天數", "min"), A_黃燈最多=("A 黃燈天數", "max"), A_最低備轉率=("A 最低備轉率%", "min"),
                                      B_黃燈最多=("B 黃燈天數", "max"), B_最低備轉率=("B 最低備轉率%", "min"))
OSM.index = [f"{m_} 月開始" for m_ in OSM.index]
print("表 8-5　依歲修開始月份彙整（實際尖峰）"); display(OSM.round(2))
# 情境 B：春秋錯開排程 vs 夏季最差視窗
stag = pd.Series(0.0, index=days); stag["2026-03-15":"2026-04-28"] = 1.0; stag["2026-10-15":"2026-11-28"] = 1.0
summer = OSC[OSC.index.month.isin([6, 7, 8])]; s_worst = summer["B 最低備轉率%"].idxmin(); a_worst = OSC["A 黃燈天數"].idxmax()
def win(s_): m_ = pd.Series(0.0, index=days); m_.loc[s_: s_ + pd.Timedelta(days=OUT_LEN - 1)] = 1.0; return m_
cases = {"A：全年滿載（+951）": CAP3 + 0 * stag,
         f"A：最差 45 天歲修（{a_worst:%m/%d}–{a_worst + pd.Timedelta(days=OUT_LEN - 1):%m/%d}）": CAP3 * (1 - win(a_worst)),
         "A：夏季歲修（07/01–08/14）": CAP3 * (1 - win(pd.Timestamp("2026-07-01"))),
         "B：全年滿載（+1,902）": 2 * CAP3 + 0 * stag,
         "B：春秋錯開各歲修 45 天（03/15–04/28、10/15–11/28）": 2 * CAP3 - CAP3 * stag,
         f"B：夏季單機歲修最差（{s_worst:%m/%d}–{s_worst + pd.Timedelta(days=OUT_LEN - 1):%m/%d}）": 2 * CAP3 - CAP3 * win(s_worst)}
ob = []
for k_, add in cases.items():
    rpa, ya = outage_run(add); rpp, yp = outage_run(add, T.pred)
    ob.append({"排程": k_, "歲修天數": int(((add < (2 * CAP3 if k_.startswith("B") else CAP3) - 1)).sum()), "平均備轉率%": rpa.mean(), "最低備轉率%": rpa.min(),
               "最低備轉日": f"{rpa.idxmin():%m/%d}", "夏季6–9月平均%": rpa[rpa.index.month.isin([6, 7, 8, 9])].mean(),
               "黃燈天數(實際尖峰)": ya, "黃燈天數(隔日預測尖峰)": yp})
OB = pd.DataFrame(ob).set_index("排程"); STAG = stag
print("表 8-6　代表性歲修排程比較（2026 年 333 天）")
OB.round(2)

# %% [code] nuc_outage_plot
fig, axes = plt.subplots(1, 3, figsize=(19, 5), gridspec_kw={"width_ratios": [0.9, 1.4, 1.4]})
ax = axes[0]; cfx = [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7]
for nm, c in zip(names[1:], scol[1:]):
    for src, ls in [("實際尖峰", "-"), ("隔日預測尖峰", "--")]:
        load = T.peak_mw if src == "實際尖峰" else T.pred
        mins = [((T.supply_mw + SC[nm] * f - load) / load * 100).min() for f in cfx]
        ax.plot([f * 100 for f in cfx], mins, ls, marker="o", ms=3, color=c, label=f"{nm.split('：')[0]}（{src}）")
ax.axhline(10, color="#D9A400", ls=":", lw=1.3); ax.axvspan(80, 100, color="#2F9C95", alpha=.07)
ax.invert_xaxis(); ax.set_xlabel("容量因數／可用率（%）"); ax.set_ylabel("2026 年最低備轉容量率（%）"); ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2); ax.set_title("(a) 容量因數折扣下的最低備轉率")
ax = axes[1]
ax.step(OSC.index, OSC["A 黃燈天數"], where="post", color="#6BAED6", lw=2, label="情境 A：黃燈天數（左軸）")
ax.step(OSC.index, OSC["B 黃燈天數"], where="post", color="#08519C", lw=1.5, ls="--", label="情境 B（單機歲修）：黃燈天數（左軸）")
for t_ in base_yd: ax.axvline(t_, color="#F2C200", lw=.8, alpha=.7)
ax.set_ylabel("2026 年黃燈天數（<10%）"); ax.set_ylim(-0.3, max(OSC["A 黃燈天數"].max(), 1) + 1.5)
ax2 = ax.twinx(); ax2.plot(OSC.index, OSC["A 最低備轉率%"], color="#D7263D", lw=1, alpha=.8, label="情境 A：最低備轉率（右軸）")
ax2.plot(OSC.index, OSC["B 最低備轉率%"], color="#8F4556", lw=1, ls=":", label="情境 B：最低備轉率（右軸）"); ax2.axhline(10, color="#D9A400", ls=":", lw=1); ax2.set_ylabel("最低備轉率（%）")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d")); ax.set_xlabel("45 天歲修視窗的開始日（黃色細線＝基準情境的 12 個黃燈日）")
ax.set_title("(b) 單機 45 天歲修視窗掃描（289 個起始日）")
ax = axes[2]
for k_, c, lw in [("基準：2026 實際（無核電，+0 MW）", "#9AA5B1", .8)]:
    ax.plot(T.index, RP[(k_, "實際尖峰")], color=c, lw=lw, label="基準（+0 MW）")
rp_full, _ = outage_run(2 * CAP3); rp_st, _ = outage_run(2 * CAP3 - CAP3 * STAG)
ax.plot(T.index, rp_full, color="#3182BD", lw=.8, alpha=.7, label="情境 B 全年滿載")
ax.plot(T.index, rp_st, color="#08519C", lw=1.1, label="情境 B 春秋錯開歲修")
for a_, b_ in [("2026-03-15", "2026-04-28"), ("2026-10-15", "2026-11-28")]: ax.axvspan(pd.Timestamp(a_), pd.Timestamp(b_), color="#F28C28", alpha=.12)
ax.axhline(10, color="#D9A400", ls="--", lw=1.2, label="黃燈門檻 10%"); ax.set_ylabel("備轉容量率（%）（實際尖峰）"); ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d")); ax.set_title("(c) 情境 B：春秋錯開歲修（橘底＝單機歲修期間）")
plt.suptitle("圖 24　核電可用率與 45 天歲修排程的敏感度（2026 年 333 天，實際尖峰為主）"); savefig("24_nuclear_outage_sensitivity")

# %% [code] save
P.round(1).to_csv(f"{DATA}/test_predictions_2026.csv", encoding="utf-8-sig")
R.round(4).to_csv(f"{DATA}/regression_results.csv", encoding="utf-8-sig")
DF[KM_COLS + ["day_type", "cluster"]].to_csv(f"{DATA}/kmeans_clusters.csv", encoding="utf-8-sig")
F.to_csv(f"{DATA}/features.csv", encoding="utf-8-sig")
NS.round(3).to_csv(f"{DATA}/nuclear_scenarios.csv", encoding="utf-8-sig")
ALT.round(4).to_csv(f"{DATA}/nuclear_alert_results.csv", encoding="utf-8-sig")
wx_out = pd.DataFrame({f"{m}｜{en}": v for (m, en), v in PX.items()}); wx_out.insert(0, "實際", tex.y)
wx_out.round(1).to_csv(f"{DATA}/weather_test_predictions_2026.csv", encoding="utf-8-sig")
RX.round(4).to_csv(f"{DATA}/weather_experiment_results.csv", encoding="utf-8-sig")
TX.round(5).to_csv(f"{DATA}/weather_significance_tests.csv", encoding="utf-8-sig")
CFD.round(3).to_csv(f"{DATA}/nuclear_capacity_factor.csv", encoding="utf-8-sig", index=False)
OSC.round(3).to_csv(f"{DATA}/nuclear_outage_scan.csv", encoding="utf-8-sig")
OB.round(3).to_csv(f"{DATA}/nuclear_outage_cases.csv", encoding="utf-8-sig")
print("已輸出：", ["test_predictions_2026.csv", "regression_results.csv", "kmeans_clusters.csv", "features.csv", "nuclear_scenarios.csv", "nuclear_alert_results.csv",
               "weather_test_predictions_2026.csv", "weather_experiment_results.csv", "weather_significance_tests.csv",
               "nuclear_capacity_factor.csv", "nuclear_outage_scan.csv", "nuclear_outage_cases.csv"])


