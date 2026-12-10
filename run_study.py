"""Topic 1: dated Taiwan power observations; preregistered chronological design.
Default dataset uses 24TW's daily maximum of reported hourly samples, not the
official instantaneous maximum. The separate official extract tests arithmetic.
"""
import argparse, calendar, json, os, re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parent
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--input',type=Path,default=ROOT/'data/observed_daily.csv',help='Normalized CSV: date,peak_mw,reserve_pct,source')
ap.add_argument('--official-check',type=Path,default=ROOT/'data/official_check.csv')
ap.add_argument('--output',type=Path,default=ROOT/'output')
args=ap.parse_args()
out=args.output
out.mkdir(parents=True,exist_ok=True)
incoming=pd.read_csv(args.input)
incoming['date']=pd.to_datetime(incoming['date'],format='%Y-%m-%d',errors='raise')
for c in ['peak_mw','reserve_pct']:
    incoming[c]=pd.to_numeric(incoming[c],errors='raise')
if incoming['date'].duplicated().any(): raise ValueError('Duplicate dates: verify upstream before deduplication.')
if not incoming['peak_mw'].dropna().between(10000,70000).all(): raise ValueError('Check peak units: input requires MW.')
if not incoming['reserve_pct'].dropna().between(0,100).all(): raise ValueError('Check reserve rates: input requires percent.')
# Select full-month window. Reindex first so shift(7) means 7 calendar days,
# even across source omissions. No filling target or missing historical readings.
start,end=pd.Timestamp('2024-07-01'),pd.Timestamp('2026-11-30')
raw=incoming.set_index('date').sort_index().reindex(pd.date_range(start,end,freq='D',name='date'))
raw.to_csv(out/'daily_clean.csv',float_format='%.4f')
frame=raw[['peak_mw']].copy()
for lag in [1,7,14]:
    frame[f'lag_{lag}_mw']=raw['peak_mw'].shift(lag)
frame['past_7_mean_mw']=raw['peak_mw'].shift(1).rolling(7,min_periods=7).mean()
phase=2*np.pi*(frame.index.dayofyear-1)/365.25
frame['year_sin']=np.sin(phase);frame['year_cos']=np.cos(phase)
for i in range(1,7):
    frame[f'weekday_{i}']=(frame.index.dayofweek==i).astype(int)
continuous=['lag_1_mw','lag_7_mw','lag_14_mw','past_7_mean_mw','year_sin','year_cos']
features=continuous+[f'weekday_{i}' for i in range(1,7)]
usable=frame.dropna(subset=['peak_mw']+features)
train=usable.loc[:'2025-12-31']; valid=usable.loc['2026-01-01':'2026-04-30']; test=usable.loc['2026-05-01':]
if min(len(train),len(valid),len(test))<45: raise ValueError('Too few matched observations for the fixed time split; do not report scores.')
def fit_knn(k,x):
    prep=ColumnTransformer([('continuous',StandardScaler(),continuous)],remainder='passthrough')
    return make_pipeline(prep,KNeighborsRegressor(n_neighbors=k)).fit(x[features],x.peak_mw)
def linear(x):return LinearRegression().fit(x[features],x.peak_mw)
def values(x,p):
    return {'mae_mw':mean_absolute_error(x,p),'rmse_mw':np.sqrt(mean_squared_error(x,p)),'r2':r2_score(x,p)}
k_result={k:mean_absolute_error(valid.peak_mw,fit_knn(k,train).predict(valid[features])) for k in [3,5,9,15,25,51]}
best_k=min(k_result,key=k_result.get)
pretest=pd.concat([train,valid])
preds=pd.DataFrame({'actual_mw':test.peak_mw,'weekly':test.lag_7_mw,
                    'linear':linear(pretest).predict(test[features]),
                    'knn':fit_knn(best_k,pretest).predict(test[features])})
preds.to_csv(out/'predictions.csv',float_format='%.4f')
met={k:values(preds.actual_mw,preds[k]) for k in ['weekly','linear','knn']}
monthly=pd.DataFrame({k:(preds[k]-preds.actual_mw).abs().groupby(preds.index.to_period('M')).mean() for k in met})
monthly.to_csv(out/'monthly_mae.csv',float_format='%.3f')
corr=train[['peak_mw']+features].corr()['peak_mw'].drop('peak_mw')
corr.to_csv(out/'train_correlations.csv',header=['pearson_r'],float_format='%.5f')
std=train[continuous].std(ddof=0)
pd.DataFrame({'mean':train[continuous].mean(),'scale':std}).to_csv(out/'train_scaling.csv',float_format='%.5f')
# Sensitivity analysis uses only the official same-definition pairs, not the proxy peak.
official=pd.read_csv(args.official_check,parse_dates=['date']).set_index('date').sort_index()
assert np.allclose(official.official_supply_mw-official.official_peak_mw,official.official_reserve_mw,atol=.001)
assert np.max(np.abs(100*official.official_reserve_mw/official.official_peak_mw-official.official_reserve_pct))<.01
compare=official.join(raw[['peak_mw','reserve_pct']]).rename(columns={'peak_mw':'hourly_proxy_mw','reserve_pct':'reproduced_reserve_pct'})
compare['proxy_minus_official_mw']=compare.hourly_proxy_mw-compare.official_peak_mw
compare.to_csv(out/'official_crosscheck.csv',float_format='%.4f')
scenario=official[['official_supply_mw','official_peak_mw','official_reserve_pct']].copy()
sc_stats=[]
for add in [0,450,900]:
    col=f'add_{add}mw_reserve_pct'
    scenario[col]=100*(scenario.official_supply_mw+add-scenario.official_peak_mw)/scenario.official_peak_mw
    sc_stats.append(dict(add_mw=add,median_pct=scenario[col].median(),
                         below_10=int((scenario[col]<10).sum()),
                         min_pct=scenario[col].min(),max_pct=scenario[col].max(),
                         median_change_pp=(scenario[col]-scenario['add_0mw_reserve_pct']).median()))
scenario.to_csv(out/'scenarios_official_sample.csv',float_format='%.4f')
summary={'archive_n':int(len(incoming)),'calendar_n':int(len(raw)),'observed_n':int(raw.peak_mw.count()),
         'missing_dates':raw.index[raw.peak_mw.isna()].strftime('%Y-%m-%d').tolist(),
         'dropped_n':int(len(raw)-len(usable)),
         'train_n':len(train),'valid_n':len(valid),'test_n':len(test),
         'k':best_k,'valid_mae_by_k':k_result,'scores':met,
         'correlations':corr.to_dict(),'scaling_sd':std.to_dict(),'scenarios':sc_stats,
         'official_n':len(official),'crosscheck_n':int(compare.proxy_minus_official_mw.count()),
         'crosscheck_mae_mw':float(compare.proxy_minus_official_mw.abs().mean()),
         'crosscheck_min_mw':float(compare.proxy_minus_official_mw.min()),
         'crosscheck_max_mw':float(compare.proxy_minus_official_mw.max()),
         'examples':scenario.reset_index().assign(date=lambda x:x.date.dt.strftime('%Y-%m-%d')).sort_values('official_reserve_pct').head(2).to_dict(orient='records')}
(out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelcolor':'#33445B','text.color':'#172842','savefig.facecolor':'white'})
colors={'actual_mw':'#172842','weekly':'#8492A7','linear':'#008D84','knn':'#E2913F'}
name={'actual_mw':'Observed (hourly maximum)','weekly':'Same day last week','linear':'Linear regression','knn':f'KNN (k={best_k})'}
fig,ax=plt.subplots(figsize=(10,3.15),layout='constrained')
ax.plot(raw.index,raw.peak_mw/1000,color='#487A8C',lw=.8)
ax.axvspan(pd.Timestamp('2026-01-01'),pd.Timestamp('2026-04-30'),color='#E2913F',alpha=.18,label='Validation')
ax.axvspan(pd.Timestamp('2026-05-01'),end,color='#008D84',alpha=.13,label='Test')
ax.axvline(pd.Timestamp('2025-05-17'),color='#8F4556',ls='--',lw=1.2,label='Nuclear Unit 2 shutdown')
ax.set(ylabel='Daily maximum, GW');ax.grid(axis='y',alpha=.2);ax.legend(loc='lower right',frameon=False,ncol=3,fontsize=8)
fig.savefig(out/'coverage.png',dpi=180);plt.close(fig)
shown=preds.loc['2026-08-01':'2026-09-15']
fig,ax=plt.subplots(figsize=(10,3.5),layout='constrained')
for k in ['actual_mw','weekly','linear','knn']:
    ax.plot(shown.index,shown[k]/1000,color=colors[k],label=name[k],ls='--' if k=='weekly' else '-',lw=1.8 if k=='actual_mw' else 1.05)
ax.set(ylabel='Daily maximum, GW');ax.grid(axis='y',alpha=.2);ax.legend(loc='lower left',frameon=True,ncol=2,fontsize=8)
fig.savefig(out/'predictions.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(8.5,2.65),layout='constrained')
keys=['weekly','linear','knn']; bv=[met[k]['mae_mw'] for k in keys]
bars=ax.barh([name[k] for k in keys],bv,color=[colors[k] for k in keys],height=.61)
ax.bar_label(bars,fmt='%.0f MW',padding=6);ax.set_xlim(0,max(bv)*1.2);ax.invert_yaxis();ax.set_xlabel('Mean absolute error (MW)');ax.grid(axis='x',alpha=.18)
fig.savefig(out/'mae.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(8.5,3.1),layout='constrained')
x=np.arange(len(scenario))
for add,c in zip([0,450,900],['#647748','#008D84','#E2913F']):
    ax.scatter(x,scenario[f'add_{add}mw_reserve_pct'],color=c,label=f'+{add} MW',s=30)
ax.set_xticks(x,scenario.index.strftime('%m/%d'),rotation=35);ax.set_ylabel('Reserve margin (%)')
ax.axhline(10,color='#9B4357',ls='--',lw=1,label='Analysis threshold (10%)')
ax.grid(axis='y',alpha=.18);ax.legend(loc='upper left',ncol=2,frameon=True,fontsize=8)
fig.savefig(out/'scenario.png',dpi=180);plt.close(fig)
print(json.dumps(summary,ensure_ascii=False,indent=2))
