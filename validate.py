"""Supplementary checks for the Taiwan day-ahead peak load study."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
ap=argparse.ArgumentParser()
ap.add_argument('--proxy',type=Path,help='Optional normalized CSV with date,peak_mw. Use the original research series only if you have access.')
ap.add_argument('--base',type=Path,help='Optional original run_study.py predictions.csv for matching proxy-series scores')
ap.add_argument('--out',type=Path,default=Path('validation'))
ap.add_argument('--official',type=Path,default=Path(__file__).resolve().parent/'data/official_2025_aug_nov.csv')
a=ap.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
def read(path,column):
    s=pd.read_csv(path,index_col='date',parse_dates=True)[column].sort_index()
    if s.index.has_duplicates: raise ValueError('Dates must be unique')
    return s.asfreq('D')
def scores(y,p):
    e=p-y
    return dict(n=len(e),mae=float(e.abs().mean()),mape=float((e.abs()/y).mean()*100),
                bias=float(e.mean()),within_5=int((e.abs()/y<=.05).sum()))
def comp(s,target):
    a1=pd.DataFrame({'y':s,'lag1':s.shift(1),'lag7':s.shift(7)})
    for i in range(6): a1['day'+str(i)]=(s.index.dayofweek==i).astype(int)
    f=a1.dropna()
    train=f.loc[:'2025-09-30'];test=f.loc['2025-10-01':]
    assert len(train)==54 and len(test)==61 and train.index.max()<test.index.min()
    cols=list(f.columns[1:])
    q=pd.DataFrame({'yesterday':test.lag1,'weekly':test.lag7},index=test.index)
    q['linear']=LinearRegression().fit(train[cols],train.y).predict(test[cols])
    q['knn5']=make_pipeline(StandardScaler(),KNeighborsRegressor(5)).fit(train[cols],train.y).predict(test[cols])
    # Exploratory alternative; fixed 28-day lookback, selected as a design, not tuned.
    q['linear_rolling28']=[float(LinearRegression().fit(z[cols],z.y).predict(test.loc[[t],cols])[0])
                            for t in test.index for z in [f.loc[f.index<t].tail(28)]]
    out={}
    for grp in ['2025-10','2025-11','all']:
        xx=q if grp=='all' else q.loc[grp]
        out[grp]={c:scores(test.loc[xx.index,'y'],xx[c]) for c in xx}
    if target=='official':q.assign(actual=test.y).to_csv(a.out/'official_test_predictions.csv',float_format='%.5f')
    return out
official=read(a.official,'official_peak_kw')/1000
assert len(official)==122 and official.notna().all() and official.index[[0,-1]].strftime('%Y-%m-%d').tolist()==['2025-08-01','2025-11-30']
report={'official':comp(official,'official')}
if a.proxy:
    proxy=read(a.proxy,'peak_mw')
    aligned=proxy.reindex(official.index); assert aligned.notna().all()
    e=aligned-official
    report['same_dates']={'n':len(e),'mae':float(e.abs().mean()),'bias':float(e.mean()),'above':int((e>0).sum())}
    report['proxy_same_protocol']=comp(aligned,'proxy')
    if a.base:
        d=pd.read_csv(a.base,index_col='date',parse_dates=True);d['yesterday']=proxy.shift(1).reindex(d.index)
        assert d.notna().all().all() and np.allclose(d.actual_mw,proxy.reindex(d.index))
        full=pd.DataFrame({'y':proxy,'lag1':proxy.shift(1),'lag7':proxy.shift(7),'lag14':proxy.shift(14),'lag7mean':proxy.shift(1).rolling(7).mean()})
        features=list(full.columns[1:]);full=full.loc['2024-07-15':'2026-11-30'].dropna()
        pre=full.loc[:'2026-04-30'];toscore=full.reindex(d.index); assert toscore.notna().all().all()
        d['linear_without_calendar']=LinearRegression().fit(pre[features],pre.y).predict(toscore[features])
        report['original_proxy']={'all':{k:scores(d.actual_mw,d[k]) for k in d.columns if k!='actual_mw'}}
        report['original_proxy']['by_month']={month:{k:scores(z.actual_mw,z[k]) for k in d.columns if k!='actual_mw'} for month,z in d.groupby(d.index.strftime('%Y-%m'))}
(a.out/'validation.json').write_text(json.dumps(report,indent=2))
for k, x in report.items():
    print(k,{m:round(v['mae']) for m,v in x['all'].items()} if 'all' in x else x)
