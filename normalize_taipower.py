"""Optional: convert a manually downloaded official #19995 CSV to run_study input."""
import argparse,re,unicodedata
import pandas as pd
URL='https://data.gov.tw/dataset/19995'
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('source'); p.add_argument('output')
a=p.parse_args()
for encoding in ('utf-8-sig','cp950'):
    try:
        df=pd.read_csv(a.source,encoding=encoding,dtype=str);break
    except UnicodeDecodeError:continue
else:raise ValueError('無法辨識 CSV 編碼。')
def norm(x):return re.sub(r'\s+','',unicodedata.normalize('NFKC',str(x)))
def get(pattern):
    matches=[c for c in df if re.search(pattern,norm(c),re.I)]
    if len(matches)!=1:raise ValueError(f'需要唯一欄位 {pattern}，找到 {matches}')
    return matches[0]
d=get(r'^日期');peak=get(r'^(?:系統)?(?:瞬時)?尖峰負載');res=get(r'^備轉容量率')
u=norm(peak)
if '萬瓩' in u or '萬kW' in u: mult=10
elif 'MW' in u.upper(): mult=1
elif '瓩' in u or 'KW' in u.upper(): mult=.001
else: raise ValueError(f'尖峰負載單位不明：{peak}')
def date(x):
    v=norm(x)
    if re.fullmatch(r'\d{7,8}',v): y,m,dd=int(v[:-4]),int(v[-4:-2]),int(v[-2:])
    else:
        ma=re.fullmatch(r'(\d{2,4})[./-](\d{1,2})[./-](\d{1,2})',v)
        if not ma: raise ValueError(f'未知日期格式：{v}')
        y,m,dd=map(int,ma.groups())
    return pd.Timestamp(y+1911 if y<1911 else y,m,dd)
def num(s):
    return pd.to_numeric(s.str.replace(',','',regex=False).str.replace('%','',regex=False)
                         .replace({'-':None,'--':None,'':None}),errors='raise')
out=pd.DataFrame({'date':df[d].map(date),'peak_mw':num(df[peak])*mult,'reserve_pct':num(df[res]),'source':URL})
if out.date.duplicated().any():raise ValueError('原始日期重複，不自動覆蓋。')
out.sort_values('date').to_csv(a.output,index=False)
print(f'{len(out)} 筆；{out.date.min().date()} 至 {out.date.max().date()}')
