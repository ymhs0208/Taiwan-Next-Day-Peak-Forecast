"""Predict the next Taiwan calendar day's instantaneous peak using an official CSV."""
import argparse
import json
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def predict(path: Path, as_of: date) -> dict:
    records = pd.read_csv(path, dtype={'date': str})
    if 'date' not in records or ('peak_mw' in records) == ('official_peak_kw' in records):
        raise ValueError('CSV 需有 date，及 peak_mw 或 official_peak_kw 其中一欄。')
    if not records.date.str.fullmatch(r'\d{4}-\d{2}-\d{2}').fillna(False).all():
        raise ValueError('日期須使用 YYYY-MM-DD。')
    dates = pd.to_datetime(records.date, format='%Y-%m-%d')
    if dates.duplicated().any():
        raise ValueError('CSV 有重複日期。')
    end = pd.Timestamp(as_of)
    # 28 training targets need seven earlier days for lag 7, so use 35 days.
    history = pd.date_range(end=end, periods=35, freq='D')
    if 'official_peak_kw' in records:
        s = pd.Series(pd.to_numeric(records.official_peak_kw).to_numpy() / 1000, index=dates)
    else:
        s = pd.Series(pd.to_numeric(records.peak_mw).to_numpy(), index=dates)
    s = s.reindex(history)
    valid = s.between(10000, 70000)
    if not valid.all():
        bad = s.index[~valid].strftime('%Y-%m-%d').tolist()
        raise ValueError('缺少或無效的尖峰負載（應為 MW）：' + ', '.join(bad))
    target = end + pd.Timedelta(days=1)
    y = s.reindex(history.append(pd.DatetimeIndex([target])))
    f = pd.DataFrame({'lag1': y.shift(1), 'lag7': y.shift(7)})
    for i in range(6):
        f[f'day{i}'] = (f.index.dayofweek == i).astype(int)
    training = history[7:]
    model = LinearRegression().fit(f.loc[training], y.loc[training])
    value = float(model.predict(f.loc[[target]])[0])
    if not np.isfinite(value) or not 10000 <= value <= 70000:
        raise ValueError('模型輸出超出合理範圍，請檢查輸入資料。')
    return {
        'timezone': 'Asia/Taipei',
        'as_of': as_of.isoformat(),
        'forecast_for': target.date().isoformat(),
        'predicted_peak_mw': round(value, 2),
        'previous_day_baseline_mw': round(float(f.loc[target, 'lag1']), 2),
        'previous_week_baseline_mw': round(float(f.loc[target, 'lag7']), 2),
        'training_days': len(training),
        'method': 'linear_rolling28',
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path, help='台電已確認的每日瞬時尖峰 CSV')
    p.add_argument('--as-of', type=date.fromisoformat,
                   help='已確認的最後觀測日；預設台灣今天，缺值即停止。')
    a = p.parse_args()
    today = datetime.now(ZoneInfo('Asia/Taipei')).date()
    as_of = a.as_of if a.as_of is not None else today
    try:
        if as_of > today:
            raise ValueError('最後觀測日不能在未來。')
        output = predict(a.input, as_of)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
