"""Audit five PJME hourly-load CSVs. Run from the project with python src/check_data.py."""
from pathlib import Path
import hashlib
import json
import sys
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
PROCESSED = ROOT / 'data' / 'processed'
RESULTS = ROOT / 'results'
TIME = 'datetime_beginning_utc'
LOCAL = 'datetime_beginning_ept'
LOAD = 'estimated_load_hourly'
AREA = 'load_area'
YEARS = range(2021, 2026)
FMT = '%m/%d/%Y %I:%M:%S %p'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    print('=== PJME data audit ===')
    print('Project:', ROOT)
    print('Python:', sys.version.split()[0], '| pandas:', pd.__version__)
    print('Run time (UTC):', datetime.now(timezone.utc).isoformat())
    frames, stats = [], []
    for year in YEARS:
        path = RAW / f'PJME_{year}.csv'
        df = pd.read_csv(path, encoding='utf-8-sig')
        require({TIME, LOCAL, LOAD, AREA}.issubset(df.columns), f'{path.name}: missing required columns')
        raw_missing = int(df.isna().sum().sum())
        ts = pd.to_datetime(df[TIME], format=FMT, utc=True, errors='raise')
        local = pd.to_datetime(df[LOCAL], format=FMT, errors='raise')
        load = pd.to_numeric(df[LOAD], errors='coerce')
        require(df[AREA].eq('PJME').fillna(False).all(), f'{path.name}: non-PJME or missing region')
        require(ts.notna().all(), f'{path.name}: missing UTC timestamps')
        require(np.isfinite(load.to_numpy(dtype=float, na_value=np.nan)).all(), f'{path.name}: missing/invalid load')
        require((load > 0).all(), f'{path.name}: nonpositive load')
        expected = pd.date_range(f'{year}-01-01', f'{year+1}-01-01', freq='h', inclusive='left', tz='America/New_York').tz_convert('UTC')
        actual = pd.DatetimeIndex(ts).sort_values()
        dup = int(ts.duplicated().sum())
        missing_hours = len(expected.difference(actual))
        extra_hours = len(actual.difference(expected))
        stats.append(dict(year=year, rows=len(df), expected_hours=len(expected), raw_missing_cells=raw_missing,
                          utc_duplicates=dup, missing_hours=missing_hours, extra_hours=extra_hours,
                          ept_duplicates=int(local.duplicated().sum()), load_min_mw=float(load.min()),
                          load_mean_mw=float(load.mean()), load_max_mw=float(load.max()),
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        print(f'{year}: rows={len(df)}, missing cells={raw_missing}, UTC duplicates={dup}, missing hours={missing_hours}, extra hours={extra_hours}, min/mean/max MW={load.min():.2f}/{load.mean():.2f}/{load.max():.2f}')
        require(raw_missing == 0 and dup == 0 and missing_hours == 0 and extra_hours == 0,
                f'{path.name}: audit failed; inspect source data before preprocessing')
        frames.append(pd.DataFrame({'timestamp_utc': ts, 'load_mw': load}))
    data = pd.concat(frames, ignore_index=True).sort_values('timestamp_utc').reset_index(drop=True)
    require(not data.timestamp_utc.duplicated().any(), 'Duplicate UTC timestamps across files')
    require(data.timestamp_utc.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all(), 'Non-hourly interval across files')
    n = len(data)
    summary = dict(rows=n, utc_start=data.timestamp_utc.iloc[0].isoformat(), utc_end=data.timestamp_utc.iloc[-1].isoformat(),
                   raw_missing_cells=sum(x['raw_missing_cells'] for x in stats), utc_duplicates=0, missing_hours=0,
                   load_min_mw=float(data.load_mw.min()), load_mean_mw=float(data.load_mw.mean()), load_max_mw=float(data.load_mw.max()),
                   window_length=24, possible_windows=n-24, interpolation_applied=False, annual=stats)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    data.to_csv(PROCESSED / 'pjme_hourly_clean.csv', index=False)
    pd.DataFrame(stats).drop(columns='sha256').to_csv(RESULTS / 'data_audit_by_year.csv', index=False)
    (RESULTS / 'data_audit.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('--- Combined data ---')
    print('UTC start:', summary['utc_start'])
    print('UTC end:  ', summary['utc_end'])
    print('Total rows:', n)
    print('Missing cells / UTC duplicates / missing hours: 0 / 0 / 0')
    print(f"Load min/mean/max (MW): {summary['load_min_mw']:.2f}/{summary['load_mean_mw']:.2f}/{summary['load_max_mw']:.2f}")
    print('Possible 24-hour windows:', n-24)
    print('Interpolation applied: False')
    print('Saved: data/processed/pjme_hourly_clean.csv')
    print('Saved: results/data_audit_by_year.csv, results/data_audit.json')
    print('DATA AUDIT: PASS')


if __name__ == '__main__':
    main()
