"""B1: one-hour persistence and ordinary least squares on the V1.0 split.
Run from project root: python src/b1_strong_baselines.py
No changes to V1.0 data, models, or results. CPU only.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[1]
V1_RUN = 'full_20261229T092755022582Z'
WINDOW = 24
V1_MODELS = ['Persistence', 'KNN', 'MLP', 'LSTM']


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def score(y, p):
    e = p - y
    require(e.shape == y.shape and np.isfinite(e).all(), 'Invalid prediction')
    return dict(n=int(len(y)), mae_mw=float(np.abs(e).mean()),
                rmse_mw=float(np.sqrt(np.mean(e**2))), bias_mw=float(e.mean()))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--v1-run', type=Path, default=ROOT / 'results' / 'experiments' / V1_RUN,
                    help='Folder of the original full experiment (not smoke test)')
    args = ap.parse_args()
    prior = args.v1_run.resolve()
    raw_path = ROOT / 'data' / 'processed' / 'pjme_hourly_clean.csv'
    npz_path = ROOT / 'data' / 'processed' / 'chronological.npz'
    print('=== B1: stronger baselines ===', flush=True)
    print('Project:', ROOT)
    print('Python:', sys.version.split()[0], '| sklearn:', sklearn.__version__)
    print('Reference run:', prior)
    cfg = json.loads((prior / 'run_config.json').read_text(encoding='utf-8'))
    require(cfg['mode'] == 'full' and cfg['window'] == WINDOW and cfg['seed'] == 42,
            'Expected original full run with window=24 and seed=42')
    df = pd.read_csv(raw_path)
    times = pd.to_datetime(df['timestamp_utc'], utc=True, errors='raise')
    raw = df['load_mw'].to_numpy(dtype=np.float64)
    require(len(raw) == 43824 and np.isfinite(raw).all() and (raw > 0).all(), 'Invalid source data')
    require(times.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all(), 'Non-hourly UTC data')
    x = np.lib.stride_tricks.sliding_window_view(raw, WINDOW)[:-1]
    y = raw[WINDOW:]
    ts = times.iloc[WINDOW:].dt.strftime('%Y-%m-%dT%H:%M:%SZ').to_numpy(dtype='U20')
    with np.load(npz_path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    require(int(d['window_length']) == WINDOW and int(d['seed']) == 42, 'NPZ configuration mismatch')
    mean, std = float(d['mean']), float(d['std'])
    require(np.isfinite([mean, std]).all() and std > 0, 'Invalid scaler')
    bounds = {'train': (0,31536), 'val': (31536,35040), 'test': (35040,43800)}
    for name, (a,b) in bounds.items():
        ix = d[f'idx_{name}']
        require(np.array_equal(ix, np.arange(a,b)), f'{name} index mismatch')
        require(np.array_equal(y[ix], d[f'y_{name}_mw'].ravel()), f'{name} target mismatch')
        require(np.array_equal(ts[ix], d[f'time_{name}']), f'{name} timestamp mismatch')
        require(d[f'X_{name}'].shape == (len(ix), WINDOW, 1) and
                np.allclose(d[f'X_{name}'][...,0], (x[ix]-mean)/std, atol=1e-6, rtol=1e-6),
                f'{name} standardized inputs mismatch')
    # Original preprocessing fits scaler on unique raw input hours of train windows.
    unique_train_inputs = raw[:bounds['train'][1]+WINDOW-1]
    require(np.isclose(mean, unique_train_inputs.mean(), rtol=0, atol=1e-7) and
            np.isclose(std, unique_train_inputs.std(), rtol=0, atol=1e-7), 'Training scaler mismatch')
    tr, te = d['idx_train'], d['idx_test']
    actual = y[te]
    print(f'Train / val / test: {len(tr)} / {len(d["idx_val"])} / {len(te)}')
    print('Test UTC:', ts[te[0]], 'to', ts[te[-1]])
    # Recompute all original chronological scores; never mix smoke or random results.
    old_metrics = pd.read_csv(prior / 'metrics.csv')
    predictions = {}
    source_hashes = {}
    for name in V1_MODELS:
        pfile = prior / f'predictions_chronological_{name}.csv'
        p = pd.read_csv(pfile).sort_values('sample_id')
        require(np.array_equal(p['sample_id'].to_numpy(), te), f'{name} test indices mismatch')
        pt = pd.to_datetime(p['timestamp_utc'], utc=True).dt.strftime('%Y-%m-%dT%H:%M:%SZ').to_numpy()
        require(np.array_equal(pt, ts[te]), f'{name} timestamps mismatch')
        require(np.array_equal(p['actual_mw'].to_numpy(), actual), f'{name} actual values mismatch')
        pred = p['predicted_mw'].to_numpy(dtype=np.float64)
        m = score(actual, pred)
        ref = old_metrics[(old_metrics['scheme']=='chronological') & (old_metrics['model']==name)]
        require(len(ref)==1 and all(np.isclose(float(ref.iloc[0][k]), v, atol=1e-6, rtol=0) for k,v in m.items()),
                f'{name} original metrics mismatch')
        predictions[name] = pred
        source_hashes[name] = sha(pfile)
    require(np.array_equal(predictions['Persistence'], x[te,0]), 'Original 24h persistence mismatch')
    print('V1 predictions and test alignment: PASS')
    # New baseline 1: last known load (one hour before target).
    predictions['Persistence_1h'] = x[te,-1].copy()
    # New baseline 2: OLS in the SAME training-only standardized coordinates.
    # The validation set is not used for this fixed, unregularized model.
    model = LinearRegression(fit_intercept=True)
    model.fit((x[tr]-mean)/std, (y[tr]-mean)/std)
    predictions['LinearRegression'] = model.predict((x[te]-mean)/std)*std+mean
    peak = np.zeros(len(te), dtype=bool)
    peak[np.lexsort((te,-actual))[:(len(te)+9)//10]] = True
    order = ['Persistence', 'Persistence_1h', 'LinearRegression', 'KNN', 'MLP', 'LSTM']
    rows, peaks = [], []
    print('\nModel                  MAE (MW)    RMSE (MW)    Bias (MW)')
    for name in order:
        p = predictions[name]
        m = score(actual,p)
        rows.append(dict(model=name, source='B1' if name not in V1_MODELS else 'V1', **m))
        peaks.append(dict(model=name, **score(actual[peak],p[peak])))
        print(f'{name:20s} {m["mae_mw"]:11.2f} {m["rmse_mw"]:12.2f} {m["bias_mw"]:12.2f}')
    ref = rows[2]; lstm = rows[-1]
    gain = {k: 100*(ref[k]-lstm[k])/ref[k] for k in ['mae_mw','rmse_mw']}
    print(f'Linear -> LSTM improvement: MAE={gain["mae_mw"]:.2f}% | RMSE={gain["rmse_mw"]:.2f}%')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out = ROOT / 'results' / 'extensions' / ('B1_'+stamp)
    out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(rows).to_csv(out/'metrics_b1.csv', index=False)
    pd.DataFrame(peaks).to_csv(out/'peak_metrics_b1.csv', index=False)
    for name in ['Persistence_1h','LinearRegression']:
        p = predictions[name]
        pd.DataFrame(dict(sample_id=te,timestamp_utc=ts[te],actual_mw=actual,
                          predicted_mw=p,error_mw=p-actual,is_peak=peak)).to_csv(out/f'predictions_{name}.csv',index=False)
    pd.DataFrame({'lag_hours':np.arange(24,0,-1), 'weight':model.coef_}).to_csv(out/'linear_coefficients.csv',index=False)
    meta = dict(experiment='B1', utc=stamp, python=sys.version.split()[0], numpy=np.__version__,
                pandas=pd.__version__, sklearn=sklearn.__version__, window=WINDOW, horizon_hours=1,
                seed_of_original_split=42, split='chronological', train=len(tr), val=len(d['idx_val']), test=len(te),
                test_start_utc=str(ts[te[0]]), test_end_utc=str(ts[te[-1]]), train_mean_mw=mean, train_std_mw=std,
                ols_fit_intercept=True, ols_intercept_standardized=float(model.intercept_),
                ols_intercept_mw=float(mean+std*model.intercept_-mean*model.coef_.sum()),
                ols_rank=int(model.rank_), ols_parameters=25, ols_fit='train only; no hyperparameter selection',
                peak_definition='top ceil(10%) of actual test loads; ties by sample_id', peak_n=int(peak.sum()),
                peak_min_mw=float(actual[peak].min()), prior_run=prior.name,
                raw_sha256=sha(raw_path), npz_sha256=sha(npz_path),
                prior_npz_sha256=cfg.get('data_sha256',{}).get('chronological'),
                prior_prediction_sha256=source_hashes, prior_metrics_sha256=sha(prior/'metrics.csv'),
                lstm_relative_gain_vs_ols_pct=gain,
                evaluation_note='Previously observed 2025 benchmark; supplementary comparison, not independent confirmation')
    (out/'run_config_b1.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('\nSaved:',out)
    print('B1: PASS')


if __name__=='__main__':
    main()
