"""Build one-hour-ahead PJME datasets. Run: python src/preprocess.py"""
from pathlib import Path
from datetime import datetime, timezone
import json
import hashlib
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / 'data' / 'processed'
RESULTS = ROOT / 'results'
SOURCE = PROCESSED / 'pjme_hourly_clean.csv'
WINDOW = 24
SEED = 42


def require(condition, message):
    if not condition:
        raise ValueError(message)


def make_splits(n, scheme):
    n_pool = int(n * 0.8)
    n_val = n_pool // 10
    n_train = n_pool - n_val
    order = np.arange(n, dtype=np.int64)
    if scheme == 'random':
        order = np.random.default_rng(SEED).permutation(order)
    return {'train': order[:n_train], 'val': order[n_train:n_pool],
            'test': order[n_pool:]}


def input_mask(sample_ids, n_rows):
    # Sample i uses raw rows [i, i+WINDOW); target is row i+WINDOW.
    delta = np.zeros(n_rows + 1, dtype=np.int64)
    np.add.at(delta, sample_ids, 1)
    np.add.at(delta, sample_ids + WINDOW, -1)
    return np.cumsum(delta[:-1]) > 0


def main():
    print('=== PJME preprocessing ===')
    print('Project:', ROOT)
    print('Python:', sys.version.split()[0], '| numpy:', np.__version__, '| pandas:', pd.__version__)
    print('Run time (UTC):', datetime.now(timezone.utc).isoformat())
    df = pd.read_csv(SOURCE)
    require({'timestamp_utc', 'load_mw'}.issubset(df.columns), 'Unexpected clean CSV columns')
    ts = pd.to_datetime(df['timestamp_utc'], utc=True, errors='raise')
    load = pd.to_numeric(df['load_mw'], errors='raise').to_numpy(dtype=np.float64)
    require(len(load) > WINDOW + 10, 'Insufficient data')
    require(ts.notna().all() and ts.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all(), 'UTC sequence must be strictly hourly')
    require(np.isfinite(load).all() and (load > 0).all(), 'Invalid load; rerun data audit')
    # No window uses its own target as an input.
    x = np.lib.stride_tricks.sliding_window_view(load, WINDOW)[:-1]
    y = load[WINDOW:]
    n = len(y)
    require(x.shape == (n, WINDOW), 'Unexpected window shape')
    target_ts = ts.iloc[WINDOW:].dt.strftime('%Y-%m-%dT%H:%M:%SZ').to_numpy(dtype='U20')
    print('Raw rows:', len(load), '| Windows:', n)
    print('X shape:', (n, WINDOW, 1), '| y shape:', (n, 1))
    print('Window length:', WINDOW, '| Seed:', SEED)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary = dict(source=str(SOURCE.relative_to(ROOT)), source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                   window_length=WINDOW, horizon_hours=1, seed=SEED, random_generator='numpy default_rng (PCG64)',
                   raw_rows=len(load), samples=n, standardization='Population mean/std (ddof=0) on unique raw input hours of training windows only; same scaler for X and y', schemes={})
    rows = []
    for scheme in ('chronological', 'random'):
        splits = make_splits(n, scheme)
        combined = np.concatenate(list(splits.values()))
        require(np.array_equal(np.sort(combined), np.arange(n)), 'Split is not a partition')
        if scheme == 'chronological':
            require(splits['train'].max() < splits['val'].min() and splits['val'].max() < splits['test'].min(), 'Chronological split order invalid')
        train_mask = input_mask(splits['train'], len(load))
        fit_values = load[train_mask]
        mean, std = float(fit_values.mean()), float(fit_values.std(ddof=0))
        require(np.isfinite(std) and std > 0, 'Invalid training scale')
        test_ids = splits['test']
        # Count test targets observed as inputs of some training window.
        exposed = int(train_mask[test_ids + WINDOW].sum())
        if scheme == 'chronological':
            require(exposed == 0, 'Future test target leaked into training inputs')
        payload = {'mean': np.array(mean), 'std': np.array(std), 'window_length': np.array(WINDOW), 'seed': np.array(SEED)}
        meta = dict(mean_mw=mean, std_mw=std, scaler_fit_unique_input_hours=len(fit_values),
                    test_targets_seen_in_train_inputs=exposed, test_targets_total=len(test_ids), splits={})
        print('\n---', scheme, '---')
        print(f'Train scaler: mean={mean:.4f} MW, std={std:.4f} MW, unique input hours={len(fit_values)}')
        for name, ids in splits.items():
            X = ((x[ids] - mean) / std).astype(np.float32)[..., None]
            Y = ((y[ids] - mean) / std).astype(np.float32)[:, None]
            require(np.isfinite(X).all() and np.isfinite(Y).all(), 'Nonfinite standardized data')
            payload.update({f'X_{name}': X, f'y_{name}': Y, f'y_{name}_mw': y[ids, None],
                            f'idx_{name}': ids, f'time_{name}': target_ts[ids]})
            info = dict(samples=len(ids), first_target_utc=target_ts[ids.min()].item(), last_target_utc=target_ts[ids.max()].item())
            meta['splits'][name] = info
            rows.append(dict(scheme=scheme, split=name, **info))
            print(f'{name:5s}: {len(ids):6d} | X={X.shape} | y={Y.shape} | {info["first_target_utc"]} to {info["last_target_utc"]}')
        print(f'Test targets appearing in train inputs: {exposed}/{len(test_ids)}')
        np.savez_compressed(PROCESSED / f'{scheme}.npz', **payload)
        summary['schemes'][scheme] = meta
    pd.DataFrame(rows).to_csv(RESULTS / 'split_summary.csv', index=False)
    (RESULTS / 'preprocess_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('\nSaved: data/processed/chronological.npz, data/processed/random.npz')
    print('Saved: results/split_summary.csv, results/preprocess_summary.json')
    print('PREPROCESSING: PASS')


if __name__ == '__main__':
    main()
