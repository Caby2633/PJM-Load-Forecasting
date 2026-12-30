"""PJM-LSTM experiments. Run from project root: python src/train_experiments.py
Use --smoke-test for a small, separate pipeline check (not report results).
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.neighbors import KNeighborsRegressor
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
BATCH = 64
LR = 1e-3
EPOCHS = 30
PATIENCE = 5
WINDOW = 24


class LSTMRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=32, num_layers=1, batch_first=True)
        self.output = nn.Linear(32, 1)

    def forward(self, x):
        sequence, _ = self.lstm(x)
        return self.output(sequence[:, -1, :])


class MLPRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(WINDOW, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x)


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def load_data(scheme, smoke):
    path = ROOT / 'data' / 'processed' / f'{scheme}.npz'
    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    assert int(d['window_length']) == WINDOW and int(d['seed']) == SEED
    assert float(d['std']) > 0
    for name, limit in [('train', 512), ('val', 128), ('test', 128)]:
        x, y = d[f'X_{name}'], d[f'y_{name}']
        assert x.shape == (len(y), WINDOW, 1) and y.shape == (len(y), 1)
        assert np.isfinite(x).all() and np.isfinite(y).all()
        assert np.allclose(y.astype(np.float64) * float(d['std']) + float(d['mean']), d[f'y_{name}_mw'], atol=0.01, rtol=0)
        if smoke:
            for key in [f'X_{name}', f'y_{name}', f'y_{name}_mw', f'idx_{name}', f'time_{name}']:
                d[key] = d[key][:limit]
    return d, hashlib.sha256(path.read_bytes()).hexdigest()


def make_loader(x, y, shuffle=False):
    generator = torch.Generator().manual_seed(SEED)
    return DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=BATCH,
                      shuffle=shuffle, num_workers=0, generator=generator)


def train_neural(model_class, d, device, epochs, tag, out, models):
    set_seed()
    model = model_class().to(device)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'\n{tag}: parameters={params}', flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    train = make_loader(d['X_train'], d['y_train'], True)
    val = make_loader(d['X_val'], d['y_val'])
    best, best_epoch, stale = float('inf'), 0, 0
    history = []
    checkpoint = models / f'{tag}.pt'
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for x, y in train:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total += float(loss.detach().item()) * len(x)
        train_mse = total / len(train.dataset)
        model.eval()
        total = 0.0
        with torch.no_grad():
            for x, y in val:
                x, y = x.to(device), y.to(device)
                total += float(criterion(model(x), y).item()) * len(x)
        val_mse = total / len(val.dataset)
        if not np.isfinite([train_mse, val_mse]).all():
            raise RuntimeError('Nonfinite loss')
        history.append(dict(epoch=epoch, train_mse=train_mse, val_mse=val_mse))
        print(f'  epoch {epoch:02d}/{epochs} | train MSE={train_mse:.6f} | val MSE={val_mse:.6f}', flush=True)
        if val_mse < best:
            best, best_epoch, stale = val_mse, epoch, 0
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, checkpoint)
        else:
            stale += 1
            if stale >= PATIENCE:
                print('  Early stopping', flush=True)
                break
    pd.DataFrame(history).to_csv(out / f'history_{tag}.csv', index=False)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    model.eval()
    preds = []
    with torch.no_grad():
        for x, _ in make_loader(d['X_test'], d['y_test']):
            preds.append(model(x.to(device)).cpu().numpy())
    pred = np.concatenate(preds).astype(np.float64).ravel() * float(d['std']) + float(d['mean'])
    return pred, dict(parameters=params, epochs_run=len(history), best_epoch=best_epoch, best_val_mse=best)


def metrics(y, pred):
    err = pred - y
    return dict(n=len(y), mae_mw=float(np.abs(err).mean()), rmse_mw=float(np.sqrt(np.square(err).mean())), bias_mw=float(err.mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke-test', action='store_true', help='Small subset, one epoch, separate output; NOT report results')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA not available')
    if device.type == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run = ('smoke_' if args.smoke_test else 'full_') + stamp
    out = ROOT / 'results' / 'experiments' / run
    models = ROOT / 'models' / run
    out.mkdir(parents=True)
    models.mkdir(parents=True)
    start = time.perf_counter()
    meta = dict(mode='smoke' if args.smoke_test else 'full', run_utc=stamp, python=sys.version.split()[0],
                torch=torch.__version__, numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
                device=str(device), gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
                cuda=torch.version.cuda, seed=SEED, window=WINDOW, batch=BATCH, lr=LR,
                max_epochs=1 if args.smoke_test else EPOCHS, patience=PATIENCE, optimizer='Adam', loss='MSE',
                deterministic_algorithms=True, knn_k=5, lstm_hidden=32, lstm_layers=1, mlp_hidden=64,
                data_sha256={}, neural_training={})
    print('=== PJME forecasting experiments ===', flush=True)
    print('Project:', ROOT, '\nMode:', meta['mode'], '| Device:', device, '| GPU:', meta['gpu'], flush=True)
    print('Python:', meta['python'], '| PyTorch:', meta['torch'], '| UTC:', stamp, flush=True)
    raw = pd.read_csv(ROOT / 'data' / 'processed' / 'pjme_hourly_clean.csv')['load_mw'].to_numpy(dtype=np.float64)
    records, peak_records = [], []
    for scheme in ['chronological', 'random']:
        d, sha = load_data(scheme, args.smoke_test)
        meta['data_sha256'][scheme] = sha
        print(f'\n{scheme}: train={len(d["X_train"])} val={len(d["X_val"])} test={len(d["X_test"])}', flush=True)
        y = d['y_test_mw'].ravel().astype(np.float64)
        ids = d['idx_test'].astype(np.int64)
        if not np.array_equal(raw[ids + WINDOW], y):
            raise ValueError('Raw data and test target mismatch; rerun preprocessing')
        predictions = {}
        if scheme == 'chronological':
            # Window i begins exactly 24 hours before its forecast target i+24 (UTC).
            predictions['Persistence'] = raw[ids]
            knn = KNeighborsRegressor(n_neighbors=5, metric='euclidean', weights='uniform', n_jobs=1)
            knn.fit(d['X_train'].reshape(-1, WINDOW), d['y_train'].ravel())
            predictions['KNN'] = knn.predict(d['X_test'].reshape(-1, WINDOW)).astype(np.float64) * float(d['std']) + float(d['mean'])
            tag = scheme + '_MLP'
            predictions['MLP'], meta['neural_training'][tag] = train_neural(MLPRegressor, d, device, meta['max_epochs'], tag, out, models)
        tag = scheme + '_LSTM'
        predictions['LSTM'], meta['neural_training'][tag] = train_neural(LSTMRegressor, d, device, meta['max_epochs'], tag, out, models)
        # Peak set: top ceil(10%) by true load; ties broken by chronological sample index.
        peak_n = (len(y) + 9) // 10
        peak_ids = np.lexsort((ids, -y))[:peak_n]
        peak_mask = np.zeros(len(y), dtype=bool)
        peak_mask[peak_ids] = True
        for name, pred in predictions.items():
            if pred.shape != y.shape or not np.isfinite(pred).all():
                raise ValueError(f'Invalid predictions: {name}')
            score = metrics(y, pred)
            records.append(dict(scheme=scheme, model=name, **score))
            print(f'{scheme:13} {name:11} MAE={score["mae_mw"]:.2f} MW | RMSE={score["rmse_mw"]:.2f} MW', flush=True)
            table = pd.DataFrame(dict(sample_id=ids, timestamp_utc=d['time_test'], actual_mw=y, predicted_mw=pred, error_mw=pred-y, is_peak=peak_mask))
            table.sort_values('sample_id').to_csv(out / f'predictions_{scheme}_{name}.csv', index=False)
            if scheme == 'chronological' and name == 'LSTM':
                peak_records.extend([dict(subset='overall', **score), dict(subset='top10_percent', **metrics(y[peak_mask], pred[peak_mask]))])
                meta['peak_min_actual_mw'] = float(y[peak_mask].min())
    pd.DataFrame(records).to_csv(out / 'metrics.csv', index=False)
    pd.DataFrame(peak_records).to_csv(out / 'peak_metrics.csv', index=False)
    meta['elapsed_seconds'] = time.perf_counter() - start
    (out / 'run_config.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print('\nSaved:', out, '\nModels:', models, flush=True)
    print('SMOKE TEST: PASS (not report results)' if args.smoke_test else 'EXPERIMENTS: PASS', flush=True)


if __name__ == '__main__':
    main()
