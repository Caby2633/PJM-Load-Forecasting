"""B5: direct forecasts at 1, 3, 6, 24 hours with common target timestamps.
Run from project root: python src/b5_multi_horizon.py --device cuda
Requires original train_experiments.py and b3_peak_weighted_lstm.py in src.
Smoke results are NOT report results.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, hashlib, json, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression
import train_experiments as v1
import b3_peak_weighted_lstm as b3

ROOT=Path(__file__).resolve().parents[1]
HORIZONS=[1,3,6,24]
SEEDS=[42,123,2024]
WINDOW=24
ROLES=['train','val','test']

def load_source():
    path=ROOT/'data'/'processed'/'pjme_hourly_clean.csv'
    df=pd.read_csv(path)
    ts=pd.to_datetime(df.timestamp_utc,utc=True,errors='raise')
    y=df.load_mw.to_numpy(dtype=np.float64)
    assert len(y)==43824 and np.isfinite(y).all() and (y>0).all()
    assert ts.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all()
    assert ts.iloc[0]==pd.Timestamp('2021-01-01T05:00:00Z') and ts.iloc[-1]==pd.Timestamp('2026-01-01T04:00:00Z')
    return y,ts.dt.strftime('%Y-%m-%dT%H:%M:%SZ').to_numpy(dtype='U20'),hashlib.sha256(path.read_bytes()).hexdigest()

def target_splits(smoke):
    # Raw target indices, inclusive end. Keep identical targets for every horizon.
    # Original V1 targets: train 24..31559, val 31560..35063, test 35064..43823.
    # Drop earliest 23 train targets and latest 23 train/val targets.
    # At max horizon 24: last train label <= first val origin; last val label <= first test origin.
    ids={'train':np.arange(47,31537),'val':np.arange(31560,35041),'test':np.arange(35064,43824)}
    if smoke:
        ids={r:ids[r][:n] for r,n in [('train',512),('val',128),('test',128)]}
    return ids

def make_data(raw,ts,ids,h):
    xall=np.lib.stride_tricks.sliding_window_view(raw,WINDOW)
    # For target t, origin t-h; input includes origin and preceding 23 hours.
    starts={r:ids[r]-h-WINDOW+1 for r in ROLES}
    assert min(s.min() for s in starts.values())>=0
    assert ids['train'][-1]<=ids['val'][0]-h and ids['val'][-1]<=ids['test'][0]-h
    # Unique observed training input hours only; independent scaler per horizon.
    s=starts['train']; used=np.unique((s[:,None]+np.arange(WINDOW)).ravel())
    mean=float(raw[used].mean()); std=float(raw[used].std())
    assert std>0 and used.max()<ids['val'][0]-h
    d={'mean':mean,'std':std}
    info={'horizon_hours':h,'scaler_mean_mw':mean,'scaler_std_mw':std,'scaler_unique_input_hours':len(used)}
    for r in ROLES:
        t=ids[r]; X=xall[starts[r]]; Y=raw[t]
        assert X.shape==(len(t),WINDOW) and np.array_equal(X[:,-1],raw[t-h])
        d.update({'X_'+r:((X-mean)/std).astype(np.float32)[...,None], 'y_'+r:((Y-mean)/std).astype(np.float32)[:,None], 'y_'+r+'_mw':Y[:,None], 'idx_'+r:t, 'time_'+r:ts[t]})
        assert np.allclose(d['y_'+r].astype(float)*std+mean,Y[:,None],atol=.01,rtol=0)
        info[r+'_n']=len(t); info[r+'_first_target']=str(ts[t[0]]); info[r+'_last_target']=str(ts[t[-1]]); info[r+'_first_origin']=str(ts[t[0]-h])
    return d,info

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--smoke-test',action='store_true'); ap.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    a=ap.parse_args(); device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    if device.type=='cpu': torch.set_num_threads(min(2,torch.get_num_threads()))
    raw,ts,digest=load_source(); ids=target_splits(a.smoke_test); seeds=SEEDS[:1] if a.smoke_test else SEEDS; epochs=1 if a.smoke_test else 30
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'); tag=('B5_smoke_' if a.smoke_test else 'B5_')+stamp
    out=ROOT/'results'/'extensions'/tag; models=ROOT/'models'/tag; out.mkdir(parents=True,exist_ok=False); models.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter(); records=[]; tables=[]; training=[]; audit=[]
    print('=== B5: direct multi-horizon forecasts ===',flush=True)
    print('Project:',ROOT,'\nMode:', 'smoke' if a.smoke_test else 'full','| Device:',device,'| Torch:',torch.__version__,'| UTC:',stamp,flush=True)
    print('Common target counts:',{r:len(ids[r]) for r in ROLES},'| horizons:',HORIZONS,'| seeds:',seeds,flush=True)
    test=ids['test']; y=raw[test]; peak=b3.peak_mask(y,test)
    def record(h,name,seed,p):
        p=np.asarray(p,dtype=float).ravel(); assert p.shape==y.shape and np.isfinite(p).all()
        for subset,mask in [('overall',np.ones(len(y),bool)),('top10_percent',peak),('non_peak',~peak)]:
            records.append(dict(horizon_hours=h,model=name,seed=seed,subset=subset,**b3.score(y[mask],p[mask])))
        tables.append(pd.DataFrame(dict(horizon_hours=h,model=name,seed=seed,target_row=test,timestamp_utc=ts[test],origin_utc=ts[test-h],actual_mw=y,predicted_mw=p,error_mw=p-y,is_peak=peak)))
        print(f'  TEST h={h} {name} seed={seed} MAE={records[-3]["mae_mw"]:.2f} RMSE={records[-3]["rmse_mw"]:.2f} MW',flush=True)
    for h in HORIZONS:
        d,info=make_data(raw,ts,ids,h); audit.append(info)
        print(f'\n--- horizon {h}h --- | last train target: {info["train_last_target"]} | first val origin: {info["val_first_origin"]} | last val target: {info["val_last_target"]} | first test origin: {info["test_first_origin"]}',flush=True)
        # Deterministic baselines use seed=-1 (no random repetition).
        record(h,'LastObserved',-1,raw[test-h]); record(h,'Seasonal24h',-1,raw[test-24])
        ols=LinearRegression().fit(d['X_train'].reshape(-1,WINDOW),d['y_train'].ravel())
        record(h,'LinearRegression',-1,ols.predict(d['X_test'].reshape(-1,WINDOW)).astype(float)*d['std']+d['mean'])
        for seed in seeds:
            for name,cls in [('MLP',v1.MLPRegressor),('LSTM',v1.LSTMRegressor)]:
                v1.SEED=seed
                run=f'h{h}_{name}_seed{seed}'
                p,meta=v1.train_neural(cls,d,device,epochs,run,out,models)
                training.append(dict(horizon_hours=h,model=name,seed=seed,**meta)); record(h,name,seed,p)
    m=pd.DataFrame(records); m.to_csv(out/'metrics_b5.csv',index=False)
    cols=['mae_mw','rmse_mw','bias_mw','underestimate_pct']; g=m.groupby(['horizon_hours','model','subset'])[cols].agg(['mean','std','count']); g.columns=['_'.join(c) for c in g.columns]; g.reset_index().to_csv(out/'summary_b5.csv',index=False)
    pred=pd.concat(tables,ignore_index=True); pred.to_csv(out/'predictions_b5.csv',index=False)
    pd.DataFrame(training).to_csv(out/'training_b5.csv',index=False); pd.DataFrame(audit).to_csv(out/'split_audit_b5.csv',index=False)
    diff=[]
    for (h,subset),rows in m[m.seed!=-1].groupby(['horizon_hours','subset']):
        a1=rows[rows.model=='LSTM'].set_index('seed'); b1=rows[rows.model=='MLP'].set_index('seed')
        for seed in seeds: diff.append(dict(horizon_hours=int(h),subset=subset,seed=seed,mae_lstm_minus_mlp=float(a1.loc[seed,'mae_mw']-b1.loc[seed,'mae_mw']),rmse_lstm_minus_mlp=float(a1.loc[seed,'rmse_mw']-b1.loc[seed,'rmse_mw'])))
    pd.DataFrame(diff).to_csv(out/'paired_differences_b5.csv',index=False)
    cfg=dict(mode='smoke' if a.smoke_test else 'full',utc=stamp,device=str(device),gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else None,torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__,python=os.sys.version.split()[0],source_sha256=digest,horizons=HORIZONS,seeds=seeds,window=WINDOW,hidden=32,mlp_hidden=64,batch=64,lr=.001,max_epochs=epochs,patience=5,optimizer='Adam',loss='MSE',checkpoint_rule='minimum validation MSE',deterministic_algorithms=True,forecast='direct single target at origin+h, no recursive or intermediate prediction',split_rule='same raw target rows across horizons; remove 23 first train targets and 23 last train/val targets from V1 to prevent model fitting/selection beyond forecast origin',baseline_rule='LastObserved=y[t-h]; Seasonal24h=y[t-24] (same as LastObserved at h=24); OLS fits train only; deterministic baselines seed=-1, std undefined',scaler_rule='per horizon, unique observed training input hours only',peak_rule='top ceil(10%) true test values, ties by raw target row',test_note='Retrospective 2025 benchmark previously inspected; no test tuning; actual loads available through each rolling origin.',elapsed_seconds=time.perf_counter()-start)
    (out/'run_config_b5.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    print('\nSaved:',out,'\nModels:',models,flush=True)
    print('B5 SMOKE TEST: PASS (not report results)' if a.smoke_test else 'B5: PASS',flush=True)
if __name__=='__main__': main()
