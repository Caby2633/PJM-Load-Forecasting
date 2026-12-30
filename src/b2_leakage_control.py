"""B2: matched retrospective leakage diagnostic, separate from V1/B1.
Run from project: python src/b2_leakage_control.py --device cuda
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, hashlib, json, random, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
WINDOW, HIDDEN, BATCH, LR, EPOCHS, PATIENCE = 24, 32, 64, 1e-3, 30, 5
SEEDS = [42, 123, 2024]
SPLIT_SEED = 42
GROUPS = ['A_past_only', 'B_mixed_purged', 'C_mixed_overlap']

class LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, HIDDEN, batch_first=True)
        self.output = nn.Linear(HIDDEN, 1)
    def forward(self, x):
        seq, _ = self.lstm(x)
        return self.output(seq[:, -1, :])

def coverage(ids, n, width):
    # Window i uses raw hours i..i+23; target is raw hour i+24.
    diff = np.zeros(n+1, dtype=np.int64)
    np.add.at(diff, ids, 1)
    np.add.at(diff, ids+width, -1)
    return np.cumsum(diff[:-1]) > 0

def intersect_windows(ids, mask):
    pref = np.r_[0, np.cumsum(mask, dtype=np.int64)]
    return pref[ids+WINDOW+1] - pref[ids] > 0

def build_plan(times, smoke):
    targets = times.iloc[WINDOW:].reset_index(drop=True)
    def pos(s):
        found = np.flatnonzero((targets == pd.Timestamp(s)).to_numpy())
        if len(found)!=1: raise ValueError('Missing exact target: '+s)
        return int(found[0])
    va0 = pos('2023-12-01T05:00:00Z')
    va1 = pos('2024-01-01T05:00:00Z')
    first = pos('2024-01-08T05:00:00Z')
    end = pos('2025-01-01T05:00:00Z')
    # Weekly 24-hour blocks. All matching replacements are within 48 hours
    # of the block; paired shifts are 24 hours, preserving UTC hour of day.
    starts = np.arange(first, end-71, 168, dtype=np.int64)
    if smoke: starts = starts[:2]
    test = np.concatenate([np.arange(t,t+24) for t in starts])
    overlap = np.concatenate([np.r_[np.arange(t-24,t),np.arange(t+24,t+48)] for t in starts])
    purged = np.concatenate([np.r_[np.arange(t-48,t-24),np.arange(t+48,t+72)] for t in starts])
    val = np.arange(va0,va1,dtype=np.int64)
    if smoke: val=val[:128]
    # Last possible past training target is 25 hours before validation starts.
    rng = np.random.default_rng(SPLIT_SEED)
    past_pool = rng.permutation(np.arange(0,va0-WINDOW,dtype=np.int64))
    base_n = 128 if smoke else 12000
    base=np.sort(past_pool[:base_n])
    past=np.sort(past_pool[base_n:base_n+len(overlap)])
    extra=dict(zip(GROUPS,[past,np.sort(purged),np.sort(overlap)]))
    train={g:np.sort(np.r_[base,extra[g]]) for g in GROUPS}
    n=len(times)
    test_raw=coverage(test,n,WINDOW+1)
    val_raw=coverage(val,n,WINDOW+1)
    diagnostics=[]
    for g in GROUPS:
        tr=train[g]
        assert len(np.unique(tr))==len(tr)==base_n+len(overlap)
        assert not np.intersect1d(tr,test).size and not np.intersect1d(tr,val).size
        assert not intersect_windows(tr,val_raw).any()
        inp=coverage(tr,n,WINDOW)
        tr_raw=coverage(tr,n,WINDOW+1)
        diagnostics.append(dict(group=g,train_n=len(tr),shared_base_n=len(base),replacement_n=len(extra[g]),val_n=len(val),test_n=len(test),test_blocks=len(starts),
            train_windows_sharing_test_raw=int(intersect_windows(tr,test_raw).sum()),
            test_windows_sharing_train_raw=int(intersect_windows(test,tr_raw).sum()),
            test_targets_in_train_inputs=int(inp[test+WINDOW].sum()),
            test_targets_in_train_inputs_pct=float(100*inp[test+WINDOW].mean()),
            train_targets_after_first_test=int((tr>test.min()).sum()),
            train_targets_after_last_test=int((tr>test.max()).sum())))
    assert not intersect_windows(train[GROUPS[0]],test_raw).any()
    assert not intersect_windows(train[GROUPS[1]],test_raw).any()
    assert coverage(train[GROUPS[2]],n,WINDOW)[test+WINDOW].all()
    assert train[GROUPS[0]].max()<test.min()
    assert np.array_equal(np.sort(overlap%24), np.sort(purged%24))
    assert len(np.intersect1d(train[GROUPS[1]],train[GROUPS[2]]))==len(base)
    assert max(np.concatenate(list(train.values())))<end and test.max()<end
    return base, extra, train, val, test, diagnostics

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)

def fit(x,y,tr,va,te,mean,std,seed,device,epochs,checkpoint):
    seed_all(seed)
    def tensors(ix):
        return torch.from_numpy(((x[ix]-mean)/std).astype(np.float32)[...,None]), torch.from_numpy(((y[ix]-mean)/std).astype(np.float32)[:,None])
    xt,yt=tensors(tr); xv,yv=tensors(va); xe,_=tensors(te)
    train=DataLoader(TensorDataset(xt,yt),batch_size=BATCH,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(seed))
    val=DataLoader(TensorDataset(xv,yv),batch_size=BATCH,num_workers=0)
    model=LSTM().to(device); opt=torch.optim.Adam(model.parameters(),lr=LR); loss_fn=nn.MSELoss()
    best=float('inf'); best_epoch=0; stale=0; hist=[]; best_state=None
    for ep in range(1,epochs+1):
        model.train(); total=0.
        for a,b in train:
            a,b=a.to(device),b.to(device); opt.zero_grad(set_to_none=True)
            loss=loss_fn(model(a),b); loss.backward(); opt.step(); total+=float(loss.detach())*len(a)
        model.eval(); vtotal=0.
        with torch.no_grad():
            for a,b in val:
                a,b=a.to(device),b.to(device); vtotal+=float(loss_fn(model(a),b))*len(a)
        tm,vm=total/len(tr),vtotal/len(va)
        if not np.isfinite([tm,vm]).all(): raise RuntimeError('Nonfinite loss')
        hist.append(dict(epoch=ep,train_mse=tm,val_mse=vm))
        print(f'  epoch {ep:02d}/{epochs}: train={tm:.6f} val={vm:.6f}',flush=True)
        if vm<best:
            best,best_epoch,stale=vm,ep,0
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            stale+=1
            if stale>=PATIENCE: break
    torch.save(best_state,checkpoint); model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        pred=np.concatenate([model(a.to(device)).cpu().numpy().ravel() for a in xe.split(BATCH)]).astype(np.float64)*std+mean
    if not np.isfinite(pred).all(): raise RuntimeError('Nonfinite predictions')
    return pred,hist,best_epoch,best

def score(y,p):
    e=p-y
    return dict(n=len(y),mae_mw=float(np.abs(e).mean()),rmse_mw=float(np.sqrt(np.mean(e**2))),bias_mw=float(e.mean()))

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--device',choices=['auto','cpu','cuda'],default='auto'); ap.add_argument('--smoke-test',action='store_true'); args=ap.parse_args()
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA not available')
    if device.type=='cpu': torch.set_num_threads(min(2,torch.get_num_threads()))
    file=ROOT/'data'/'processed'/'pjme_hourly_clean.csv'; df=pd.read_csv(file); times=pd.to_datetime(df.timestamp_utc,utc=True,errors='raise'); raw=df.load_mw.to_numpy(dtype=np.float64)
    assert len(raw)==43824 and np.isfinite(raw).all() and (raw>0).all()
    assert times.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all()
    x=np.lib.stride_tricks.sliding_window_view(raw,WINDOW)[:-1]; y=raw[WINDOW:]; ts=times.iloc[WINDOW:].dt.strftime('%Y-%m-%dT%H:%M:%SZ').to_numpy()
    base,extra,train,val,test,diag=build_plan(times,args.smoke_test)
    # A single scaler fit on the SHARED training subset (unique input hours only).
    # This is deliberately held constant across the three interventions.
    scaler_hours=coverage(base,len(raw),WINDOW); mean=float(raw[scaler_hours].mean()); std=float(raw[scaler_hours].std()); assert std>0
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'); tag=('B2_smoke_' if args.smoke_test else 'B2_')+stamp
    out=ROOT/'results'/'extensions'/tag; out.mkdir(parents=True,exist_ok=False)
    models=ROOT/'models'/tag; models.mkdir(parents=True,exist_ok=False)
    seeds=SEEDS[:1] if args.smoke_test else SEEDS; epochs=1 if args.smoke_test else EPOCHS
    print('=== B2: fixed-test leakage control ===',flush=True); print('Project:',ROOT,'\nMode:', 'smoke' if args.smoke_test else 'full','| Device:',device,'| PyTorch:',torch.__version__,'| UTC:',stamp,flush=True)
    print('Fixed test:',ts[test[0]],'to',ts[test[-1]],'| blocks:',diag[0]['test_blocks'],'| samples:',len(test),flush=True)
    print('Fixed validation:',ts[val[0]],'to',ts[val[-1]],'| samples:',len(val),flush=True)
    print('Shared train-only scaler:',mean,std,'| raw hours:',int(scaler_hours.sum()),flush=True)
    for d in diag: print(d['group'], '| train:',d['train_n'],'| shared base:',d['shared_base_n'],'| test targets in training inputs:',f"{d['test_targets_in_train_inputs']}/{len(test)}",'| train windows sharing test raw:',d['train_windows_sharing_test_raw'],flush=True)
    pd.DataFrame(diag).to_csv(out/'overlap_audit.csv',index=False)
    assignments=[]
    for g in GROUPS:
        for role,ids in [('train_base',base),('train_replacement',extra[g]),('val',val),('test',test)]:
            assignments.append(pd.DataFrame(dict(group=g,role=role,sample_id=ids,timestamp_utc=ts[ids])))
    pd.concat(assignments,ignore_index=True).to_csv(out/'split_assignments.csv',index=False)
    rows=[]; predictions=[]; histories=[]; start=time.perf_counter()
    for seed in seeds:
        for g in GROUPS:
            print(f'\n{g} | seed={seed}',flush=True)
            pred,hist,best_ep,best=fit(x,y,train[g],val,test,mean,std,seed,device,epochs,models/f'{g}_seed{seed}.pt')
            m=score(y[test],pred); rows.append(dict(group=g,seed=seed,**m,epochs_run=len(hist),best_epoch=best_ep,best_val_mse=best))
            print(f'  MAE={m["mae_mw"]:.2f} MW | RMSE={m["rmse_mw"]:.2f} MW | Bias={m["bias_mw"]:.2f} MW',flush=True)
            predictions.append(pd.DataFrame(dict(group=g,seed=seed,sample_id=test,timestamp_utc=ts[test],actual_mw=y[test],predicted_mw=pred,error_mw=pred-y[test])))
            histories.extend(dict(group=g,seed=seed,**r) for r in hist)
    scores=pd.DataFrame(rows); scores.to_csv(out/'metrics_b2.csv',index=False)
    pd.concat(predictions,ignore_index=True).to_csv(out/'predictions_b2.csv',index=False)
    pd.DataFrame(histories).to_csv(out/'history_b2.csv',index=False)
    cols=['mae_mw','rmse_mw','bias_mw']; summary=scores.groupby('group',sort=False)[cols].agg(['mean','std']); summary.columns=['_'.join(c) for c in summary.columns]; summary.reset_index().to_csv(out/'summary_b2.csv',index=False)
    diffs=[]
    for seed in seeds:
        s=scores[scores.seed==seed].set_index('group')
        for label,a,b in [('A_minus_B',GROUPS[0],GROUPS[1]),('B_minus_C',GROUPS[1],GROUPS[2]),('A_minus_C',GROUPS[0],GROUPS[2])]:
            diffs.append(dict(seed=seed,contrast=label,**{f'{k}_difference':float(s.loc[a,k]-s.loc[b,k]) for k in cols}))
    pd.DataFrame(diffs).to_csv(out/'paired_differences_b2.csv',index=False)
    meta=dict(mode='smoke' if args.smoke_test else 'full',utc=stamp,device=str(device),gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else None,torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__,python=os.sys.version.split()[0],source_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),window=WINDOW,hidden=HIDDEN,batch=BATCH,lr=LR,max_epochs=epochs,patience=PATIENCE,seeds=seeds,split_seed=SPLIT_SEED,scaler_mean_mw=mean,scaler_std_mw=std,scaler_unique_input_hours=int(scaler_hours.sum()),scaler_fit='shared training base only',test_start=str(ts[test[0]]),test_end=str(ts[test[-1]]),test_blocks=diag[0]['test_blocks'],validation_start=str(ts[val[0]]),validation_end=str(ts[val[-1]]),loss='MSE',optimizer='Adam',deterministic_algorithms=True,elapsed_seconds=time.perf_counter()-start,protocol='fixed historical 2024 weekly blocks; all groups matched size; B/C matched UTC hour of day, not exact day or load distribution; A/B contrast also changes recency and calendar distribution; no 2025 data used; retrospective diagnostic not unseen confirmation',contrast_sign='positive A-B or B-C means lower error in second group',overlap_definition='shared raw timestamp within input+target 25-hour span; target-in-input counted by timestamp, not equality of load values',audit=diag)
    (out/'run_config_b2.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('\nMean metrics (sample std across training seeds):\n',summary.to_string(),flush=True)
    print('Saved:',out,'\nModels:',models,flush=True)
    print('B2 SMOKE TEST: PASS (not report results)' if args.smoke_test else 'B2: PASS',flush=True)

if __name__=='__main__': main()
