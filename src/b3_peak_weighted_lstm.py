"""B3: peak-aware weighted MSE on the original chronological split.
Run: python src/b3_peak_weighted_lstm.py --device cuda
Smoke mode is a pipeline check, never a report result.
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
SEEDS = [42, 123, 2024, 2025, 2026]
ALPHAS = [0, 1, 2, 4]
VAL_MAE_BUDGET = 0.02

class LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, HIDDEN, batch_first=True)
        self.output = nn.Linear(HIDDEN, 1)
    def forward(self, x):
        seq, _ = self.lstm(x)
        return self.output(seq[:, -1, :])

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)

def loader(d, role, seed, shuffle=False):
    return DataLoader(TensorDataset(torch.from_numpy(d['X_'+role]), torch.from_numpy(d['y_'+role])),
                      batch_size=BATCH, shuffle=shuffle, num_workers=0,
                      generator=torch.Generator().manual_seed(seed))

def predict(model, d, role, device, seed):
    model.eval()
    with torch.no_grad():
        p=np.concatenate([model(x.to(device)).cpu().numpy().ravel() for x,_ in loader(d,role,seed)])
    p=p.astype(np.float64)*float(d['std'])+float(d['mean'])
    if not np.isfinite(p).all(): raise ValueError('Nonfinite predictions')
    return p

def peak_mask(y, ids):
    # Exactly ceil(10%); ties by earliest chronological sample id.
    mask=np.zeros(len(y),dtype=bool)
    mask[np.lexsort((ids,-y))[:(len(y)+9)//10]]=True
    return mask

def score(y,p):
    e=p-y
    return dict(n=len(y),mae_mw=float(np.abs(e).mean()),rmse_mw=float(np.sqrt(np.mean(e**2))),
                bias_mw=float(e.mean()),underestimate_pct=float(100*np.mean(e<0)))

def evaluate(d,role,p,alpha,seed):
    y=d['y_'+role+'_mw'].ravel().astype(np.float64); ids=d['idx_'+role]; mask=peak_mask(y,ids)
    return ([dict(alpha=alpha,seed=seed,split=role,subset=name,**score(y[m],p[m]))
             for name,m in [('overall',np.ones(len(y),bool)),('top10_percent',mask),('non_peak',~mask)]],
            pd.DataFrame(dict(alpha=alpha,seed=seed,split=role,sample_id=ids,timestamp_utc=d['time_'+role],actual_mw=y,predicted_mw=p,error_mw=p-y,is_peak=mask)))

def fit(d,alpha,seed,threshold_mw,device,epochs,checkpoint):
    seed_all(seed)
    model=LSTM().to(device); opt=torch.optim.Adam(model.parameters(),lr=LR)
    assert sum(p.numel() for p in model.parameters())==4513
    # Use exact original MW targets for the threshold, avoiding float32 roundoff at the cutoff.
    train_peak=torch.from_numpy((d['y_train_mw']>=threshold_mw).astype(np.float32))
    train=DataLoader(TensorDataset(torch.from_numpy(d['X_train']),torch.from_numpy(d['y_train']),train_peak),
                     batch_size=BATCH,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(seed))
    val=loader(d,'val',seed)
    best=float('inf'); best_ep=0; stale=0; hist=[]; best_state=None
    for ep in range(1,epochs+1):
        model.train(); weighted_sum=0.; mse_sum=0.
        for x,y,peak in train:
            x,y,peak=x.to(device),y.to(device),peak.to(device)
            opt.zero_grad(set_to_none=True)
            sq=(model(x)-y).square()
            # Mean of weighted squared errors (not divided by sum of weights).
            loss=(sq*(1+alpha*peak)).mean()
            loss.backward(); opt.step()
            weighted_sum+=float(loss.detach())*len(x); mse_sum+=float(sq.detach().mean())*len(x)
        model.eval(); vtotal=0.
        with torch.no_grad():
            for x,y in val:
                x,y=x.to(device),y.to(device)
                vtotal+=float((model(x)-y).square().mean())*len(x)
        tm=weighted_sum/len(train.dataset); um=mse_sum/len(train.dataset); vm=vtotal/len(val.dataset)
        if not np.isfinite([tm,um,vm]).all(): raise ValueError('Nonfinite loss')
        hist.append(dict(alpha=alpha,seed=seed,epoch=ep,train_weighted_mse=tm,train_mse=um,val_mse=vm))
        print(f'  epoch {ep:02d}/{epochs} | weighted={tm:.6f} | train MSE={um:.6f} | val MSE={vm:.6f}',flush=True)
        # Same unweighted validation MSE checkpoint rule for every alpha.
        if vm<best:
            best,best_ep,stale=vm,ep,0
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:
            stale+=1
            if stale>=PATIENCE: break
    torch.save(best_state,checkpoint); model.load_state_dict(best_state)
    return model,hist,dict(alpha=alpha,seed=seed,epochs_run=len(hist),best_epoch=best_ep,best_val_mse=best)

def aggregate(frame):
    cols=['mae_mw','rmse_mw','bias_mw','underestimate_pct']
    g=frame.groupby(['alpha','split','subset'],sort=False)[cols].agg(['mean','std'])
    g.columns=['_'.join(c) for c in g.columns]
    return g.reset_index()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    ap.add_argument('--smoke-test',action='store_true')
    args=ap.parse_args()
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    if device.type=='cpu': torch.set_num_threads(min(2,torch.get_num_threads()))
    source=ROOT/'data'/'processed'/'chronological.npz'
    with np.load(source,allow_pickle=False) as f: d={k:f[k] for k in f.files}
    mean,std=float(d['mean']),float(d['std'])
    assert int(d['window_length'])==WINDOW and int(d['seed'])==42 and std>0
    for role,n in [('train',31536),('val',3504),('test',8760)]:
        assert d['X_'+role].shape==(n,WINDOW,1) and d['y_'+role].shape==(n,1)
        assert np.isfinite(d['X_'+role]).all() and np.isfinite(d['y_'+role]).all()
        assert np.allclose(d['y_'+role].astype(np.float64)*std+mean,d['y_'+role+'_mw'],atol=.01,rtol=0)
    assert np.array_equal(np.concatenate([d['idx_'+r] for r in ('train','val','test')]),np.arange(43800))
    assert str(d['time_test'][0])=='2025-01-01T05:00:00Z' and str(d['time_test'][-1])=='2026-01-01T04:00:00Z'
    # Train-only threshold; smoke uses its own small training subset.
    if args.smoke_test:
        for role,limit in [('train',512),('val',128),('test',128)]:
            for key in ['X_'+role,'y_'+role,'y_'+role+'_mw','idx_'+role,'time_'+role]: d[key]=d[key][:limit]
    threshold=float(np.quantile(d['y_train_mw'],.9)); train_peak_n=int((d['y_train_mw']>=threshold).sum())
    seeds=SEEDS[:1] if args.smoke_test else SEEDS; epochs=1 if args.smoke_test else EPOCHS
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'); tag=('B3_smoke_' if args.smoke_test else 'B3_')+stamp
    out=ROOT/'results'/'extensions'/tag; out.mkdir(parents=True,exist_ok=False)
    models=ROOT/'models'/tag; models.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter(); rows=[]; histories=[]; training=[]; predictions=[]
    print('=== B3: peak-aware weighted LSTM ===',flush=True)
    print('Project:',ROOT,'\nMode:', 'smoke' if args.smoke_test else 'full','| Device:',device,'| Torch:',torch.__version__,'| UTC:',stamp,flush=True)
    print('Training-only Q90:',threshold,'MW | weighted training samples:',train_peak_n,'/',len(d['y_train']),flush=True)
    print('Alphas:',ALPHAS,'| seeds:',seeds,'| train/val/test:',*[len(d['y_'+r]) for r in ('train','val','test')],flush=True)
    for seed in seeds:
        for alpha in ALPHAS:
            print(f'\nalpha={alpha} | seed={seed}',flush=True)
            ck=models/f'alpha{alpha}_seed{seed}.pt'
            model,hist,info=fit(d,alpha,seed,threshold,device,epochs,ck)
            histories.extend(hist); training.append(info)
            records,table=evaluate(d,'val',predict(model,d,'val',device,seed),alpha,seed)
            rows.extend(records); predictions.append(table)
            print(f'  VAL overall MAE={records[0]["mae_mw"]:.2f} | peak MAE={records[1]["mae_mw"]:.2f} MW',flush=True)
    # Freeze alpha using validation predictions only, before any test inference.
    val_frame=pd.DataFrame(rows)
    val_summary=aggregate(val_frame)
    overall=val_summary[val_summary.subset=='overall'].set_index('alpha').mae_mw_mean
    peak=val_summary[val_summary.subset=='top10_percent'].set_index('alpha').mae_mw_mean
    cap=float(overall.loc[0]*(1+VAL_MAE_BUDGET))
    selection=pd.DataFrame([dict(alpha=a,val_overall_mae_mw=float(overall.loc[a]),val_peak_mae_mw=float(peak.loc[a]),
                                 overall_mae_cap_mw=cap,eligible=bool(overall.loc[a]<=cap)) for a in ALPHAS])
    chosen=int(selection[selection.eligible].sort_values(['val_peak_mae_mw','alpha']).iloc[0].alpha)
    selection['selected']=selection.alpha.eq(chosen); selection.to_csv(out/'selection_b3.csv',index=False)
    protocol=dict(selected_alpha=chosen,selection_rule='Minimum mean validation top10% MAE among alpha with mean overall validation MAE <= 1.02*alpha0; ties choose smaller alpha. Alpha0 may win.',validation_mae_budget=VAL_MAE_BUDGET,validation_mae_cap_mw=cap,seed_count=len(seeds))
    (out/'selection_b3.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    print('\nVALIDATION SELECTION (frozen before test):\n',selection.to_string(index=False),flush=True)
    # All preregistered alpha results are reported descriptively; do NOT reselect on test.
    for seed in seeds:
        for alpha in ALPHAS:
            model=LSTM().to(device); model.load_state_dict(torch.load(models/f'alpha{alpha}_seed{seed}.pt',map_location='cpu',weights_only=True))
            records,table=evaluate(d,'test',predict(model,d,'test',device,seed),alpha,seed)
            rows.extend(records); predictions.append(table)
            print(f'TEST alpha={alpha} seed={seed} | overall MAE={records[0]["mae_mw"]:.2f} | peak MAE={records[1]["mae_mw"]:.2f} MW',flush=True)
    metrics=pd.DataFrame(rows); metrics.to_csv(out/'metrics_b3.csv',index=False)
    summary=aggregate(metrics); summary['selected_alpha']=summary.alpha.eq(chosen); summary.to_csv(out/'summary_b3.csv',index=False)
    pd.concat(predictions,ignore_index=True).to_csv(out/'predictions_b3.csv',index=False)
    pd.DataFrame(histories).to_csv(out/'history_b3.csv',index=False); pd.DataFrame(training).to_csv(out/'training_b3.csv',index=False)
    diff=[]
    for (split,subset,seed),g in metrics.groupby(['split','subset','seed']):
        g=g.set_index('alpha')
        for a in ALPHAS:
            diff.append(dict(split=split,subset=subset,seed=int(seed),alpha=a,**{c+'_minus_baseline':float(g.loc[a,c]-g.loc[0,c]) for c in ['mae_mw','rmse_mw','bias_mw','underestimate_pct']}))
    pd.DataFrame(diff).to_csv(out/'paired_differences_b3.csv',index=False)
    meta=dict(mode='smoke' if args.smoke_test else 'full',utc=stamp,device=str(device),gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else None,
              torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__,python=os.sys.version.split()[0],source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
              seeds=seeds,alphas=ALPHAS,window=WINDOW,hidden=HIDDEN,batch=BATCH,lr=LR,max_epochs=epochs,patience=PATIENCE,optimizer='Adam',
              deterministic_algorithms=True,scaler_mean_mw=mean,scaler_std_mw=std,train_peak_threshold_mw=threshold,train_peak_count=train_peak_n,
              training_loss='mean((1+alpha*I(y_MW>=train_Q90))*(pred_z-y_z)^2)',checkpoint_rule='minimum unweighted validation MSE',
              evaluation_peak_rule='top ceil(10%) actual values independently per validation/test, ties by sample_id',
              evaluation_peak_min_mw={r:float(d['y_'+r+'_mw'].ravel()[peak_mask(d['y_'+r+'_mw'].ravel(),d['idx_'+r])].min()) for r in ['val','test']},
              split_sizes={r:len(d['y_'+r]) for r in ['train','val','test']},selection=protocol,
              test_note='2025 is previously observed in V1/B1; retrospective benchmark, not independent confirmation. All fixed grid test results descriptive; do not change selected alpha from test results.',elapsed_seconds=time.perf_counter()-start)
    (out/'run_config_b3.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('\nTEST SUMMARY (all fixed alphas):\n',summary[(summary.split=='test')&(summary.subset!='non_peak')].to_string(index=False),flush=True)
    print('Selected alpha (validation only):',chosen,'\nSaved:',out,'\nModels:',models,flush=True)
    print('B3 SMOKE TEST: PASS (not report results)' if args.smoke_test else 'B3: PASS',flush=True)

if __name__=='__main__': main()
