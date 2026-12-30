"""B6: one-factor LSTM sensitivity analysis; matched targets and scaler.
Run from project root: python src/b6_ablation.py --device cuda
Dependencies: train_experiments.py, b3_peak_weighted_lstm.py, b5_multi_horizon.py.
Smoke outputs are not report results.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, json, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import train_experiments as v1
import b3_peak_weighted_lstm as b3
import b5_multi_horizon as b5

ROOT=Path(__file__).resolve().parents[1]
CONFIGS=[(24,32),(12,32),(48,32),(24,16),(24,64)]
SEEDS=[42,123,2024]
ROLES=['train','val','test']

class LSTM(nn.Module):
    def __init__(self,hidden):
        super().__init__()
        self.lstm=nn.LSTM(1,hidden,batch_first=True)
        self.output=nn.Linear(hidden,1)
    def forward(self,x):
        seq,_=self.lstm(x)
        return self.output(seq[:,-1,:])

def splits(smoke):
    # Common target rows for every window, with 48 hours available at first target.
    ids={'train':np.arange(48,31560),'val':np.arange(31560,35064),'test':np.arange(35064,43824)}
    if smoke: ids={r:ids[r][:n] for r,n in [('train',512),('val',128),('test',128)]}
    return ids

def make_data(raw,ts,ids,window,mean,std):
    d={'mean':mean,'std':std}
    view=np.lib.stride_tricks.sliding_window_view(raw,window)
    for r in ROLES:
        t=ids[r]; x=view[t-window]; y=raw[t]
        assert np.array_equal(x[:,-1],raw[t-1]) and x.shape==(len(t),window)
        d.update({'X_'+r:((x-mean)/std).astype(np.float32)[...,None], 'y_'+r:((y-mean)/std).astype(np.float32)[:,None], 'y_'+r+'_mw':y[:,None], 'idx_'+r:t, 'time_'+r:ts[t]})
        assert np.allclose(d['y_'+r].astype(float)*std+mean,y[:,None],atol=.01,rtol=0)
    return d

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke-test',action='store_true'); p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    a=p.parse_args(); device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    if device.type=='cpu': torch.set_num_threads(min(2,torch.get_num_threads()))
    raw,ts,digest=b5.load_source(); ids=splits(a.smoke_test)
    seeds=SEEDS[:1] if a.smoke_test else SEEDS; epochs=1 if a.smoke_test else 30
    # A single scaler from the common observed training input hours of the 12h window.
    common=np.unique((ids['train'][:,None]-12+np.arange(12)).ravel())
    assert common.max()<ids['val'][0]
    mean=float(raw[common].mean()); std=float(raw[common].std()); assert std>0
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'); tag=('B6_smoke_' if a.smoke_test else 'B6_')+stamp
    out=ROOT/'results'/'extensions'/tag; models=ROOT/'models'/tag
    out.mkdir(parents=True,exist_ok=False); models.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter(); records=[]; predictions=[]; training=[]; audits=[]
    print('=== B6: LSTM window and hidden-size sensitivity ===',flush=True)
    print('Project:',ROOT,'\nMode:', 'smoke' if a.smoke_test else 'full','| Device:',device,'| Torch:',torch.__version__,'| UTC:',stamp,flush=True)
    print('Common target counts:',{r:len(ids[r]) for r in ROLES},'| seeds:',seeds,'| scaler:',mean,std,flush=True)
    for window,hidden in CONFIGS:
        d=make_data(raw,ts,ids,window,mean,std)
        for r in ROLES:
            t=ids[r]; audits.append(dict(window=window,hidden=hidden,split=r,n=len(t),first_target=ts[t[0]],last_target=ts[t[-1]],first_input=ts[t[0]-window],last_input=ts[t[-1]-1]))
        for seed in seeds:
            v1.SEED=seed; name=f'w{window}_h{hidden}_seed{seed}'
            test_pred,meta=v1.train_neural(lambda:LSTM(hidden),d,device,epochs,name,out,models)
            assert meta['parameters']==4*hidden*(hidden+3)+hidden+1
            training.append(dict(window=window,hidden=hidden,seed=seed,**meta))
            model=LSTM(hidden).to(device); model.load_state_dict(torch.load(models/f'{name}.pt',map_location='cpu',weights_only=True)); model.eval()
            with torch.no_grad():
                val_pred=np.concatenate([model(x.to(device)).cpu().numpy() for x,_ in v1.make_loader(d['X_val'],d['y_val'])]).astype(float).ravel()*std+mean
            for split,pr in [('val',val_pred),('test',test_pred)]:
                t=ids[split]; y=raw[t]; pr=np.asarray(pr,dtype=float).ravel(); assert pr.shape==y.shape and np.isfinite(pr).all()
                peak=b3.peak_mask(y,t)
                for subset,mask in [('overall',np.ones(len(y),bool)),('top10_percent',peak),('non_peak',~peak)]:
                    records.append(dict(window=window,hidden=hidden,seed=seed,split=split,subset=subset,**b3.score(y[mask],pr[mask])))
                predictions.append(pd.DataFrame(dict(window=window,hidden=hidden,seed=seed,split=split,target_row=t,timestamp_utc=ts[t],actual_mw=y,predicted_mw=pr,error_mw=pr-y,is_peak=peak)))
                print(f'  {split.upper()} {name}: MAE={records[-3]["mae_mw"]:.2f} RMSE={records[-3]["rmse_mw"]:.2f} MW',flush=True)
    m=pd.DataFrame(records); m.to_csv(out/'metrics_b6.csv',index=False)
    cols=['mae_mw','rmse_mw','bias_mw','underestimate_pct']; g=m.groupby(['window','hidden','split','subset'])[cols].agg(['mean','std']); g.columns=['_'.join(c) for c in g.columns]; g=g.reset_index(); g.to_csv(out/'summary_b6.csv',index=False)
    # Descriptive sensitivity only; retain original architecture, no test-driven tuning.
    val=g[(g.split=='val')&(g.subset=='overall')].sort_values(['mae_mw_mean','window','hidden']); val.to_csv(out/'validation_ranking_b6.csv',index=False)
    diffs=[]
    for (split,subset,seed),sub in m.groupby(['split','subset','seed']):
        base=sub[(sub.window==24)&(sub.hidden==32)].iloc[0]
        for _,r in sub.iterrows():
            diffs.append(dict(split=split,subset=subset,seed=int(seed),window=int(r.window),hidden=int(r.hidden),**{c+'_minus_reference':float(r[c]-base[c]) for c in cols}))
    pd.DataFrame(diffs).to_csv(out/'paired_differences_b6.csv',index=False)
    pd.concat(predictions,ignore_index=True).to_csv(out/'predictions_b6.csv',index=False)
    pd.DataFrame(training).to_csv(out/'training_b6.csv',index=False); pd.DataFrame(audits).to_csv(out/'split_audit_b6.csv',index=False)
    cfg=dict(mode='smoke' if a.smoke_test else 'full',utc=stamp,device=str(device),gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else None,torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__,python=os.sys.version.split()[0],source_sha256=digest,configs=[dict(window=w,hidden=h) for w,h in CONFIGS],seeds=seeds,split_sizes={r:len(ids[r]) for r in ROLES},horizon=1,batch=64,lr=.001,max_epochs=epochs,patience=5,optimizer='Adam',loss='MSE',checkpoint_rule='minimum validation MSE',deterministic_algorithms=True,scaler_rule='single scaler on unique common training input hours of the 12h window',scaler_mean_mw=mean,scaler_std_mw=std,scaler_unique_input_hours=len(common),reference={'window':24,'hidden':32},selection_note='Sensitivity only; no architecture change based on test. Validation ranking reported separately.',test_note='Previously inspected 2025 retrospective benchmark.',elapsed_seconds=time.perf_counter()-start)
    (out/'run_config_b6.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    print('\nTEST SUMMARY:\n',g[(g.split=='test')&(g.subset=='overall')][['window','hidden','mae_mw_mean','mae_mw_std','rmse_mw_mean','rmse_mw_std']].to_string(index=False),flush=True)
    print('Saved:',out,'\nModels:',models,flush=True)
    print('B6 SMOKE TEST: PASS (not report results)' if a.smoke_test else 'B6: PASS',flush=True)
if __name__=='__main__': main()
