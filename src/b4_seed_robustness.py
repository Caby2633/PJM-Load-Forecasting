"""B4: five training seeds; reuse frozen B3 chronological results.
Run from project root: python src/b4_seed_robustness.py --device cuda
Requires the unchanged V1 train_experiments.py and B3 script in src.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, hashlib, json, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import train_experiments as v1
import b3_peak_weighted_lstm as b3

ROOT=Path(__file__).resolve().parents[1]
SEEDS=[42,123,2024,2025,2026]
COLS=['mae_mw','rmse_mw','bias_mw','underestimate_pct']

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def load_scheme(scheme, smoke):
    p=ROOT/'data'/'processed'/f'{scheme}.npz'
    with np.load(p,allow_pickle=False) as f: d={k:f[k] for k in f.files}
    assert int(d['seed'])==42 and int(d['window_length'])==24 and float(d['std'])>0
    for role,n,lim in [('train',31536,512),('val',3504,128),('test',8760,128)]:
        assert d['X_'+role].shape==(n,24,1) and d['y_'+role].shape==(n,1)
        assert np.isfinite(d['X_'+role]).all() and np.isfinite(d['y_'+role]).all()
        assert np.allclose(d['y_'+role].astype(float)*float(d['std'])+float(d['mean']),d['y_'+role+'_mw'],atol=.01,rtol=0)
        if smoke:
            for k in ['X_'+role,'y_'+role,'y_'+role+'_mw','idx_'+role,'time_'+role]: d[k]=d[k][:lim]
    if not smoke: assert np.array_equal(np.sort(np.concatenate([d['idx_'+r] for r in ['train','val','test']])),np.arange(43800))
    return d,sha(p)

def scores(table,scheme,model,seed,source):
    y=table.actual_mw.to_numpy(float); p=table.predicted_mw.to_numpy(float); ids=table.sample_id.to_numpy(int)
    mask=b3.peak_mask(y,ids)
    assert np.isfinite(p).all() and len(np.unique(ids))==len(ids)
    assert np.allclose(table.error_mw,p-y,rtol=0,atol=1e-8)
    assert np.array_equal(table.is_peak.to_numpy(bool),mask)
    return [dict(scheme=scheme,model=model,seed=seed,source=source,subset=sub,**b3.score(y[m],p[m]))
            for sub,m in [('overall',np.ones(len(y),bool)),('top10_percent',mask),('non_peak',~mask)]]

def make_table(d,p):
    y=d['y_test_mw'].ravel().astype(float); ids=d['idx_test']; mask=b3.peak_mask(y,ids)
    return pd.DataFrame(dict(sample_id=ids,timestamp_utc=d['time_test'],actual_mw=y,predicted_mw=p,error_mw=p-y,is_peak=mask))

def reuse_b3(path,d,digest):
    cfg=json.loads((path/'run_config_b3.json').read_text(encoding='utf-8'))
    sel=json.loads((path/'selection_b3.json').read_text(encoding='utf-8'))
    assert cfg['mode']=='full' and cfg['source_sha256']==digest, 'B3 and local chronological.npz differ'
    assert cfg['seeds']==SEEDS and cfg['selection']==sel and sel['selected_alpha']==1
    for k,val in dict(window=24,hidden=32,batch=64,lr=.001,max_epochs=30,patience=5,optimizer='Adam').items(): assert cfg[k]==val
    pred=pd.read_csv(path/'predictions_b3.csv'); met=pd.read_csv(path/'metrics_b3.csv')
    hist=pd.read_csv(path/'history_b3.csv'); training=pd.read_csv(path/'training_b3.csv')
    # Independently recheck the frozen validation selection from saved metrics.
    vm=met[met.split.eq('val')].groupby(['alpha','subset']).mae_mw.mean().unstack()
    cap=vm.loc[0,'overall']*1.02
    chosen=int(vm[vm.overall<=cap].sort_values('top10_percent').index[0]); assert chosen==1
    rows=[]; tables=[]; infos=[]
    cols=['sample_id','timestamp_utc','actual_mw','predicted_mw','error_mw','is_peak']
    for alpha,model in [(0,'LSTM'),(1,'WeightedLSTM')]:
        for seed in SEEDS:
            tab=pred[(pred.alpha==alpha)&(pred.seed==seed)&(pred.split=='test')][cols].sort_values('sample_id').reset_index(drop=True)
            expected=make_table(d,np.zeros(len(d['idx_test']))).sort_values('sample_id').reset_index(drop=True)
            for k in ['sample_id','timestamp_utc','actual_mw','is_peak']: assert np.array_equal(tab[k].to_numpy(),expected[k].to_numpy()), k
            r=scores(tab,'chronological',model,seed,'B3_reused')
            for row in r:
                saved=met[(met.alpha==alpha)&(met.seed==seed)&(met.split=='test')&(met.subset==row['subset'])]
                assert len(saved)==1 and int(saved.iloc[0].n)==row['n']
                assert np.allclose(saved.iloc[0][COLS].to_numpy(float),[row[c] for c in COLS],rtol=0,atol=1e-8)
            rows.extend(r); tables.append(tab.assign(scheme='chronological',model=model,seed=seed,source='B3_reused'))
            info=training[(training.alpha==alpha)&(training.seed==seed)].iloc[0]; hh=hist[(hist.alpha==alpha)&(hist.seed==seed)]
            assert len(hh)==info.epochs_run and hh.loc[hh.val_mse.idxmin(),'epoch']==info.best_epoch
            infos.append(dict(scheme='chronological',model=model,seed=seed,source='B3_reused',parameters=4513,epochs_run=int(info.epochs_run),best_epoch=int(info.best_epoch),best_val_mse=float(info.best_val_mse)))
    return rows,tables,infos,cfg

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    ap.add_argument('--smoke-test',action='store_true')
    ap.add_argument('--b3-run',type=Path,default=ROOT/'results'/'extensions'/'B3_20261229T110312056826Z')
    args=ap.parse_args(); smoke=args.smoke_test
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    if device.type=='cpu': torch.set_num_threads(min(2,torch.get_num_threads()))
    data={}; hashes={}
    for scheme in ['chronological','random']: data[scheme],hashes[scheme]=load_scheme(scheme,smoke)
    rows=[]; tables=[]; infos=[]; b3cfg=None
    if not smoke:
        rows,tables,infos,b3cfg=reuse_b3(args.b3_run,data['chronological'],hashes['chronological'])
        print('B3 reuse: PASS (10 models; alpha 0 and frozen alpha 1)',flush=True)
    else: print('Smoke: new training only; B3 reuse checked in full mode.',flush=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'); tag=('B4_smoke_' if smoke else 'B4_')+stamp
    out=ROOT/'results'/'extensions'/tag; models=ROOT/'models'/tag
    out.mkdir(parents=True,exist_ok=False); models.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter(); seeds=SEEDS[:1] if smoke else SEEDS; epochs=1 if smoke else 30
    print('=== B4 seed robustness ===\nProject:',ROOT,'\nDevice:',device,'| Torch:',torch.__version__,'| UTC:',stamp,flush=True)
    print('Training seeds:',seeds,'| split seed fixed at 42',flush=True)
    for scheme,model,cls in [('chronological','MLP',v1.MLPRegressor),('random','LSTM',v1.LSTMRegressor)]:
        for seed in seeds:
            # V1 exposes one seed global used by both model initialization and DataLoader.
            v1.SEED=seed
            d=data[scheme]; name=f'{scheme}_{model}_seed{seed}'
            p,info=v1.train_neural(cls,d,device,epochs,name,out,models)
            tab=make_table(d,p); r=scores(tab,scheme,model,seed,'B4_new')
            rows.extend(r); tables.append(tab.assign(scheme=scheme,model=model,seed=seed,source='B4_new'))
            infos.append(dict(scheme=scheme,model=model,seed=seed,source='B4_new',**info))
            print(f'{name}: MAE={r[0]["mae_mw"]:.2f} RMSE={r[0]["rmse_mw"]:.2f} MW',flush=True)
    m=pd.DataFrame(rows); m.to_csv(out/'metrics_b4.csv',index=False)
    summary=m.groupby(['scheme','model','subset'])[COLS].agg(['mean','std']); summary.columns=['_'.join(c) for c in summary.columns]; summary=summary.reset_index(); summary.to_csv(out/'summary_b4.csv',index=False)
    pd.concat(tables,ignore_index=True).to_csv(out/'predictions_b4.csv',index=False)
    pd.DataFrame(infos).to_csv(out/'training_b4.csv',index=False)
    diffs=[]
    if not smoke:
        for (seed,subset),g in m.groupby(['seed','subset']):
            x=g.set_index(['scheme','model']); base=x.loc[('chronological','LSTM')]
            for scheme,model in [('chronological','MLP'),('chronological','WeightedLSTM'),('random','LSTM')]:
                row=x.loc[(scheme,model)]
                diffs.append(dict(seed=seed,subset=subset,scheme=scheme,model=model,comparison='same_test' if scheme=='chronological' else 'different_test_descriptive',**{c+'_minus_chronological_LSTM':float(row[c]-base[c]) for c in COLS}))
    pd.DataFrame(diffs,columns=['seed','subset','scheme','model','comparison']+[c+'_minus_chronological_LSTM' for c in COLS]).to_csv(out/'paired_differences_b4.csv',index=False)
    meta=dict(mode='smoke' if smoke else 'full',utc=stamp,device=str(device),gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else None,torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__,python=os.sys.version.split()[0],seeds=seeds,split_seed=42,data_sha256=hashes,window=24,hidden=32,mlp_hidden=64,batch=64,lr=.001,max_epochs=epochs,patience=5,optimizer='Adam',loss='MSE (B3 reused WeightedLSTM uses frozen alpha=1)',checkpoint_rule='minimum unweighted validation MSE',deterministic_algorithms=True,b3_run=str(args.b3_run) if not smoke else None,b3_selection=b3cfg['selection'] if b3cfg else None,b3_file_sha256={n:sha(args.b3_run/n) for n in ['predictions_b3.csv','metrics_b3.csv','selection_b3.json','run_config_b3.json']} if not smoke else {},new_models=2*len(seeds),reused_models=10 if not smoke else 0,test_note='Retrospective benchmark; random and chronological test samples differ. Seed repetition varies model initialization and shuffling, not splits; no independence claim.',elapsed_seconds=time.perf_counter()-start)
    (out/'run_config_b4.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('\nTEST SUMMARY (mean +/- sample SD):\n',summary[summary.subset!='non_peak'].to_string(index=False),flush=True)
    print('Saved:',out,'\nModels:',models,flush=True)
    print('B4 SMOKE TEST: PASS (not report results)' if smoke else 'B4: PASS',flush=True)

if __name__=='__main__': main()
