"""C3: adapt official LTSF-Linear models to the PJME one-hour benchmark.
Run from project root: python src/c3_pjm_ltsf.py --device cuda
Original model files are imported without modification; training follows V1/B4.
Smoke mode uses small subsets and is NOT a report result.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, hashlib, importlib.util, json, time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import LinearRegression
import train_experiments as v1
import b4_seed_robustness as b4

ROOT=Path(__file__).resolve().parents[1]
SEEDS=[42,123,2024,2025,2026]
NEW={'Linear':25,'NLinear':25,'DLinear':50}
OLD={'LSTM':4513,'MLP':1665,'WeightedLSTM':4513}
COLS=b4.COLS
KEYS=['sample_id','timestamp_utc','actual_mw','is_peak']

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def model_factory(repo,name):
    path=repo/'models'/f'{name}.py'
    if not path.is_file(): raise FileNotFoundError(f'Official model missing: {path}')
    spec=importlib.util.spec_from_file_location(f'c3_official_{name}',path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    config=SimpleNamespace(seq_len=24,pred_len=1,enc_in=1,individual=False)
    class Adapter(nn.Module):
        def __init__(self):
            super().__init__(); self.core=module.Model(config)
            assert sum(p.numel() for p in self.parameters())==NEW[name]
        def forward(self,x):
            y=self.core(x)
            assert y.shape==(len(x),1,1), f'{name}: unexpected output shape {y.shape}'
            return y.squeeze(-1)  # [B,1,1] -> [B,1] avoids unintended MSE broadcasting.
    return Adapter,sha(path)

def compare_reused(path,d,digest):
    cfg=json.loads((path/'run_config_b4.json').read_text(encoding='utf-8'))
    assert cfg['mode']=='full' and cfg['data_sha256']['chronological']==digest, 'B4/local NPZ hash mismatch; do not regenerate data'
    assert cfg['seeds']==SEEDS and cfg['b3_selection']['selected_alpha']==1
    for k,v in dict(window=24,batch=64,lr=.001,max_epochs=30,patience=5,optimizer='Adam').items(): assert cfg[k]==v,(k,cfg[k])
    pred=pd.read_csv(path/'predictions_b4.csv'); met=pd.read_csv(path/'metrics_b4.csv')
    info=pd.read_csv(path/'training_b4.csv')
    expected=b4.make_table(d,np.zeros(len(d['idx_test']))).sort_values('sample_id').reset_index(drop=True)
    rows=[]; tables=[]; infos=[]
    for model,params in OLD.items():
        for seed in SEEDS:
            g=pred[(pred.scheme=='chronological')&(pred.model==model)&(pred.seed==seed)].sort_values('sample_id').reset_index(drop=True)
            for k in KEYS: assert np.array_equal(g[k].to_numpy(),expected[k].to_numpy()),(model,seed,k)
            r=b4.scores(g,'chronological',model,seed,'B4_reused')
            for row in r:
                s=met[(met.scheme=='chronological')&(met.model==model)&(met.seed==seed)&(met.subset==row['subset'])]
                assert len(s)==1 and int(s.iloc[0].n)==row['n']
                assert np.allclose(s.iloc[0][COLS].to_numpy(float),[row[k] for k in COLS],rtol=0,atol=1e-8)
            rows.extend(r); tables.append(g.assign(source='B4_reused'))
            record=info[(info.scheme=='chronological')&(info.model==model)&(info.seed==seed)]
            assert len(record)==1 and int(record.iloc[0].parameters)==params
            infos.append(dict(**record.iloc[0].drop(labels=['source']).to_dict(),source='B4_reused'))
    print('B4 reuse and test alignment: PASS (15 models)',flush=True)
    return rows,tables,infos

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device',choices=['cpu','cuda','auto'],default='auto')
    ap.add_argument('--smoke-test',action='store_true')
    ap.add_argument('--repo',type=Path,default=ROOT/'paper_reproduction'/'LTSF-Linear')
    ap.add_argument('--b4-run',type=Path,default=ROOT/'results'/'extensions'/'B4_20261229T111852552018Z')
    args=ap.parse_args(); smoke=args.smoke_test
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    if device.type=='cpu': torch.set_num_threads(min(2,torch.get_num_threads()))
    d,digest=b4.load_scheme('chronological',smoke)
    if not smoke:
        assert np.array_equal(np.concatenate([d['idx_'+r] for r in ('train','val','test')]),np.arange(43800))
        assert str(d['time_test'][0])=='2025-01-01T05:00:00Z' and str(d['time_test'][-1])=='2026-01-01T04:00:00Z'
    factories={}; hashes={}
    for name in NEW: factories[name],hashes[name]=model_factory(args.repo,name)
    rows=[]; tables=[]; infos=[]
    if not smoke: rows,tables,infos=compare_reused(args.b4_run,d,digest)
    seeds=SEEDS[:1] if smoke else SEEDS; epochs=1 if smoke else 30
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'); tag=('C3_smoke_' if smoke else 'C3_')+stamp
    out=ROOT/'results'/'extensions'/tag; models=ROOT/'models'/tag
    out.mkdir(parents=True,exist_ok=False); models.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    print('=== C3: official LTSF-Linear models on PJME ===\nProject:',ROOT,'\nRepo:',args.repo,'\nDevice:',device,'| Torch:',torch.__version__,'| UTC:',stamp,flush=True)
    print('Train/val/test:',*[len(d['y_'+r]) for r in ('train','val','test')], 'Seeds:',seeds,flush=True)
    # Deterministic closed-form OLS comparator; not repeated over random seeds.
    ols=LinearRegression().fit(d['X_train'].reshape(-1,24).astype(np.float64),d['y_train'].ravel().astype(np.float64))
    pred=ols.predict(d['X_test'].reshape(-1,24).astype(np.float64))*float(d['std'])+float(d['mean'])
    tab=b4.make_table(d,pred)
    rows.extend(b4.scores(tab,'chronological','OLS',-1,'C3_OLS'))
    tables.append(tab.assign(scheme='chronological',model='OLS',seed=-1,source='C3_OLS'))
    pd.DataFrame({'lag_hours':np.arange(24,0,-1),'coefficient':ols.coef_}).to_csv(out/'ols_coefficients_c3.csv',index=False)
    (out/'ols_intercept_c3.json').write_text(json.dumps({'intercept_standardized':float(ols.intercept_)},indent=2),encoding='utf-8')
    for name,factory in factories.items():
        for seed in seeds:
            v1.SEED=seed
            p,info=v1.train_neural(factory,d,device,epochs,f'{name}_seed{seed}',out,models)
            assert info['parameters']==NEW[name]
            tab=b4.make_table(d,p); r=b4.scores(tab,'chronological',name,seed,'C3_new')
            rows.extend(r); tables.append(tab.assign(scheme='chronological',model=name,seed=seed,source='C3_new'))
            infos.append(dict(scheme='chronological',model=name,seed=seed,source='C3_new',**info))
            print(f'{name} seed={seed}: MAE={r[0]["mae_mw"]:.2f} | Peak MAE={r[1]["mae_mw"]:.2f} MW',flush=True)
    m=pd.DataFrame(rows); m.to_csv(out/'metrics_c3.csv',index=False)
    summary=m.groupby(['model','subset'])[COLS].agg(['mean','std']); summary.columns=['_'.join(c) for c in summary.columns]; summary=summary.reset_index()
    n=m.groupby(['model','subset']).size().rename('repetitions').reset_index(); summary=summary.merge(n,on=['model','subset'])
    summary['parameters']=summary.model.map({**NEW,**OLD,'OLS':25}); summary.to_csv(out/'summary_c3.csv',index=False)
    pd.concat(tables,ignore_index=True).to_csv(out/'predictions_c3.csv',index=False)
    pd.DataFrame(infos).to_csv(out/'training_c3.csv',index=False)
    diffs=[]
    if not smoke:
        for (seed,subset),g in m[m.seed!=-1].groupby(['seed','subset']):
            ix=g.set_index('model')
            for name in NEW:
                for ref in OLD:
                    diffs.append(dict(seed=seed,subset=subset,model=name,reference=ref,**{k+'_difference':float(ix.loc[name,k]-ix.loc[ref,k]) for k in COLS}))
    pd.DataFrame(diffs,columns=['seed','subset','model','reference']+[k+'_difference' for k in COLS]).to_csv(out/'paired_differences_c3.csv',index=False)
    meta=dict(mode='smoke' if smoke else 'full',utc=stamp,device=str(device),gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else None,torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__,python=os.sys.version.split()[0],data_sha256=digest,official_repository='https://github.com/cure-lab/LTSF-Linear',official_model_sha256=hashes,repo=str(args.repo),seq_len=24,pred_len=1,enc_in=1,individual=False,dlinear_kernel=25,model_parameters={**NEW,**OLD,'OLS':25},seeds=seeds,split_seed=42,batch=64,lr=.001,max_epochs=epochs,patience=5,optimizer='Adam',loss='MSE (reused WeightedLSTM uses alpha=1)',checkpoint_rule='minimum unweighted validation MSE',deterministic_algorithms=True,b4_run=str(args.b4_run) if not smoke else None,b4_file_sha256={n:sha(args.b4_run/n) for n in ['predictions_b4.csv','metrics_b4.csv','training_b4.csv','run_config_b4.json']} if not smoke else {},new_models=len(NEW)*len(seeds),reused_models=0 if smoke else len(OLD)*len(seeds),ols_seed=-1,elapsed_seconds=time.perf_counter()-start,note='Adaptation, not Electricity reproduction or pretrained transfer. Train from scratch with identical PJME split; official architecture, changed input/output sizes and training protocol. Retrospective test; no new independent dataset. OLS is one deterministic fit; std undefined. No model selection on test.')
    (out/'run_config_c3.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('\nTEST SUMMARY:\n',summary[summary.subset.isin(['overall','top10_percent'])].to_string(index=False),flush=True)
    print('Saved:',out,'\nModels:',models,flush=True)
    print('C3 SMOKE TEST: PASS (not report results)' if smoke else 'C3: PASS',flush=True)

if __name__=='__main__': main()
