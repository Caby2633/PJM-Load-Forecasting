# -*- coding: utf-8 -*-
"""Draw report figures from the existing experiment CSVs; no training.
Usage: python src/plot_final_report.py --root . --out report_assets/final_figures
"""
import argparse, re, json, shutil, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path('.')); p.add_argument('--out',type=Path,default=Path('report_assets/final_figures')); a=p.parse_args()
root=a.root.resolve(); out=a.out.resolve(); out.mkdir(parents=True,exist_ok=True)
# No font files distributed. Use a local installed CJK font.
fonts={f.name for f in font_manager.fontManager.ttflist}
for font in ['Microsoft YaHei','Noto Sans CJK SC','Noto Sans CJK JP','SimHei','SimSun','WenQuanYi Zen Hei']:
    if font in fonts: break
else: raise RuntimeError('Install or enable a Chinese font before plotting.')
plt.rcParams.update({'font.family':font,'font.size':10,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#263746','xtick.color':'#334155','ytick.color':'#334155','axes.edgecolor':'#94a3b8','figure.facecolor':'white','savefig.facecolor':'white','axes.titleweight':'medium','legend.frameon':False})
blue='#35678f'; teal='#267b79'; orange='#b65d37'; grey='#8996a5'; navy='#263746'
records={}; checks={}
ids={'B1':'B1_20261229T102959611311Z','B2':'B2_20261229T105118301726Z','B3':'B3_20261229T110312056826Z','B4':'B4_20261229T111852552018Z','B5':'B5_20261229T113239014875Z','B6':'B6_20261229T114804332538Z','C3':'C3_20261229T142239496635Z'}
base=root/'results/experiments/full_20261229T092755022582Z'
def read(path):
    path=Path(path); records[str(path.relative_to(root))]=hashlib.sha256(path.read_bytes()).hexdigest(); return pd.read_csv(path)
def r(stage,name): return read(root/'results/extensions'/ids[stage]/name)
def fig(name, width=7.2,height=3.3):
    f,ax=plt.subplots(figsize=(width,height),layout='constrained'); return f,ax

def save(f,name):
    f.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight',pad_inches=.08); plt.close(f)
def grid(ax,axis='y'):
    ax.grid(axis=axis,alpha=.20,linewidth=.7); ax.set_axisbelow(True)
def points(ax,x,y,sd=None,color=blue,label=None,marker='o'):
    ax.errorbar(x,y,yerr=sd,fmt=marker+'-',color=color,capsize=3,linewidth=1.7,markersize=4,label=label)
def hbar(ax,labels,vals,colors=None):
    y=np.arange(len(labels)); bars=ax.barh(y,vals,color=colors or blue,height=.6); ax.set_yticks(y,labels); ax.invert_yaxis(); ax.bar_label(bars,fmt='%.2f',padding=4,fontsize=9); ax.set_xlim(0,max(vals)*1.18); grid(ax,'x')
# Audit summary means/std against reported per-run metrics.
for st,keys in [('B2',['group']),('B3',['alpha','split','subset']),('B4',['scheme','model','subset']),('B5',['horizon_hours','model','subset']),('B6',['window','hidden','split','subset']),('C3',['model','subset'])]:
    m=r(st,f'metrics_{st.lower()}.csv'); s=r(st,f'summary_{st.lower()}.csv'); g=m.groupby(keys,dropna=False)
    n=0
    for metric in ['mae_mw','rmse_mw','bias_mw']:
        z=g[metric].agg(['mean','std']).reset_index().merge(s,on=keys,validate='one_to_one')
        assert len(z)==len(s)==g.ngroups,(st,len(z),len(s))
        assert np.allclose(z['mean'],z[metric+'_mean'],atol=1e-7)
        assert np.allclose(z['std'].fillna(0),z[metric+'_std'].fillna(0),atol=1e-7)
        n+=len(z)*2
    checks[st]={'aggregate_values_checked':n,'status':'PASS'}
# 1. Dataset summary
s=read(root/'results/data_audit_by_year.csv'); f,ax=fig('annual')
y=s.year.to_numpy(); ax.fill_between(y,s.load_min_mw,s.load_max_mw,color=blue,alpha=.13,label='年度最小—最大'); points(ax,y,s.load_mean_mw,color=blue,label='年度均值'); ax.set_xticks(y); ax.set_ylabel('负荷（MW）'); ax.legend(loc='upper right'); grid(ax); save(f,'01_annual_load')
# 2. B1 six baselines
s=r('B1','metrics_b1.csv').sort_values('mae_mw'); labels={'Persistence':'前24小时持续法','Persistence_1h':'前1小时持续法','LinearRegression':'OLS线性回归','KNN':'KNN','MLP':'MLP','LSTM':'LSTM'}
f,ax=fig('baseline',height=3.8); hbar(ax,[labels[x] for x in s.model],s.mae_mw.to_numpy(),[blue if x=='LSTM' else grey for x in s.model]); ax.set_xlabel('MAE（MW）'); save(f,'02_b1_baselines')
# 3. B2 paired seed plus mean SD
m=r('B2','metrics_b2.csv'); s=r('B2','summary_b2.csv'); order=['A_past_only','B_mixed_purged','C_mixed_overlap']; s=s.set_index('group').loc[order]; f,ax=fig('b2'); x=np.arange(3)
for seed,part in m.groupby('seed'): ax.plot(x,part.set_index('group').loc[order].mae_mw,marker='o',alpha=.6,label=f'Seed {seed}',linewidth=1.1)
ax.errorbar(x,s.mae_mw_mean,yerr=s.mae_mw_std,fmt='D',capsize=5,color=navy,markersize=6,label='均值 ± SD',linewidth=2); ax.set_xticks(x,['A 严格历史','B 混合·隔离','C 混合·重叠']); ax.set_ylabel('MAE（MW）'); ax.legend(ncol=2,fontsize=9); grid(ax); save(f,'03_b2_fixed_test')
# 4. B3 validation selection; scatter both metrics, show eligibility cap.
s=r('B3','selection_b3.csv'); f,ax=fig('selection'); ax.axvline(s.overall_mae_cap_mw.iloc[0],color=orange,linestyle='--',label='整体MAE约束上限');
for row in s.itertuples():
    ax.scatter(row.val_overall_mae_mw,row.val_peak_mae_mw,s=65,c=teal if row.selected else grey,zorder=3); ax.annotate(f'α={row.alpha}'+('（选定）' if row.selected else ''),(row.val_overall_mae_mw,row.val_peak_mae_mw),xytext=(5,5),textcoords='offset points',fontsize=9)
ax.set_xlabel('验证集整体 MAE（MW）'); ax.set_ylabel('验证集峰值 MAE（MW）'); ax.set_xlim(s.val_overall_mae_mw.min()-2,s.val_overall_mae_mw.max()+5); ax.set_ylim(s.val_peak_mae_mw.min()-5,s.val_peak_mae_mw.max()+7); ax.legend(loc='lower right',fontsize=9); grid(ax); save(f,'04_b3_validation_selection')
# 5. B3 test means and SD
s=r('B3','summary_b3.csv').query("split=='test'"); f,ax=fig('weight');
for subset,label,color in [('overall','整体',blue),('top10_percent','峰值',orange)]:
    t=s[s.subset==subset].sort_values('alpha'); points(ax,t.alpha,t.mae_mw_mean,t.mae_mw_std,color,label)
ax.set_xticks([0,1,2,4]); ax.set_xlabel('峰值额外权重 α（α=1 由验证集选定）'); ax.set_ylabel('测试集 MAE（MW）'); ax.legend(); grid(ax); save(f,'05_b3_test_weight')
# 6. B4 fixed-split stability, no random test mixed in
m=r('B4','metrics_b4.csv').query("scheme=='chronological' and subset=='overall'"); f,ax=fig('seed');
for model,label,color in [('LSTM','LSTM',grey),('MLP','MLP',blue),('WeightedLSTM','Weighted-LSTM',teal)]:
    t=m[m.model==model].sort_values('seed'); ax.scatter(np.arange(len(t))+{'LSTM':-.12,'MLP':0,'WeightedLSTM':.12}[model],t.mae_mw,color=color,label=label,s=32)
ax.set_xticks(range(5),['42','123','2024','2025','2026']); ax.set_xlabel('训练随机种子（相同时间划分）'); ax.set_ylabel('MAE（MW）'); ax.legend(ncol=3,fontsize=9); grid(ax); save(f,'06_b4_seed_stability')
# 7. B5 horizon
s=r('B5','summary_b5.csv').query("subset=='overall'"); f,ax=fig('horizon',height=3.7)
for model,label,color,style in [('LastObserved','最近观测值',grey,'--'),('Seasonal24h','前24小时',orange,'--'),('LinearRegression','OLS',navy,':'),('MLP','MLP',teal,'-'),('LSTM','LSTM',blue,'-')]:
    t=s[s.model==model].sort_values('horizon_hours'); ax.plot(np.arange(4),t.mae_mw_mean,marker='o',label=label,color=color,linestyle=style,linewidth=1.5)
ax.set_xticks(range(4),['1','3','6','24']); ax.set_xlabel('直接预测步长（h）'); ax.set_ylabel('MAE（MW）'); ax.legend(ncol=3,fontsize=9); grid(ax); save(f,'07_b5_horizon')
# 8. B6 one-factor configurations, show common reference once per plot as intentionally shared
s=r('B6','summary_b6.csv').query("split=='test' and subset=='overall'"); f,axes=plt.subplots(1,2,figsize=(7.2,3.3),layout='constrained',sharey=True)
for ax,t,key,label in [(axes[0],s[s.hidden==32],'window','历史窗口（h）'),(axes[1],s[s.window==24],'hidden','隐藏单元数')]:
    t=t.sort_values(key); points(ax,np.arange(3),t.mae_mw_mean,t.mae_mw_std,blue); ax.set_xticks(range(3),t[key]); ax.set_xlabel(label); grid(ax)
axes[0].set_ylabel('测试集 MAE（MW）'); axes[0].set_title('固定 hidden=32',fontsize=10); axes[1].set_title('固定 window=24',fontsize=10); save(f,'08_b6_sensitivity')
# 9. Paper comparison. Use paper table 2 published rounded references, parse local log.
log=root/'result.txt'; records['result.txt']=hashlib.sha256(log.read_bytes()).hexdigest(); txt=log.read_text(encoding='utf-8'); pattern=r'Electricity_336_96_(DLinear|NLinear|Linear)_.*?\n\s*mse:([0-9.eE+-]+),\s*mae:([0-9.eE+-]+)'; vals={m:(float(x),float(y)) for m,x,y in re.findall(pattern,txt)}; assert set(vals)=={'DLinear','Linear','NLinear'}
rows=[]
for model,p_mse,p_mae in [('Linear',.140,.237),('NLinear',.141,.237),('DLinear',.140,.237)]:
    x,y=vals[model]; rows.append(dict(model=model,paper_mse=p_mse,local_mse=x,paper_mae=p_mae,local_mae=y,mse_diff_pct=100*(x/p_mse-1),mae_diff_pct=100*(y/p_mae-1)))
s=pd.DataFrame(rows); s.to_csv(out/'C2_reproduction_comparison.csv',index=False,encoding='utf-8-sig'); f,ax=fig('paper'); x=np.arange(3); ax.bar(x-.18,s.mse_diff_pct,width=.34,color=blue,label='MSE'); ax.bar(x+.18,s.mae_diff_pct,width=.34,color=teal,label='MAE'); ax.axhline(0,color=navy,linewidth=.8); ax.set_xticks(x,s.model); ax.set_ylabel('相对论文公布值差异（%）'); ax.set_ylim(-.24,.24); ax.legend(); grid(ax); save(f,'09_c2_reproduction')
# 10. C3 final comparison overall and peak mean MAE
s=r('C3','summary_c3.csv'); t=s.query("subset=='overall'").sort_values('mae_mw_mean'); u=s.query("subset=='top10_percent'").set_index('model').loc[t.model]; f,ax=fig('final',height=4.1); x=np.arange(len(t)); labels=['Weighted-LSTM' if m=='WeightedLSTM' else m for m in t.model]; ax.barh(x-.19,t.mae_mw_mean,height=.34,color=blue,label='整体'); ax.barh(x+.19,u.mae_mw_mean,height=.34,color=orange,label='峰值（真实负荷最高10%）'); ax.set_yticks(x,labels); ax.invert_yaxis(); ax.set_xlabel('MAE（MW）'); ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,fontsize=9); grid(ax,'x'); save(f,'10_c3_final_comparison')
# 11. Deterministically chosen actual peak ±24 h, seed 42 (no selection by error)
m=r('C3','predictions_c3.csv'); t=m.query("model=='LSTM' and seed==42").sort_values('sample_id'); peak=t.loc[t.actual_mw.idxmax(),'sample_id']; f,ax=fig('peak',height=3.6); t=t[t.sample_id.between(peak-24,peak+24)]; x=np.arange(len(t))-24; ax.plot(x,t.actual_mw,color=navy,linewidth=2,label='实际负荷'); ax.plot(x,t.predicted_mw,color=blue,linewidth=1.3,label='LSTM'); w=m.query("model=='WeightedLSTM' and seed==42").set_index('sample_id').loc[t.sample_id]; ax.plot(x,w.predicted_mw,color=orange,linestyle='--',linewidth=1.3,label='Weighted-LSTM'); ax.axvline(0,color=grey,linestyle=':',linewidth=1); ax.set_xlabel('相对2025年实测最大负荷时刻（h）'); ax.set_ylabel('负荷（MW）'); ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=3,fontsize=9); grid(ax); save(f,'11_peak_event')
# 12. V1 training loss
f,ax=fig('loss'); h=read(base/'history_chronological_LSTM.csv'); ax.semilogy(h.epoch,h.train_mse,label='训练 MSE',color=blue); ax.semilogy(h.epoch,h.val_mse,label='验证 MSE',color=orange); e=h.loc[h.val_mse.idxmin(),'epoch']; ax.axvline(e,color=grey,linestyle='--',label=f'最佳验证轮次 {e}'); ax.set_xlabel('Epoch'); ax.set_ylabel('标准化空间 MSE（对数轴）'); ax.xaxis.set_major_locator(MaxNLocator(integer=True)); ax.legend(fontsize=9); grid(ax); save(f,'12_v1_training_loss')
for name in ['LSTM_network.png','LSTM_network.drawio']:
    src=root/'figures'/name
    if src.is_file(): shutil.copy2(src,out/name)
(out/'figure_audit.json').write_text(json.dumps({'official_runs':ids,'summary_audit':checks,'input_sha256':records,'paper_reference':'Zeng et al., AAAI 2023, Table 2, Electricity, prediction length 96. Published rounded values.','note':'Plots read existing outputs; not independent per-prediction metric recalculation. SD is sample standard deviation across seeds.'},ensure_ascii=False,indent=2),encoding='utf-8')
print('D2 FIGURES: PASS |',len(list(out.glob('*.png'))),'PNG files | summary values checked:',sum(x['aggregate_values_checked'] for x in checks.values()))
