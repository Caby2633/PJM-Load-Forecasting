"""Generate report figures from a full experiment directory or its ZIP.
Usage: python src/plot_results.py results/experiments/full_... --out figures
"""
import argparse
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager, dates as mdates


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--out',type=Path,default=Path('figures'))
    args=p.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    z=zipfile.ZipFile(args.run) if args.run.is_file() else None
    def read(name):
        if z:
            matches=[n for n in z.namelist() if Path(n).name==name]
            if len(matches)!=1: raise ValueError(f'Expected one {name}')
            return z.open(matches[0])
        return (args.run/name).open('rb')
    def csv(n):
        with read(n) as f: return pd.read_csv(f)
    with read('run_config.json') as f: config=json.load(f)
    assert config['mode']=='full'
    names={x.name for x in font_manager.fontManager.ttflist}
    for name in ['Microsoft YaHei','SimHei','Noto Sans CJK SC','Noto Sans CJK JP','Arial Unicode MS']:
        if name in names:
            plt.rcParams['font.family']=name; break
    plt.rcParams.update({'axes.unicode_minus':False,'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
    def save(fig,name):
        fig.savefig(args.out/(name+'.png'),dpi=300,bbox_inches='tight',pad_inches=.15)
        plt.close(fig)
    def grouped(labels,mae,rmse,name,ylim=None):
        fig,ax=plt.subplots(figsize=(7.2,4.2),layout='constrained'); x=np.arange(len(labels)); w=.34
        for delta,data,label in [(-w/2,mae,'MAE'),(w/2,rmse,'RMSE')]:
            bars=ax.bar(x+delta,data,w,label=label)
            ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=10)
        ax.set_xticks(x,labels); ax.set_ylabel('预测误差 / MW'); ax.set_ylim(0,ylim or max(rmse)*1.2); ax.legend(frameon=False); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True); save(fig,name)
    m=csv('metrics.csv'); c=m[m.scheme=='chronological'].set_index('model').loc[['Persistence','KNN','MLP','LSTM']]; grouped(c.index,c.mae_mw,c.rmse_mw,'01_baseline_comparison')
    l=m[m.model=='LSTM'].set_index('scheme').loc[['chronological','random']]; grouped(['时间顺序划分','随机划分'],l.mae_mw,l.rmse_mw,'02_split_comparison')
    q=csv('peak_metrics.csv').set_index('subset').loc[['overall','top10_percent']]; grouped(['整体（8760小时）','峰值（876小时）'],q.mae_mw,q.rmse_mw,'03_peak_comparison')
    fig,ax=plt.subplots(figsize=(7.2,4.2),layout='constrained'); h=csv('history_chronological_LSTM.csv'); best=config['neural_training']['chronological_LSTM']['best_epoch']; ax.plot(h.epoch,h.train_mse,'o-',ms=3,label='训练 MSE'); ax.plot(h.epoch,h.val_mse,'s-',ms=3,label='验证 MSE'); ax.axvline(best,ls='--',lw=1.1,color='0.45',label=f'最佳验证轮次：{best}'); ax.set_yscale('log'); ax.set_xlabel('训练轮次 / Epoch'); ax.set_ylabel('标准化空间 MSE（对数刻度）'); ax.set_xticks([1,5,10,15,16,21]); ax.grid(alpha=.2); ax.legend(frameon=False); save(fig,'04_training_loss')
    d=csv('predictions_chronological_LSTM.csv').sort_values('sample_id'); d['t']=pd.to_datetime(d.timestamp_utc,utc=True); peak=d.loc[d.actual_mw.idxmax(),'t']; v=d[(d.t>=peak-pd.Timedelta(hours=36)) & (d.t<=peak+pd.Timedelta(hours=36))]; fig,ax=plt.subplots(figsize=(8.0,4.4),layout='constrained'); ax.plot(v.t,v.actual_mw,label='真实负荷',lw=1.8); ax.plot(v.t,v.predicted_mw,label='LSTM 预测',ls='--',lw=1.5); ax.axvline(peak,color='0.45',ls=':',label='全年最高负荷时刻'); ax.xaxis.set_major_locator(mdates.HourLocator(interval=12)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M')); ax.set_xlabel('时间（UTC）'); ax.set_ylabel('负荷 / MW'); ax.legend(frameon=False); ax.grid(alpha=.2); fig.autofmt_xdate(rotation=25); save(fig,'05_peak_prediction')
    if z: z.close()
    print('Saved 5 figures to',args.out)

if __name__=='__main__': main()
