#!/usr/bin/env python3
"""Fig. 5: paired donor-selection performance relative to GeoNear; no RF fits."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent.parent / 'modeling' / 'results_final'
ROOT = BASE / 'donor_index'
OUT = BASE / 'figures'
STRATEGIES = ['LogPrecipNear','GeoLogPrecip','AridityNear','GeoAridity','ClimateNear','GeoClimate','MeteoReducedNear','GeoMeteoReduced','SMNear','GeoSM']
LABELS = ['Precip\nNear','Geo\nPrecip','Aridity\nNear','Geo\nAridity','Climate\nNear','Geo\nClimate','Meteo\nNear','Geo\nMeteo','SM\nNear','Geo\nSM']
COLORS = ['#91B9D5']*4 + ['#427DA8']*4 + ['#C88C56']*2
# Figure settings (standalone)
FIG_WIDTH, FIG_HEIGHT = 12.5, 4.8
DPI = 600
FONT_FAMILY = 'DejaVu Sans'
FONT_SIZE, TITLE_SIZE, AXIS_LABEL_SIZE = 12, 14, 13
TICK_SIZE, LEGEND_SIZE, ANNOTATION_SIZE = 12, 12, 12
X_TICK_SIZE = 8  # Ten categories per panel; adjust if needed.
BAR_LABEL_SIZE = 9
TITLE_X = (0.0, 0.0)
TITLE_Y = (1.0, 1.0)
TITLE_PAD = (12, 12)
X_TICK_PAD = 3
Y_LABEL_PAD = 4
Y_LIMITS = (None, (0, 108))
Y_TICKS = (None, np.arange(0, 101, 20))
plt.rcParams.update({'font.family': FONT_FAMILY, 'font.size': FONT_SIZE,
                     'axes.titlesize': TITLE_SIZE, 'axes.labelsize': AXIS_LABEL_SIZE,
                     'xtick.labelsize': TICK_SIZE, 'ytick.labelsize': TICK_SIZE,
                     'legend.fontsize': LEGEND_SIZE, 'savefig.dpi': DPI,
                     'axes.spines.top': False, 'axes.spines.right': False})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--scenario',choices=['main','buffer50','k5','rf_flexible','rf_regularized'],default='main')
    p.add_argument('--metric',choices=['nrmse_sd','ubnrmse_sd','anomaly_r'],default='nrmse_sd')
    p.add_argument('--all-indices',action='store_true',help='Read the six main indices from the all-index output instead')
    a=p.parse_args()
    source=a.root/a.scenario/('all_indices' if a.all_indices else 'main_indices')/'selection'
    df=pd.read_csv(source/'paired_comparison.csv',dtype={'test_id':str})
    k=5 if a.scenario=='k5' else 3
    df=df[df.donor_n.eq(k)&df.strategy.isin(STRATEGIES)].copy()
    if df.test_id.isna().any(): raise ValueError('Missing target IDs')
    ids=sorted(df.test_id.unique())
    if len(ids)!=35 or df.duplicated(['test_id','strategy']).any() or set(zip(df.test_id,df.strategy))!={(t,s) for t in ids for s in STRATEGIES}:
        raise ValueError('Expected 35 targets for each of the ten alternative strategies')
    metric=a.metric; col='delta_'+metric; higher=metric=='anomaly_r'
    for field in (col, metric, 'geo_'+metric):
        df[field] = pd.to_numeric(df[field], errors='raise')
        if np.isinf(df[field]).any(): raise ValueError(f'Infinite values in {field}')
    if df.groupby('test_id')['geo_'+metric].nunique(dropna=False).gt(1).any():
        raise ValueError('Inconsistent GeoNear baseline within target')
    if not np.allclose(df[col],df[metric]-df['geo_'+metric],equal_nan=True): raise ValueError('Paired differences do not match GeoNear')
    name={'nrmse_sd':'nRMSE','ubnrmse_sd':'nubRMSE','anomaly_r':'Anomaly correlation'}[metric]
    vals=[df[df.strategy.eq(s)].set_index('test_id').reindex(ids)[col].to_numpy(float) for s in STRATEGIES]
    valid=[v[np.isfinite(v)] for v in vals]
    if any(len(v)==0 for v in valid): raise ValueError('No valid paired differences')
    counts=[int(np.sum(v>0 if higher else v<0)) for v in valid]; pct=[100*n/len(v) for n,v in zip(counts,valid)]
    fig,(ax,bx)=plt.subplots(1,2,figsize=(FIG_WIDTH,FIG_HEIGHT))
    pos=np.arange(1,11)
    bp=ax.boxplot(valid,positions=pos,widths=.55,patch_artist=True,showfliers=False,whis=(5,95),medianprops={'color':'#222222','linewidth':2},boxprops={'edgecolor':'#555555'},whiskerprops={'color':'#777777'},capprops={'color':'#777777'})
    rng=np.random.default_rng(42)
    for i,(x,v,c,patch) in enumerate(zip(pos,vals,COLORS,bp['boxes'])):
        patch.set_facecolor(c); patch.set_alpha(.23)
        if i%2: patch.set_hatch('//')
        jitter=rng.uniform(-.16,.16,len(v)); ok=np.isfinite(v)
        ax.scatter(x+jitter[ok],v[ok],s=18,c=c,alpha=.8,edgecolors='white',linewidths=.35,zorder=3)
    ax.axhline(0,color='#777777',ls='--',lw=1)
    ax.set_ylabel(
        rf"$\mathrm{{{name.replace(' ', '~')}}}_{{\mathrm{{strategy}}}}"
        rf"-\mathrm{{{name.replace(' ', '~')}}}_{{\mathrm{{GeoNear}}}}$"
    )

    ax.set_title(f'(a) Differences in {name}',
                 loc='left', fontweight='bold',
                 x=TITLE_X[0], y=TITLE_Y[0], pad=TITLE_PAD[0])
    bars=bx.bar(pos,pct,color=COLORS,width=.65,edgecolor='#666666',linewidth=.5)
    for i,(bar,n,v,y) in enumerate(zip(bars,counts,valid,pct)):
        if i%2: bar.set_hatch('//')
        bx.text(bar.get_x()+bar.get_width()/2,y+2,f'{n}/{len(v)}',ha='center',fontsize=BAR_LABEL_SIZE)
    bx.axhline(50,color='#777777',ls='--',lw=1)
    bx.set_ylabel('Targets improved (%)'); bx.set_title('(b) Improvement frequency',loc='left',fontweight='bold',x=TITLE_X[1],y=TITLE_Y[1],pad=TITLE_PAD[1])
    for axis in (ax,bx):
        axis.set_xticks(pos,LABELS); axis.set_xlim(.4,10.6)
        axis.tick_params(axis='x',pad=X_TICK_PAD,labelsize=X_TICK_SIZE)
        axis.grid(axis='y',alpha=.25,ls='--'); axis.set_axisbelow(True)
    for i, axis in enumerate((ax,bx)):
        axis.yaxis.labelpad = Y_LABEL_PAD
        if Y_TICKS[i] is not None: axis.set_yticks(Y_TICKS[i])
        if Y_LIMITS[i] is not None: axis.set_ylim(*Y_LIMITS[i])
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = '_all_indices' if a.all_indices else ''
    stem=OUT/f'fig5_final_{a.scenario}_{metric}{suffix}'

    fig.subplots_adjust(
        left=0.08,
        right=0.98,
        bottom=0.15,
        top=0.90,
        wspace=0.25,
    )

    fig.savefig(stem.with_suffix('.png'),dpi=DPI,bbox_inches=None,facecolor='white')
    plt.close(fig)
    print(pd.DataFrame({'strategy':STRATEGIES,'median_delta':[np.median(v) for v in valid],'improved_n':counts,'valid_n':[len(v) for v in valid],'improved_pct':pct}).to_string(index=False))
    print('Saved:',stem)

if __name__=='__main__': main()
