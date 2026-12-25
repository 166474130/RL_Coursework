"""Final seed-level analysis of the four CartPole DQN conditions.
Run from the project root: python scripts/analyse_final.py
Requires numpy, pandas, scipy and matplotlib. No training is performed.
"""
import argparse
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon, t

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ['original', 'fixed', 'narrow', 'wide']
LABELS = {'original': 'Original DQN', 'fixed': 'Fixed', 'narrow': 'Narrow', 'wide': 'Wide'}


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
    return adjusted


def pairwise(wide, groups, family):
    rows = []
    for a, b in combinations(groups, 2):
        diff = (wide[b] - wide[a]).to_numpy()
        result = wilcoxon(diff, alternative='two-sided', method='exact')
        lo, hi = t.interval(.95, len(diff)-1, loc=diff.mean(), scale=diff.std(ddof=1)/np.sqrt(len(diff)))
        rows.append(dict(family=family, reference=a, comparison=b, mean_difference=diff.mean(),
                         t_ci95_low_unadjusted=lo, t_ci95_high_unadjusted=hi,
                         n_positive=int((diff > 0).sum()), n_pairs=len(diff),
                         wilcoxon_statistic=result.statistic, p_raw=result.pvalue))
    out = pd.DataFrame(rows)
    out['p_holm'] = holm(out.p_raw)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--processed-dir', type=Path, default=ROOT/'results'/'processed')
    parser.add_argument('--figures-dir', type=Path, default=ROOT/'figures')
    args = parser.parse_args()
    p, f = args.processed_dir, args.figures_dir
    f.mkdir(parents=True, exist_ok=True)
    df = pd.concat([pd.read_csv(p/'main_seed_summary.csv'), pd.read_csv(p/'original_seed_summary.csv')], ignore_index=True)
    keys = ['group','training_seed','delay_steps']
    expected = pd.MultiIndex.from_product([GROUPS, range(11,21),range(9)], names=keys)
    assert len(df)==360 and not df.duplicated(keys).any()
    assert set(pd.MultiIndex.from_frame(df[keys])) == set(expected)
    assert (df.delay_ms == 20*df.delay_steps).all()
    assert df.mean_return.between(1,500).all() and df.success_rate.between(0,1).all()
    df = df.sort_values(keys)
    df.to_csv(p/'final_seed_summary.csv', index=False)
    gen = df[df.delay_steps.isin([6,7,8])].groupby(['group','training_seed']).agg(
        unseen_mean_return=('mean_return','mean'), unseen_success_rate=('success_rate','mean')).reset_index()
    gen.to_csv(p/'final_generalisation_by_seed.csv', index=False)
    rng = np.random.default_rng(2026)
    indices = rng.integers(0, 10, size=(20000,10))  # resample trained seeds, not episodes
    def summarise(values):
        a = np.asarray(values, dtype=float)
        assert len(a)==10
        lo, hi = np.quantile(a[indices].mean(axis=1), [.025,.975])
        return a.mean(), a.std(ddof=1), lo, hi
    rows=[]
    for (g,d),sub in df.groupby(['group','delay_ms']):
        sub=sub.sort_values('training_seed')
        mr,sr,lr,hr=summarise(sub.mean_return)
        ms,ss,ls,hs=summarise(sub.success_rate)
        rows.append(dict(group=g,delay_ms=d,n_seeds=10,mean_return=mr,std_return=sr,return_ci95_low=lr,return_ci95_high=hr,
                         mean_success_rate=ms,std_success_rate=ss,success_ci95_low=ls,success_ci95_high=hs))
    delay=pd.DataFrame(rows)
    delay.to_csv(p/'final_delay_summary.csv',index=False)
    rows=[]
    for g in GROUPS:
        sub=gen[gen.group==g].sort_values('training_seed')
        mr,sr,lr,hr=summarise(sub.unseen_mean_return)
        ms,ss,ls,hs=summarise(sub.unseen_success_rate)
        rows.append(dict(group=g,n_seeds=10,mean_return=mr,std_return=sr,return_ci95_low=lr,return_ci95_high=hr,
                         mean_success_rate=ms,std_success_rate=ss,success_ci95_low=ls,success_ci95_high=hs))
    summary=pd.DataFrame(rows)
    summary.to_csv(p/'final_generalisation_summary.csv',index=False)
    w=gen.pivot(index='training_seed',columns='group',values='unseen_mean_return')
    tests=[]; omnibus=[]
    for gs, family in [(GROUPS[1:], 'primary_three_groups'),(GROUPS,'exploratory_four_groups')]:
        stat,pval=friedmanchisquare(*[w[g] for g in gs])
        omnibus.append(dict(family=family,n_pairs=len(w),df=len(gs)-1,statistic=stat,p_value_asymptotic=pval))
        tests.append(pairwise(w,gs,family))
    omnibus=pd.DataFrame(omnibus); tests=pd.concat(tests,ignore_index=True)
    omnibus.to_csv(p/'final_friedman_tests.csv',index=False)
    tests.to_csv(p/'final_pairwise_tests.csv',index=False)
    for value,lo,hi,scale,ylim,ylabel,name in [
        ('mean_return','return_ci95_low','return_ci95_high',1,(0,500),'Mean episodic return','final_return'),
        ('mean_success_rate','success_ci95_low','success_ci95_high',100,(0,100),'Success rate (%)','final_success')]:
        fig,ax=plt.subplots(figsize=(6.6,4.0),layout='constrained')
        for g,marker,style in zip(GROUPS,['o','s','^','D'],['--','-', '-', '-']):
            q=delay[delay.group==g].sort_values('delay_ms')
            x=q.delay_ms.to_numpy(); y=q[value].to_numpy()*scale
            line,=ax.plot(x,y,marker=marker,linestyle=style,label=LABELS[g],markersize=4)
            ax.fill_between(x,q[lo].to_numpy()*scale,q[hi].to_numpy()*scale,color=line.get_color(),alpha=.12)
        ax.set(xlabel='Action execution delay (ms)',ylabel=ylabel,ylim=ylim,xticks=range(0,161,20))
        ax.axvspan(110,160,color='gray',alpha=.06)
        ax.grid(alpha=.2); ax.legend(frameon=False,fontsize=8)
        for ext in ['pdf','png']: fig.savefig(f/f'{name}.{ext}',dpi=300)
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(5.3,3.8),layout='constrained')
    positions=np.arange(4)
    for _,row in w.iterrows(): ax.plot(positions,row[GROUPS],color='gray',alpha=.25,lw=.8,zorder=1)
    for i,g in enumerate(GROUPS):
        q=summary[summary.group==g].iloc[0]
        ax.scatter(np.full(10,i),w[g],s=18,alpha=.8,zorder=2)
        ax.errorbar(i,q.mean_return,yerr=[[max(0,q.mean_return-q.return_ci95_low)],[max(0,q.return_ci95_high-q.mean_return)]],fmt='D',color='black',capsize=5,zorder=3)
    ax.set(xticks=positions,xticklabels=[LABELS[g] for g in GROUPS],ylabel='Mean return at 120–160 ms',ylim=(0,500))
    ax.grid(axis='y',alpha=.2)
    for ext in ['pdf','png']: fig.savefig(f/f'final_generalisation.{ext}',dpi=300)
    plt.close(fig)
    print('\nFINAL GENERALISATION (seed bootstrap percentile 95% CIs)\n',summary.to_string(index=False))
    print('\nFRIEDMAN TESTS (asymptotic p)\n',omnibus.to_string(index=False))
    print('\nPAIRWISE WILCOXON (two-sided, Holm within each family)\n',tests.to_string(index=False))
    print('\nFinal analysis completed successfully.')

if __name__=='__main__':
    main()
