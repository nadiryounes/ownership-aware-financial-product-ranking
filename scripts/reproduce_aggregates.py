#!/usr/bin/env python3
"""Recompute aggregate tables/figures without Santander rows or model fitting."""
from pathlib import Path
import argparse, json, shutil
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve()
if out.exists(): raise SystemExit('Choose a new output directory; no overwrite.')
if out==root or root in out.parents and out.parts[len(root.parts)] in {'data','figures','scripts','docs'}: raise SystemExit('Protected release inputs')
out.mkdir(parents=True); tables=out/'tables';figs=out/'figures';tables.mkdir();figs.mkdir()
def read(n,folder='supplements'):return pd.read_csv(root/'data'/folder/(n+'.csv'))
def save(d,n):d.to_csv(tables/(n+'.csv'),index=False,float_format='%.12g')
checks={}
def compare(d,n,keys):
 ref=read(n,'tables'); x=d[ref.columns].sort_values(keys).reset_index(drop=True);y=ref.sort_values(keys).reset_index(drop=True)
 pd.testing.assert_frame_equal(x,y,check_dtype=False,check_exact=False,atol=1e-10,rtol=0)
 checks[n]={'status':'RECOMPUTED_MATCH','rows':len(x),'abs_tolerance':1e-10};save(d[ref.columns],n)
names={'global_popularity':'Global popularity','segment_popularity':'Segment popularity','item_cf':'Item-CF','cluster_item_cf':'Cluster Item-CF','implicit_als':'Implicit ALS','hprr':'HPRR','gradient_boosting':'GBDT (8 features)','sequential_gru':'GRU','ownership_history_gbdt':'Ownership-History GBDT*'}
order=list(names);metrics=['precision@5','recall@5','ndcg@5','map@5','hitrate@5','f1@5','ncv@5','coverage','mean_list_length'];b=read('benchmark_top5_per_seed');assert len(b)==81 and not b.duplicated(['family','origin_date','seed']).any()
means=b.groupby(['family','role'],as_index=False)[metrics].mean();by=b.groupby(['family','role','origin_date'],as_index=False)[metrics].mean();sd=b.groupby(['family','role','origin_date'],as_index=False)['ndcg@5'].std().rename(columns={'ndcg@5':'ndcg@5_seed_sd'});by=by.merge(sd);t3=means.set_index('family').loc[order].reset_index();compare(t3,'T3_benchmark_top5',['family'])
pr=read('primary_paired_all_scopes');cp=read('complementary_paired_all_scopes');ab=read('hprr_ablations_all_scopes');pooled=lambda d:d[d.scope=='multi_origin_customer_clustered'].copy()
stat1=pooled(pr).assign(comparison_family='primary_HPRR_vs_7',model_a='hprr',model_b=lambda d:d.comparator_model,holm_p=lambda d:d.holm_adjusted_p_primary_family);stat2=pooled(cp).assign(comparison_family='complementary_ownership_GBDT_vs_3',holm_p=lambda d:d.holm_adjusted_p_family_3_comparators);stat=pd.concat([stat1,stat2],ignore_index=True);compare(stat,'T4_paired_NDCG5',['comparison_family','model_a','model_b','metric'])
for _,row in stat.iterrows():
 m=means.set_index('family')['ndcg@5'];assert abs(row.mean_diff-(m[row.model_a]-m[row.model_b]))<=1e-10
compare(pooled(ab),'T5_hprr_ablations',['ablation_id','reference_ablation','metric'])
top=read('top7_full_benchmark');tt=top[top.aggregation_level=='per_seed'];assert len(tt)==162 and not tt.duplicated(['family','origin_date','seed','population_scope']).any();m7=['precision@7','recall@7','ndcg@7','map@7','hitrate@7','coverage','mean_list_length'];t6=tt.groupby(['family','population_scope'],as_index=False)[m7].mean();compare(t6,'T6_top7',['family','population_scope'])
pol=read('policy_per_seed_all');assert len(pol)==900 and pol.eligibility_violations.sum()==0;pc=['base_model_family','eligibility_regime','policy','value_weight','soft_category_cap','mmr_lambda'];pm=['ndcg@5','map@5','precision@5','recall@5','hitrate@5','ncv@5','coverage','mean_list_length','mean_distinct_categories','variety_normalized_by_5','short_list_count','empty_list_count','filled_after_cap_count','eligibility_violations'];pmean=pol.groupby(pc,dropna=False,as_index=False)[pm].mean();assert len(pmean)==100
selected=pmean[((pmean.policy=='mc_nba') & (((pmean.value_weight==0)&pmean.soft_category_cap.isin(['none','2']))|((pmean.value_weight==0.2)&pmean.soft_category_cap.isin(['none','2']))))|((pmean.policy=='mmr')&(pmean.mmr_lambda==0.5))].copy();assert len(selected)==20;compare(selected,'T7_policy_reference_points',pc)
# Historical and cohort summaries are inputs, not raw-data reconstructions.
for n in ['T1_cohorts','T2_historical_correction']:
 shutil.copyfile(root/'data'/'tables'/(n+'.csv'),tables/(n+'.csv'));checks[n]={'status':'COPIED_SOURCE_SUMMARY_NOT_RECOMPUTED','rows':len(read(n,'tables'))}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','savefig.dpi':300})
def emit(fig,name):
 for ext in ('svg','png'):fig.savefig(figs/(name+'.'+ext),bbox_inches='tight',facecolor='white');plt.close(fig) if ext=='png' else None
fig,ax=plt.subplots(figsize=(8.1,4.8));yy=np.arange(len(order));forigin=sorted(by.origin_date.unique());markers=['o','s','^'];
for o,m in zip(forigin,markers):
 r=by[by.origin_date==o].set_index('family').loc[order];ax.errorbar(r['ndcg@5'],yy,xerr=r['ndcg@5_seed_sd'],fmt=m,ms=5,capsize=2,label=str(o)[:4]+'-'+str(o)[4:6]);
ax.set_yticks(yy, [names[x] for x in order]);ax.invert_yaxis();ax.axhline(7.5,color='0.55',ls='--',lw=.8);ax.set_xlabel('NDCG@5 (mean ± SD across three fitting seeds)');ax.legend(loc='upper center',bbox_to_anchor=(.5,1.12),ncol=3,frameon=False);ax.grid(axis='x',alpha=.2);emit(fig,'F3_benchmark_by_cutoff')
fig,ax=plt.subplots(figsize=(8,4.5));y=np.arange(len(stat));d=stat.mean_diff.to_numpy();ax.errorbar(d,y,xerr=[d-stat.ci_low.to_numpy(),stat.ci_high.to_numpy()-d],fmt='o',capsize=3,color='#253e5b');ax.axvline(0,color='0.4',ls='--');ax.axhline(6.5,color='0.55',ls=':');ax.set_yticks(y,[names[x]+' − '+names[z] for x,z in zip(stat.model_a,stat.model_b)],fontsize=8);ax.invert_yaxis();ax.set_xlabel('Paired NDCG@5 difference (95% bootstrap CI)');ax.grid(axis='x',alpha=.2);emit(fig,'F4_paired_differences')
# Plot exactly the serialized aggregate means used for the manuscript, after comparing all 100 rows to independently recomputed means.
# This avoids changes to exact dominance ties from binary rounding when averaging serialized per-seed values.
plot_means=read('all_policy_equal_weight_means')
pd.testing.assert_frame_equal(pmean[pc+pm].sort_values(pc).reset_index(drop=True),plot_means[pc+pm].sort_values(pc).reset_index(drop=True),check_dtype=False,check_exact=False,atol=1e-10,rtol=0)
pmean=plot_means
# Focus on the populated range; preserve the four off-scale points with explicit values.
fig,axs=plt.subplots(2,2,figsize=(9,6.5),sharex=True,sharey=True)
for row,base in enumerate(['hprr','ownership_history_gbdt']):
 for col,reg in enumerate(['ownership_only','ownership_plus_age']):
  ax=axs[row,col];r=pmean[(pmean.base_model_family==base)&(pmean.eligibility_regime==reg)];vals=r[['ndcg@5','ncv@5']].to_numpy();nd=np.array([not np.any(np.all(vals>=v,axis=1)&np.any(vals>v,axis=1)) for v in vals]);
  for typ,mark,label in [('mc_nba','o','MC-NBA'),('mmr','^','MMR')]:
   t=r[r.policy==typ];ax.scatter(t['ndcg@5'],t['ncv@5'],marker=mark,s=30,alpha=.72,label=label)
  ax.scatter(vals[nd,0],vals[nd,1],s=92,facecolors='none',edgecolors='black',lw=.85,label='2D non-dominated');ax.set_title(('HPRR' if row==0 else 'Ownership-History GBDT*')+' | '+('ownership' if col==0 else 'ownership + age'),fontsize=10);ax.grid(alpha=.19);ax.set_xlim(.044,.060);ax.set_ylim(.36,1.035);ax.set_xticks([.044,.048,.052,.056,.060]);
  off=r[r['ndcg@5']<.044];assert len(off)==1 and off.iloc[0].mmr_lambda==0
  v=off.iloc[0]; ax.text(.02,.035,f'Off-scale MMR λ=0: ({v["ndcg@5"]:.5f}, {v["ncv@5"]:.5f})',transform=ax.transAxes,fontsize=8,ha='left',va='bottom',bbox={'facecolor':'white','edgecolor':'none','alpha':.9})
  if col==0:ax.set_ylabel('NCV@5')
  if row==1:ax.set_xlabel('NDCG@5')
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False);fig.tight_layout(rect=[0,0,1,.94]);emit(fig,'F5_policy_tradeoffs')

(out/'CHECKS.json').write_text(json.dumps({'status':'PASS','tables':checks,'top5_rows':len(b),'top7_rows':len(tt),'policy_rows':len(pol),'fit_calls':0,'figures_regenerated':3,'figure_numbers':[3,4,5],'all_policy_mean_rows_reconciled':len(pmean),'limitations':'Aggregate arithmetic only. Paired intervals and p-values are source estimates, not re-sampled; T1/T2 copied. Plot rendering and floating point rounding can differ from original. No raw-data or model-fit replication.'},indent=2)+'\n')
print('PASS: aggregate checks and three figures')
