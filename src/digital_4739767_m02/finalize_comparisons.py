"""Use exact retained aggregate baselines and tolerance-aware ranking ties.

Only aggregate tables are read. No metric or inference is rerun.
"""
from pathlib import Path
import csv,json,argparse
ATOL=1e-12
METRICS=['precision@5','recall@5','ndcg@5','map@5','hitrate@5','f1@5','ncv@5','coverage']
def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    p=argparse.ArgumentParser();p.add_argument('--project-root',type=Path,required=True);a=p.parse_args();out=Path(__file__).resolve().parents[1]
    source=a.project_root/'results/ijecs_final_corrected/canonical/santander_hprr_pure_relevance_seed42/metrics_nba.csv'
    historical={r['model']:r for r in csv.DictReader(source.open())};comparisons=[];rankings=[]
    for protocol,filename in [('A','CORRECTED_METRICS_FIXED_COHORT.csv'),('B','CORRECTED_METRICS_ELIGIBLE_COHORT.csv')]:
        current={r['model']:r for r in csv.DictReader((out/filename).open())}
        for model,r in current.items():
            for metric in METRICS:
                k='mean_intra_list_diversity' if metric=='ncv@5' else metric
                old=float(historical[model][k]);new=float(r[metric]);delta=new-old
                comparisons.append({'protocol':protocol,'model':model,'metric':metric,'historical_users':10000,'corrected_users':int(r['evaluated_users']),'historical_value':old,'corrected_value':new,'absolute_difference':delta,'relative_difference':delta/old if old else '', 'relative_difference_percent':100*delta/old if old else '', 'difference_within_tolerance':abs(delta)<=ATOL})
        for metric in METRICS:
            k='mean_intra_list_diversity' if metric=='ncv@5' else metric
            hv={m:float(r[k]) for m,r in historical.items()};cv={m:float(r[metric]) for m,r in current.items()}
            for m in current:
                hr=1+sum(v>hv[m]+ATOL for v in hv.values());cr=1+sum(v>cv[m]+ATOL for v in cv.values())
                rankings.append({'protocol':protocol,'model':m,'metric':metric,'historical_rank':hr,'corrected_rank':cr,'rank_change':cr-hr})
    write(out/'BEFORE_AFTER_METRICS.csv',comparisons);write(out/'MODEL_RANK_CHANGES.csv',rankings)
    (out/'COMPARISON_CONVENTIONS.json').write_text(json.dumps({'historical_values':'Exact parsed values from canonical metrics_nba.csv; already reproduced within 1e-12','corrected_values':'Computed from unchanged historical lists and corrected truth','rank_method':'competition rank = 1 + number of values exceeding current value by more than 1e-12','absolute_difference':'signed corrected minus historical, in original metric units','relative_difference':'signed change divided by historical value; blank when historical zero','difference_within_tolerance':'abs(change) <= 1e-12, meaning no resolved numerical change'},indent=2))
    print('Aggregate comparison baselines and tolerance-aware ranks finalized.')
if __name__=='__main__':main()
