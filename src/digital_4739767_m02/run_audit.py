"""Mission 02: immutable historical-list evaluation and aggregate-only outputs.

Reads prepared local files. Does not fit models, generate recommendations,
download data, import project runners, or write any individual-level output.
"""
from pathlib import Path
import argparse,csv,hashlib,json,sys,time,platform,concurrent.futures,collections
import numpy as np
import pandas as pd
from metrics_vectorized import METRICS,evaluate,aggregate,validate_alignment,reconcile
from metrics_independent import evaluate_one
from paired_inference import paired,holm

RUN=Path('results/ijecs_final_corrected/canonical/santander_hprr_pure_relevance_seed42')
PREP=Path('banking_nba_data/santander_prepared_v2')
ATOL=1e-12
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def write_json(path,data):path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def write_csv(path,rows):
    if not rows:raise ValueError('Refuse empty result table')
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ensure(condition,label):
    if not bool(condition):raise RuntimeError(label)
def parse_items(s):return tuple(int(x) for x in str(s).split(';') if x!='')

def verify_sources(root,out):
    manifest=json.loads((root/RUN/'reproducibility_manifest.json').read_text())
    output_hashes=json.loads((root/RUN/'output_hashes.json').read_text())
    snapshot={}
    for line in (root/'SHA256SUMS_FINAL_PROJECT.txt').read_text().splitlines():
        h,p=line.split('  ',1);snapshot[p.removeprefix('./')]=h
    required=[PREP/n for n in ['interactions.csv','profiles.csv','products.csv','ownership_at_test_cutoff.csv.gz','initial_holdings.csv.gz','split_protocol.json','dataset_metadata.json']]
    required += [RUN/n for n in ['per_user_metrics_nba.csv','metrics_nba.csv','summary.json','output_hashes.json','reproducibility_manifest.json','ownership_mask_validation.json','recommendation_validity_summary.json']]
    records=[]
    for rel in required:
        expected=[]
        for a in manifest['dataset_fingerprints']:
            if rel==PREP/Path(a['path']).name:expected.append({'manifest':str(RUN/'reproducibility_manifest.json'),'sha256':a['sha256'],'size_bytes':a['size_bytes']})
        for source,entries in [(RUN/'reproducibility_manifest.json',manifest['output_hashes_before_reproducibility_manifest']),(RUN/'output_hashes.json',output_hashes)]:
            for a in entries:
                if rel==RUN/a['file']:expected.append({'manifest':str(source),'sha256':a['sha256'],'size_bytes':a['size_bytes']})
        if str(rel) in snapshot:expected.append({'manifest':'SHA256SUMS_FINAL_PROJECT.txt','sha256':snapshot[str(rel)]})
        p=root/rel;actual=sha(p) if p.is_file() else None
        okay=bool(expected) and p.is_file() and all(actual==x['sha256'] and (x.get('size_bytes',p.stat().st_size)==p.stat().st_size) for x in expected)
        records.append({'path':str(rel),'exists':p.is_file(),'observed_sha256':actual,'historical_evidence':expected,'status':'PASS' if okay else 'BLOCKED'})
    report={'status':'PASS' if all(x['status']=='PASS' for x in records) else 'BLOCKED','required_file_count':len(required),'files':records,'historical_snapshot_sha256':sha(root/'SHA256SUMS_FINAL_PROJECT.txt'),'interpretation':'File-integrity comparison with retained local historical manifests, not a signed third-party attestation.'}
    write_json(out/'SOURCE_HASH_VERIFICATION.json',report)
    ensure(report['status']=='PASS','Phase A blocked by missing/discrepant indispensable input')
    print('PHASE A PASS: 14 indispensable files agree with historical hashes.',flush=True)
    return manifest

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--project-root',type=Path,required=True);parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args();root=args.project_root.resolve();out=Path(__file__).resolve().parents[1]
    started=time.time();manifest=verify_sources(root,out)
    summary=json.loads((root/RUN/'summary.json').read_text());protocol=json.loads((root/PREP/'split_protocol.json').read_text())
    per=pd.read_csv(root/RUN/'per_user_metrics_nba.csv',dtype={'customer_id':str},keep_default_na=False)
    saved=pd.read_csv(root/RUN/'metrics_nba.csv').set_index('model')
    models=list(saved.index);ensure(len(models)==13 and set(models)==set(per.model.unique()),'13-method set mismatch')
    groups={m:per.loc[per.model==m].reset_index(drop=True) for m in models}
    reference=groups['hprr'];user_idx=reference.user_idx.to_numpy(dtype=np.int64);ids=reference.customer_id.tolist()
    ensure(len(reference)==10000,'Canonical cohort size mismatch')
    ensure(len(set(ids))==10000,'Duplicate canonical customer rows')
    ensure(np.all(np.diff(user_idx)>0),'Historical user-index order not strictly increasing')
    cohort_hash=hashlib.sha256('\n'.join(ids).encode()).hexdigest()
    ensure(cohort_hash==summary['evaluation_cohort_sha256'],'Historical cohort hash mismatch')
    for m,g in groups.items():
        validate_alignment(list(zip(reference.user_idx,reference.customer_id)),list(zip(g.user_idx,g.customer_id)))
        ensure(g.relevant_items.equals(reference.relevant_items),'Relevant-set strings disagree across methods')
    # Preserve the historical pandas inference -> str conversion and lexical mapping.
    inter=pd.read_csv(root/PREP/'interactions.csv')
    profiles=pd.read_csv(root/PREP/'profiles.csv',usecols=['customer_id'])
    products=pd.read_csv(root/PREP/'products.csv')
    for df in [inter,profiles,products]:
        for col in ['customer_id','product_id']:
            if col in df:df[col]=df[col].astype(str)
    inter['interaction_date']=pd.to_datetime(inter.interaction_date,errors='coerce')
    inter=inter.sort_values(['customer_id','product_id','interaction_date']).dropna(subset=['customer_id','product_id']).drop_duplicates(['customer_id','product_id','interaction_date'],keep='last').reset_index(drop=True)
    customers=sorted(set(inter.customer_id)|set(profiles.customer_id))
    pids=sorted(set(inter.product_id)|set(products.product_id))
    ensure(len(customers)==920242 and len(pids)==24,'Historical mapping dimensions mismatch')
    cindex=pd.Index(customers);pindex=pd.Index(pids)
    ensure(np.array_equal(np.asarray(customers,dtype=object)[user_idx],np.asarray(ids,dtype=object)),'Historical user mapping mismatch')
    products=products.set_index('product_id').loc[pids].reset_index()
    ensure(not products.product_id.duplicated().any(),'Duplicate product metadata')
    categories=products.category.fillna('unknown').astype(str).tolist()
    catmap={s:i for i,s in enumerate(sorted(set(categories)))};catcodes=[catmap[s] for s in categories]
    write_csv(out/'PRODUCT_INDEX_MAPPING.csv',[{'product_index':i,'product_code':pid,'category':categories[i]} for i,pid in enumerate(pids)])
    train_end=pd.Timestamp(protocol['train_end']);cutoff=pd.Timestamp(protocol['validation_end'])
    ensure(str(cutoff.date())=='2016-01-28','Unexpected decision cutoff')
    date=inter.interaction_date
    counts={'train_interactions':int((date<=train_end).sum()),'calibration_interactions':int(((date>train_end)&(date<=cutoff)).sum()),'test_interactions':int((date>cutoff).sum())}
    ensure(all(counts[k]==summary[k] for k in counts),'Temporal event counts disagree with historical summary')
    test=inter.loc[date>cutoff,['customer_id','product_id','interaction_date']]
    global_truth=np.zeros((len(customers),24),dtype=bool)
    rr=cindex.get_indexer(test.customer_id);cc=pindex.get_indexer(test.product_id)
    ensure(np.all(rr>=0) and np.all(cc>=0),'Unmapped future interaction')
    global_truth[rr,cc]=True
    future=np.flatnonzero(global_truth.any(axis=1));ensure(len(future)==94280,'Future adopter population mismatch')
    rng=np.random.default_rng(42);sampled=np.sort(rng.choice(future,10000,replace=False))
    ensure(np.array_equal(sampled,user_idx),'Historical deterministic cohort selection mismatch')
    truth=global_truth[user_idx].copy()
    saved_truth=np.zeros_like(truth)
    for i,s in enumerate(reference.relevant_items):
        items=parse_items(s);ensure(len(items)==len(set(items)),'Duplicate historical relevant item')
        ensure(all(0<=j<24 for j in items),'Invalid relevant product index')
        saved_truth[i,list(items)]=True
    ensure(np.array_equal(truth,saved_truth),'Prepared future labels disagree with stored historical labels')
    arrays={};oldvalues={};histrows=[];checks=[];independent_max=0.0
    for model,g in groups.items():
        rec=np.full((10000,5),-1,dtype=np.int16)
        for i,s in enumerate(g.recommended_items):
            items=parse_items(s);ensure(len(items)<=5,'Overlong historical list');rec[i,:len(items)]=items
        rec.setflags(write=False);arrays[model]=rec
        v=evaluate(rec,truth,catcodes);oldvalues[model]=v
        scalar=np.asarray([evaluate_one([int(x) for x in row if x>=0],set(np.flatnonzero(truth[i]).tolist()),categories) for i,row in enumerate(rec)])
        independent_max=max(independent_max,float(np.max(np.abs(v-scalar))))
        ensure(np.max(np.abs(v-scalar))<=ATOL,'Independent historical metric mismatch')
        ag=aggregate(v,rec,24)
        for j,key in enumerate(METRICS):
            source_col='intra_list_diversity' if key=='ncv@5' else key
            err=float(np.max(np.abs(v[:,j]-g[source_col].to_numpy(float))))
            ensure(err<=ATOL,'Stored per-user metric mismatch')
            saved_key='mean_intra_list_diversity' if key=='ncv@5' else key
            expected=float(saved.loc[model,saved_key]);error=abs(ag[key]-expected)
            histrows.append({'model':model,'metric':key,'n_users':10000,'canonical_value':expected,'recomputed_value':ag[key],'absolute_error':error,'max_individual_error':err,'absolute_tolerance':ATOL,'status':'PASS' if error<=ATOL else 'BLOCKED'})
            ensure(error<=ATOL,'Historical aggregate mismatch')
        value=float(saved.loc[model,'coverage']);err=abs(ag['coverage']-value)
        histrows.append({'model':model,'metric':'coverage','n_users':10000,'canonical_value':value,'recomputed_value':ag['coverage'],'absolute_error':err,'max_individual_error':'','absolute_tolerance':ATOL,'status':'PASS' if err<=ATOL else 'BLOCKED'})
        ensure(err<=ATOL,'Historical coverage mismatch')
        checks.append({'check':'historical_lists_and_metrics_'+model,'status':'PASS','rows':len(g),'short_lists':int(np.sum((rec>=0).sum(axis=1)<5)),'empty_lists':int(np.sum((rec>=0).sum(axis=1)==0))})
    write_csv(out/'HISTORICAL_METRICS_REPRODUCTION.csv',histrows)
    list_hashes={m:hashlib.sha256(a.tobytes()).hexdigest() for m,a in arrays.items()}
    print('PHASE B PASS: all 13 methods, mappings, labels and metrics reconcile.',flush=True)
    ownership=pd.read_csv(root/PREP/'ownership_at_test_cutoff.csv.gz')
    ownership['customer_id']=ownership.customer_id.astype(str);ownership['product_id']=ownership.product_id.astype(str)
    if 'owned' in ownership:ownership=ownership.loc[pd.to_numeric(ownership.owned,errors='coerce').fillna(0)>0]
    ownr=cindex.get_indexer(ownership.customer_id);ownc=pindex.get_indexer(ownership.product_id);valid=(ownr>=0)&(ownc>=0)
    owned=np.zeros_like(global_truth);owned[ownr[valid],ownc[valid]]=True
    ensure(int(owned.sum())==summary['ownership_pairs_at_cutoff'],'Cutoff ownership-pair count mismatch')
    # No age / policy eligibility filter enters this common truth correction.
    global_corrected=reconcile(global_truth,owned);corrected=global_corrected[user_idx]
    keep=corrected.any(axis=1);ensure(keep.any(),'No eligible users after correction')
    scope_stats={};by_product=[];distributions=[]
    for scope,idx in [('canonical_10000',user_idx),('all_future_adopters_94280',future)]:
        before=global_truth[idx];after=global_corrected[idx];removed=before&~after;per_removed=removed.sum(axis=1);n=len(idx)
        scope_stats[scope]={'users_before':n,'relevant_pairs_before':int(before.sum()),'removed_pairs':int(removed.sum()),'removed_pairs_percent':float(100*removed.sum()/before.sum()),'relevant_pairs_after':int(after.sum()),'affected_users':int((per_removed>0).sum()),'affected_users_percent':float(100*(per_removed>0).sum()/n),'users_with_empty_corrected_truth':int((~after.any(axis=1)).sum()),'empty_corrected_truth_percent':float(100*(~after.any(axis=1)).sum()/n),'users_with_nonempty_corrected_truth':int(after.any(axis=1).sum()),'removed_count_distribution':{str(k):int(v) for k,v in sorted(collections.Counter(per_removed.tolist()).items())}}
        for k,v in sorted(collections.Counter(per_removed.tolist()).items()):distributions.append({'scope':scope,'removed_products_per_user':int(k),'users':int(v),'percent_users':100*v/n})
        for j,pid in enumerate(pids):
            b=int(before[:,j].sum());r=int(removed[:,j].sum())
            by_product.append({'scope':scope,'product_index':j,'product_code':pid,'category':categories[j],'relevant_pairs_before':b,'excluded_pairs':r,'relevant_pairs_after':b-r,'percent_relevant_pairs_excluded':100*r/b if b else ''})
    violations=[]
    for m,a in arrays.items():
        good=a>=0;bad=owned[user_idx[:,None],np.maximum(a,0)]&good
        violations.append({'model':m,'users':len(a),'recommendation_entries':int(good.sum()),'incompatible_entries':int(bad.sum()),'affected_lists':int(bad.any(axis=1).sum())})
    recon={'status':'PASS','cutoff':str(cutoff.date()),'definitions':{'R':'unique products with recorded adoption event after cutoff','O':'positive ownership at the last valid cutoff snapshot','C':'24-product catalog minus O','R_corrected':'R intersect C; no age-specific rule'},'cohort':scope_stats,'event_counts':counts,'evaluation_months':sorted(test.interaction_date.dt.strftime('%Y-%m-%d').unique().tolist()),'mapped_users':len(customers),'catalog_size':24,'ownership_pairs':int(owned.sum()),'ownership_rows_outside_mapping':int((~valid).sum()),'ownership_recommendation_violations':violations,'full_population_recommendation_check':'NOT AVAILABLE outside the saved 10000-user cohort; no lists or scores generated','protocol_A_users':10000,'protocol_B_users':int(keep.sum()),'independent_relevance_check':'Saved sets agree exactly with prepared future events for every canonical user.'}
    write_json(out/'GROUND_TRUTH_RECONCILIATION_SUMMARY.json',recon)
    write_csv(out/'GROUND_TRUTH_EXCLUSIONS_BY_PRODUCT.csv',by_product)
    write_csv(out/'REMOVALS_PER_USER_DISTRIBUTION.csv',distributions)
    write_csv(out/'OWNERSHIP_RECOMMENDATION_CHECK.csv',violations)
    print('PHASE C:',json.dumps(scope_stats),flush=True)
    corrected_values={};tables={'A':[],'B':[]};beforeafter=[]
    for m,a in arrays.items():
        v=evaluate(a,corrected,catcodes);corrected_values[m]=v
        scalar=np.asarray([evaluate_one([int(x) for x in row if x>=0],set(np.flatnonzero(corrected[i]).tolist()),categories) for i,row in enumerate(a)])
        independent_max=max(independent_max,float(np.max(np.abs(v-scalar))))
        ensure(np.max(np.abs(v-scalar))<=ATOL,'Independent corrected metric mismatch')
        old={key:float(saved.loc[m,'mean_intra_list_diversity' if key=='ncv@5' else key]) for key in [*METRICS,'coverage']}
        for protocol_label,mask in [('A',np.ones(10000,bool)),('B',keep)]:
            new=aggregate(v[mask],a[mask],24);tables[protocol_label].append({'protocol':protocol_label,'model':m,**new})
            for key in [*METRICS,'coverage']:
                delta=new[key]-old[key]
                beforeafter.append({'protocol':protocol_label,'model':m,'metric':key,'historical_users':10000,'corrected_users':int(mask.sum()),'historical_value':old[key],'corrected_value':new[key],'absolute_difference':delta,'relative_difference':delta/old[key] if old[key]!=0 else '', 'relative_difference_percent':100*delta/old[key] if old[key]!=0 else '', 'difference_within_tolerance':abs(delta)<=ATOL})
    write_csv(out/'CORRECTED_METRICS_FIXED_COHORT.csv',tables['A'])
    write_csv(out/'CORRECTED_METRICS_ELIGIBLE_COHORT.csv',tables['B'])
    write_csv(out/'BEFORE_AFTER_METRICS.csv',beforeafter)
    rankrows=[]
    for key in [*METRICS,'coverage']:
        hist_values={m:float(saved.loc[m,'mean_intra_list_diversity' if key=='ncv@5' else key]) for m in models}
        hist={m:1+sum(v>hist_values[m]+ATOL for v in hist_values.values()) for m in models}
        for lab in ['A','B']:
            values={r['model']:r[key] for r in tables[lab]}
            ranks={m:1+sum(v>values[m]+ATOL for v in values.values()) for m in models}
            for m in models:rankrows.append({'protocol':lab,'model':m,'metric':key,'historical_rank':int(hist[m]),'corrected_rank':int(ranks[m]),'rank_change':int(ranks[m]-hist[m])})
    write_csv(out/'MODEL_RANK_CHANGES.csv',rankrows)
    print('PHASE D PASS:',int(keep.sum()),'users in Protocol B; independent scalar checks complete.',flush=True)
    # Original inference pd.read_csv inferred numeric customer IDs before pivot sorting.
    ensure(all(str(int(s))==s for s in ids),'Cannot reproduce original numeric inference ordering')
    numeric_order=np.argsort(np.asarray(ids,dtype=np.int64));orders={'A':numeric_order,'B':numeric_order[keep[numeric_order]]}
    base=['global_popularity','segment_popularity','item_cf','cluster_item_cf','implicit_als'];four=['precision@5','recall@5','ndcg@5','map@5']
    families=[('HPRR_20','hprr',base,42,'hprr_vs_baselines_all_metrics.csv'),('MC_NBA_24','mc_nba',base+['hprr'],42,'mc_nba_inference.csv'),('UPDATED_POPULARITY_8','hprr',['updated_global_popularity','updated_segment_popularity'],4200,'sensitivity_same_cutoff_inference.csv')]
    jobs=[]
    for lab in ['A','B']:
        for family,proposed,comparators,start_seed,_ in families:
            for ci,comparator in enumerate(comparators):
                for mi,key in enumerate(four):jobs.append((lab,family,proposed,comparator,key,start_seed+ci*4+mi,len(comparators)*4))
    def execute(job):
        lab,family,proposed,comparator,key,seed,fsize=job;order=orders[lab];col=METRICS.index(key)
        left=corrected_values[proposed][order,col];right=corrected_values[comparator][order,col]
        stats=paired(left-right,seed)
        ensure(abs(stats['delta']-(left.mean()-right.mean()))<=ATOL,'Paired aggregate identity mismatch')
        return {'protocol':lab,'family':family,'family_size':fsize,'proposed_model':proposed,'comparator':comparator,'metric':key,'proposed_mean':float(left.mean()),'comparator_mean':float(right.mean()),**stats,'holm_p':None,'significant_holm_005':None,'raw_p_display_6g':format(stats['raw_p'],'.6g')}
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for n,result in enumerate(pool.map(execute,jobs),1):
            results.append(result)
            if n%4==0:print('PAIRED_INFERENCE',n,'/',len(jobs),result['protocol'],result['family'],result['comparator'],flush=True)
    for lab in ['A','B']:
        for family,_,comparators,_,_ in families:
            subset=[r for r in results if r['protocol']==lab and r['family']==family]
            ensure(len(subset)==4*len(comparators),'Incomplete Holm family')
            for r,adjusted in zip(subset,holm([r['raw_p'] for r in subset])):r['holm_p']=float(adjusted);r['significant_holm_005']=bool(adjusted<.05)
    write_csv(out/'CORRECTED_PAIRED_INFERENCE.csv',results)
    # Sentinel checks reproduce one historical NDCG comparison in each family.
    sentinels=[]
    for family,proposed,comparators,seed,filename in families:
        comparator='hprr' if proposed=='mc_nba' else comparators[0]
        ci=comparators.index(comparator);actual_seed=seed+4*ci+2
        table=pd.read_csv(root/'results/ijecs_final_corrected'/filename)
        historical=table.loc[(table.comparator==comparator)&(table.metric=='NDCG@5')].iloc[0]
        # Use stored float values, as did original inference; rounding is a separate check.
        col='ndcg@5';left=groups[proposed][col].to_numpy(float)[numeric_order];right=groups[comparator][col].to_numpy(float)[numeric_order]
        st=paired(left-right,actual_seed)
        for key in ['delta','ci_low','ci_high','raw_p']:
            err=abs(st[key]-float(historical[key]));ensure(err<=5e-12,'Historical inference sentinel mismatch')
            sentinels.append({'family':family,'proposed_model':proposed,'comparator':comparator,'metric':'NDCG@5','statistic':key,'historical_rounded_value':float(historical[key]),'recomputed_value':st[key],'absolute_error':err,'absolute_tolerance':5e-12,'seed':actual_seed,'status':'PASS'})
    write_csv(out/'HISTORICAL_INFERENCE_REPRODUCTION.csv',sentinels)
    ensure(all(hashlib.sha256(a.tobytes()).hexdigest()==list_hashes[m] for m,a in arrays.items()),'Recommendation array mutated')
    initial=json.loads((out/'ORIGINAL_SOURCE_BASELINE.json').read_text());changed=[]
    for r in initial:
        p=root/r['path'];st=p.stat()
        if sha(p)!=r['sha256_before'] or st.st_size!=r['size_bytes'] or st.st_mtime_ns!=r['mtime_ns']:changed.append(r['path'])
    ensure(not changed,'Original source changed during analysis')
    write_json(out/'ANALYSIS_CHECKS.json',{'status':'PASS','absolute_metric_tolerance':ATOL,'relative_tolerance':0,'max_historical_aggregate_error':max(r['absolute_error'] for r in histrows),'max_independent_metric_error':independent_max,'independent_row_checks':260000,'historical_reproduction_rows':len(histrows),'checks':checks,'historical_mappings_and_cohort_reproduced':True,'historical_labels_reproduced_from_prepared_events':True,'recommendation_arrays_unchanged':True,'original_source_hashes_unchanged':len(initial),'original_source_changes':changed,'inference_rows':len(results),'historical_inference_sentinels':3})
    write_json(out/'ANALYSIS_EXECUTION.json',{'status':'PASS','started_unix':started,'elapsed_seconds':time.time()-started,'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'platform':platform.platform(),'execution_location':'local original project workspace, not a remote ENSET execution','workers':args.workers,'fitting_calls':0,'recommendations_generated':0,'individual_output_files':0,'statistical_order':'numeric customer_id ascending, matching historical pandas numeric pivot; IDs never exported','families':[{'name':f,'proposed':p,'comparators':c,'starting_seed':s,'size':len(c)*4} for f,p,c,s,_ in families],'bootstrap':1000,'permutations':10000,'p_minimum':1/10001,'p_value_type':'Monte Carlo two-sided paired sign flip with plus-one correction, not exhaustive enumeration','holm_scope':'separate historical family within each of A and B; no joint A+B family','conditioning':'fixed fitted models, fixed saved lists, adopter-conditioned cohort; no retraining or causal claim'})
    print('MISSION ANALYSIS PASS. Outputs are aggregate only.',flush=True)

if __name__=='__main__':
    try:main()
    except Exception as exc:
        out=Path(__file__).resolve().parents[1]
        write_json(out/'BLOCKED.json',{'status':'BLOCKED','exception_type':type(exc).__name__,'reason':str(exc),'no_original_modified_by_script':True})
        raise
