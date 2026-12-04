"""NumPy implementation for immutable Top-5 lists; no model or data fitting."""
import numpy as np

METRICS = ['precision@5','recall@5','ndcg@5','map@5','hitrate@5','f1@5','ncv@5']

def validate_recommendations(recommendations, catalog_size):
    a=np.asarray(recommendations)
    if a.ndim!=2 or a.shape[1]!=5: raise ValueError('Expected five padded positions')
    if not np.issubdtype(a.dtype,np.integer): raise ValueError('Product indices must be integers')
    if np.any((a < -1)|(a >= catalog_size)): raise ValueError('Invalid product index')
    for j in range(1,5):
        if np.any((a[:,j]>=0)&(a[:,j-1]<0)):raise ValueError('Non-trailing padding')
        if np.any((a[:,j]>=0)&np.any(a[:,j,None]==a[:,:j],axis=1)):raise ValueError('Duplicate recommendation')

def evaluate(recommendations, truth, category_codes):
    a=np.asarray(recommendations); truth=np.asarray(truth,dtype=bool)
    validate_recommendations(a,truth.shape[1])
    if len(a)!=len(truth):raise ValueError('Row alignment failure')
    valid=a>=0; safe=np.maximum(a,0)
    hits=truth[np.arange(len(a))[:,None],safe]&valid
    nh=hits.sum(axis=1); nr=truth.sum(axis=1)
    p=nh/5.0
    r=np.divide(nh,nr,out=np.zeros(len(a)),where=nr>0)
    weights=1/np.log2(np.arange(2,7,dtype=float))
    ideal=np.r_[0.0,np.cumsum(weights)][np.minimum(nr,5)]
    dcg=(hits*weights).sum(axis=1)
    ndcg=np.divide(dcg,ideal,out=np.zeros(len(a)),where=ideal>0)
    numerator=(hits*np.cumsum(hits,axis=1)/np.arange(1,6)).sum(axis=1)
    ap=np.divide(numerator,np.minimum(nr,5),out=np.zeros(len(a)),where=nr>0)
    f1=np.divide(2*p*r,p+r,out=np.zeros(len(a)),where=(p+r)>0)
    cat=np.asarray(category_codes)[safe]; distinct=valid.copy()
    for j in range(1,5):distinct[:,j]&=~np.any((cat[:,j,None]==cat[:,:j])&valid[:,:j],axis=1)
    lengths=valid.sum(axis=1)
    ncv=np.divide(distinct.sum(axis=1),lengths,out=np.zeros(len(a)),where=lengths>0)
    return np.column_stack([p,r,ndcg,ap,(nh>0).astype(float),f1,ncv])

def aggregate(values,recommendations,catalog_size):
    if not len(values): raise ValueError('Empty evaluation cohort')
    ans=dict(zip(METRICS,values.mean(axis=0).tolist()))
    covered=np.unique(recommendations[recommendations>=0])
    ans.update(evaluated_users=len(values),coverage=len(covered)/catalog_size,coverage_count=len(covered),catalog_size=catalog_size)
    return ans

def validate_alignment(reference,other):
    if len(reference)!=len(set(reference)) or len(other)!=len(set(other)):raise ValueError('Duplicate user')
    if list(reference)!=list(other):raise ValueError('User alignment failure')

def reconcile(truth,ownership):
    truth=np.asarray(truth,dtype=bool);ownership=np.asarray(ownership,dtype=bool)
    if truth.shape!=ownership.shape:raise ValueError('Truth/ownership shape mismatch')
    return truth & ~ownership
