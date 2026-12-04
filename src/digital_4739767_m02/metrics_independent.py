"""Independent scalar reference: Python sets, rank loops and math only.

Does not call or import the vectorized implementation or original metric code.
"""
import math

def evaluate_one(recommendations,relevant,categories):
    rec=tuple(recommendations); relevant=frozenset(relevant)
    if len(rec)>5 or len(rec)!=len(set(rec)):raise ValueError('Invalid or duplicate list')
    if any(not isinstance(i,int) or i<0 or i>=len(categories) for i in rec):raise ValueError('Invalid index')
    hit_count=len(set(rec).intersection(relevant))
    precision=hit_count/5
    recall=hit_count/len(relevant) if relevant else 0.0
    gain=0.0;ap_numerator=0.0;prefix_hits=0
    for rank,product in enumerate(rec,1):
        if product in relevant:
            prefix_hits+=1
            gain+=1/math.log2(rank+1)
            ap_numerator+=prefix_hits/rank
    ideal=sum(1/math.log2(rank+1) for rank in range(1,min(5,len(relevant))+1))
    ndcg=gain/ideal if ideal else 0.0
    ap=ap_numerator/min(5,len(relevant)) if relevant else 0.0
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
    ncv=len({categories[p] for p in rec})/len(rec) if rec else 0.0
    return (precision,recall,ndcg,ap,float(hit_count>0),f1,ncv)
