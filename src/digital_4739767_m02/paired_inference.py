"""Historical paired bootstrap/sign-flip conventions, no model fitting."""
import numpy as np

def paired(differences,seed,bootstrap=1000,permutations=10000,batch_size=100):
    d=np.asarray(differences,dtype=np.float64)
    if len(d)==0 or not np.isfinite(d).all():raise ValueError('Invalid paired vector')
    rng=np.random.default_rng(seed);n=len(d)
    boot=np.empty(bootstrap)
    for i in range(bootstrap):boot[i]=d[rng.integers(0,n,size=n)].mean()
    observed=abs(d.mean());exceed=0;done=0
    choices=np.asarray([-1,1],dtype=np.int8)
    while done<permutations:
        current=min(batch_size,permutations-done)
        signs=rng.choice(choices,size=(current,n))
        exceed+=int((np.abs((signs*d).mean(axis=1))>=observed).sum())
        done+=current
    return {'delta':float(d.mean()),'ci_low':float(np.quantile(boot,.025)),
            'ci_high':float(np.quantile(boot,.975)),'raw_p':(exceed+1)/(permutations+1),
            'exceedance_count':exceed,'p_numerator':exceed+1,'p_denominator':permutations+1,
            'bootstrap_repetitions':bootstrap,'permutation_repetitions':permutations,'seed':seed,'n_users':n}

def holm(values):
    p=np.asarray(values,dtype=float);order=np.argsort(p);out=np.empty(len(p));running=0.0
    for rank,i in enumerate(order):
        running=max(running,(len(p)-rank)*p[i]);out[i]=min(1.0,running)
    return out
