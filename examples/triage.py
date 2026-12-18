"""Run with NumPy and pandas. Optional: --verify with RankFit 0.5.0 installed."""
import sys
import numpy as np
import pandas as pd
rng=np.random.default_rng(7361)
out=[]
for size in [5000,10000,50000]:
    n=100000
    k=size//10
    events=size//50
    j=np.tile([-1]*80+[0]*8+[1]*8+[3]*4,1000)
    p=np.exp(-rng.uniform(.19,.53,(n,1))*np.arange(10))
    p/=p.sum(1,keepdims=True)
    for h in [0,1,3]:
        p[j==h,h:h+2]=p[j==h,h:h+2][:,::-1]
    x=rng.multinomial(events,p)
    neg=k-x
    auc=(x*(size-events-neg.cumsum(1)+neg/2)).sum(1)/(events*(size-events))
    assert (auc>.5).all()
    diff=np.diff(x)
    if size!=10000: continue
    early=(j==0)|(j==1)
    for pp in (0,.25,.5,1):
        hit=(diff>0)&(diff*100>=pp*k)
        flag=hit[:,:2].any(1)
        exact=early & hit[np.arange(n),j]
        out.append(dict(pp=pp,all_reviews=hit.any(1).sum(),flags=flag.sum(),correct=exact.sum(),precision=100*exact.sum()/flag.sum(),recall=100*exact.sum()/early.sum(),chart_precision=100*early[flag].mean()))
        if '--verify' in sys.argv:
            from rankfit import screen
            charts={str(i):(np.arange(size)[::-1],(np.arange(k)<x[i,:,None]).astype(int).ravel()) for i in [1,7,80,82,88,91,96,99]}
            for row in screen(charts,min_bump_pp=pp).itertuples():
                i=int(row.chart)
                assert row.status==('flag' if flag[i] else 'check' if hit[i].any() else 'ok')
df=pd.DataFrame(out)
print(df.to_string(index=False))
df.to_csv('thresholds.csv',index=False)
