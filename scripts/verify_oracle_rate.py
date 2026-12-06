"""Numerical verification of Corollary 4.0: the oracle excess of a causal
plug-in gate decays with trailing-window size W. Run with .venv/bin/python.
"""
import numpy as np
rng=np.random.default_rng(7)
# Scenario: true a*(s) crosses 0.1 sharply; causal estimate uses trailing W observations
# of a within signal strata. Measure E-level oracle excess as W grows -> should fall ~W^-1/2.
n=400000
s=rng.normal(size=n)
a_star=0.05+0.10*(s>0)          # 0.05 below, 0.15 above -> margin 0.05, gate fires on s>0
g_star=(a_star>0.1).astype(float)
dh=np.ones(n)
print("True oracle gain (E-level):", -np.mean(g_star*dh*(2-20*a_star)))
rows=[]
for W in (8,16,32,64,128,256):
    # causal estimate: trailing mean of A for observations in same signal stratum
    A = (rng.random(n)<a_star).astype(float)
    ahat=np.empty(n)
    for stratum in (0,1):
        idx=np.flatnonzero((s>0).astype(int)==stratum)
        vals=A[idx]
        csum=np.concatenate([[0],np.cumsum(vals)])
        est=np.empty(len(idx))
        for j in range(len(idx)):
            lo=max(0,j-W); est[j]=(csum[j+1]-csum[lo])/(j+1-lo)
        ahat[idx]=est
    ghat=(ahat>0.1).astype(float)
    gain_star=-np.mean(g_star*dh*(2-20*a_star))
    gain_hat=-np.mean(ghat*dh*(2-20*a_star))
    excess=gain_star-gain_hat
    # sharp bound
    sharp=20*np.mean(dh*np.abs(ahat-a_star))
    rows.append((W,excess,sharp,ghat.mean()))
import pandas as pd
df=pd.DataFrame(rows,columns=['W','oracle_excess','sharp_bound','fire_rate'])
print(df.round(5).to_string(index=False))
# fit rate: excess ~ C W^-alpha on positive values
pos=df[df.oracle_excess>1e-4]
if len(pos)>=2:
    alpha=np.polyfit(np.log(pos.W),np.log(pos.oracle_excess),1)[0]
    print(f"Fitted decay exponent alpha = {-alpha:.3f} (theory predicts ~0.5)")
