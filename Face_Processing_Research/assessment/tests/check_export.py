"""Run from the new website folder after installing the exported model data.
Native Python checks, not a substitute for an actual browser test.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.stats import skewnorm
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app import model as m

# Check that conditional priors are normalized, have their intended mean/SD,
# and that references retain the fitted age-30 identification and 70+ plateau.
s=m.DRAWS.iloc[[0,1499,1500,2999,3000,4499,4500,5999]]
for age in (6,18,30,50,70,80,100):
    for gender in ('Female','Male'):
        mu,sd,refs=m._references(s,age,gender)
        if age==30: assert np.allclose(sd,1,atol=1e-10)
        if age>=70: assert np.allclose(sd,m._references(s,70,gender)[1])
        for j in (0,7):
            sh=float(s.skew_alpha.iloc[j]); mj=float(mu[j]);sj=float(sd[j]);
            def density(t):return float(np.exp(m._log_skew_prior(t,mj,sj,sh)))
            low=mj-12*sj; high=mj+12*sj
            assert abs(quad(density,low,high)[0]-1)<1e-8
            assert abs(quad(lambda t:(t-mj)*density(t),low,high)[0])<1e-8
            assert abs(quad(lambda t:((t-mj)/sj)**2*density(t),low,high)[0]-1)<1e-8
            assert abs(quad(density,low,float(refs['age_gender'][j]))[0]-.025)<2e-6
print('Conditional prior, residual quantile, and reference checks PASS')
# Numerical resolution comparisons: identical model draws, finer latent grid and
# quadrature. Quick mode for initial checks; full and actual browser checks follow.
from numpy.polynomial.hermite import hermgauss
nodes,weights=m.NODES.copy(),m.WEIGHTS.copy()
try:
    for age,gender,cfmq,cfmt,correct,k,cfpt in [(30,'Female',70,52,25,35,36),(28,'Female',29,41,9,37,74/3),(85,'Male',43,40,9,30,22),(10,'Female',70,50,15,20,36)]:
        x=dict(age=age,gender=gender,cfmq=cfmq,cfmt=cfmt,ffmt_correct=correct,ffmt_familiar=k,cfpt_accuracy=cfpt,mode='quick')
        m.NODES,m.WEIGHTS=nodes,weights
        a=m._estimate(**x,step=.025)
        u,w=hermgauss(21);m.NODES=u*np.sqrt(2);m.WEIGHTS=w/np.sqrt(np.pi)
        b=m._estimate(**x,step=.0125)
        probs=['overall','age_only','age_gender','overall_mean_minus_1_7SD','age_only_mean_minus_1_7SD','age_gender_mean_minus_1_7SD']
        delta=max(abs(a['references'][k]['probability']-b['references'][k]['probability']) for k in probs)
        mean_delta=abs(a['estimate']['mean']-b['estimate']['mean'])
        print(age,gender,'max probability change',delta,'mean change',mean_delta)
        assert delta<.005 and mean_delta<.01,'Refine integration before release'
finally:m.NODES,m.WEIGHTS=nodes,weights
print('Native numerical smoke checks PASS; full-mode and browser tests still required.')
