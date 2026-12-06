"""PLATEAU_70 Part 3: new-person Bayesian update; research prototype.
Public files contain global draws only. No fallback to the previous model.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import betaln, expit, log_ndtr, logsumexp, ndtr, owens_t
from numpy.polynomial.hermite import hermgauss
ROOT = Path(__file__).resolve().parent.parent
DRAWS = pd.read_csv(ROOT / 'data' / 'plateau70_draws.csv')
BASIS = pd.read_csv(ROOT / 'data' / 'plateau70_age_basis.csv').set_index('age')
META = pd.read_csv(ROOT / 'data' / 'plateau70_metadata.csv')
if len(META)!=1: raise ValueError('Expected one PLATEAU_70 metadata row.')
m = META.iloc[0]
if m['model']!='PLATEAU_70' or int(m.training_n)!=2076 or int(m.draws)!=6000 or int(m.chains)!=4 or int(m.iterations_per_chain)!=6000:
    raise ValueError('Wrong model or posterior export. No legacy fallback.')
A=[f'beta_age[{i}]' for i in range(1,5)]
I=[f'beta_interaction[{i}]' for i in range(1,5)]
H=[f'beta_scale_age[{i}]' for i in range(1,3)]
CORE=['skew_alpha','kappa_qf','kappa_mp','phi_cfmq','phi_cfmt','phi_ffmt','beta_familiarity','omega_cfpt','su_gamma','su_delta']+[f'alpha[{i}]' for i in range(1,5)]+[f'lambda[{i}]' for i in range(1,5)]
required=CORE+A+I+H+['beta_gender','chain','iteration','residual_q025','overall_q025','overall_mean_minus_1_7SD']
if len(DRAWS)!=6000 or any(c not in DRAWS for c in required) or not np.isfinite(DRAWS[required].to_numpy(dtype=float)).all():
    raise ValueError('Incomplete PLATEAU_70 posterior export.')
if not np.array_equal(DRAWS.chain.to_numpy(),np.repeat(np.arange(1,5),1500)) or not np.array_equal(DRAWS.iteration.to_numpy(),np.tile(np.rint(np.linspace(1,6000,1500)).astype(int),4)):
    raise ValueError('Chain/iteration alignment check failed.')
SUPPORTED_AGES=list(range(6,101)); AGE_SCOPE='6–100'
if list(BASIS.index)!=SUPPORTED_AGES or int(m.age_min)!=6 or int(m.age_max)!=100 or list(BASIS.columns)!=['b1','b2','b3','b4','h1','h2'] or not np.isfinite(BASIS.to_numpy()).all():
    raise ValueError('Unexpected age-basis export.')
if not np.allclose(BASIS.loc[30].to_numpy(),0,atol=1e-9) or not np.allclose(BASIS.loc[70:,['h1','h2']].to_numpy(),BASIS.loc[70,['h1','h2']].to_numpy(),atol=1e-9):
    raise ValueError('Age-30 reference or age-70 plateau check failed.')
FFMT_FAMILIAR_MEAN=float(m.familiar_mean); FFMT_FAMILIAR_SD=float(m.familiar_sd); MALE_WEIGHT=float(m.age_only_male_weight)
if not (1<=FFMT_FAMILIAR_MEAN<=40 and FFMT_FAMILIAR_SD>0 and 0<MALE_WEIGHT<1): raise ValueError('Invalid reference metadata.')
NODES, WEIGHTS=hermgauss(11); NODES*=np.sqrt(2.0); WEIGHTS/=np.sqrt(np.pi)

def _log_interval(a, b):
    """log(Φ(b)-Φ(a)) with stable computation in both normal tails."""
    # SciPy norm survival: log SF(x) = log Phi(-x)
    la = log_ndtr(a)
    lb = log_ndtr(b)
    lsa = log_ndtr(-a)
    lsb = log_ndtr(-b)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        left = lb + np.log(-np.expm1(np.minimum(0.0, la-lb)))
        right = lsa + np.log(-np.expm1(np.minimum(0.0, lsb-lsa)))
    return np.where(a>=0, right, left)


def _log_beta_binomial(y, n, p, phi):
    a = np.clip(p,1e-9,1-1e-9) * phi
    b = np.clip(1-p,1e-9,1-1e-9) * phi
    # The binomial coefficient is constant across theta and model draws:
    # omit it because it cancels in the individual posterior normalisation.
    return betaln(y+a, n-y+b) - betaln(a,b)


def _pair_log_likelihood(theta, cols, cfmq, cfmt, ffmt, familiar, cfpt):
    """Exact 31H working likelihoods, latent pair effects integrated out."""
    a1,a2,a3,a4 = (cols[f'alpha[{i}]'][:,None] for i in range(1,5))
    l1,l2,l3,l4 = (cols[f'lambda[{i}]'][:,None] for i in range(1,5))
    kq = cols['kappa_qf'][:,None]
    km = cols['kappa_mp'][:,None]
    phi_q,phi_m,phi_f = (cols[n][:,None] for n in ('phi_cfmq','phi_cfmt','phi_ffmt'))
    familiar_z = (familiar-FFMT_FAMILIAR_MEAN)/FFMT_FAMILIAR_SD
    fam_c = cols['beta_familiarity'][:,None]*familiar_z
    omega = cols['omega_cfpt'][:,None]
    su_gamma = cols['su_gamma'][:,None]
    su_delta = cols['su_delta'][:,None]
    qf = None
    mp = None
    for u, w in zip(NODES, WEIGHTS):
        pq = expit(a1 + l1*theta + kq*u)
        pf = expit(a3 + l3*theta + kq*u + fam_c)
        lnqf = _log_beta_binomial(cfmq-18,72,pq,phi_q) + _log_beta_binomial(ffmt,familiar,pf,phi_f) + np.log(w)
        qf = lnqf if qf is None else np.logaddexp(qf,lnqf)

        pm = 1/3 + (2/3)*expit(a2+l2*theta+km*u)
        xi = 72*expit(a4+l4*theta+km*u)
        zl=su_gamma+su_delta*np.arcsinh((cfpt-0.5-xi)/omega)
        zh=su_gamma+su_delta*np.arcsinh((cfpt+0.5-xi)/omega)
        zmin=su_gamma+su_delta*np.arcsinh((6.5-xi)/omega)
        zmax=su_gamma+su_delta*np.arcsinh((72.5-xi)/omega)
        lnp=_log_interval(zl,zh)-_log_interval(zmin,zmax)
        lnmp=_log_beta_binomial(cfmt,72,pm,phi_m)+lnp+np.log(w)
        mp=lnmp if mp is None else np.logaddexp(mp,lnmp)
    return qf+mp


def _shape(skew):
    delta=skew/np.sqrt(1+skew**2)
    return delta*np.sqrt(2/np.pi),np.sqrt(1-2*delta**2/np.pi)


def _log_skew_prior(theta,mu,sd,skew):
    raw_mean,raw_sd=_shape(skew)
    z=raw_sd*(theta-mu)/sd+raw_mean
    return np.log(2)+np.log(raw_sd)-np.log(sd)-.5*(np.log(2*np.pi)+z**2)+log_ndtr(skew*z)


def _std_cdf(z,shape):
    raw_mean,raw_sd=_shape(shape)
    x=z*raw_sd+raw_mean
    return np.clip(ndtr(x)-2*owens_t(x,shape),0,1)


def _references(sub,age,gender):
    b=BASIS.loc[age,['b1','b2','b3','b4']].to_numpy(dtype=float)
    h=BASIS.loc[age,['h1','h2']].to_numpy(dtype=float)
    f=sub[A].to_numpy()@b
    male=f+sub.beta_gender.to_numpy()+sub[I].to_numpy()@b
    sd=np.exp(sub[H].to_numpy()@h)
    shape=sub.skew_alpha.to_numpy(); qz=sub.residual_q025.to_numpy()
    mu=f if gender=='Female' else male
    qf=f+sd*qz; qm=male+sd*qz
    # The mixture quantile lies between the component quantiles, not their average.
    lo=np.minimum(qf,qm)-.01*sd; hi=np.maximum(qf,qm)+.01*sd
    w=MALE_WEIGHT
    for _ in range(40):
        mid=(lo+hi)/2
        v=(1-w)*_std_cdf((mid-f)/sd,shape)+w*_std_cdf((mid-male)/sd,shape)
        low=v<.025; lo=np.where(low,mid,lo); hi=np.where(low,hi,mid)
    age_q=(lo+hi)/2
    mix_cdf=(1-w)*_std_cdf((age_q-f)/sd,shape)+w*_std_cdf((age_q-male)/sd,shape)
    if np.max(np.abs(mix_cdf-.025))>1e-7: raise ArithmeticError('Age-only reference quantile check failed.')
    if np.max(np.abs(_std_cdf(qz,shape)-.025))>2e-6: raise ArithmeticError('Exported residual quantile check failed.')
    mean_age=(1-w)*f+w*male
    sd_age=np.sqrt(sd**2+w*(1-w)*(f-male)**2)
    refs={'overall':sub.overall_q025.to_numpy(),'age_only':age_q,'age_gender':mu+sd*qz,
          'overall_mean_minus_1_7SD':sub.overall_mean_minus_1_7SD.to_numpy(),
          'age_only_mean_minus_1_7SD':mean_age-1.7*sd_age,'age_gender_mean_minus_1_7SD':mu-1.7*sd}
    if not np.all(np.isfinite(sd)) or np.any(sd<=0) or not all(np.isfinite(v).all() for v in refs.values()): raise ArithmeticError('Invalid demographic predictions.')
    return mu,sd,refs


def _draw_indices(mode):
    if mode=='full':return np.arange(len(DRAWS),dtype=int)
    if mode!='quick':raise ValueError('mode must be quick or full')
    # Exactly 200 draws per chain in Fast mode.
    return np.concatenate([1500*c+np.rint(np.linspace(0,1499,200)).astype(int) for c in range(4)])


def _estimate(age,gender,cfmq,cfmt,ffmt_correct,ffmt_familiar,cfpt_accuracy,threshold=-1.7,mode='full',step=.025):
    if isinstance(age,bool) or not isinstance(age,(int,np.integer)) or age not in SUPPORTED_AGES:
        raise ValueError('Enter a whole age from 6–100.')
    if gender not in ('Female','Male'):raise ValueError('Select Female or Male, matching the fitted coding.')
    def integer(n,label,lo,hi):
        if isinstance(n,bool) or not isinstance(n,(int,np.integer)) or not lo<=n<=hi:raise ValueError(f'{label} must be a whole number from {lo} to {hi}.')
    integer(cfmq,'CFMQ',18,90);integer(cfmt,'CFMT III',0,72);integer(ffmt_familiar,'FFMT-A familiar',1,40);integer(ffmt_correct,'FFMT-A correct',0,ffmt_familiar)
    if not isinstance(cfpt_accuracy,(int,float)) or not np.isfinite(cfpt_accuracy):raise ValueError('CFPT accuracy must be numeric.')
    units=round(float(cfpt_accuracy)*1.5)
    if not (7<=units<=72 and abs(float(cfpt_accuracy)-units*2/3)<=.02):raise ValueError('CFPT must be on the fitted 2/3-point grid (4.667–48).')
    if not isinstance(threshold,(int,float)) or not np.isfinite(threshold) or not -8.9<=threshold<=4.9:raise ValueError('Fixed threshold must be between −8.9 and 4.9.')
    idx=_draw_indices(mode); sub=DRAWS.iloc[idx]; mu,sd,refs=_references(sub,age,gender)
    # Common integration grid across parameter draws, with resolution adapted to
    # the narrowest conditional SD. Use wide tails, and refuse truncated results.
    dx=min(step,float(np.min(sd))/12)
    lo=float(np.min(mu-12*sd));hi=float(np.max(mu+12*sd))
    lo=min(lo,min(float(np.min(v)) for v in refs.values())-dx*2)
    hi=max(hi,max(float(np.max(v)) for v in refs.values())+dx*2)
    n=int(np.ceil((hi-lo)/dx))+1
    if n>12000:raise ArithmeticError('Ability grid too large; numerical review required for this age.')
    grid=np.linspace(lo,hi,n); dx=float(grid[1]-grid[0]); x=grid[None,:]
    log_grid=np.full(n,-np.inf); log_total=-np.inf
    log_tail={k:-np.inf for k in refs}; evid=[]
    for offset in range(0,len(idx),64):
        end=min(offset+64,len(idx)); sl=slice(offset,end)
        cols={k:sub[k].to_numpy(dtype=float)[sl] for k in CORE}
        prior=_log_skew_prior(x,mu[sl,None],sd[sl,None],cols['skew_alpha'][:,None])
        lp=prior+_pair_log_likelihood(x,cols,cfmq,cfmt,ffmt_correct,ffmt_familiar,units)
        le=logsumexp(lp,axis=1); mass=np.exp(lp-le[:,None]); cdf=np.cumsum(mass,axis=1)-.5*mass
        if not np.isfinite(le).all():raise ArithmeticError('Non-finite likelihood evidence.')
        for k,v in refs.items():
            c=v[sl]; j=np.clip(np.searchsorted(grid,c,side='right')-1,0,n-2); t=(c-grid[j])/dx
            rr=np.arange(end-offset); below=np.clip((1-t)*cdf[rr,j]+t*cdf[rr,j+1],0,1)
            log_tail[k]=np.logaddexp(log_tail[k],logsumexp(le+np.log(np.clip(below,1e-300,1))))
        log_grid=np.logaddexp(log_grid,logsumexp(lp,axis=0)); log_total=np.logaddexp(log_total,logsumexp(le)); evid.extend(le.tolist())
    probs=np.exp(log_grid-logsumexp(log_grid)); cdf=np.cumsum(probs)-.5*probs
    if probs[:4].sum()+probs[-4:].sum()>1e-8:raise ArithmeticError('Posterior grid boundary mass too large; numerical review required.')
    q=lambda p:float(np.interp(p,cdf,grid)); ev=np.array(evid); w=np.exp(ev-logsumexp(ev))
    ref_results={}
    for k,v in refs.items():
        p=float(np.clip(np.exp(log_tail[k]-log_total),0,1)); a,b,c=np.quantile(v,[.025,.5,.975])
        ref_results[k]={'probability':p,'flag_90':bool(p>=.9),'flag_95':bool(p>=.95),'cutoff_median':float(b),'cutoff_lo95':float(a),'cutoff_hi95':float(c)}
    e={'median':q(.5),'mean':float(np.dot(probs,grid)),'ci_lower':q(.025),'ci_upper':q(.975),
       'probability_at_or_below_threshold':float(np.interp(threshold,grid,cdf,left=0,right=1)),
       'effective_parameter_draws':float(1/np.sum(w*w))}
    for k,r in ref_results.items():
        e['probability_'+k]=r['probability'];e['flag90_'+k]=r['flag_90'];e['cutoff_median_'+k]=r['cutoff_median'];e['cutoff_lo95_'+k]=r['cutoff_lo95'];e['cutoff_hi95_'+k]=r['cutoff_hi95']
    warnings=['Research prototype; not independently validated or a clinical diagnosis.', 'Sample-based reference distributions, not national norms.', 'Variance held constant beyond age 70; mean can still change.', 'Cutoff summaries describe the fitted reference before observing the new scores; tail probabilities integrate their matched draws weighted by the new scores.']
    if e['effective_parameter_draws']<100:warnings.append('Low effective parameter-draw count; numerical sensitivity review advised.')
    if any(abs(ref_results[k]['probability']-.9)<.02 for k in ('overall','age_only','age_gender')):warnings.append('Near the 90% boundary: use Full mode and confirm numerical stability.')
    return {'model':'PLATEAU_70 · Part 2 · N=2076','draws_used':len(idx),'scope':'Ages 6–100','integration':f'11-point Gauss–Hermite per pair; {n}-point adaptive ability grid','input':dict(age=age,gender=gender,cfmq_total=cfmq,cfmt_iii=cfmt,ffmt_correct=ffmt_correct,ffmt_familiar=ffmt_familiar,cfpt_accuracy=units*2/3,threshold=threshold),'estimate':e,'references':ref_results,'density':{'theta':grid.tolist(),'value':(probs/dx).tolist()},'warnings':warnings}


def estimate(age,gender,cfmq,cfmt,ffmt_correct,ffmt_familiar,cfpt_accuracy,threshold=-1.7,mode='full'):
    return _estimate(age,gender,cfmq,cfmt,ffmt_correct,ffmt_familiar,cfpt_accuracy,threshold,mode)
