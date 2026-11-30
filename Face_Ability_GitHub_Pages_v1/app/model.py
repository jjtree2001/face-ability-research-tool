"""Individual predictive update for Model 31H Part 2, available age range.

Fitted 6000 posterior draws of population model parameters. For a NEW
individual, marginalise the two pair-specific N(0,1) effects with
Gauss-Hermite quadrature; integrate the skew-normal latent residual
prior and four working measurement likelihoods over a theta grid.
Posterior model-parameter draws are reweighted by the new observation's
likelihood, as demanded by Bayes' rule.

This is a research prototype, not validated clinical assessment.
"""
from __future__ import annotations
import functools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import betaln, expit, log_ndtr, logsumexp
from numpy.polynomial.hermite import hermgauss

ROOT = Path(__file__).resolve().parent.parent
FULL_AGE_PATH = ROOT / 'data' / 'part2_posterior_all_ages.csv'
CUTOFF_PATH = ROOT / 'data' / 'part3_bottom_2_5_cutoff_draws.csv'
if not FULL_AGE_PATH.exists():
    raise ValueError('Population-tail probabilities require the full-age (6–100) posterior export.')
DRAWS = pd.read_csv(FULL_AGE_PATH)
if not CUTOFF_PATH.exists():
    raise ValueError('The aligned posterior population-cutoff draws are missing.')
_cdf = pd.read_csv(CUTOFF_PATH)
if list(_cdf.columns) != ['part3_bottom_2_5_percentile_cutoff_draw']:
    raise ValueError('Unexpected population-cutoff file structure.')
CUTOFF_DRAWS = _cdf.iloc[:, 0].to_numpy(dtype=float)
if len(CUTOFF_DRAWS) != len(DRAWS) or len(DRAWS) != 6000 or not np.all(np.isfinite(CUTOFF_DRAWS)) or not np.all((-6 < CUTOFF_DRAWS) & (CUTOFF_DRAWS < 0)):
    raise ValueError('Population-cutoff draws must align one-to-one with the 6,000 full-age posterior draws.')
# Rows are aligned in their original Stan posterior-draw order. Never shuffle either CSV.

SUPPORTED_AGES = sorted({int(c.rsplit('_',1)[1]) for c in DRAWS.columns
                         if c.startswith('female_age_')
                         and 'male_age_'+c.rsplit('_',1)[1] in DRAWS.columns})
if not SUPPORTED_AGES: raise ValueError('No matched female/male age-specific posterior columns.')
if SUPPORTED_AGES != list(range(min(SUPPORTED_AGES),max(SUPPORTED_AGES)+1)):
    raise ValueError('The posterior export has missing ages and cannot safely serve a continuous age interval.')
if SUPPORTED_AGES not in (list(range(25,36)),list(range(6,101))):
    raise ValueError('Unexpected posterior age range. Expected the validated 25–35 or exported 6–100 model.')
required = ['skew_alpha','kappa_qf','kappa_mp','phi_cfmq','phi_cfmt','phi_ffmt',
            'beta_familiarity','omega_cfpt','su_gamma','su_delta'] + [f'alpha[{i}]' for i in range(1,5)] + [f'lambda[{i}]' for i in range(1,5)]
if any(x not in DRAWS.columns for x in required):
    raise ValueError('Posterior export lacks required measurement parameters.')
if len(DRAWS)<1000 or DRAWS.isna().values.any():
    raise ValueError('Posterior export is incomplete or contains missing values.')
AGE_SCOPE = f'{min(SUPPORTED_AGES)}–{max(SUPPORTED_AGES)}'
GRID = np.linspace(-9.0, 5.0, 421)
NODES, WEIGHTS = hermgauss(11)
NODES = np.sqrt(2.0) * NODES
WEIGHTS = WEIGHTS / np.sqrt(np.pi)
# From the exact N=2076 complete age/gender training sample used in Stan.
FFMT_FAMILIAR_MEAN = 32.94219653179191
FFMT_FAMILIAR_SD = 8.316598690289952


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


def _log_skew_prior(theta, mu, skew):
    """Stan skew_normal standardized to mean zero, SD one."""
    delta = skew / np.sqrt(1.0+skew**2)
    raw_mean = delta * np.sqrt(2.0 / np.pi)
    raw_sd = np.sqrt(1.0-(2.0/np.pi)*delta**2)
    z = raw_sd*(theta-mu) + raw_mean
    return np.log(2.0) + np.log(raw_sd) - 0.5*(np.log(2.0*np.pi)+z**2) + log_ndtr(skew*z)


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


def _draw_indices(mode):
    if mode not in ('quick','full'): raise ValueError('mode must be quick or full')
    if mode=='full': return np.arange(len(DRAWS),dtype=int)
    # Deterministic evenly spread selection; no extra Monte Carlo randomness.
    return np.unique(np.linspace(0,len(DRAWS)-1,800,dtype=int))


def estimate(age,gender,cfmq,cfmt,ffmt_correct,ffmt_familiar,cfpt_accuracy, threshold=-1.7, mode='quick'):
    if isinstance(age,bool) or not isinstance(age,(int,np.integer)) or age not in SUPPORTED_AGES:
        raise ValueError(f'Current posterior export supports whole ages {AGE_SCOPE} only.')
    if gender not in ('Female','Male'):
        raise ValueError('Select Female or Male, matching the original model coding.')
    def integer(n,label,lo,hi):
        if isinstance(n,bool) or not isinstance(n,(int,np.integer)) or not lo<=n<=hi:
            raise ValueError(f'{label} must be a whole number between {lo} and {hi}.')
    integer(cfmq,'CFMQ total',18,90)
    integer(cfmt,'CFMT III correct',0,72)
    integer(ffmt_familiar,'FFMT-A familiar',1,40)
    integer(ffmt_correct,'FFMT-A correct',0,ffmt_familiar)
    if not isinstance(cfpt_accuracy,(int,float)) or not np.isfinite(cfpt_accuracy):
        raise ValueError('CFPT accuracy must be numeric.')
    units = round(float(cfpt_accuracy)*1.5)
    if not (7<=units<=72 and abs(float(cfpt_accuracy)-units*2/3) <= 0.02):
        raise ValueError('CFPT must be a valid accuracy-grid score: units of 2/3, within the fitted 7–72 transformed-unit support.')
    if not isinstance(threshold,(int,float)) or not np.isfinite(threshold) or not -8.9<=threshold<=4.9:
        raise ValueError('Threshold must be between −8.9 and 4.9.')
    idx = _draw_indices(mode)
    npar = len(idx)
    cutoffs = CUTOFF_DRAWS[idx]
    log_grid = np.full(len(GRID),-np.inf)
    log_evidence_total = -np.inf
    log_tail_evidence_total = -np.inf
    mu_col = f'{gender.lower()}_age_{age}'

    for offset in range(0,len(idx),100):
        sub=DRAWS.iloc[idx[offset:offset+100]]
        cols={name: sub[name].to_numpy(dtype=float) for name in sub.columns}
        x=GRID[None,:]
        mu=cols[mu_col][:,None]
        prior=_log_skew_prior(x,mu,cols['skew_alpha'][:,None])
        lp=prior+_pair_log_likelihood(x,cols,cfmq,cfmt,ffmt_correct,ffmt_familiar,units)
        # Keep each posterior parameter draw paired with ITS OWN bottom-2.5% cutoff.
        # The new person's likelihood reweights those draws automatically.
        per_draw_log_evidence=logsumexp(lp,axis=1)
        conditional_mass=np.exp(lp-per_draw_log_evidence[:,None])
        per_draw_cdf=np.cumsum(conditional_mass,axis=1)-0.5*conditional_mass
        row_cutoffs=cutoffs[offset:offset+len(sub)]
        j=np.clip(np.searchsorted(GRID,row_cutoffs,side='right')-1,0,len(GRID)-2)
        t=(row_cutoffs-GRID[j])/(GRID[j+1]-GRID[j])
        below=(1-t)*per_draw_cdf[np.arange(len(sub)),j]+t*per_draw_cdf[np.arange(len(sub)),j+1]
        below=np.where(row_cutoffs<=GRID[0],0,np.where(row_cutoffs>=GRID[-1],1,below))
        log_evidence_total=np.logaddexp(log_evidence_total,logsumexp(per_draw_log_evidence))
        log_tail_evidence_total=np.logaddexp(log_tail_evidence_total,logsumexp(per_draw_log_evidence+np.log(np.clip(below,1e-300,1))))
        log_grid=np.logaddexp(log_grid,logsumexp(lp,axis=0))
    # cell mass is common-width grid; normalization removes constants
    probs=np.exp(log_grid-logsumexp(log_grid))
    cdf=np.cumsum(probs)-0.5*probs  # midpoint integration reduces grid-cell bias
    def quantile(q):return float(np.interp(q,cdf,GRID))
    prob_low = float(np.interp(threshold,GRID,cdf,left=0,right=1))
    p_population_tail = float(np.clip(np.exp(log_tail_evidence_total-log_evidence_total),0,1))
    cutoff_median=float(np.median(cutoffs))
    cutoff_low,cutoff_high=np.quantile(cutoffs,[.025,.975]).tolist()
    dx=float(GRID[1]-GRID[0])
    density=probs/dx
    return {
      'model':'31H Part 2, spline age/gender, 2076 training participants',
      'draws_used':npar,'integration':'11-point Gaussian-Hermite for each pair-specific effect; 421-point ability grid',
      'scope':f'Ages {AGE_SCOPE}; exact exported age-specific population parameters',
      'input':{'age':age,'gender':gender,'cfmq_total':cfmq,'cfmt_iii':cfmt,
               'ffmt_correct':ffmt_correct,'ffmt_familiar':ffmt_familiar,
               'cfpt_accuracy':float(units*2/3),'cfpt_units':units,'threshold':threshold},
      'estimate':{'median':quantile(.5),'mean':float(np.dot(probs,GRID)),
                  'ci_lower':quantile(.025),'ci_upper':quantile(.975),
                  'probability_bottom_2_5':p_population_tail,
                  'probability_at_or_below_threshold':prob_low,
                  'population_cutoff_median':cutoff_median,
                  'population_cutoff_ci_lower':float(cutoff_low),
                  'population_cutoff_ci_upper':float(cutoff_high),
                  'population_reference_n':2076,
                  'research_90pct_flag':bool(p_population_tail>=.90)},
      'density':{'theta':GRID.tolist(), 'value':density.tolist()},
      'warnings':['Not independently validated for new participants; not a clinical diagnosis.',
                  'Bottom-2.5% probability uses each posterior draw’s pooled age/gender population cutoff (N=2076 sample composition), not a nationally representative or age-specific norm.',
                  'The population-cutoff draws must be kept aligned with the same fitted 6000 posterior parameter draws.',
                  'A fixed custom threshold is reported separately.',
                  'Age/gender effects are associations; measurement invariance has not been established.']
    }
