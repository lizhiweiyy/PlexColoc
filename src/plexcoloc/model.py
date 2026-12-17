"""v0.3 flexible-covariance single-effect evidence and linear-time independent-block composites.

Layer order: Olink, SomaScan, eQTL, sQTL, disease. omega is prior SD.
Single-SNP BFs use local multivariate normal score summaries. The production distinct sum uses
independent blocks. Research-only Woodbury scoring uses pair_logbf for scalar blocks.
Missing entire layers are marginalized; per-variant missingness is rejected.
"""
import numpy as np
from scipy.special import logsumexp, softmax
from scipy.optimize import minimize_scalar
from scipy.stats import multivariate_normal

CLASSES=['M0_NullDistinct','M1_Artifact','M2_Concordant','M3_SheddingRev','M4_CellSpecific','M5_CodingCausal']
OMEGA=(.10,.40,1.20)
GWAS_OMEGA=(.02,.08,.25)

def basis():
    """Legacy rank-one reference only; v0.3 inference uses covariance_components."""
    b={i:[] for i in range(1,6)}
    b[1]=[np.array(x,float) for x in [(1,0,0,0,0),(0,1,0,0,0),(1,-1,0,0,0),(1,1,0,0,0)]]
    for d in (-1,1):
        b[2].append(np.array([1,1,1,0,d],float))
        b[3].append(np.array([1,1,-1,0,d],float))
        for s in (-1,1): b[3].append(np.array([1,1,0,s,d],float))
        for plasma in (0,.2):
            b[4].extend([np.array([plasma,plasma,1,0,d]),np.array([plasma,plasma,0,1,d])])
        for ratio in (.25,1,4,-.25,-1,-4): b[5].append(np.array([1,ratio,0,0,d]))
    return b

def _estimate_null_truncated(z,threshold=2):
    """Pairwise truncated bivariate-normal MLE, then correlation-cone projection.
    Truncation correction matters: raw corr(|Z|<2) is downward biased.
    No claim that this finite-sample estimator is exact or contamination-free.
    """
    z=np.asarray(z); k=z.shape[1]; c=np.eye(k); counts=np.zeros((k,k),int)
    for i in range(k):
        for j in range(i):
            ok=np.isfinite(z[:,i])&np.isfinite(z[:,j])&(abs(z[:,i])<threshold)&(abs(z[:,j])<threshold)
            x,y=z[ok,i],z[ok,j]; counts[i,j]=counts[j,i]=len(x)
            if len(x)<30:continue
            def loss(r):
                cov=[[1,r],[r,1]]
                # deterministic one-dimensional quadrature for rectangle probability
                from scipy.integrate import quad
                from scipy.special import ndtr
                p=quad(lambda t:np.exp(-t*t/2)/np.sqrt(2*np.pi)*(ndtr((threshold-r*t)/np.sqrt(1-r*r))-ndtr((-threshold-r*t)/np.sqrt(1-r*r))),-threshold,threshold,epsabs=1e-9)[0]
                return .5*len(x)*np.log(1-r*r)+np.sum(x*x+y*y-2*r*x*y)/(2*(1-r*r))+len(x)*np.log(p)
            c[i,j]=c[j,i]=minimize_scalar(loss,bounds=(-.9,.9),method='bounded').x
    e,u=np.linalg.eigh(c); c=(u*np.maximum(e,.01))@u.T;c/=np.sqrt(np.outer(np.diag(c),np.diag(c)))
    return c,counts

def estimate_null(z,threshold=2,**kwargs):
    """Guarded v1 compatibility entry point; returns covariance and diagnostics.

    Cis-window calls now return I. Genome-wide independent status must be explicit.
    """
    from .null_cov import estimate_null_cov_genomewide
    return estimate_null_cov_genomewide(z,threshold=threshold,**kwargs)


def continuous_priors(annotation):
    """Annotation score is actual VEP severity when known; zero means missing.
    Fixed slopes, no labels. Normalize within each mechanism over all variants.
    """
    a=np.asarray(annotation,float); slopes=np.array([0,1.2,0,.3,0,1.2])
    w=a[:,None]*slopes; return w-logsumexp(w,axis=0)

def single_logbf(z,se,c,v,omega):
    a=omega*v[None,:]/se; ci=np.linalg.inv(c)
    g=np.einsum('ni,ij,nj->n',a,ci,a);q=np.einsum('ni,ij,nj->n',a,ci,z)
    return .5*(q*q/(1+g)-np.log1p(g))

def pair_logbf(z,se,c,r,v,w,omega1,omega2):
    """Every ordered j != k; Woodbury rank-two identity, no top-K pruning."""
    ci=np.linalg.inv(c);a=omega1*v[None,:]/se;b=omega2*w[None,:]/se
    ga=np.einsum('ni,ij,nj->n',a,ci,a);gb=np.einsum('ni,ij,nj->n',b,ci,b)
    qa=np.einsum('ni,ij,nj->n',a,ci,z);qb=np.einsum('ni,ij,nj->n',b,ci,z)
    cross=r*((a@ci)@b.T);aa=1+ga[:,None];bb=1+gb[None,:]
    det=aa*bb-cross*cross
    out=.5*((bb*qa[:,None]**2+aa*qb[None,:]**2-2*cross*qa[:,None]*qb[None,:])/det-np.log(det))
    np.fill_diagonal(out,-np.inf);return out

def _logsumexp_numpy(x,axis=None):
    """NumPy-only stable reduction for real log weights (including all -inf)."""
    x=np.asarray(x,float)
    m=np.max(x,axis=axis,keepdims=True)
    finite=np.isfinite(m);origin=np.where(finite,m,0.)
    with np.errstate(divide='ignore',invalid='ignore'):
        out=np.log(np.sum(np.exp(x-origin),axis=axis,keepdims=True))+origin
    out=np.where(finite,out,m)
    return np.squeeze(out,axis=axis)


def log_distinct(log_a, log_b):
    """Exact O(p) off-diagonal product sum, stable even at a shared huge peak.

    Prefix/suffix exclusion avoids subtracting almost equal exp(logsumexp)s.
    This identity is a joint BF ONLY when the two blocks are independent.
    """
    a,b=np.asarray(log_a,float),np.asarray(log_b,float)
    if a.ndim!=1 or a.shape!=b.shape or not len(a):
        raise ValueError('Equal nonempty evidence vectors required')
    left=np.r_[-np.inf,np.logaddexp.accumulate(b[:-1])]
    right=np.r_[np.logaddexp.accumulate(b[:0:-1])[::-1],-np.inf]
    return _logsumexp_numpy(a+np.logaddexp(left,right))


def molecular_covariance(indices, correlations=None, scales=None):
    """Positive definite on active molecular layers; inactive layers have zero variance."""
    u=np.zeros((5,5));k=len(indices)
    r=np.eye(k) if correlations is None else np.asarray(correlations,float)
    d=np.ones(k) if scales is None else np.asarray(scales,float)
    np.linalg.cholesky(r)
    u[np.ix_(indices,indices)]=r*np.outer(d,d)
    return u


def covariance_components():
    """Fixed biological hypotheses, never selected or fitted using locus labels.

    Each entry is (molecular unit covariance, independent disease indicator).
    Optional splice hypotheses retain opposite eQTL signs when eQTL is observed.
    """
    cov=molecular_covariance
    two=lambda rho: [[1,rho],[rho,1]]
    concord=np.array([[1,.85,.75],[.85,1,.75],[.75,.75,1]])
    reverse=concord*np.outer([1,1,-1],[1,1,-1])
    return {
      1:[(cov([0]),False),(cov([1]),False),
         (cov([0,1],two(-.75)),False),(cov([0,1],two(.75)),False)],
      2:[(cov([0,1,2],concord),True)],
      3:[(cov([0,1,2],reverse),True)],
      4:[(cov([2]),True),(cov([3]),True),
         (cov([2,3],two(.75)),True)],
      5:[(cov([0,1],two(rho),[1,ratio]),True)
         for rho in (.80,.30,-.50) for ratio in (.5,1.,2.)]}


def _chol_quadratic_logdet(a,y):
    """Vectorized small SPD Cholesky; no Python loop over variants or grids."""
    k=a.shape[-1];l=np.zeros_like(a);v=np.zeros_like(y)
    for i in range(k):
        for j in range(i+1):
            t=a[...,i,j]-np.sum(l[...,i,:j]*l[...,j,:j],axis=-1)
            l[...,i,j]=np.sqrt(t) if i==j else t/l[...,j,j]
        v[...,i]=(y[...,i]-np.sum(l[...,i,:i]*v[...,:i],axis=-1))/l[...,i,i]
    return np.sum(v*v,axis=-1),2*np.log(np.diagonal(l,axis1=-2,axis2=-1)).sum(-1)


def mvn_logbf(beta,se,c,u):
    """Exact closed-form log N(beta;0,Sigma+U)/N(beta;0,Sigma).

    u may be one (d,d) covariance or a (g,d,d) grid. Full error covariance
    is retained, including correlations between active and inactive layers.
    """
    beta=np.asarray(beta);se=np.asarray(se);u=np.asarray(u)
    scalar=u.ndim==2
    if scalar:u=u[None]
    sigma=se[:,:,None]*c*se[:,None,:]
    q0,ld0=_chol_quadratic_logdet(sigma,beta)
    q1,ld1=_chol_quadratic_logdet(sigma[None]+u[:,None],np.broadcast_to(beta,(len(u),)+beta.shape))
    ans=.5*(q0[None]-q1+ld0[None]-ld1)
    return ans[0] if scalar else ans


def evidence(beta,se,r=None,c=None,annotation=None,composites=True,
             p_sig=1e-4,p_shared=1e-5,correlated_blocks='reject',diagnostics=None,
             molecular_scales=OMEGA,gwas_scales=GWAS_OMEGA,variant_diagnostics=None):
    """Production evidence. All layer errors must be independent (C = I).

    A product of single-site marginal BFs under independent noise has a
    different base measure from shared-site BFs under correlated noise.
    """
    if correlated_blocks == 'marginal_product':
        raise ValueError('marginal_product uses a mismatched null base measure for distinct and shared effects')
    if correlated_blocks != 'reject':
        raise ValueError('Production scoring requires reject and C = I; woodbury_topk failed real-locus validation')
    return _evidence(beta,se,r,c,annotation,composites,p_sig,p_shared,correlated_blocks,
                     diagnostics,molecular_scales,gwas_scales,variant_diagnostics)


def _evidence(beta,se,r=None,c=None,annotation=None,composites=True,
             p_sig=1e-4,p_shared=1e-5,correlated_blocks='reject',diagnostics=None,
             molecular_scales=OMEGA,gwas_scales=GWAS_OMEGA,variant_diagnostics=None):
    """Fixed-grid MVN evidence with independent molecular and disease scales.

    Identity errors give an exact linear-time distinct-block sum.
    The Woodbury sensitivity uses a common LD matrix and a truncated SNP grid.
    Entire missing layers are analytically marginalized, never set to zero.
    An optional variant_diagnostics mapping receives log weights by SNP for
    each shared class M2--M5, including its class prior and annotation weight.
    """
    beta=np.asarray(beta,float);se=np.asarray(se,float)
    if beta.ndim!=2 or beta.shape[1]!=5 or beta.shape!=se.shape or not len(beta):
        raise ValueError('Nonempty matching (p,5) beta and SE required')
    if not (0<p_sig<1 and 0<p_shared<1):raise ValueError('Invalid priors')
    n=len(beta);present=np.any(np.isfinite(beta),axis=0)
    if not present.any():raise ValueError('No observed layers')
    if np.any(~np.isfinite(beta[:,present])) or np.any(~np.isfinite(se[:,present])) or np.any(se[:,present]<=0):
        raise ValueError('Intersect variants and supply positive finite SE')
    c=np.eye(5) if c is None else np.asarray(c,float)
    if c.shape!=(5,5) or not np.allclose(c,c.T):raise ValueError('Invalid covariance')
    np.linalg.cholesky(c)
    if correlated_blocks not in ('reject','woodbury_topk'):raise ValueError('Invalid covariance policy')
    if correlated_blocks=='reject' and not np.array_equal(c,np.eye(5)):
        raise ValueError('Cross-block error covariance: production scoring requires C = I')
    woodbury = correlated_blocks=='woodbury_topk'
    if woodbury:
        from .rank_two import covariance_pair_sum
        r=np.asarray(r,float)
        if (r.shape!=(n,n) or not np.isfinite(r).all() or not np.allclose(r,r.T)
                or not np.allclose(r.diagonal(),1) or np.max(np.abs(r))>1+1e-6):
            raise ValueError('woodbury_topk requires a finite aligned LD correlation matrix')
    from .priors import variant_priors
    lp=np.log(variant_priors(annotation,n=n))
    molecular_scales=np.asarray(molecular_scales,float);gwas_scales=np.asarray(gwas_scales,float)
    if np.any(molecular_scales<=0) or np.any(gwas_scales<=0):raise ValueError('Positive scales required')
    cache={}
    def grid(u,disease,block=False):
        active=np.diag(u)>0;active[4]=disease
        observed=present & active if block else present.copy()
        # Independent inactive layers cancel exactly from a density ratio.
        inactive=observed & ~active
        if not np.any(abs(c[np.ix_(observed & active,inactive)])>1e-12):
            observed &= active
        if not observed.any():return np.zeros(n)
        reduced=u[np.ix_(observed,observed)]
        key=(reduced.tobytes(),disease and observed[4],observed.tobytes())
        if key in cache:return cache[key]
        # With independent GWAS errors the 3x3 product grid separates exactly.
        if disease and observed[4] and np.any(observed[:4]) and not np.any(abs(c[4,observed & (np.arange(5)!=4)])>1e-12):
            a=grid(u,False,block)
            b=grid(np.zeros((5,5)),True,True)
            cache[key]=a+b;return a+b
        us=np.square(molecular_scales)[:,None,None]*reduced
        if not np.any(reduced):us=us[:1]
        if disease and observed[4]:
            gw=np.zeros_like(reduced);gw[-1,-1]=1
            us=(us[:,None]+np.square(gwas_scales)[None,:,None,None]*gw).reshape(-1,len(reduced),len(reduced))
        val=mvn_logbf(beta[:,observed],se[:,observed],c[np.ix_(observed,observed)],us)
        out=_logsumexp_numpy(val,axis=0)-np.log(len(us));cache[key]=out;return out
    components=covariance_components();ev=np.zeros(6)
    # Integrate over observed coordinates only. A shared hypothesis needs
    # both an observed molecular effect and an observed disease outcome.
    for m,items in components.items():
        items=[(u,d) for u,d in items if np.any((np.diag(u)>0) & present)
               and (not d or present[4])]
        if not items:
            ev[m]=-np.inf
            if variant_diagnostics is not None and m>=2:
                variant_diagnostics[m]=np.full(n,-np.inf)
            continue
        vals=[_logsumexp_numpy(grid(u,d)+lp[:,m]) for u,d in items]
        ev[m]=_logsumexp_numpy(vals)-np.log(len(vals))+np.log(p_sig if m==1 else p_shared)
        if variant_diagnostics is not None and m>=2:
            variant_diagnostics[m]=(_logsumexp_numpy([grid(u,d)+lp[:,m] for u,d in items],axis=0)
                                    -np.log(len(items))+np.log(p_shared))
    # Single regulatory and disease signals compete with sharing even at
    # one variant or when the two-site composite family is disabled.
    for k in (2,3,4):
        if present[k]:
            unit=molecular_covariance([k]) if k!=4 else np.zeros((5,5))
            term=_logsumexp_numpy(grid(unit,k==4)+lp[:,0])+np.log(p_sig)
            ev[0]=np.logaddexp(ev[0],term)
    if diagnostics is not None:diagnostics['distinct_components']=[]
    if composites and n>1:
        cov=molecular_covariance
        # Full pQTL-only mixture versus eQTL+GWAS or disease-only;
        # single-platform artifact versus the other platform+eQTL+GWAS.
        pairs=[]
        for u,_ in components[1]:
            pairs.extend([(u,False,cov([2]),True,1,2),
                          (u,False,np.zeros((5,5)),True,1,0)])
        for i,j in [(1,0),(0,1)]:
            pairs.append((cov([i]),False,cov([j,2],[[1,.75],[.75,1]]),True,1,2))
        for i in range(5):
            for j in range(i+1,5):
                pairs.append((cov([i]) if i!=4 else np.zeros((5,5)),i==4,
                              cov([j]) if j!=4 else np.zeros((5,5)),j==4,0,0))
        vals=[];pair_details=[]
        for u,du,v,dv,m1,m2 in pairs:
            av=(np.diag(u)>0);av[4]=du;av &= present
            aw=(np.diag(v)>0);aw[4]=dv;aw &= present
            if not av.any() or not aw.any():continue
            a=grid(u,du,not woodbury)+lp[:,m1]
            b=grid(v,dv,not woodbury)+lp[:,m2]
            if woodbury:
                def effect_grid(unit,disease):
                    mol=[unit*x*x for x in molecular_scales] if np.any(unit[np.ix_(present,present)]) else [unit]
                    scales=gwas_scales if disease and present[4] else [0.]
                    return [(base+np.diag([0,0,0,0,y*y]))[np.ix_(present,present)]
                            for base in mol for y in scales]
                ids=(np.argsort(-a,kind='stable')[:50],np.argsort(-b,kind='stable')[:50])
                vals.append(covariance_pair_sum(beta[:,present],se[:,present],c[np.ix_(present,present)],
                            r,effect_grid(u,du),effect_grid(v,dv),(lp[:,m1],lp[:,m2]),ids))
            else:
                vals.append(log_distinct(a,b))
            if diagnostics is not None:
                # Max ordered off-diagonal pair in linear time (identity mode).
                best={}
                if not woodbury:
                    k=int(np.argmax(b))
                    second=int(np.argmax(np.where(np.arange(n)==k,-np.inf,b)))
                    kk=np.where(np.arange(n)==k,second,k)
                    jj=int(np.argmax(a+b[kk]))
                    best=dict(left_peak=jj,right_peak=int(kk[jj]),log_peak=float(a[jj]+b[kk[jj]]))
                    if 'probe_pair' in diagnostics:
                        jp,kp=diagnostics['probe_pair']
                        if not (0<=jp<n and 0<=kp<n and jp!=kp):
                            raise ValueError('probe_pair requires distinct in-range indices')
                        best['probe_log_weight']=float(a[jp]+b[kp])
                pair_details.append(dict(**best,left_annotation_class=m1,right_annotation_class=m2,left_layers=np.where(av)[0].tolist(),right_layers=np.where(aw)[0].tolist(),
                    left_molecular_covariance=u.tolist(),right_molecular_covariance=v.tolist(),log_product_sum=float(vals[-1]),
                    cross_block_error_nonzero=bool(np.any(abs(c[np.ix_(av,aw)])>1e-12))))
        if vals:ev[0]=np.logaddexp(ev[0],_logsumexp_numpy(vals)-np.log(len(vals))+2*np.log(p_sig))
        if diagnostics is not None:diagnostics['distinct_components']=pair_details
    if diagnostics is not None:diagnostics['log_evidence']=ev.tolist()
    return ev


def standardize_z(z,maf,n_eff):
    """Trait-SD approximation; case-control n_eff must be 4/(1/ncase+1/ncontrol)."""
    z,maf,n_eff=np.broadcast_arrays(np.asarray(z,float),np.asarray(maf,float),np.asarray(n_eff,float))
    if np.any(~np.isfinite(z+maf+n_eff)) or np.any((maf<=0)|(maf>=1)|(n_eff<=0)):
        raise ValueError('Finite z, polymorphic frequency and positive effective N required')
    se=1/np.sqrt(2*maf*(1-maf)*(n_eff+z*z))
    return z*se,se


def single_effect_residuals(z,se,ld=None,matched=False,n_effects=3,max_iter=100,tol=1e-7):
    """IBSS-style fixed-prior Gaussian single-effect residual summaries.

    Accepts ONE cohort at a time. No-LD fallback returns the marginal summary.
    This small fixed-variance implementation is not the susieR package: no
    learned prior variance, credible-set purity, or automatic signal counting.
    Outputs all requested components, including weak/empty ones.
    """
    z=np.asarray(z,float);se=np.asarray(se,float)
    if z.ndim!=1 or z.shape!=se.shape or np.any(~np.isfinite(z+se)) or np.any(se<=0):
        raise ValueError('Finite vectors and positive SE required')
    if ld is None:return {'z':z[None,:],'se':se[None,:],'mode':'marginal_no_matched_ld','converged':True}
    if not matched:raise ValueError('Conditioning requires explicitly trusted cohort-native LD')
    r=np.asarray(ld,float)
    if r.shape!=(len(z),len(z)) or not np.allclose(r,r.T) or not np.allclose(np.diag(r),1):raise ValueError('Invalid LD')
    if n_effects<1:raise ValueError('n_effects must be positive')
    means=np.zeros((n_effects,len(z)));alpha=means.copy();residual=means.copy()
    tau=np.square(np.array(OMEGA)[:,None]/se)
    for iteration in range(max_iter):
        old=means.copy()
        for l in range(n_effects):
            residual[l]=z-r@(means.sum(0)-means[l])
            lbf=.5*(tau*residual[l]**2/(1+tau)-np.log1p(tau))
            joint=softmax(lbf.ravel()).reshape(lbf.shape)
            alpha[l]=joint.sum(0)
            means[l]=(joint*(tau/(1+tau))*residual[l]).sum(0)
        if np.max(abs(means-old))<tol:break
    for l in range(n_effects):residual[l]=z-r@(means.sum(0)-means[l])
    return {'z':residual,'se':np.broadcast_to(se,residual.shape).copy(),'alpha':alpha,
            'posterior_mean_z':means,'mode':'matched_ld_ibss','iterations':iteration+1,
            'converged':bool(np.max(abs(means-old))<tol)}


def fit_em(ev,iterations=200):
    pi=np.ones(6)/6
    for _ in range(iterations):
        resp=softmax(ev+np.log(pi),axis=1);new=(resp.sum(0)+1)/(len(ev)+6)
        if np.max(abs(new-pi))<1e-8:break
        pi=new
    return pi

def crossfit(ev,groups):
    out=np.zeros_like(ev);weights={}
    for g in sorted(set(groups)):
        hold=np.array(groups)==g;pi=fit_em(ev[~hold]);out[hold]=softmax(ev[hold]+np.log(pi),axis=1);weights[g]=pi.tolist()
    return out,weights

def evidence_signal_pairs(summaries,c=None,annotation=None,**kwargs):
    """Score every supplied cohort-native component combination.

    summaries maps layer index to {'z': (L,p), 'se': (L,p)} as returned
    by single_effect_residuals, or supplied by an external fine-mapper.
    Variant order must already be harmonized. Each combination is a separate
    result, NOT an independent observation or a locus posterior to multiply.
    Complexity is O(p * product(L_k)); decomposition cost is separate.
    """
    return _signal_pairs(summaries,evidence,c=c,annotation=annotation,**kwargs)


def _signal_pairs(summaries,scorer,c=None,annotation=None,**kwargs):
    from itertools import product
    if not summaries:raise ValueError('At least one layer summary required')
    layers=sorted(summaries);arrays={};n=None
    for layer in layers:
        if layer not in range(5):raise ValueError('Invalid layer index')
        z=np.asarray(summaries[layer]['z'],float);s=np.asarray(summaries[layer]['se'],float)
        if z.ndim!=2 or z.shape!=s.shape or not len(z):raise ValueError('Expected (L,p) summaries')
        if n is None:n=z.shape[1]
        if z.shape[1]!=n:raise ValueError('Variant intersections must match')
        arrays[layer]=(z,s)
    out=[]
    for indices in product(*(range(len(arrays[l][0])) for l in layers)):
        b=np.full((n,5),np.nan);s=b.copy()
        for l,idx in zip(layers,indices):
            zz,ss=arrays[l];b[:,l]=zz[idx]*ss[idx];s[:,l]=ss[idx]
        ev=scorer(b,s,c=c,annotation=annotation,**kwargs)
        out.append({'components':dict(zip(layers,indices)),'log_evidence':ev,'posterior':softmax(ev)})
    return out
