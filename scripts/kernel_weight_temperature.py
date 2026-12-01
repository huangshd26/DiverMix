"""Temperature calibration of frozen Kernel-only inclusion probabilities."""
import math
import numpy as np

VERSION='choice-dpp-kernel-weight-temperature-v1'
TEMPERATURES=(.75,1.,1.5)

def coefficients(novelty,original_weights,temperature):
    if isinstance(temperature,bool) or temperature not in TEMPERATURES:
        raise ValueError('Only authorized weight temperatures .75/1/1.5')
    v=np.asarray(novelty,dtype=np.float64);old=np.asarray(original_weights,dtype=np.float64)
    if (v.ndim!=1 or not len(v) or old.shape!=v.shape or not np.isfinite(v).all()
            or not np.isfinite(old).all() or min(v)<=0 or max(v)>1+1e-10 or min(old)<=0
            or not math.isclose(float(old.sum()),1.,abs_tol=1e-12)):
        raise ValueError('Expected valid frozen Kernel-only probabilities and weights')
    inclusion=v/(1+v);base=inclusion/inclusion.sum()
    if not np.allclose(old,base,atol=1e-14,rtol=1e-12):raise ValueError('Frozen Kernel-only weights changed')
    # Exact old float coefficients at T=1 make the new 1200 repeat a strict
    # whole-stream reproducibility control, not a reused quality measurement.
    if temperature==1.:return list(original_weights)
    z=(np.log(v)-np.log1p(v))/temperature;values=np.exp(z-z.max());values/=values.sum()
    if min(values)<=0 or not math.isclose(float(values.sum()),1.,abs_tol=1e-12):
        raise ValueError('Invalid temperature coefficients')
    return values.tolist()
