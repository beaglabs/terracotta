"""Gold-core-only dipole sensitivity for the smaller published magnetic rod."""
import json
import numpy as np
from .guest_host import HERE
w=np.arange(420,901,5)
nk=np.loadtxt(HERE/'gold_jc_subset.dat')
eps=(np.interp(w,1000*nk[:,0],nk[:,1])+1j*np.interp(w,1000*nk[:,0],nk[:,2]))**2
length,width=78.,21.
ecc=np.sqrt(1-(width/length)**2)
long=(1-ecc**2)*(np.log((1+ecc)/(1-ecc))-2*ecc)/(2*ecc**3)
vol=np.pi*length*width**2/6
k=2*np.pi*1.6/w
rows=[]
for dep in ((1-long)/2,long):
    alpha=vol*(eps-1.6**2)/(1.6**2+dep*(eps-1.6**2))
    alpha/=1-1j*k**3*alpha/(6*np.pi)
    ext=k*alpha.imag
    sca=k**4*abs(alpha)**2/(6*np.pi)
    assert np.all(ext>=sca)
    rows.append(ext)
    if len(rows)==1: scatter=[]
    scatter.append(sca.tolist())
phi=.0005*1.03/19.3
perp,parallel=np.array(rows)*1750*phi/vol
# Transferred high-field aqueous effective order; no extrapolation to 5 mT.
order=.15
random=(1-order)/3
y=perp+random*(parallel-perp)
span=50*abs(np.exp(-y)-np.exp(-y-order*(parallel-perp)))
out=dict(nm=w.tolist(),core_ext_nm2=np.array(rows).tolist(),core_sca_nm2=scatter,
         absolute_unpolarized_span_pp=span.tolist())
(HERE/'magnetic_rod_bound.json').write_text(json.dumps(out))
print([(int(w[i]),round(span[i],4)) for i in [np.argmax(span[w<=700]),np.argmax(span)]])
