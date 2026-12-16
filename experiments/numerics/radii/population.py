"""C16 raw Gaussian population distortion; no archived benchmark imports."""
import numpy as np
from scipy.special import gammaincc, gamma
from numpy.polynomial.legendre import leggauss

SQRT2=np.sqrt(2.)

def gauss(n,lo,hi,panels=1):
    z,w=leggauss(n)
    edges=np.linspace(lo,hi,panels+1)
    x=np.concatenate([(l+h)/2+(h-l)*z/2 for l,h in zip(edges[:-1],edges[1:])])
    weights=np.concatenate([(h-l)*w/2 for l,h in zip(edges[:-1],edges[1:])])
    return x,weights

def tails(t):
    z=t*t/2
    finite=np.isfinite(z)
    p=np.zeros_like(z);m=np.zeros_like(z)
    p[finite]=np.exp(-z[finite])*(1+z[finite])
    m[finite]=SQRT2*gamma(2.5)*gammaincc(2.5,z[finite])
    return p,m

def ray(ab,h1,h2):
    """E[max(0,2*a*h1*R-a²,2*b*h2*R-b²)] and shell gradient."""
    a,b=ab;s=[2*a*h1,2*b*h2];p=[a*a,b*b];hs=[h1,h2]
    gain=np.zeros_like(h1);grad=[]
    for i in range(2):
        j=1-i; ds=s[i]-s[j];dp=p[i]-p[j]
        lo=p[i]/s[i];hi=np.full_like(lo,np.inf)
        ratio=np.divide(dp,ds,out=np.zeros_like(ds),where=ds!=0)
        lo=np.where(ds>0,np.maximum(lo,ratio),lo)
        hi=np.where(ds<0,ratio,hi)
        active=(hi>lo)&((ds!=0)|(dp<=0))
        # Exact coincident lines are assigned to the first group.
        if i==1: active &= ~((ds==0)&(dp==0))
        pl,ml=tails(np.where(active,lo,np.inf));ph,mh=tails(np.where(active,hi,np.inf))
        prob=pl-ph;moment=ml-mh
        gain+=s[i]*moment-p[i]*prob
        grad.append((ab[i]*prob-hs[i]*moment)/2)
    return gain,np.stack(grad)

class Population:
    def __init__(self,n,panels=1):
        theta,w=gauss(n,0,np.pi/3,panels)
        t1,t2=np.meshgrid(theta,theta,indexing='ij')
        self.c1=np.cos(np.pi/3-t1).ravel();self.c2=np.cos(np.pi/3-t2).ravel()
        self.d1=np.cos(t1).ravel();self.d2=np.cos(t2).ravel()
        self.weights=(np.outer(w,w)/(np.pi/3)**2).ravel()
        self.z,self.w=leggauss(n)
    def __call__(self,ab):
        total=0.;gradient=np.zeros(2)
        for start in range(0,len(self.c1),4096):
            end=start+4096
            value,g=self._chunk(ab,self.c1[start:end],self.c2[start:end],self.d1[start:end],self.d2[start:end],self.weights[start:end])
            total+=value;gradient+=g
        return 1-total/4,gradient
    def _chunk(self,ab,c1,c2,d1,d2,angular_weights):
        a,b=ab
        sw=c1/c2
        cuts=[np.zeros_like(c1),np.arctan(sw),np.full_like(c1,np.pi/2)]
        for k in [a/b,b/a]:
            t=(SQRT2*c1/k-d1)/d2
            cuts.append(np.arctan(np.where((t>0)&(t<sw),t,sw)))
            den=SQRT2*c2-k*d2
            t=np.divide(k*d1,den,out=np.full_like(den,-1),where=den!=0)
            cuts.append(np.arctan(np.where(t>sw,t,sw)))
        cuts=np.sort(np.stack(cuts),axis=0)
        total=0.;gradient=np.zeros(2)
        for lo,hi in zip(cuts[:-1],cuts[1:]):
            half=(hi-lo)/2
            psi=(lo+hi)[None,:]/2+self.z[:,None]*half[None,:]
            ca,sa=np.cos(psi),np.sin(psi)
            h1=np.maximum(ca*c1,sa*c2);h2=(ca*d1+sa*d2)/SQRT2
            gain,g=ray(ab,h1,h2)
            weight=self.w[:,None]*half[None,:]*np.sin(2*psi)*angular_weights[None,:]
            total+=np.sum(weight*gain)
            gradient+=np.sum(weight[None,:,:]*g,axis=(1,2))
        return total,gradient
