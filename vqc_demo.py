"""Exact policy objectives on four contexts. No quantum SDK or hardware."""
import numpy as np
from simulation_qq import write, context_distribution

CX = np.eye(4)[[0,3,2,1]]
CZ = np.diag([1.,1.,1.,-1.])
SIGNS = np.array([1.,-1.,-1.,1.])
GRAD_SHIFTS = (np.pi/2)*np.eye(8)


def r_y(a):
    c,s = np.cos(a/2),np.sin(a/2)
    return np.stack((c,-s,s,c),axis=-1).reshape(*a.shape,2,2)


def policy(theta, gate=CX):
    """p(action=0|context) for all four inputs. Last axis of theta has size 8."""
    batch = theta.shape[:-1]
    u = np.eye(4)
    for j in range(4):
        left,right = r_y(theta[...,2*j]),r_y(theta[...,2*j+1])
        layer = np.einsum("...ij,...kl->...ikjl",left,right).reshape(*batch,4,4)
        u = layer @ u
        if j != 3:
            u = gate @ u
    return (u[...,:2,:]**2).sum(axis=-2)


def reward(p0, mass):
    """mass[..., y, s] is P(Y=y, S=s); p0[..., s] may include extra model axes."""
    return np.sum(mass[...,0,:]*p0 + mass[...,1,:]*(1-p0),axis=-1)


def gradient(theta, mass, gate):
    shifted = np.concatenate((theta[...,None,:]+GRAD_SHIFTS,theta[...,None,:]-GRAD_SHIFTS),axis=-2)
    values = reward(policy(shifted,gate),mass[...,None,:,:])
    return (values[...,:8]-values[...,8:])/2


def fit(theta, mass, gate=CX, steps=140, lr=.35):
    hist = []
    for _ in range(steps):
        hist.append(reward(policy(theta,gate),mass))
        theta = theta + lr*gradient(theta,mass,gate)
    hist.append(reward(policy(theta,gate),mass))
    return theta, np.stack(hist,axis=-1)


def initial(seeds):
    return np.stack([np.random.default_rng(s).uniform(-np.pi,np.pi,size=8) for s in seeds])


def xor_task():
    mass = np.stack((1+SIGNS,1-SIGNS))/8
    theta = initial(range(100))
    fd = np.stack([(reward(policy(theta+e),mass)-reward(policy(theta-e),mass))/2e-6
                   for e in np.eye(8)*1e-6],axis=-1)
    err = np.max(np.abs(fd-gradient(theta,mass,CX)))
    assert err < 2e-9
    runs = []
    for name,gate in (("CX",CX),("CZ",CZ),("local",np.eye(4))):
        _,h = fit(theta,mass,gate)
        runs.append(h)
        print(name,"initial at zero",reward(policy(np.zeros(8),gate),mass),
              "final p10,50,90",np.quantile(h[:,-1],[.1,.5,.9]),
              ">=.99",(h[:,-1]>=.99).sum())
    write("xor.csv","seed,step,CX,CZ,local",
          np.column_stack((np.repeat(np.arange(100),141),np.tile(np.arange(141),100),
                           *(x.reshape(-1) for x in runs))))
    print("seed 3 initial, first step >= .99; FD error",runs[0][3,0],np.argmax(runs[0][3]>=.99),err)
    return runs


def task(alpha,delta,lam):
    """Rows are +/- latent rotation, columns AB agree, AB differ, BA agree, BA differ."""
    a,d = np.deg2rad([alpha,delta])
    truth = np.array([context_distribution(a,d,lam),context_distribution(a,-d,lam)])/2
    b,k = (1-lam)*np.array([np.cos(a)*np.cos(d),np.sin(a)*np.sin(d)])
    residual = truth[0,0]*4 - truth[0,2]*4
    np.testing.assert_allclose(residual,k,atol=2e-14)
    np.testing.assert_allclose(truth.sum(axis=1),.5,atol=2e-14)
    np.testing.assert_allclose(truth[0]-truth[1],SIGNS*k/4,atol=2e-14)
    return truth,b,k


if __name__ == "__main__":
    xor_task()
