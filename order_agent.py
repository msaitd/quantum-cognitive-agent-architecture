"""Order-based action selection, exact population evaluation and finite calibration."""
import numpy as np
from simulation_qq import write
from vqc_demo import initial, policy, task, reward, fit, CZ, SIGNS

TRAINING_POINT = (90, 30, 0)  # alpha (degrees), delta (degrees), lambda


def grid_regret(rows):
    """Return Bayes minus CZ reward on the full grid and on unseen settings."""
    at_training_point = np.all(rows[:, :3] == TRAINING_POINT, axis=1)
    regret = rows[:, 6] - rows[:, 7]
    return regret, regret[~at_training_point]


def step(theta,order,first,second,orientation=1,allow=(True,True),fallback=0):
    """One exact classical deployment step, returning a distribution and trace.
    order is 0 for AB, 1 for BA. An orientation of -1 reverses the action codes.
    Output slots are positive sign, negative sign and defer.
    """
    s = 2*order+int(first!=second)
    p = float(policy(theta,CZ)[s])
    p = np.clip(p,0.,1.)
    probs = np.array([p,1-p])
    if orientation<0:
        probs = probs[::-1]
    if orientation==0:
        probs[:] = .5
    executed = np.zeros(3)
    for act,weight in enumerate(probs):
        out = act if allow[act] else (fallback if allow[fallback] else 2)
        executed[out] += weight
    return executed, (order,first,second,s,probs)


def population():
    # Order is a stored bit, disagreement is computed from a pair of readouts.
    # Training labels are available from the rewards of a binary decision.
    mass,_,_ = task(*TRAINING_POINT)
    theta,h = fit(initial(range(100)),mass,CZ)
    p = policy(theta,CZ)
    write("policy.csv","seed,step,reward",np.column_stack((
        np.repeat(np.arange(100),141),np.tile(np.arange(141),100),h.ravel())))
    rows = []
    for alpha in (30,60,90,120,150):
        for delta in (0,10,30,60):
            for lam in (0,.25,.5,.75,1):
                mass,b,k = task(alpha,delta,lam)
                opt = mass.max(axis=0).sum()
                np.testing.assert_allclose(opt,(1+k)/2,atol=2e-14)
                # Reuse the same frozen policy at every test setting.
                scores = reward(p,mass)
                lookup = reward((1+SIGNS)/2,mass)
                no_order = mass.reshape(2,2,2).sum(axis=1).max(axis=0).sum()
                no_pair = mass.reshape(2,2,2).sum(axis=2).max(axis=0).sum()
                assert np.allclose([lookup,no_order,no_pair],[opt,.5,.5])
                for i,s in enumerate(scores):
                    rows.append((alpha,delta,lam,i,b,k,opt,s,lookup,no_order,no_pair))
    rows = np.array(rows)
    write("grid.csv","alpha_deg,delta_deg,lambda,seed,b,k,bayes,CZ,parity,no_order,no_pair",rows)
    print("CZ train final", np.quantile(h[:,-1],[0,.1,.5,.9,1]))
    full, held_out = grid_regret(rows)
    for label, gaps in (("full grid, including training", full),
                        ("non-training settings, section 7.2", held_out)):
        print(f"CZ {label} (n={gaps.size}): "
              f"mean regret={gaps.mean():.9g}, max regret={gaps.max():.9g}")
    return rows,p


def axes(rng,n):
    x = rng.normal(size=(n,3))
    return x / np.linalg.norm(x,axis=1,keepdims=True)


def features(rng,n):
    a,b = axes(rng,n),axes(rng,n)
    return np.cross(a,b), (b[:,:,None]*a[:,None,:]).reshape(n,9), np.sum(a*b,axis=1), a,b


def decoder_score(contrast,pred,policy_probs):
    """Average over two orders, with sign orientation chosen per order."""
    d = policy_probs[::2]-policy_probs[1::2]
    factor = np.repeat(d,len(contrast)//2)
    signs = np.sign(pred)
    signs[len(contrast)//2:] *= -1
    return .5+.5*np.mean(contrast*signs*factor)


def transfer(p, repeats=100, ntest=256):
    """Fit on known + and - rotations. Use sign of fitted contrast to orient
    the CZ decoder. Query order at test is uniform over random ordered axes.
    """
    out = []
    for rep in range(repeats):
        rng = np.random.default_rng(81400+rep)
        axis = axes(rng,1)[0]
        sine,cosine = .5,np.sqrt(3)/2
        train = features(rng,64)
        test = features(rng,ntest)
        cross,full = train[:2]
        tc,tf = test[:2]

        def probabilities(features,eta1,eta2):
            x,_,dot,a,b = features
            even = cosine*dot+(1-cosine)*(a@axis)*(b@axis)
            odd = sine*(x@axis)
            return np.column_stack(((1+eta1*(even+odd))/2,(1+eta2*(even-odd))/2))

        attenuation = p[rep]@SIGNS/2
        for cond,(eta1,eta2) in enumerate(((.8,.8),(.95,.35),(.65,.65))):
            prob = probabilities(train,eta1,eta2)
            tp = probabilities(test,eta1,eta2)
            rev = probabilities((-tc,tf,test[2],test[3],test[4]),eta1,eta2)
            kt = np.concatenate((tp[:,0]-tp[:,1],rev[:,0]-rev[:,1]))
            xc = np.vstack((tc,-tc))
            xf = np.vstack((tf,tf.reshape(-1,3,3).transpose(0,2,1).reshape(-1,9)))
            ceiling = .5+np.mean(abs(kt))/2
            for shots in (16,128):
                counts = rng.binomial(shots,prob)
                qhat = (counts[:,0]-counts[:,1])/shots
                for n in (12,64):
                    preds = []
                    for x,z in ((cross,xc),(full,xf)):
                        beta = np.linalg.lstsq(x[:n],qhat[:n],rcond=None)[0]
                        preds.append(z@beta)
                    w = beta.reshape(3,3)
                    preds.append(xf@((w-w.T)/2).ravel())
                    # Ridge on all nine terms. Choose penalty by leave-one-out
                    # squared error on calibration pairs only. No intercept.
                    u,s,vt = np.linalg.svd(full[:n],full_matrices=False)
                    penalties = np.r_[0.,10.**np.arange(-5,4)]
                    D = s**2/(s**2+penalties[:,None])
                    fitted = ((u.T@qhat[:n])*D)@u.T
                    resid = (qhat[:n]-fitted)/(1-D@(u**2).T)
                    best = np.argmin(np.mean(resid**2,axis=1))
                    preds.append(xf@vt.T@((u.T@qhat[:n])*D[best]/s))
                    cx = cross[:n]
                    proj = cx@np.linalg.pinv(cx)
                    skew_resid = (qhat[:n]-proj@qhat[:n])/(1-proj.diagonal())
                    use_cross = np.mean(skew_resid**2) <= np.mean(resid[best]**2)
                    preds.append(np.full(2*ntest,qhat[:n].mean()))
                    scores = [.5+.5*np.mean(kt*np.sign(pred)) for pred in preds]
                    rms = [np.mean((kt-pred)**2)**.5 for pred in preds]
                    vqc = decoder_score(kt,preds[0],p[rep])
                    assert max(scores+[vqc]) <= ceiling+1e-12
                    out.append((rep,n,shots,cond,ceiling,*scores,vqc,*rms,attenuation,penalties[best],int(use_cross),scores[0 if use_cross else 3]))
    out = np.array(out)
    write("transfer.csv","rep,pairs,shots_per_sign,mismatch,oracle,cross,bilinear,projected,ridge,constant,cross_CZ,rmse_cross,rmse_bilinear,rmse_projected,rmse_ridge,rmse_constant,CZ_contrast,ridge_penalty,choose_cross,selected",out)
    for cond in (0,1,2):
        for n in (12,64):
            for shots in (16,128):
                rows = out[(out[:,1]==n)&(out[:,2]==shots)&(out[:,3]==cond)]
                diff = rows[:,5]-rows[:,8]
                print(cond,n,shots,"means",rows[:,4:15].mean(axis=0).round(6),
                      "chosen, rate",rows[:,19].mean(),rows[:,18].mean(),"cross - ridge +/- MCSE",diff.mean(),diff.std(ddof=1)/np.sqrt(repeats))
    return out


if __name__ == "__main__":
    transfer(population()[1])
