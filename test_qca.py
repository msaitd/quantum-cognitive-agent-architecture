"""Independent checks for the formulas, optimisation and deployment rule."""
import unittest
import numpy as np
from simulation_qq import I,Y,SIGMA,projector_from_axis as state,joint,classical,affine_errors
from vqc_demo import task,policy,initial,CX,CZ,reward,gradient
from order_agent import axes,step,decoder_score,grid_regret



def matrix_score(theta,a,b,axis,orientation,etap,etam):
    """Enumerate both signs and both orders with density matrices and gates."""
    generator = sum(v*g for v,g in zip(axis,SIGMA))
    total = 0.
    for sign,eta in enumerate((etap,etam)):
        z = (-1)**sign*np.pi/12
        u = np.cos(z)*I-1j*np.sin(z)*generator
        def ch(r):
            return eta*(u@r@u.conj().T)+(1-eta)*np.trace(r)*I/2
        for order,(x,y) in enumerate(((a,b),(b,a))):
            table = joint(I/2,state(x),state(y),ch)
            for i,j in np.ndindex(2,2):
                out,_ = step(theta,order,i,j,orientation)
                total += table[i,j]*out[sign]/4
    return total


class Check(unittest.TestCase):
    def test_grid_regret(self):
        # Exclude every training seed but retain points sharing two coordinates.
        rows = np.array([[90,30,0,0,0,0,.75,.50],
                         [90,30,0,1,0,0,.75,.625],
                         [90,30,.5,0,0,0,.625,.625],
                         [90,10,0,0,0,0,.55,.53],
                         [30,30,0,0,0,0,.625,.615]])
        full, held_out = grid_regret(rows)
        np.testing.assert_allclose(full, [.25,.125,0,.02,.01])
        np.testing.assert_allclose(held_out, [0,.02,.01])

    def test_antipodal_errors(self):
        # q(r) = skew + drift and q(-r) = skew - drift.
        rows = np.array([[.375,.125,.25,.125,0.,0.],
                         [.375,.25,.25,.125,0.,.0625]])
        np.testing.assert_allclose(affine_errors(rows), [[0.,0.,0.],[0.,.125,.0625]])

    def test_matrix(self):
        rng=np.random.default_rng(103)
        for t in initial(range(12)):
            for s in range(4):
                psi = np.eye(4)[:,s]
                for i,(l,r) in enumerate(t.reshape(4,2)):
                    def y(x):
                        return np.cos(x/2)*I-1j*np.sin(x/2)*Y
                    psi=np.kron(y(l),y(r))@psi
                    if i<3:psi=CZ@psi
                self.assertAlmostEqual(policy(t,CZ)[s],np.linalg.norm(psi[:2])**2,places=12)
            a,b,n=axes(rng,3)
            for eta,mu in ((.8,.8),(.95,.35)):
                k=(eta+mu)*.5*.5*(np.cross(a,b)@n)+(eta-mu)*.5*(
                    np.cos(np.pi/6)*(a@b)+(1-np.cos(np.pi/6))*(a@n)*(b@n))
                for orient in (-1,1):
                    # Ordered pair treated as canonical for the two order codes.
                    val=matrix_score(t,a,b,n,orient,eta,mu)
                    c0=policy(t,CZ)
                    k2=k-(eta+mu)*.5*(np.cross(a,b)@n)
                    ref=.5+orient*(k*(c0[0]-c0[1])+k2*(c0[2]-c0[3]))/4
                    self.assertAlmostEqual(val,ref,places=12)
                    calc=decoder_score(np.array([k,k2]),np.array([orient,-orient]),c0)
                    self.assertAlmostEqual(val,calc,places=12)

    def test_selection(self):
        # Direct refits, independent of the smoother diagonal implementation.
        import order_agent as oa
        from unittest.mock import patch
        from contextlib import redirect_stdout
        import io
        rng=np.random.default_rng(81400)
        axis=axes(rng,1)[0]
        x,full,dot,a,b=oa.features(rng,64)
        tx,tf,td,ta,tb=oa.features(rng,256)
        even=np.cos(np.pi/6)*dot+(1-np.cos(np.pi/6))*(a@axis)*(b@axis)
        prob=np.stack([.5+.4*(even+sign*.5*(x@axis)) for sign in (1,-1)],axis=1)
        draws=rng.binomial(16,prob)
        y=(draws[:12,0]-draws[:12,1])/16
        def loo(z,alpha):
            loss=[]
            for j in range(len(y)):
                keep=np.arange(len(y))!=j
                q=z[keep]
                beta=np.linalg.solve(q.T@q+alpha*np.eye(q.shape[1]),q.T@y[keep])
                loss.append((y[j]-z[j]@beta)**2)
            return np.mean(loss)
        pen=np.r_[0.,10.**np.arange(-5,4)]
        losses=[loo(full[:12],p) for p in pen]
        with patch.object(oa,"write"), redirect_stdout(io.StringIO()):
            runs=oa.transfer(policy(initial(range(2)),CZ),repeats=2)
        self.assertAlmostEqual(runs[0,17],pen[np.argmin(losses)])
        self.assertEqual(runs[0,18],int(loo(x[:12],0.)<=min(losses)))
        self.assertAlmostEqual(runs[0,4],.5+.2*np.mean(abs(tx@axis)))
        self.assertEqual(runs.shape,(24,20))

    def test_gate(self):
        t=initial([12])[0]
        np.testing.assert_allclose(step(t,1,1,0,allow=(True,False))[0],[1,0,0])
        np.testing.assert_allclose(step(t,0,0,1,allow=(False,False))[0],[0,0,1])
        np.testing.assert_allclose(step(t,1,0,0,allow=(False,True),fallback=1)[0],[0,1,0])

    def test_tied(self):
        a,b,u=.2,.8,.75
        self.assertAlmostEqual(np.trace(classical(a,b,u)),np.trace(classical(b,a,u)))
        self.assertGreater(abs(classical(a,b,u)[0,0]-classical(b,a,u)[0,0]),.3)

    def test_limits(self):
        np.testing.assert_allclose(policy(np.zeros(8),CX),[1,0,0,1],atol=1e-14)
        for alpha in (0,30,90,120,180):
            for d in (-90,-30,0,20,45,90):
                for lam in (0,.25,1.):
                    mass,b,k=task(alpha,d,lam)
                    self.assertAlmostEqual(mass.max(axis=0).sum(),(1+abs(k))/2,places=12)
                    if lam==1:self.assertAlmostEqual(k,0.)

    def test_shift(self):
        m,_,_=task(90,30,0)
        t=initial(range(7))
        for gate in (CZ,CX):
            by_fd=np.stack([(reward(policy(t+e,gate),m)-reward(policy(t-e,gate),m))/2e-6
                            for e in np.eye(8)*1e-6],axis=-1)
            np.testing.assert_allclose(by_fd,gradient(t,m,gate),atol=2e-9,rtol=0)

if __name__=="__main__":
    unittest.main()
