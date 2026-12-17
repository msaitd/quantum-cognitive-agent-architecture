"""Order residuals, closed-form channel checks and classical controls."""
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent / "outputs"
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1., -1.])
SIGMA = np.array([X, Y, Z])


def write(name, columns, data):
    OUT.mkdir(exist_ok=True)
    np.savetxt(OUT / name, np.asarray(data), delimiter=",", header=columns,
               comments="", fmt="%.16g")


def joint(rho, a, b, channel=lambda r: r):
    """Rows are first outcomes (+/-), columns second (+/-)."""
    unit = np.eye(len(a))
    p = np.array([[np.trace(q @ channel(p @ rho @ p))
                   for q in (b, unit-b)] for p in (a, unit-a)])
    if abs(p.imag).max() > 2e-12 or p.real.min() < -2e-12 or abs(p.sum()-1) > 2e-12:
        raise ArithmeticError("Invalid joint distribution")
    return p.real


def projector(n, rng):
    k = rng.integers(1, n)
    m = rng.normal(size=(n,n)) + 1j*rng.normal(size=(n,n))
    v = np.linalg.qr(m)[0][:, :k]
    return v @ v.conj().T


def classical(first, second, strength):
    """Binary copying: repeat first with given probability, else redraw."""
    a = np.array([first, 1-first])
    b = np.array([second, 1-second])
    return a[:, None]*((1-strength)*b[None, :] + strength*np.eye(2))


def controls(n=5000, seed=20260625):
    rng = np.random.default_rng(seed)
    q = np.empty(n)
    for k in range(n):
        v = rng.normal(size=4) + 1j*rng.normal(size=4)
        v /= np.linalg.norm(v)
        rho = np.outer(v,v.conj())
        a,b = projector(4,rng), projector(4,rng)
        q[k] = np.trace(joint(rho,a,b))-np.trace(joint(rho,b,a))
    params = rng.random((n,4))
    res = []
    for a,b,u,v in params:
        ab = classical(a,b,u)
        ba = classical(b,a,v)
        same = classical(b,a,u)
        for p in (ab,ba,same):
            if p.min() < 0 or abs(p.sum()-1)>1e-12:
                raise ArithmeticError("Invalid classical table")
        res.append((np.trace(ab)-np.trace(same),np.trace(ab)-np.trace(ba),
                    (u-v)*(a+b-2*a*b), abs(ab[0,0]-same[0,0])))
    result = np.column_stack((q,params,res))
    np.testing.assert_allclose(result[:,6],result[:,7],rtol=0,atol=2e-14)
    np.testing.assert_allclose(result[:,[0,5]],0,atol=1e-13)
    write("controls.csv","q_projective,a,b,u,v,q_shared,q_independent,analytic_independent,abs_shared_YY_order_effect",result)
    return result


def projector_from_axis(v):
    return (I + np.einsum('i,ijk->jk', v, SIGMA))/2


def unit(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def rotations(theta):
    return I*np.cos(theta/2)-1j*Y*np.sin(theta/2)


def environment(delta, lam):
    """Y-axis dephasing followed by rotation, on unnormalised input as well."""
    u = rotations(delta)
    return lambda r: u @ ((1-lam/2)*r+(lam/2)*Y@r@Y) @ u.conj().T


def context_distribution(angle, delta, lam):
    """Joint P(order, disagreement) conditional on one signed rotation."""
    a = (I+Z)/2
    b = (I+np.sin(angle)*X+np.cos(angle)*Z)/2
    ch = environment(delta,lam)
    tables = [joint(I/2,p,q,ch) for p,q in ((a,b),(b,a))]
    return np.array([[np.trace(t),t[0,1]+t[1,0]] for t in tables]).ravel()/2


def affine_check(n=1000, seed=20261217):
    """Compare explicit Kraus probabilities and Bloch prediction, including drift."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n):
        a,b = unit(rng),unit(rng)
        r = unit(rng)*rng.uniform()
        pa,pb = projector_from_axis(a),projector_from_axis(b)
        # Random isometry C^2 -> C^2 x C^2, traced environment of dimension 2.
        v = rng.normal(size=(4,2))+1j*rng.normal(size=(4,2))
        kraus = np.linalg.qr(v)[0].reshape(2,2,2)
        def ch(mat):
            return sum(g @ mat @ g.conj().T for g in kraus)
        def coord(mat):
            return np.array([np.trace(s@mat).real for s in SIGMA])
        c = coord(ch(I/2))
        m = np.stack([coord(ch(s/2)) for s in SIGMA],axis=1)
        skew = (b@m@a-a@m@b)/2
        drift = ((a@r)*(b@c)-(b@r)*(a@c))/2
        def residual(x):
            rho = projector_from_axis(x)
            return np.trace(joint(rho,pa,pb,ch))-np.trace(joint(rho,pb,pa,ch))
        plus,minus = residual(r),residual(-r)
        rows.append((plus,minus,skew,drift,plus-skew-drift,(plus+minus)/2-skew))
    rows = np.array(rows)
    np.testing.assert_allclose(affine_errors(rows),0,atol=2e-13)
    write("affine.csv","q_plus,q_minus,skew,drift,error_full,error_paired",rows)
    return rows


def affine_errors(rows):
    """Direct minus predicted residual for r, -r (eq. 26) and their mean (eq. 27)."""
    reverse = rows[:,1] - rows[:,2] + rows[:,3]
    return np.column_stack((rows[:,4], reverse, rows[:,5]))


if __name__ == "__main__":
    print("Maximum |q|:",abs(controls()[:,0]).max())
    print("Maximum absolute affine errors [q(r), q(-r), antipodal mean]:",
          abs(affine_errors(affine_check())).max(axis=0))
