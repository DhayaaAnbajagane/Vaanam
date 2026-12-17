r"""
Numba kernels for :class:`Vaanam.Kappa.MakeRayTracedShells`.

The per-ray work of one lens plane (evaluating the deflection and shear
matrix at the ray, the two-plane recurrence, and the great-circle move with
parallel transport of the local frame) is fused into a single parallel loop
over rays, operating on in-memory arrays.

Ray state columns (``_NSTATE = 14``): unit vector of the ray (0-2), angular
displacement since the previous plane in the local basis (3-4), distortion
matrices :math:`A^{n-1}` (5-8) and :math:`A^n` (9-12), row-major with the
output index in the local basis, and the accumulated parallel-transport
angle of the observer frame (13).

Lens-plane maps hold the symmetrised covariant derivatives of the lensing
potential in the local :math:`(\hat{\theta}, \hat{\phi})` basis of each map
pixel, ordered by rank and then by the number of :math:`\phi` indices:
:math:`\nabla\psi` (2 components), :math:`\nabla^2\psi` (3),
:math:`\nabla^3\psi` (4), :math:`\nabla^4\psi` (5) and :math:`\nabla^5\psi` (6).
"""

import numpy as np
import numba as nb

_NSTATE = 14



@nb.njit(cache = True)
def vec2pix_ring(nside, x, y, z):
    r"""HEALPix ring-scheme pixel containing the unit vector ``(x, y, z)`` (as ``healpy.vec2pix``)."""

    za  = abs(z)
    phi = np.arctan2(y, x)
    tt  = (phi * 2. / np.pi) % 4.                 #in [0, 4)
    nl4 = 4 * nside

    if za <= 2. / 3.:
        temp1 = nside * (0.5 + tt)
        temp2 = nside * z * 0.75
        jp = np.int64(temp1 - temp2)
        jm = np.int64(temp1 + temp2)
        ir = nside + 1 + jp - jm                  #ring number counted from z = 2/3, in [1, 2 nside + 1]
        kshift = 1 - (ir & 1)
        ip = (jp + jm - nside + kshift + 1) // 2
        ip = ip % nl4
        return 2 * nside * (nside - 1) + (ir - 1) * nl4 + ip

    tp = tt - np.int64(tt)
    if za < 0.99:
        tmp = nside * np.sqrt(3. * (1. - za))
    else:
        sth = np.sqrt(x * x + y * y)
        tmp = nside * sth / np.sqrt((1. + za) / 3.)
    jp = np.int64(tp * tmp)
    jm = np.int64((1. - tp) * tmp)
    ir = jp + jm + 1
    ip = np.int64(tt * ir)
    ip = ip % (4 * ir)
    if z > 0:
        return 2 * ir * (ir - 1) + ip
    return 12 * nside * nside - 2 * ir * (ir + 1) + ip


@nb.njit(cache = True)
def pix2vec_ring(nside, pix):
    r"""Unit vector of the centre of a HEALPix ring-scheme pixel (as ``healpy.pix2vec``)."""

    npix  = 12 * nside * nside
    ncap  = 2 * nside * (nside - 1)
    fact2 = 4. / npix
    fact1 = 2 * nside * fact2

    if pix < ncap:
        iring = (1 + np.int64(np.sqrt(1. + 2. * pix))) >> 1
        if 2 * iring * (iring - 1) > pix: iring -= 1          #guard against rounding in the square root
        iphi  = pix + 1 - 2 * iring * (iring - 1)
        tmp   = iring * iring * fact2
        z     = 1. - tmp
        sth   = np.sqrt(tmp * (2. - tmp))
        phi   = (iphi - 0.5) * np.pi / (2. * iring)
    elif pix < npix - ncap:
        ip    = pix - ncap
        nl4   = 4 * nside
        iring = ip // nl4 + nside
        iphi  = ip % nl4 + 1
        fodd  = 1. if ((iring + nside) & 1) else 0.5
        z     = (2 * nside - iring) * fact1
        sth   = np.sqrt((1. - z) * (1. + z))
        phi   = (iphi - fodd) * np.pi / (2. * nside)
    else:
        ip    = npix - pix
        iring = (1 + np.int64(np.sqrt(2. * ip - 1.))) >> 1
        if 2 * iring * (iring + 1) < ip: iring += 1
        if 2 * iring * (iring - 1) >= ip: iring -= 1
        iphi  = 4 * iring + 1 - (ip - 2 * iring * (iring - 1))
        tmp   = iring * iring * fact2
        z     = tmp - 1.
        sth   = np.sqrt(tmp * (2. - tmp))
        phi   = (iphi - 0.5) * np.pi / (2. * iring)

    return sth * np.cos(phi), sth * np.sin(phi), z


@nb.njit(cache = True)
def nearest_pixel(nside, vx, vy, vz):
    r"""
    HEALPix pixel whose centre is nearest to the unit vector ``(vx, vy, vz)``.

    HEALPix pixels are not round, so the pixel containing a point can have
    its centre up to ~1 pixel away while a neighbour's centre is closer. The
    pixels containing 8 points half a pixel around ``v`` cover the
    neighbours; the nearest centre is then at most ~0.75 pixel away.
    """

    j = vec2pix_ring(nside, vx, vy, vz)
    px, py, pz = pix2vec_ring(nside, j)
    best = px * vx + py * vy + pz * vz

    r = np.sqrt(vx * vx + vy * vy)
    c, s = vx / r, vy / r
    tx, ty, tz, fx, fy = vz * c, vz * s, -r, -s, c
    h = 0.5 * np.sqrt(np.pi / 3.) / nside

    for a in range(-1, 2):
        for b in range(-1, 2):
            if a == 0 and b == 0: continue
            qx, qy, qz = vx + h * (a * tx + b * fx), vy + h * (a * ty + b * fy), vz + h * a * tz
            n = np.sqrt(qx * qx + qy * qy + qz * qz)
            k = vec2pix_ring(nside, qx / n, qy / n, qz / n)
            if k == j: continue
            ax, ay, az = pix2vec_ring(nside, k)
            cc = ax * vx + ay * vy + az * vz
            if cc > best:
                best, j, px, py, pz = cc, k, ax, ay, az

    return j, px, py, pz


@nb.njit(parallel = True, cache = True)
def _vec2pix_many(nside, v):
    out = np.empty(v.shape[0], dtype = np.int64)
    for i in nb.prange(v.shape[0]): out[i] = vec2pix_ring(nside, v[i, 0], v[i, 1], v[i, 2])
    return out


@nb.njit(parallel = True, cache = True)
def _pix2vec_many(nside, pix):
    out = np.empty((pix.size, 3))
    for i in nb.prange(pix.size): out[i, 0], out[i, 1], out[i, 2] = pix2vec_ring(nside, pix[i])
    return out


@nb.njit(cache = True)
def _frame(x, y, z):
    r = np.sqrt(x * x + y * y)
    c, s = x / r, y / r
    return z * c, z * s, -r, -s, c, 0.


@nb.njit(cache = True)
def _eval_taylor(M, j, px, py, pz, vx, vy, vz, order):
    r"""
    Nearest-pixel Taylor expansion of the deflection and shear matrix.

    The ray position :math:`v` is mapped to normal (log-map) coordinates
    :math:`(x, y)` about the pixel centre :math:`p`, and

    .. math::

        \alpha_a = \sum_n \frac{1}{n!}\nabla^{n+1}_{a b_1\ldots b_n}\psi\,
        \Delta^{b_1}\cdots\Delta^{b_n}, \qquad
        U_{ab} = \sum_n \frac{1}{n!}\nabla^{n+2}_{ab b_1\ldots b_n}\psi\,
        \Delta^{b_1}\cdots\Delta^{b_n},

    truncated at ``order + 1`` (deflection) and ``order`` (shear) powers of
    :math:`\Delta`. Values are in the local basis at ``p``.
    """

    tx, ty, tz, fx, fy, fz = _frame(px, py, pz)

    cosd = px * vx + py * vy + pz * vz
    if cosd > 1.: cosd = 1.
    wx, wy, wz = vx - cosd * px, vy - cosd * py, vz - cosd * pz
    nrm = np.sqrt(wx * wx + wy * wy + wz * wz)
    if nrm > 0.:
        f = np.arccos(cosd) / nrm
        x = f * (wx * tx + wy * ty + wz * tz)
        y = f * (wx * fx + wy * fy + wz * fz)
    else:
        x, y = 0., 0.

    #rank 1 and 2
    a_t, a_p = M[0, j], M[1, j]
    U_tt, U_tp, U_pp = M[2, j], M[3, j], M[4, j]
    a_t += x * U_tt + y * U_tp
    a_p += x * U_tp + y * U_pp

    if order >= 1:
        T0, T1, T2, T3 = M[5, j], M[6, j], M[7, j], M[8, j]
        a_t  += 0.5 * (x * x * T0 + 2. * x * y * T1 + y * y * T2)
        a_p  += 0.5 * (x * x * T1 + 2. * x * y * T2 + y * y * T3)
        U_tt += x * T0 + y * T1
        U_tp += x * T1 + y * T2
        U_pp += x * T2 + y * T3

    if order >= 2:
        Q0, Q1, Q2, Q3, Q4 = M[9, j], M[10, j], M[11, j], M[12, j], M[13, j]
        x2, xy, y2 = x * x, x * y, y * y
        a_t  += (x2 * x * Q0 + 3. * x2 * y * Q1 + 3. * x * y2 * Q2 + y2 * y * Q3) / 6.
        a_p  += (x2 * x * Q1 + 3. * x2 * y * Q2 + 3. * x * y2 * Q3 + y2 * y * Q4) / 6.
        U_tt += 0.5 * (x2 * Q0 + 2. * xy * Q1 + y2 * Q2)
        U_tp += 0.5 * (x2 * Q1 + 2. * xy * Q2 + y2 * Q3)
        U_pp += 0.5 * (x2 * Q2 + 2. * xy * Q3 + y2 * Q4)

    if order >= 3:
        R0, R1, R2, R3, R4, R5 = M[14, j], M[15, j], M[16, j], M[17, j], M[18, j], M[19, j]
        x2, y2 = x * x, y * y
        c0, c1, c2, c3, c4 = x2 * x2, 4. * x2 * x * y, 6. * x2 * y2, 4. * x * y2 * y, y2 * y2
        a_t  += (c0 * R0 + c1 * R1 + c2 * R2 + c3 * R3 + c4 * R4) / 24.
        a_p  += (c0 * R1 + c1 * R2 + c2 * R3 + c3 * R4 + c4 * R5) / 24.
        d0, d1, d2, d3 = x2 * x, 3. * x2 * y, 3. * x * y2, y2 * y
        U_tt += (d0 * R0 + d1 * R1 + d2 * R2 + d3 * R3) / 6.
        U_tp += (d0 * R1 + d1 * R2 + d2 * R3 + d3 * R4) / 6.
        U_pp += (d0 * R2 + d1 * R3 + d2 * R4 + d3 * R5) / 6.

    return a_t, a_p, U_tt, U_tp, U_pp, tx, ty, tz, fx, fy, fz


@nb.njit(cache = True)
def _project(a_t, a_p, U_tt, U_tp, U_pp, tx, ty, tz, fx, fy, fz, rtx, rty, rtz, rfx, rfy, rfz):
    r"""Project a vector and a symmetric tensor from the basis at a pixel to the basis at the ray."""

    Ptt = rtx * tx + rty * ty + rtz * tz
    Ptp = rtx * fx + rty * fy + rtz * fz
    Ppt = rfx * tx + rfy * ty + rfz * tz
    Ppp = rfx * fx + rfy * fy + rfz * fz

    b_t = Ptt * a_t + Ptp * a_p
    b_p = Ppt * a_t + Ppp * a_p

    Xtt, Xtp = Ptt * U_tt + Ptp * U_tp, Ptt * U_tp + Ptp * U_pp
    Xpt, Xpp = Ppt * U_tt + Ppp * U_tp, Ppt * U_tp + Ppp * U_pp

    return b_t, b_p, Xtt * Ptt + Xtp * Ptp, Xtt * Ppt + Xtp * Ppp, Xpt * Ptt + Xpp * Ptp, Xpt * Ppt + Xpp * Ppp


@nb.njit(parallel = True, cache = True)
def combine(inv, vals, out, row):
    r"""``out[row + k] = sum_c inv[k, c] * vals[c]``, written directly into the (float32) lens maps."""
    n = len(vals)
    for i in nb.prange(out.shape[1]):
        for k in range(inv.shape[0]):
            acc = 0.
            for c in range(n): acc += inv[k, c] * vals[c][i]
            out[row + k, i] = acc


@nb.njit(parallel = True, cache = True)
def spin_alm(psi_lm, lmax, s, c0, c1, c2):
    r"""
    :math:`\sqrt{(\ell+s)!/(\ell-s)!}\,(c_0 + c_1\nabla^2 + c_2\nabla^4)\,\psi_{\ell m}`
    with :math:`\nabla^2 = -\ell(\ell+1)`, for alms in healpy ordering.
    """
    out = np.empty_like(psi_lm)
    for m in nb.prange(lmax + 1):
        i0 = m * (2 * lmax + 1 - m) // 2
        for l in range(m, lmax + 1):
            f = 1.
            for k in range(-s + 1, s + 1): f *= l + k
            lap = -l * (l + 1.)
            out[i0 + l] = np.sqrt(max(f, 0.)) * (c0 + c1 * lap + c2 * lap * lap) * psi_lm[i0 + l]
    return out


@nb.njit(parallel = True, cache = True)
def init_state(S, pvec):
    r"""Rays at the given unit vectors, undeflected and undistorted."""
    for i in nb.prange(S.shape[0]):
        S[i, 0], S[i, 1], S[i, 2] = pvec[i, 0], pvec[i, 1], pvec[i, 2]
        for c in range(3, _NSTATE): S[i, c] = 0.
        S[i, 5], S[i, 8], S[i, 9], S[i, 12] = 1., 1., 1., 1.


@nb.njit(parallel = True, cache = True)
def record(S, kappa, gamma1, gamma2, omega, rotation, theta, phi, want):
    r"""
    Convergence, shear, rotation and deflected positions at a source plane.

    The distortion matrix is first expressed in the parallel-transported
    observer frame. ``want`` flags (kappa, gamma1, gamma2, omega, rotation,
    beta) select which outputs are written.
    """
    for i in nb.prange(S.shape[0]):
        c, s = np.cos(S[i, 13]), -np.sin(S[i, 13])
        A0 = c * S[i, 9]  - s * S[i, 11]
        A1 = c * S[i, 10] - s * S[i, 12]
        A2 = s * S[i, 9]  + c * S[i, 11]
        A3 = s * S[i, 10] + c * S[i, 12]
        if want[0]: kappa[i]    = 1. - 0.5 * (A0 + A3)
        if want[1]: gamma1[i]   = 0.5 * (A3 - A0)
        if want[2]: gamma2[i]   = -0.5 * (A1 + A2)
        if want[3]: omega[i]    = 0.5 * (A1 - A2)
        if want[4]: rotation[i] = S[i, 13]
        if want[5]:
            z = S[i, 2]
            if z > 1.: z = 1.
            if z < -1.: z = -1.
            theta[i] = np.arccos(z)
            p = np.arctan2(S[i, 1], S[i, 0])
            phi[i] = p + 2. * np.pi if p < 0. else p


@nb.njit(parallel = True, cache = True)
def step(S, M, nside_maps, pix, w, pvec, f, g, mode, order):
    r"""
    Propagate all rays from the current plane to the next one.

    Parameters
    ----------
    S : (n_rays, 14) float64
        Ray state, updated in place.
    M : (n_comp, n_pix) float32 or float64, or an empty array
        Derivative maps of the current lens plane. An empty array means no
        deflection on this plane.
    nside_maps : int
        HEALPix resolution of ``M``. For ``mode`` 0 and 2 the map pixel with
        the nearest centre is found here (see :func:`nearest_pixel`).
    pix : (4, n_rays) int64
        Bilinear neighbours of each ray (``mode`` 1 only).
    w : (4, n_rays) float64
        Bilinear weights (``mode`` 1 only).
    pvec : (4, n_rays, 3) float64
        Unit vectors of the pixel centres in ``pix`` (``mode`` 1 only).
    f, g : float
        Recurrence coefficients.
    mode : int
        0 nearest pixel, 1 bilinear, 2 Taylor.
    order : int
        Taylor order (``mode`` 2).
    """

    lens = M.shape[0] > 0

    for i in nb.prange(S.shape[0]):

        vx, vy, vz = S[i, 0], S[i, 1], S[i, 2]
        rtx, rty, rtz, rfx, rfy, rfz = _frame(vx, vy, vz)

        a_t, a_p, U0, U1, U3 = 0., 0., 0., 0., 0.

        if lens:
            if mode == 1:
                for k in range(pix.shape[0]):
                    j = pix[k, i]
                    tx, ty, tz, fx, fy, fz = _frame(pvec[k, i, 0], pvec[k, i, 1], pvec[k, i, 2])
                    b_t, b_p, u0, u1, u2, u3 = _project(M[0, j], M[1, j], M[2, j], M[3, j], M[4, j],
                                                        tx, ty, tz, fx, fy, fz, rtx, rty, rtz, rfx, rfy, rfz)
                    a_t += w[k, i] * b_t; a_p += w[k, i] * b_p
                    U0  += w[k, i] * u0;  U1  += w[k, i] * u1; U3 += w[k, i] * u3
            else:
                j, px, py, pz = nearest_pixel(nside_maps, vx, vy, vz)
                if mode == 2:
                    q_t, q_p, Q_tt, Q_tp, Q_pp, tx, ty, tz, fx, fy, fz = _eval_taylor(M, j, px, py, pz, vx, vy, vz, order)
                else:
                    q_t, q_p, Q_tt, Q_tp, Q_pp = M[0, j], M[1, j], M[2, j], M[3, j], M[4, j]
                    tx, ty, tz, fx, fy, fz = _frame(px, py, pz)
                a_t, a_p, U0, U1, u2, U3 = _project(q_t, q_p, Q_tt, Q_tp, Q_pp,
                                                    tx, ty, tz, fx, fy, fz, rtx, rty, rtz, rfx, rfy, rfz)

        #Recurrence (Hilbert et al. 2009) for the displacement and distortion matrix
        d_t = (f - 1.) * S[i, 3] - g * a_t
        d_p = (f - 1.) * S[i, 4] - g * a_p

        C0, C1, C2, C3 = S[i, 9], S[i, 10], S[i, 11], S[i, 12]
        N0 = (1. - f) * S[i, 5] + f * C0 - g * (U0 * C0 + U1 * C2)
        N1 = (1. - f) * S[i, 6] + f * C1 - g * (U0 * C1 + U1 * C3)
        N2 = (1. - f) * S[i, 7] + f * C2 - g * (U1 * C0 + U3 * C2)
        N3 = (1. - f) * S[i, 8] + f * C3 - g * (U1 * C1 + U3 * C3)

        #Great-circle move by d, and parallel transport of the local frame
        dx = d_t * rtx + d_p * rfx
        dy = d_t * rty + d_p * rfy
        dz = d_t * rtz + d_p * rfz
        sd = np.sqrt(dx * dx + dy * dy + dz * dz)

        if sd > 0.:
            ux, uy, uz = dx / sd, dy / sd, dz / sd
            cs, ss = np.cos(sd), np.sin(sd)
            nx_, ny_, nz_ = cs * vx + ss * ux, cs * vy + ss * uy, cs * vz + ss * uz
            nn = np.sqrt(nx_ * nx_ + ny_ * ny_ + nz_ * nz_)
            nx_, ny_, nz_ = nx_ / nn, ny_ / nn, nz_ / nn
            tnx, tny, tnz = -ss * vx + cs * ux, -ss * vy + cs * uy, -ss * vz + cs * uz
            #normal to the great circle
            mx, my, mz = vy * uz - vz * uy, vz * ux - vx * uz, vx * uy - vy * ux
            et_u = rtx * ux + rty * uy + rtz * uz
            et_m = rtx * mx + rty * my + rtz * mz
            ex, ey, ez = et_u * tnx + et_m * mx, et_u * tny + et_m * my, et_u * tnz + et_m * mz
            qtx, qty, qtz, qfx, qfy, qfz = _frame(nx_, ny_, nz_)
            rho = np.arctan2(ex * qfx + ey * qfy + ez * qfz, ex * qtx + ey * qty + ez * qtz)
        else:
            nx_, ny_, nz_, rho = vx, vy, vz, 0.

        c, s = np.cos(rho), np.sin(rho)

        S[i, 0], S[i, 1], S[i, 2] = nx_, ny_, nz_
        S[i, 3] = c * d_t - s * d_p
        S[i, 4] = s * d_t + c * d_p
        S[i, 5]  = c * C0 - s * C2
        S[i, 6]  = c * C1 - s * C3
        S[i, 7]  = s * C0 + c * C2
        S[i, 8]  = s * C1 + c * C3
        S[i, 9]  = c * N0 - s * N2
        S[i, 10] = c * N1 - s * N3
        S[i, 11] = s * N0 + c * N2
        S[i, 12] = s * N1 + c * N3
        S[i, 13] += rho


@nb.njit(cache = True)
def _taylor_component(M, j, off, r_lo, r_hi, nfree, nphi_free, x, y):
    r"""
    Taylor expansion of one component of the ``nfree``-th derivative of a scalar field.

    .. math::

        \sum_{r} \frac{1}{(r - n)!}\,\nabla^{r} f(\underbrace{\cdot, \ldots}_{n\ {\rm free}}, \Delta, \ldots, \Delta),

    with the rank-``r`` derivative stored at rows ``off[r] + k`` (``k`` the number of
    :math:`\phi` indices) and ``nphi_free`` of the free indices along :math:`\phi`.
    """
    val = 0.
    for r in range(r_lo, r_hi + 1):
        n = r - nfree
        fact = 1.
        for q in range(2, n + 1): fact *= q
        binom = 1.
        for k in range(n + 1):
            val += binom * x**(n - k) * y**k * M[off[r] + nphi_free + k, j] / fact
            binom = binom * (n - k) / (k + 1)
    return val


@nb.njit(parallel = True, cache = True)
def remap_taylor(theta, phi, rotation, M, nside, offT, nT, offE, offB, nP, pol, out):
    r"""
    Lensed CMB by nearest-pixel Taylor expansion of the unlensed fields.

    Temperature is expanded to order ``nT`` with its own derivatives. The
    polarization is the spin-2 part of the Hessians of the E and B
    potentials, :math:`Q + iU = \nabla^2\epsilon(m, m) + i\,\nabla^2\beta(m,
    m)`, each expanded to order ``nP`` and projected onto the basis at the
    deflected position, then rotated by the parallel-transport angle.
    """
    for i in nb.prange(theta.size):

        st, ct = np.sin(theta[i]), np.cos(theta[i])
        vx, vy, vz = st * np.cos(phi[i]), st * np.sin(phi[i]), ct
        rtx, rty, rtz, rfx, rfy, rfz = _frame(vx, vy, vz)

        j, px, py, pz = nearest_pixel(nside, vx, vy, vz)
        tx, ty, tz, fx, fy, fz = _frame(px, py, pz)

        cosd = px * vx + py * vy + pz * vz
        if cosd > 1.: cosd = 1.
        wx, wy, wz = vx - cosd * px, vy - cosd * py, vz - cosd * pz
        nrm = np.sqrt(wx * wx + wy * wy + wz * wz)
        if nrm > 0.:
            f = np.arccos(cosd) / nrm
            x = f * (wx * tx + wy * ty + wz * tz)
            y = f * (wx * fx + wy * fy + wz * fz)
        else:
            x, y = 0., 0.

        out[0, i] = _taylor_component(M, j, offT, 0, nT, 0, 0, x, y)

        if pol:
            Qv, Uv = 0., 0.
            for which in range(2):
                off = offE if which == 0 else offB
                H_tt = _taylor_component(M, j, off, 2, 2 + nP, 2, 0, x, y)
                H_tp = _taylor_component(M, j, off, 2, 2 + nP, 2, 1, x, y)
                H_pp = _taylor_component(M, j, off, 2, 2 + nP, 2, 2, x, y)
                _a, _b, h_tt, h_tp, _h_pt, h_pp = _project(0., 0., H_tt, H_tp, H_pp, tx, ty, tz, fx, fy, fz, rtx, rty, rtz, rfx, rfy, rfz)
                re, im = h_tt - h_pp, 2. * h_tp
                if which == 0:
                    Qv += re; Uv += im
                else:
                    Qv -= im; Uv += re
            c, s = np.cos(2. * rotation[i]), np.sin(2. * rotation[i])
            out[1, i] = c * Qv + s * Uv
            out[2, i] = -s * Qv + c * Uv


def _warmup():
    r"""
    Compile the kernels on tiny inputs at import, so the first real call does
    not pay the compilation. Compiled code is cached on disk, so this takes a
    few seconds only after an install or a change to this file.
    """
    npix = 12
    pvec = np.zeros((npix, 3)); pvec[:, 2] = 1.
    for k in range(npix): pvec[k] = pix2vec_ring(1, k)
    S    = np.zeros((npix, _NSTATE))
    init_state(S, pvec)
    d1   = np.zeros(npix)
    record(S, d1, d1, d1, d1, d1, d1, d1, np.ones(6, dtype = np.bool_))
    M    = np.zeros((20, npix), dtype = np.float32)
    z, o, zv = np.zeros((1, 1), dtype = np.int64), np.ones((1, 1)), np.zeros((1, 1, 3))
    step(S, M, 1, z, o, zv, 1., 0., 2, 3)
    step(S, np.zeros((0, 0), dtype = np.float32), 1, z, o, zv, 1., 0., 2, 3)
    for n in range(2, 7):
        combine(np.eye(n), tuple(np.zeros(npix) for _ in range(n)), M, 0)
    spin_alm(np.ones(6, dtype = np.complex128), 2, 1, 1., 0., 0.)
    off = np.zeros(6, dtype = np.int64)
    remap_taylor(np.ones(npix), np.ones(npix), d1, M, 1, off, 3, off, off, 3, True, np.zeros((3, npix)))


_warmup()
