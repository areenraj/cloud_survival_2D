#!/usr/bin/env python3
"""
hvc_diagnostics.py -- diagnostics of ONE HVC run (2D or 3D) from its .dat snapshots.

Computes, for every snapshot, the paper's Fig. 10 quantities (Schulreich et al. 2026,
sec. 2.7.4-2.7.5) and the quantities behind items A-H of HVC_2D_vs_3D_theory.md,
then writes one graph per quantity, a CSV of everything and a summary of key numbers.
Nothing is compared with another run: run it once per case and compare the outputs yourself.

Examples
  python hvc_diagnostics.py 'output/hvc3d_adiabatic*.dat' -o diag_3d_adiabatic --label 'AGILE 3D adiabatic' -j 4
  python hvc_diagnostics.py 'output/hvc2d_*.dat' -o diag_2d --ref output/hvc2d_0000.dat

Give the t = 0 snapshot (it is picked up automatically if it is among the inputs, or pass
--ref): it supplies the initial background rho_bg(z), p_bg(z), g(z) = (dp_bg/dz)/rho_bg
and the tracer scale. Without it the background comes from each snapshot's far field and
the drag coefficient, Mach number and Bernoulli model are less reliable.

Regions (paper sec. 2.7.4), C = cloud mass fraction:
  cloud-related C >= 1e-6;  bulk B: also rho > rho_cl0/3 (and >= --bulk-contrast x rho_bg(z));
  diffuse D = C minus B;  mixing M: D with C >= 1e-2 and 0.01 rho_cl0 <= rho < rho_cl0/3.
Masses are in units of the initial cloud mass M_cl0 (per unit length in 2D).

Outputs in <outdir>/ (graph -> paper panel or theory item):
  A1_com_height        bulk COM height + ballistic and constant-C_d point-mass models  (Fig. 10a, item A)
  A2_com_velocity      bulk COM vertical velocity + the same models                    (Fig. 10b, item A)
  A3_mach              COM Mach number |v|/c_s,bg(z_COM)                               (Fig. 10f)
  A4_drag_coefficient  C_d from the paper's eqs. 56-57                                (Fig. 10g, item A)
  B1_radius            R_cl = sqrt(A_cl/pi) (2D: half width), moment radii, Bernoulli models (Fig. 10c, item B)
  B2_aspect_ratio      vertical / horizontal moment radius of the bulk (deformation)   (item B)
  B3_expansion_rate    dR_cl/dt measured and from the Bernoulli model                  (item B)
  C1_wake_extent       under-dense wake area, width, distance to side wall (slice)     (item C)
  C2_wake_lowest       lowest point of the under-dense wake                            (item C, stall)
  C3_disturbance_falloff  exponent of |u|(r) beside the cloud (sphere -3, cylinder -2) (item C)
  D1_circulation       circulation per half of the slice, net and by sense             (item D)
  D2_kinetic_energy    box, halo and cloud-related kinetic energy / initial cloud KE   (item D)
  D3_vorticity_3d_fraction  in-plane share of vorticity in cloud gas (3D only)        (item D)
  E1_masses            bulk, diffuse, mixing mass                                      (Fig. 10d, item E)
  E2_dispersions       velocity dispersion of the three regions                        (Fig. 10e, item E)
  E3_wake_depth        deepest density deficit below the initial background            (item E)
  F1_bulk_density      mean, 95th percentile and maximum bulk density                  (item F)
  F2_rt_time           RT growth time sqrt(R_cl/|dv/dt|) while decelerating            (item F, eq. 35)
  G1_axis_depth        lowest cloud material on the axis (slice) and anywhere (volume) (item G)
  G2_axis_velocity     vertical velocity on the axis and on the flanks                  (item G)
  H1_midplane_pressure mid-plane pressure / initial, slice (and plane in 3D)           (item H)
  H2_disc_displacement shift of the disc's density-weighted height                     (item H)
  S1_stall             heights of the bulk COM and of all cloud material               (stall)
  S2_cloud_velocity    vertical velocity of the bulk COM and of all cloud material     (stall)
  X1_box_budget        box mass and cloud-tracer mass                                  (box losses)
  X2_symmetry          left-right density asymmetry of the slice                        (symmetry)
  timeseries.csv, summary.txt, cache/ (per-snapshot results; a rerun only adds new snapshots)

Slice quantities use the x-z plane (3D: y = y0, through the initial cloud centre).
"""
import argparse
import glob
import hashlib
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hvc_dat as H  # noqa: E402

VERSION = 1
NAN = float('nan')


def units_of(a):
    return H.Units(a.unit_length, a.unit_velocity, a.unit_numberdensity, a.he)


# =========================================================================== per snapshot
def volume_stats(df, a, U, cl, bg, scale, gamma):
    nd, nv = df.ndim, df.ndir
    A = defaultdict(float)
    zmin = {'C2': np.inf, 'C6': np.inf}
    zmax_B, zmin_B, pl_max = -np.inf, np.inf, -np.inf
    zedges = np.linspace(df.xmin[-1], df.xmax[-1],
                         int(round((df.xmax[-1] - df.xmin[-1]) / df.dxf[-1])) + 1)
    thist = np.zeros(len(zedges) - 1)
    bulk_rho = []
    nxf = int(round((df.xmax[0] - df.xmin[0]) / df.dxf[0]))
    if nd == 3:
        nyf = int(round((df.xmax[1] - df.xmin[1]) / df.dxf[1]))
        proj = np.zeros((nyf, nxf), bool)
    else:
        proj = np.zeros(nxf, bool)
    has_tr = df.itr is not None
    for sel in df.chunks(a.chunk):
        w = df.read(sel, df.std_vars)
        pr = H.primitives(w, nv, gamma, scale, has_tr)
        rho, v, p, C = pr['rho'], pr['v'], pr['p'], pr['C']
        shape = rho.shape
        cen = df.centres(sel)
        zc = cen[nd - 1]
        bshape = [-1] + [1] * nd
        dV = np.prod(df.dx[sel], axis=1).reshape(bshape)
        m = rho * dV
        inC = C >= 1e-6
        bulk = H.bulk_mask(rho, C, zc, cl, a.bulk_contrast, bg,
                           None if a.bulk_zmin is None else a.bulk_zmin / U.pc)
        diff = inC & ~bulk
        mix = diff & (C >= 1e-2) & (rho >= 0.01 * cl.rho0) & (rho < cl.rho0 / 3.0)
        for key, msk in (('B', bulk), ('D', diff), ('M', mix), ('C', inC)):
            if not msk.any():
                continue
            mm = m[msk]
            A[key + '_M'] += mm.sum()
            for d in range(nv):
                vd = v[d][msk]
                A[f'{key}_mv{d}'] += (mm * vd).sum()
                A[f'{key}_mvv{d}'] += (mm * vd * vd).sum()
        ke = 0.5 * rho * sum(vd * vd for vd in v) * dV
        A['box_M'] += m.sum()
        A['KE'] += ke.sum()
        A['KE_halo'] += ke[~inC].sum()
        A['KE_C'] += ke[inC].sum()
        if inC.any():
            zf = np.broadcast_to(zc, shape)
            mt = (m * C)[inC]
            ztr = zf[inC]
            A['T_M'] += mt.sum()
            A['T_mz'] += (mt * ztr).sum()
            A['T_mvz'] += (mt * v[nd - 1][inC]).sum()
            thist += np.histogram(ztr, zedges, weights=mt)[0]
            zmin['C6'] = min(zmin['C6'], ztr.min())
            c2 = C >= 1e-2
            if c2.any():
                zmin['C2'] = min(zmin['C2'], zf[c2].min())
        if bulk.any():
            mb = m[bulk]
            for d in range(nd):
                xd = np.broadcast_to(cen[d], shape)[bulk]
                A[f'B_mx{d}'] += (mb * xd).sum()
                A[f'B_mxx{d}'] += (mb * xd * xd).sum()
            A['B_V'] += np.broadcast_to(dV, shape)[bulk].sum()
            bulk_rho.append(rho[bulk])
            zb = np.broadcast_to(zc, shape)[bulk]
            zmin_B, zmax_B = min(zmin_B, zb.min()), max(zmax_B, zb.max())
            lev = np.broadcast_to(df.lev[sel].reshape(bshape), shape)[bulk]
            dxc = np.broadcast_to(df.dx[sel, 0].reshape(bshape), shape)[bulk]
            xb = np.broadcast_to(cen[0], shape)[bulk]
            ix0 = np.rint((xb - 0.5 * dxc - df.xmin[0]) / df.dxf[0]).astype(int)
            if nd == 3:
                yb = np.broadcast_to(cen[1], shape)[bulk]
                iy0 = np.rint((yb - 0.5 * dxc * df.dx1[1] / df.dx1[0] - df.xmin[1]) / df.dxf[1]).astype(int)
            for f in np.unique(2 ** (df.lmax - lev)):
                s = (2 ** (df.lmax - lev)) == f
                for i in range(f):
                    if nd == 3:
                        for j in range(f):
                            proj[iy0[s] + j, ix0[s] + i] = True
                    else:
                        proj[ix0[s] + i] = True
        dz = df.dx[sel, nd - 1].reshape(bshape)
        near = np.abs(zc) <= 0.5 * dz * 1.0001
        if near.any():
            nearf = np.broadcast_to(near, shape)
            ratio = (p / bg.p_at(zc))[nearf]
            dA = np.broadcast_to(dV / dz, shape)[nearf]
            A['pl_w'] += dA.sum()
            A['pl_s'] += (ratio * dA).sum()
            pl_max = max(pl_max, ratio.max())

    o = {}
    M0 = cl.M0
    for key in ('B', 'D', 'M', 'C'):
        M = A[key + '_M']
        o[f'M_{key}'] = M / M0
        if M > 0:
            mu = np.array([A[f'{key}_mv{d}'] / M for d in range(nv)])
            var = sum(A[f'{key}_mvv{d}'] / M for d in range(nv)) - (mu ** 2).sum()
            o[f'sig_{key}'] = np.sqrt(max(var, 0.0)) * U.kms
            o[f'vz_{key}'] = mu[nd - 1] * U.kms
        else:
            o[f'sig_{key}'] = o[f'vz_{key}'] = NAN
    MB = A['B_M']
    names = ['x', 'y', 'z'] if nd == 3 else ['x', 'z']
    if MB > 0:
        var = []
        for d in range(nd):
            c = A[f'B_mx{d}'] / MB
            o[f'{names[d]}_B'] = c * U.pc
            var.append(max(A[f'B_mxx{d}'] / MB - c * c, 0.0))
        G = 5.0 if nd == 3 else 4.0                      # uniform sphere / uniform disc
        varh = np.mean(var[:-1])
        o['Rmom_h'] = np.sqrt(G * varh) * U.pc
        o['Rmom_z'] = np.sqrt(G * var[-1]) * U.pc
        o['aspect'] = np.sqrt(var[-1] / varh) if varh > 0 else NAN
        o['V_B_code'] = A['B_V']
        o['rho_B_mean'] = MB / A['B_V'] * U.rho_mp
        br = np.concatenate(bulk_rho)
        o['rho_B_95'] = np.percentile(br, 95) * U.rho_mp
        o['rho_B_max'] = br.max() * U.rho_mp
        o['zmin_B'], o['zmax_B'] = zmin_B * U.pc, zmax_B * U.pc
        if nd == 3:
            Acl = proj.sum() * df.dxf[0] * df.dxf[1]
            o['A_cl_code'] = Acl
            o['R_cl'] = np.sqrt(Acl / np.pi) * U.pc
        else:
            W = proj.sum() * df.dxf[0]
            o['A_cl_code'] = W
            o['R_cl'] = 0.5 * W * U.pc
    else:
        for k in names:
            o[f'{k}_B'] = NAN
        for k in ('Rmom_h', 'Rmom_z', 'aspect', 'V_B_code', 'rho_B_mean', 'rho_B_95', 'rho_B_max',
                  'zmin_B', 'zmax_B', 'A_cl_code', 'R_cl'):
            o[k] = NAN
    o['M_B_code'] = MB
    TM = A['T_M']
    o['M_trc'] = TM / M0
    if TM > 0:
        o['z_trc'] = A['T_mz'] / TM * U.pc
        o['vz_trc'] = A['T_mvz'] / TM * U.kms
        cum = np.cumsum(thist) / thist.sum()
        zc_ = 0.5 * (zedges[1:] + zedges[:-1])
        for q in (5, 50, 95):
            o[f'z_trc{q:02d}'] = np.interp(q / 100.0, cum, zc_) * U.pc
    else:
        o['z_trc'] = o['vz_trc'] = o['z_trc05'] = o['z_trc50'] = o['z_trc95'] = NAN
    o['zmin_C2'] = zmin['C2'] * U.pc if np.isfinite(zmin['C2']) else NAN
    o['zmin_C6'] = zmin['C6'] * U.pc if np.isfinite(zmin['C6']) else NAN
    o['box_M_code'] = A['box_M']
    o['KE_box'] = A['KE'] / cl.KE0
    o['KE_halo'] = A['KE_halo'] / cl.KE0
    o['KE_cloudrel'] = A['KE_C'] / cl.KE0
    o['p_plane_mean'] = A['pl_s'] / A['pl_w'] if A['pl_w'] > 0 else NAN
    o['p_plane_max'] = pl_max if np.isfinite(pl_max) else NAN
    return o


def slice_stats(sl, a, U, cl, bg, r, nd):
    o = {}
    x, z, dxf, dzf = sl['x'], sl['z'], sl['dxf'], sl['dzf']
    rho, vx, vz, p, C = sl['rho'], sl['vx'], sl['vz'], sl['p'], sl['C']
    rbg = bg.rho_at(z)[:, None]
    pbg = bg.p_at(z)[:, None]
    pc = U.pc
    xedge = x[-1] + 0.5 * dxf

    # ---- under-dense wake (item C, E), on k x k block averages
    k = max(1, a.wake_block)
    nzk, nxk = len(z) // k, len(x) // k
    D = np.log10(rho / rbg)[:nzk * k, :nxk * k].reshape(nzk, k, nxk, k).mean(axis=(1, 3))
    zs = z[:nzk * k].reshape(nzk, k).mean(1)
    xs = x[:nxk * k].reshape(nxk, k).mean(1)
    zsel = (zs >= a.wake_zmin / pc) & (zs <= z[-1] - 100.0 / pc)
    und = (D <= -a.wake_dex) & zsel[:, None]
    o['wake_depth'] = float(-D[zsel].min())
    if und.any():
        o['wake_area'] = und.sum() * (k * dxf) * (k * dzf) * pc ** 2 / 1e6
        rows = np.where(und.any(1))[0]
        o['wake_zlow'] = zs[rows.min()] * pc
        wid = [xs[und[i]].max() - xs[und[i]].min() + k * dxf for i in rows]
        o['wake_width'] = max(wid) * pc
        o['wake_wall_dist'] = (xedge - np.abs(xs[und.any(0)]).max() - 0.5 * k * dxf) * pc
    else:
        o['wake_area'], o['wake_zlow'], o['wake_width'], o['wake_wall_dist'] = 0.0, NAN, 0.0, NAN

    # ---- circulation (item D): omega_y = dvz/dx - dvx/dz, counter-clockwise positive in the x-z plane
    om = np.gradient(vz, dxf, axis=1) - np.gradient(vx, dzf, axis=0)
    dA = dxf * dzf * pc * U.kms
    for half, cols in (('L', x < 0), ('R', x > 0)):
        oh = om[:, cols]
        o[f'circ_{half}_net'] = oh.sum() * dA
        o[f'circ_{half}_pos'] = oh[oh > 0].sum() * dA
        o[f'circ_{half}_neg'] = oh[oh < 0].sum() * dA
    if nd == 3:
        b, ab = sl['below'], sl['above']
        dy = 0.5 * (b['dy'] + ab['dy'])
        om_x = (ab['vz'] - b['vz']) / dy - np.gradient(sl['vy'], dzf, axis=0)
        om_z = np.gradient(sl['vy'], dxf, axis=1) - (ab['vx'] - b['vx']) / dy
        msk = C >= 1e-6
        inpl = (om_x ** 2 + om_z ** 2)[msk].sum()
        tot = inpl + (om ** 2)[msk].sum()
        o['vort_inplane_frac'] = inpl / tot if tot > 0 else NAN

    # ---- axis (item G)
    axc = np.abs(x) < a.axis_halfwidth / pc
    hit = (C[:, axc] >= 1e-2).any(1)
    o['zaxis_C2'] = z[hit].min() * pc if hit.any() else NAN
    zt = r.get('z_trc', NAN) / pc
    o['vz_axis'] = o['vz_flank'] = NAN
    if np.isfinite(o['zaxis_C2']) and np.isfinite(zt) and zt > o['zaxis_C2'] / pc + 50.0 / pc:
        band = (z >= o['zaxis_C2'] / pc) & (z <= zt)
        fl = (np.abs(x) >= 100.0 / pc) & (np.abs(x) <= 400.0 / pc)
        for key, cols in (('vz_axis', axc), ('vz_flank', fl)):
            rr = rho[band][:, cols]
            o[key] = (rr * vz[band][:, cols]).sum() / rr.sum() * U.kms

    # ---- mid-plane and disc (item H)
    mid = np.abs(z) < dzf
    ratio = (p / pbg)[mid]
    o['p_mid_mean'] = float(ratio.mean())
    o['p_mid_max'] = float(ratio.max())
    dr = np.abs(z) < 400.0 / pc
    zd = (rho[dr] * z[dr, None]).sum(0) / rho[dr].sum(0)
    zd_ref = (rbg[dr, 0] * z[dr]).sum() / rbg[dr, 0].sum()
    o['disc_dz_mean'] = (zd.mean() - zd_ref) * pc
    o['disc_dz_min'] = (zd.min() - zd_ref) * pc
    o['disc_dz_max'] = (zd.max() - zd_ref) * pc

    # ---- symmetry
    if abs(x[0] + x[-1]) < 1e-6 * dxf:
        rm = rho[:, ::-1]
        rel = 2.0 * np.abs(rho - rm) / (rho + rm)
        o['asym_median'] = float(np.median(rel))
        o['asym_p999'] = float(np.percentile(rel, 99.9))
    else:
        o['asym_median'] = o['asym_p999'] = NAN

    # ---- fall-off of the flow disturbance beside the cloud (item C)
    o['falloff_exp'] = o['u2R_over_v'] = NAN
    zB, R = r.get('z_B', NAN) / pc, r.get('R_cl', NAN) / pc
    if np.isfinite(zB) and np.isfinite(R) and R > 0 and abs(x[0] + x[-1]) < 1e-6 * dxf:
        rows = np.abs(z - zB) <= max(0.5 * R, dzf)
        spd = vx ** 2 + vz ** 2 + (sl['vy'] ** 2 if nd == 3 else 0.0)
        s = np.sqrt(spd[rows].mean(0))
        right = x > 0
        rr = x[right]
        ss = 0.5 * (s[right] + s[~right][::-1])
        lo, hi = 1.5 * R, min(4.0 * R, xedge - 100.0 / pc)
        f = (rr >= lo) & (rr <= hi) & (ss > 0)
        if f.sum() >= 5 and hi / lo >= 1.5:
            o['falloff_exp'] = float(np.polyfit(np.log(rr[f]), np.log(ss[f]), 1)[0])
        vB = abs(r.get('vz_B', NAN)) / U.kms
        if 2 * R < xedge and vB > 0:
            o['u2R_over_v'] = float(np.interp(2 * R, rr, ss) / vB)
    return o


def snapshot(job):
    path, a, bgfile, scale = job
    U = units_of(a)
    df = H.DatFile(path)
    gamma = a.gamma or df.gamma
    cl = H.Cloud(U, df.ndim, a.cloud_n, a.cloud_r, a.cloud_z, a.cloud_v)
    sl = H.slice_image(df, a.y0 / U.pc, scale, gamma)
    bg = H.Background.load(bgfile)[0] if bgfile else H.Background.from_slice(sl)
    r = {'file': os.path.basename(path), 't': df.time * U.time_myr, 't_code': df.time, 'it': df.it,
         'nleafs': df.nleafs}
    r.update(volume_stats(df, a, U, cl, bg, scale, gamma))
    r.update(slice_stats(sl, a, U, cl, bg, r, df.ndim))
    return path, {k: (float(v) if isinstance(v, (float, np.floating, np.integer)) and k != 'file' else v)
                  for k, v in r.items()}


# =========================================================================== time series
def deriv(t, y, w):
    """dy/dt by a local linear fit over a window of width w (same units as t)."""
    out = np.full(len(t), NAN)
    ok = np.isfinite(y)
    for i in range(len(t)):
        if not ok[i]:
            continue
        s = ok & (np.abs(t - t[i]) <= 0.5 * w)
        if s.sum() < 3:
            idx = np.where(ok)[0]
            idx = idx[np.argsort(np.abs(t[idx] - t[i]))[:3]]
            if len(idx) < 3:
                continue
            s = np.zeros(len(t), bool)
            s[idx] = True
        out[i] = np.polyfit(t[s] - t[i], y[s], 1)[0]
    return out


def point_mass(cl, bg, Cd, tmax, nd, dt=0.01):
    """Paper eq. 1 for a rigid cloud of constant mass, volume and area (code units)."""
    A0 = np.pi * cl.R0 ** 2 if nd == 3 else 2.0 * cl.R0
    z, v, t = cl.z0, cl.v0, 0.0
    T, Z, V = [0.0], [z], [v]

    def acc(z, v):
        rb = bg.rho_at(z)
        return (1.0 - rb * cl.V0 / cl.M0) * bg.g_at(z) - 0.5 * Cd * A0 * rb * v * abs(v) / cl.M0
    while t < tmax and z > bg.z[0]:
        k1z, k1v = v, acc(z, v)
        k2z, k2v = v + 0.5 * dt * k1v, acc(z + 0.5 * dt * k1z, v + 0.5 * dt * k1v)
        k3z, k3v = v + 0.5 * dt * k2v, acc(z + 0.5 * dt * k2z, v + 0.5 * dt * k2v)
        k4z, k4v = v + dt * k3v, acc(z + dt * k3z, v + dt * k3v)
        z += dt / 6 * (k1z + 2 * k2z + 2 * k3z + k4z)
        v += dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        t += dt
        T.append(t), Z.append(z), V.append(v)
    return np.array(T), np.array(Z), np.array(V)


def bernoulli(tc, v, chi, R0, k, chi0, nonlinear):
    """Lateral expansion R'' = k v^2/(chi R) (paper eq. 14; k = 9/8 sphere, 2 cylinder).
    Linear form (eq. 17): chi = chi0, R = R0 on the right-hand side. Code units in, R out."""
    if len(tc) < 2:
        return np.full(len(tc), NAN)
    tf = np.linspace(tc[0], tc[-1], max(2000, 20 * len(tc)))
    vf = np.interp(tf, tc, v)
    if not nonlinear:
        acc = k * vf ** 2 / (chi0 * R0)
        I1 = np.concatenate([[0], np.cumsum(0.5 * (acc[1:] + acc[:-1]) * np.diff(tf))])
        I2 = np.concatenate([[0], np.cumsum(0.5 * ((tf * acc)[1:] + (tf * acc)[:-1]) * np.diff(tf))])
        Rf = R0 + (tf - tf[0]) * I1 - (I2 - tf[0] * I1)
        return np.interp(tc, tf, Rf)
    cf = np.interp(tf, tc, chi)
    R, Rd, Rf = R0, 0.0, [R0]
    for i in range(1, len(tf)):
        h = tf[i] - tf[i - 1]
        Rd += h * k * vf[i - 1] ** 2 / (cf[i - 1] * R)
        R += h * Rd
        Rf.append(R)
    return np.interp(tc, tf, np.array(Rf))


def first_cross(t, y, level, below=True):
    """First time y crosses `level` (downward if below, else upward), linearly interpolated."""
    ok = np.isfinite(y)
    t, y = t[ok], y[ok]
    for i in range(1, len(t)):
        a_, b_ = y[i - 1] - level, y[i] - level
        if (below and a_ > 0 >= b_) or (not below and a_ < 0 <= b_):
            return t[i - 1] + (t[i] - t[i - 1]) * a_ / (a_ - b_)
    return NAN


def at(t, y, t0):
    ok = np.isfinite(y)
    if ok.sum() < 2 or t0 < t[ok][0] or t0 > t[ok][-1]:
        return NAN
    return float(np.interp(t0, t[ok], y[ok]))


def argext(t, y, fn=np.nanmax):
    ok = np.isfinite(y)
    if not ok.any():
        return NAN, NAN
    i = np.where(ok)[0][np.argmax(y[ok]) if fn is np.nanmax else np.argmin(y[ok])]
    return float(y[i]), float(t[i])


# =========================================================================== plots
def plot(outdir, name, title, ylabel, curves, head, hlines=(), logy=False, note=None, ylim=None):
    fig, ax = plt.subplots(figsize=(7.0, 4.4), dpi=130)
    for c in curves:
        t, y, lab = c[:3]
        kw = c[3] if len(c) > 3 else {}
        if np.any(np.isfinite(y)):
            ax.plot(t, y, label=lab, **({'lw': 1.6} | kw))
    for yv, lab, kw in hlines:
        ax.axhline(yv, label=lab, **({'color': '0.4', 'ls': ':', 'lw': 1.2} | kw))
    if logy:
        ax.set_yscale('log')
    if ylim is not None and all(np.isfinite(ylim)):
        ax.set_ylim(*ylim)
    ax.set_xlabel('t (Myr)')
    ax.set_ylabel(ylabel)
    ax.set_title(f'{head}: {title}', fontsize=10)
    ax.grid(alpha=0.3)
    if note:
        ax.text(0.01, 0.01, note, transform=ax.transAxes, fontsize=7, color='0.35', va='bottom')
    if ax.get_legend_handles_labels()[1]:
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, name + '.png'))
    plt.close(fig)


def analyse(rows, a, outdir, meta):
    U = units_of(a)
    nd = meta['ndim']
    cl = H.Cloud(U, nd, a.cloud_n, a.cloud_r, a.cloud_z, a.cloud_v)
    bg = meta['bg']
    geom = f'{nd}D'
    head = f'{a.label} ({geom})' if a.label else geom
    keys = list(rows[0].keys())
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    S = {k: np.array([r.get(k, NAN) for r in rows], dtype=object if k == 'file' else float) for k in keys}
    t, tc = S['t'], S['t_code']
    pc, kms = U.pc, U.kms

    # ---- derived: drag, Mach, RT, Bernoulli (code units inside)
    has = S['M_B'] > a.bulk_exists
    zB = S['z_B'] / pc
    vB = np.where(has, S['vz_B'] / kms, NAN)
    MB = np.where(has, S['M_B_code'], NAN)
    w = a.smooth / U.time_myr
    vdot = deriv(tc, vB, w)
    Mdot = deriv(tc, MB, w)
    rb = np.where(has, bg.rho_at(np.nan_to_num(zB)), NAN)
    gz = bg.g_at(np.nan_to_num(zB))
    F_drag = MB * vdot + Mdot * vB - (MB - rb * S['V_B_code']) * gz
    F_ram = -np.sign(vB) * F_drag
    with np.errstate(invalid='ignore', divide='ignore'):
        Cd = np.where(has & (np.abs(vB) > 1.0 / kms), 2 * F_ram / (rb * vB ** 2 * S['A_cl_code']), NAN)
        S['Cd'] = Cd
        S['Mach'] = np.where(has, np.abs(vB) / bg.cs_at(np.nan_to_num(zB), meta['gamma']), NAN)
        S['vdot_B'] = vdot * kms / U.time_myr                                   # km/s per Myr
        decel = has & (vdot * vB < 0)
        S['tau_RT'] = np.where(decel, np.sqrt(S['R_cl'] / pc / np.abs(vdot)) * U.time_myr, NAN)
        S['dRcl_dt'] = deriv(tc, S['R_cl'] / pc, w) * kms                         # km/s
    kB = 9.0 / 8.0 if nd == 3 else 2.0
    chi0 = cl.rho0 / bg.rho_at(cl.z0)
    hb = np.where(has)[0]
    S['R_bern_lin'] = np.full(len(t), NAN)
    S['R_bern_nl'] = np.full(len(t), NAN)
    S['dR_bern_nl_dt'] = np.full(len(t), NAN)
    t10 = first_cross(t, S['M_B'], 0.1)
    if len(hb):                                   # coherent phase: first contiguous bulk stretch, up to 10 % mass
        gap = np.where(np.diff(hb) > 1)[0]
        hb = hb[:gap[0] + 1] if gap.size else hb
        if np.isfinite(t10):
            hb = hb[t[hb] <= t10]
    if len(hb) >= 2:
        seg = np.arange(hb[0], hb[-1] + 1)
        tt, vv = tc[seg], np.nan_to_num(vB[seg], nan=0.0)
        chi = (S['rho_B_mean'][seg] / U.rho_mp) / bg.rho_at(np.nan_to_num(zB[seg]))
        chi = np.where(np.isfinite(chi), chi, chi0)
        if tt[0] > 1e-9:                                                       # start from the initial state
            tt, vv, chi = np.r_[0.0, tt], np.r_[cl.v0, vv], np.r_[chi0, chi]
        Rl = bernoulli(tt, vv, chi, cl.R0, kB, chi0, False)
        Rn = bernoulli(tt, vv, chi, cl.R0, kB, chi0, True)
        n = len(seg)
        S['R_bern_lin'][seg] = Rl[-n:] * pc
        S['R_bern_nl'][seg] = Rn[-n:] * pc
        S['dR_bern_nl_dt'][seg] = deriv(tt, Rn, w)[-n:] * kms
    tm = max(tc[-1], 1.0)
    Tb, Zb, Vb = point_mass(cl, bg, 0.0, tm, nd)
    Tc, Zc, Vc = point_mass(cl, bg, a.cd_model, tm, nd)
    Tb, Tc = Tb * U.time_myr, Tc * U.time_myr

    # ---- CSV
    cols = [k for k in S if k != 'file'] + ['file']
    with open(os.path.join(outdir, 'timeseries.csv'), 'w') as f:
        f.write(','.join(cols) + '\n')
        for i in range(len(t)):
            f.write(','.join(str(S[k][i]) if k == 'file' else f'{S[k][i]:.6g}' for k in cols) + '\n')

    # ---- graphs
    R0pc = cl.R0 * pc
    mods = [(Tb, Zb * pc, 'ballistic point mass', {'color': '0.5', 'ls': '--', 'lw': 1}),
            (Tc, Zc * pc, f'point mass, $C_d$ = {a.cd_model:g}', {'color': 'C3', 'ls': ':', 'lw': 1.2})]
    plot(outdir, 'A1_com_height', 'bulk centre-of-mass height', '$z_\\mathrm{COM}$ (pc)',
         [(t, S['z_B'], 'bulk COM (sim)', {'color': 'k'})] + mods, head)
    plot(outdir, 'A2_com_velocity', 'bulk centre-of-mass vertical velocity', '$v_z$ (km/s)',
         [(t, S['vz_B'], 'bulk COM (sim)', {'color': 'k'}),
          (Tb, Vb * kms, 'ballistic point mass', {'color': '0.5', 'ls': '--', 'lw': 1}),
          (Tc, Vc * kms, f'point mass, $C_d$ = {a.cd_model:g}', {'color': 'C3', 'ls': ':', 'lw': 1.2})], head)
    plot(outdir, 'A3_mach', 'COM Mach number $|v_z|/c_{s,bg}(z_\\mathrm{COM})$', 'Ma',
         [(t, S['Mach'], '', {'color': 'k'})], head, hlines=[(1.0, 'Ma = 1', {})])
    cd_tmax = a.cd_tmax if a.cd_tmax is not None else t10
    if not np.isfinite(cd_tmax):
        cd_tmax = t[-1]
    cdv = Cd[np.isfinite(Cd) & (t >= a.cd_tmin) & (t <= cd_tmax)]
    med = np.median(cdv) if cdv.size else NAN
    plot(outdir, 'A4_drag_coefficient', 'drag coefficient (paper eqs. 56-57)', '$C_d$',
         [(t, Cd, '', {'color': 'k', 'marker': '.', 'ms': 3})], head,
         hlines=[(med, f'median, {a.cd_tmin:g}-{cd_tmax:.1f} Myr = {med:.2f}', {'color': 'C0'})],
         note=f'derivatives: local linear fit over {a.smooth:g} Myr; y range set by the median window',
         ylim=(min(-1.0, np.percentile(cdv, 5)) * 1.1, max(6.0, np.percentile(cdv, 95)) * 1.1) if cdv.size else None)
    plot(outdir, 'B1_radius', 'bulk radius / initial radius', '$R/R_{cl,0}$',
         [(t, S['R_cl'] / R0pc, '$R_{cl}$ (projected area' + (')' if nd == 3 else ': half width)'), {'color': 'k'}),
          (t, S['Rmom_h'] / R0pc, 'moment radius, horizontal', {'color': 'C0', 'lw': 1.1}),
          (t, S['Rmom_z'] / R0pc, 'moment radius, vertical', {'color': 'C2', 'lw': 1.1}),
          (t, S['R_bern_lin'] / R0pc, f'Bernoulli eq. 17 (k = {kB:g}, $\\chi_0$, $R_0$)',
           {'color': 'C3', 'ls': '--', 'lw': 1.2}),
          (t, S['R_bern_nl'] / R0pc, f'Bernoulli eq. 14 (k = {kB:g}, $\\chi(t)$, $R(t)$)',
           {'color': 'C1', 'ls': ':', 'lw': 1.4})], head,
         note='Bernoulli models driven by the measured COM velocity; k = 9/8 sphere (3D), 2 cylinder (2D)')
    plot(outdir, 'B2_aspect_ratio', 'bulk deformation: vertical / horizontal moment radius', '$R_z/R_h$',
         [(t, S['aspect'], '', {'color': 'k'})], head, hlines=[(1.0, 'sphere / circle', {})])
    plot(outdir, 'B3_expansion_rate', 'lateral expansion rate of the bulk', '$dR/dt$ (km/s)',
         [(t, S['dRcl_dt'], '$dR_{cl}/dt$ (sim)', {'color': 'k'}),
          (t, S['dR_bern_nl_dt'], 'Bernoulli eq. 14', {'color': 'C1', 'ls': ':'})], head)
    plot(outdir, 'C1_wake_extent', f'under-dense wake (slice, $\\leq -{a.wake_dex:g}$ dex, $z \\geq$ {a.wake_zmin:g} pc)',
         'kpc$^2$ / pc',
         [(t, S['wake_area'] * 1e3, 'area (10$^{-3}$ kpc$^2$)', {'color': 'k'}),
          (t, S['wake_width'], 'max width (pc)', {'color': 'C0'}),
          (t, S['wake_wall_dist'], 'distance to side wall (pc)', {'color': 'C3'})], head)
    plot(outdir, 'C2_wake_lowest', 'lowest point of the under-dense wake', 'z (pc)',
         [(t, S['wake_zlow'], '', {'color': 'k'})], head)
    plot(outdir, 'C3_disturbance_falloff', 'fall-off of $|u|$ beside the bulk, fit over 1.5-4 $R_{cl}$',
         'exponent n in $|u| \\propto r^{n}$',
         [(t, S['falloff_exp'], '', {'color': 'k', 'marker': '.', 'ms': 3})], head,
         hlines=[(-3.0, 'sphere, potential flow', {'color': 'C0'}), (-2.0, 'cylinder, potential flow', {'color': 'C3'})])
    plot(outdir, 'D1_circulation', 'circulation in each half of the slice (counter-clockwise > 0)',
         '$\\Gamma$ (pc km/s)',
         [(t, S['circ_L_net'], 'x<0 net', {'color': 'k'}),
          (t, S['circ_L_pos'], 'x<0 positive part', {'color': 'C3', 'lw': 1}),
          (t, S['circ_L_neg'], 'x<0 negative part', {'color': 'C0', 'lw': 1}),
          (t, S['circ_R_net'], 'x>0 net', {'color': 'k', 'ls': '--', 'lw': 1})], head)
    plot(outdir, 'D2_kinetic_energy', 'kinetic energy / initial cloud kinetic energy', '$E_k/E_{k,cl,0}$',
         [(t, S['KE_box'], 'whole box', {'color': 'k'}),
          (t, S['KE_halo'], 'halo gas (C < 1e-6)', {'color': 'C0'}),
          (t, S['KE_cloudrel'], 'cloud-related gas', {'color': 'C3'})], head)
    if nd == 3:
        plot(outdir, 'D3_vorticity_3d_fraction', 'in-plane share of vorticity in cloud-related gas (slice)',
             '$(\\omega_x^2+\\omega_z^2)/|\\omega|^2$', [(t, S['vort_inplane_frac'], '', {'color': 'k'})], head,
             note='0 for an axisymmetric vortex ring cut through its axis; grows as the ring breaks up')
    plot(outdir, 'E1_masses', 'masses of the cloud components', '$M/M_{cl,0}$',
         [(t, S['M_B'], 'bulk', {'color': 'k'}), (t, S['M_D'], 'diffuse', {'color': 'C2'}),
          (t, S['M_M'], 'mixing', {'color': 'C0'})], head)
    plot(outdir, 'E2_dispersions', 'mass-weighted velocity dispersion', '$\\sigma$ (km/s)',
         [(t, S['sig_B'], 'bulk', {'color': 'k'}), (t, S['sig_D'], 'diffuse', {'color': 'C2'}),
          (t, S['sig_M'], 'mixing', {'color': 'C0'})], head)
    plot(outdir, 'E3_wake_depth', f'deepest density deficit below the initial background (slice, z $\\geq$ {a.wake_zmin:g} pc)',
         'dex', [(t, S['wake_depth'], '', {'color': 'k'})], head)
    plot(outdir, 'F1_bulk_density', 'bulk density', '$\\rho$ ($m_p$ cm$^{-3}$)',
         [(t, S['rho_B_mean'], 'mean (M/V)', {'color': 'k'}), (t, S['rho_B_95'], '95th percentile', {'color': 'C1'}),
          (t, S['rho_B_max'], 'maximum', {'color': 'C3', 'lw': 1})], head,
         hlines=[(cl.rho0 * U.rho_mp, 'initial cloud', {})])
    plot(outdir, 'F2_rt_time', 'RT growth time $\\sqrt{R_{cl}/|\\dot v|}$ while decelerating (eq. 35)', 'Myr',
         [(t, S['tau_RT'], '$\\tau_{RT}$', {'color': 'k', 'marker': '.', 'ms': 3}),
          (t, np.abs(S['vdot_B']), '$|\\dot v|$ (km/s/Myr)', {'color': 'C0', 'lw': 1})], head, logy=True)
    plot(outdir, 'G1_axis_depth', f'lowest cloud material (C $\\geq$ 1e-2)', 'z (pc)',
         [(t, S['zaxis_C2'], f'on the axis, |x| < {a.axis_halfwidth:g} pc (slice)', {'color': 'k'}),
          (t, S['zmin_C2'], 'anywhere (volume)', {'color': 'C0', 'ls': '--'}),
          (t, S['zmin_C6'], 'anywhere, C $\\geq$ 1e-6 (volume)', {'color': 'C2', 'ls': ':'})], head)
    plot(outdir, 'G2_axis_velocity', 'vertical velocity between the axial tip and the cloud-material COM (slice)',
         '$v_z$ (km/s)',
         [(t, S['vz_axis'], f'axis, |x| < {a.axis_halfwidth:g} pc', {'color': 'k'}),
          (t, S['vz_flank'], 'flanks, 100 < |x| < 400 pc', {'color': 'C3'})], head, hlines=[(0.0, '', {})])
    hl = [(t, S['p_mid_max'], 'slice, maximum', {'color': 'k'}), (t, S['p_mid_mean'], 'slice, mean', {'color': 'C0'})]
    if nd == 3:
        hl += [(t, S['p_plane_max'], 'mid-plane, maximum', {'color': 'k', 'ls': '--', 'lw': 1}),
               (t, S['p_plane_mean'], 'mid-plane, mean', {'color': 'C0', 'ls': '--', 'lw': 1})]
    plot(outdir, 'H1_midplane_pressure', 'pressure at z = 0 / initial', '$p/p_{bg}$', hl, head,
         hlines=[(1.05, '+5 %', {})])
    plot(outdir, 'H2_disc_displacement', 'shift of the density-weighted disc height (|z| < 400 pc, slice)', '$\\Delta z$ (pc)',
         [(t, S['disc_dz_mean'], 'mean over x', {'color': 'k'}), (t, S['disc_dz_min'], 'lowest column', {'color': 'C0', 'lw': 1}),
          (t, S['disc_dz_max'], 'highest column', {'color': 'C3', 'lw': 1})], head)
    plot(outdir, 'S1_stall', 'height of the bulk COM and of all cloud material', 'z (pc)',
         [(t, S['z_B'], 'bulk COM', {'color': 'k'}), (t, S['z_trc'], 'cloud-material COM', {'color': 'C0'}),
          (t, S['z_trc05'], 'cloud material, 5 % / 95 % heights', {'color': 'C0', 'ls': ':', 'lw': 1}),
          (t, S['z_trc95'], '', {'color': 'C0', 'ls': ':', 'lw': 1})], head)
    plot(outdir, 'S2_cloud_velocity', 'vertical velocity of the bulk COM and of all cloud material', '$v_z$ (km/s)',
         [(t, S['vz_B'], 'bulk COM', {'color': 'k'}), (t, S['vz_trc'], 'cloud material', {'color': 'C0'})], head,
         hlines=[(0.0, '', {})])
    bm0 = S['box_M_code'][0]
    plot(outdir, 'X1_box_budget', 'box mass and cloud material', 'ratio',
         [(t, S['box_M_code'] / bm0, f'box mass / first snapshot (t = {t[0]:.1f} Myr)', {'color': 'k'}),
          (t, S['M_trc'], 'cloud material $\\int\\rho C\\,dV / M_{cl,0}$', {'color': 'C0'})], head)
    plot(outdir, 'X2_symmetry', 'left-right relative density difference (slice)', '$2|\\rho-\\rho_{mirror}|/(\\rho+\\rho_{mirror})$',
         [(t, S['asym_median'], 'median', {'color': 'k'}), (t, S['asym_p999'], '99.9th percentile', {'color': 'C3'})],
         head, logy=True)

    # ---- summary
    L = []

    def put(name, val, unit='', fmt='.3g'):
        L.append(f'{name:58s} ' + ('n/a' if val is None or not np.isfinite(val) else f'{val:{fmt}} {unit}'))
    L.append(f'HVC diagnostics: {head}')
    L.append(f'snapshots: {len(t)}, t = {t[0]:.2f} .. {t[-1]:.2f} Myr')
    L.append(f'background: {bg.source or "far field of the first snapshot"}; tracer scale {meta["scale"]:.4f}; '
             f'bulk contrast {a.bulk_contrast:g}; bulk zmin {a.bulk_zmin}')
    L.append(f'M_cl0 = {cl.M0 * U.mass_msun:.4g} M_sun' + (' per pc' if nd == 2 else '')
             + f'; chi0 = {chi0:.1f}; initial Mach = {abs(cl.v0) / bg.cs_at(cl.z0, meta["gamma"]):.3f}')
    L.append('')
    L.append('[A] trajectory and drag')
    vmax, tvmax = argext(t, -S['vz_B'])
    put('peak fall speed of bulk COM (km/s)', vmax)
    put('  ... at t (Myr)', tvmax)
    for tt in (10, 20, 25, 29):
        put(f'bulk COM height / velocity at {tt} Myr (pc)', at(t, S['z_B'], tt))
        put(f'                                     (km/s)', at(t, S['vz_B'], tt))
    put(f'median C_d, {a.cd_tmin:g} to {cd_tmax:.1f} Myr (bulk mass > 10 %)', med)
    if cdv.size:
        put('  16th / 84th percentile', np.percentile(cdv, 16))
        put('', np.percentile(cdv, 84))
    mmax, tmm = argext(t, S['Mach'])
    put('peak Mach number', mmax)
    put('  ... at t (Myr)', tmm)
    L.append('[B] expansion')
    for tt in (10, 15, 20):
        put(f'R_cl/R0 at {tt} Myr (sim)', at(t, S['R_cl'] / R0pc, tt))
        put(f'R/R0 at {tt} Myr, Bernoulli eq. 17 / eq. 14', at(t, S['R_bern_lin'] / R0pc, tt))
        put('', at(t, S['R_bern_nl'] / R0pc, tt))
        put(f'aspect ratio R_z/R_h at {tt} Myr', at(t, S['aspect'], tt))
    rmax, trm = argext(t, S['R_cl'] / R0pc)
    put('peak R_cl/R0', rmax)
    put('  ... at t (Myr)', trm)
    L.append('[C] wake reach')
    put('wake first within 60 pc of a side wall (Myr)', first_cross(t, S['wake_wall_dist'], 60.0))
    am, tam = argext(t, S['wake_area'])
    put('peak wake area in slice (kpc^2)', am)
    put('  ... at t (Myr)', tam)
    for tt in (15, 20):
        put(f'wake max width at {tt} Myr (pc)', at(t, S['wake_width'], tt))
    fe = S['falloff_exp'][np.isfinite(S['falloff_exp'])]
    put('median fall-off exponent while bulk exists', np.median(fe) if fe.size else NAN)
    L.append('[D] vortices')
    for h in ('L', 'R'):
        cn, tcn = argext(t, -np.abs(S[f'circ_{h}_net']), np.nanmin)
        put(f'largest |net circulation|, half {h} (pc km/s)', -cn)
        put('  ... at t (Myr)', tcn)
        put(f'net / positive / negative circulation at end, half {h}', S[f'circ_{h}_net'][-1])
        put('', S[f'circ_{h}_pos'][-1])
        put('', S[f'circ_{h}_neg'][-1])
    put('box kinetic energy / initial cloud KE at end', S['KE_box'][-1])
    if nd == 3:
        put('in-plane vorticity share: max', np.nanmax(S['vort_inplane_frac']))
        put('  ... at end', S['vort_inplane_frac'][-1])
    L.append('[E] mixing and survival')
    put('bulk mass falls to 50 % (Myr)', first_cross(t, S['M_B'], 0.5))
    put('bulk mass falls to 10 % (Myr)', first_cross(t, S['M_B'], 0.1))
    last = np.where(S['M_B'] > a.bulk_exists)[0]
    put(f'bulk last seen (M_B > {a.bulk_exists:g}) (Myr)', t[last[-1]] if last.size else NAN)
    put('  ... bulk COM height then (pc)', S['z_B'][last[-1]] if last.size else NAN)
    put('lowest bulk cell ever (pc)', np.nanmin(S['zmin_B']) if np.isfinite(S['zmin_B']).any() else NAN)
    for tt in (30, 47, 51, 73, 98):
        put(f'diffuse / mixing mass at {tt} Myr', at(t, S['M_D'], tt))
        put('', at(t, S['M_M'], tt))
    sm, tsm = argext(t, S['sig_D'])
    put('peak diffuse dispersion (km/s)', sm)
    put('  ... at t (Myr)', tsm)
    for tt in (60, 98):
        put(f'diffuse dispersion at {tt} Myr (km/s)', at(t, S['sig_D'], tt))
    dm, tdm = argext(t, S['wake_depth'])
    put('deepest wake (dex)', dm)
    put('  ... at t (Myr)', tdm)
    put('wake depth at end (dex)', S['wake_depth'][-1])
    L.append('[F] front break-up')
    rm, trm2 = argext(t, S['rho_B_95'])
    put('peak 95th-percentile bulk density (m_p cm^-3)', rm)
    put('  ... at t (Myr)', trm2)
    bs, tbs = argext(t, S['sig_B'])
    put('peak bulk dispersion (km/s)', bs)
    put('  ... at t (Myr)', tbs)
    L.append('[G] axis')
    za, tza = argext(t, S['zaxis_C2'], np.nanmin)
    put('lowest cloud material on the axis (pc)', za)
    put('  ... at t (Myr)', tza)
    put('axis cloud material passes 600 pc (Myr)', first_cross(t, S['zaxis_C2'], 600.0))
    put('axis cloud material passes 150 pc (Myr)', first_cross(t, S['zaxis_C2'], 150.0))
    put('lowest cloud material anywhere, C >= 1e-2 (pc)', np.nanmin(S['zmin_C2']) if np.isfinite(S['zmin_C2']).any() else NAN)
    L.append('[H] disc')
    put('mid-plane pressure (slice max) first > +5 % (Myr)', first_cross(t, S['p_mid_max'], 1.05, below=False))
    pm, tpm = argext(t, S['p_mid_max'])
    put('peak mid-plane pressure / initial (slice)', pm)
    put('  ... at t (Myr)', tpm)
    if nd == 3:
        pp, tpp = argext(t, S['p_plane_max'])
        put('peak mid-plane pressure / initial (whole plane)', pp)
        put('  ... at t (Myr)', tpp)
    dd, tdd = argext(t, S['disc_dz_mean'], np.nanmin)
    put('largest downward disc shift, mean over x (pc)', dd)
    put('  ... at t (Myr)', tdd)
    L.append('[stall]')
    i0 = np.nanargmin(S['vz_B']) if np.isfinite(S['vz_B']).any() else 0
    ts = first_cross(t[i0:], S['vz_B'][i0:], 0.0, below=False)
    put('bulk COM stops falling (Myr)', ts)
    put('  ... at height (pc)', at(t, S['z_B'], ts) if np.isfinite(ts) else NAN)
    zt, tzt = argext(t, S['z_trc'], np.nanmin)
    put('cloud-material COM lowest height (pc)', zt)
    put('  ... at t (Myr)', tzt)
    put('cloud-material COM height at end (pc)', S['z_trc'][-1])
    put('cloud-material COM velocity at end (km/s)', S['vz_trc'][-1])
    L.append('[box]')
    put('box mass at end / first snapshot', S['box_M_code'][-1] / bm0)
    put('cloud material in box at end / M_cl0', S['M_trc'][-1])
    put('asymmetry: 99.9th percentile first > 1 % (Myr)', first_cross(t, S['asym_p999'], 0.01, below=False))
    with open(os.path.join(outdir, 'summary.txt'), 'w') as f:
        f.write('\n'.join(L) + '\n')
    return L


# =========================================================================== main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('files', nargs='+', help='.dat files or quoted glob patterns (one run)')
    p.add_argument('-o', '--outdir', default='hvc_diagnostics', help='output folder (default hvc_diagnostics)')
    p.add_argument('-j', '--jobs', type=int, default=1, help='parallel processes (default 1)')
    p.add_argument('--label', default='', help='run name used in graph titles, e.g. "AGILE 3D adiabatic"')
    p.add_argument('--smooth', type=float, default=2.0, help='window for time derivatives, Myr (default 2)')
    p.add_argument('--cd-model', type=float, default=2.6, help='C_d of the point-mass model curve (default 2.6)')
    p.add_argument('--cd-tmin', type=float, default=2.0, help='start of the C_d median, Myr (default 2)')
    p.add_argument('--cd-tmax', type=float, default=None,
                   help='end of the C_d median, Myr (default: when the bulk mass first falls below 10 %%)')
    p.add_argument('--bulk-exists', type=float, default=1e-3,
                   help='bulk counts as present above this mass / M_cl0 (default 1e-3)')
    p.add_argument('--wake-dex', type=float, default=0.15, help='wake threshold below background, dex (default 0.15)')
    p.add_argument('--wake-zmin', type=float, default=540.0, help='ignore the wake below this height, pc (default 540)')
    p.add_argument('--wake-block', type=int, default=4, help='finest cells averaged per side for the wake (default 4)')
    p.add_argument('--axis-halfwidth', type=float, default=25.0, help='axis strip half width, pc (default 25)')
    p.add_argument('--chunk', type=int, default=1500, help='blocks read at once (default 1500)')
    p.add_argument('--recompute', action='store_true', help='ignore cached per-snapshot results')
    H.add_common_args(p)
    a = p.parse_args()

    files = sorted({f for pat in a.files for f in (glob.glob(pat) or [pat])})
    files = [f for f in files if f.endswith('.dat') and os.path.isfile(f)]
    if not files:
        sys.exit('no .dat files found')
    hdr = {f: H.header_time(f) for f in files}
    files.sort(key=lambda f: hdr[f][0])
    nds = {hdr[f][1] for f in files}
    if len(nds) > 1:
        sys.exit('mixed 2D and 3D files: give one run at a time')
    nd = nds.pop()
    U = units_of(a)
    os.makedirs(os.path.join(a.outdir, 'cache'), exist_ok=True)
    ref, bg, scale = H.setup_reference(files, a, U)
    bgfile = None
    if bg is None:
        df0 = H.DatFile(files[0])
        bg = H.Background.from_slice(H.slice_image(df0, a.y0 / U.pc, scale, a.gamma))
    else:
        bgfile = os.path.join(a.outdir, 'background.npz')
        bg.save(bgfile, tracer_scale=scale)
    gamma = a.gamma or H.DatFile(files[0]).gamma

    keyd = {k: getattr(a, k) for k in ('unit_length', 'unit_velocity', 'unit_numberdensity', 'he', 'gamma',
                                       'cloud_n', 'cloud_r', 'cloud_z', 'cloud_v', 'bulk_contrast', 'bulk_zmin', 'y0',
                                       'wake_dex', 'wake_zmin', 'wake_block', 'axis_halfwidth')}
    keyd.update(version=VERSION, scale=round(scale, 10), ref=os.path.abspath(ref) if ref else None)
    key = hashlib.md5(json.dumps(keyd, sort_keys=True).encode()).hexdigest()

    rows, jobs = {}, []
    for f in files:
        cf = os.path.join(a.outdir, 'cache', os.path.basename(f) + '.json')
        st = os.stat(f)
        if not a.recompute and os.path.exists(cf):
            c = json.load(open(cf))
            if c.get('key') == key and c.get('size') == st.st_size and c.get('mtime') == st.st_mtime:
                rows[f] = c['row']
                continue
        jobs.append((f, a, bgfile, scale))
    print(f'{len(files)} snapshots ({nd}D), {len(jobs)} to process, {len(rows)} cached')

    def store(f, r):
        st = os.stat(f)
        json.dump({'key': key, 'size': st.st_size, 'mtime': st.st_mtime, 'row': r},
                  open(os.path.join(a.outdir, 'cache', os.path.basename(f) + '.json'), 'w'))
        rows[f] = r
        print(f'  {os.path.basename(f)}  t = {r["t"]:7.2f} Myr  M_B = {r["M_B"]:.3f}  M_D = {r["M_D"]:.3f}', flush=True)
    if jobs:
        if a.jobs > 1:
            with ProcessPoolExecutor(a.jobs) as ex:
                for f, r in ex.map(snapshot, jobs):
                    store(f, r)
        else:
            for j in jobs:
                store(*snapshot(j))

    ordered = [rows[f] for f in files]
    summary = analyse(ordered, a, a.outdir, {'ndim': nd, 'bg': bg, 'scale': scale, 'gamma': gamma})
    print('\n'.join(summary))
    print(f'\noutputs in {a.outdir}/')


if __name__ == '__main__':
    main()
