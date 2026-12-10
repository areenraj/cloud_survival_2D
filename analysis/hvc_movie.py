#!/usr/bin/env python3
"""
hvc_movie.py -- paper-style movie (Schulreich et al. 2026, Fig. 7 animation) from .dat snapshots.

One frame per snapshot: density (x < 0) and temperature (x > 0) in the x-z plane
(2D: the domain; 3D: the slice y = y0), in m_p cm^-3, K and kpc, with the
bulk-cloud centre of mass (paper eq. 53) marked by a black cross while bulk gas exists.

Examples
  python hvc_movie.py 'output/hvc3d_adiabatic*.dat' -o hvc3d_adiabatic.mp4 -j 4 --label 'AGILE 3D'
  python hvc_movie.py 'output/hvc2d_*.dat' -o hvc2d.mp4 --ref output/hvc2d_0000.dat
  python hvc_movie.py output/hvc3d_adiabatic0065.dat -o frame_test      # frames only, no ffmpeg

Frames go to <out>_frames/ and are reused on a rerun (use --overwrite to redraw).
The movie needs ffmpeg on the PATH or the pip package imageio-ffmpeg; without either the frames
are kept and the command is printed.
The bulk COM in 3D is a volume integral, so every 3D frame reads the whole snapshot.
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import NullLocator, LogLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hvc_dat as H  # noqa: E402

# Layout of the paper movie (1034 x 3842 px) in figure fractions
FIGSIZE, DPI = (5.17, 19.21), 200
AX_RECT = [0.2263, 0.1497, 0.7698, 0.8245]
CB_RHO = [0.2282, 0.0619, 0.3559, 0.0135]
CB_T = [0.6383, 0.0619, 0.3559, 0.0135]


def render(job):
    path, png, a, bgfile, scale = job
    U = H.Units(a.unit_length, a.unit_velocity, a.unit_numberdensity, a.he)
    df = H.DatFile(path)
    gamma = a.gamma or df.gamma
    cloud = H.Cloud(U, df.ndim, a.cloud_n, a.cloud_r, a.cloud_z, a.cloud_v)
    sl = H.slice_image(df, a.y0 / U.pc, scale, gamma)
    bg = H.Background.load(bgfile)[0] if bgfile else H.Background.from_slice(sl)
    zcut = None if a.bulk_zmin is None else a.bulk_zmin / U.pc
    com = None if a.no_com else H.bulk_com(df, cloud, a.bulk_contrast, bg, scale, zcut)

    rho = sl['rho'] * U.rho_mp
    T = sl['p'] / sl['rho'] * U.temperature
    x, z = sl['x'] * U.pc / 1e3, sl['z'] * U.pc / 1e3                    # kpc
    hx, hz = 0.5 * sl['dxf'] * U.pc / 1e3, 0.5 * sl['dzf'] * U.pc / 1e3
    L, R = x < 0, x > 0

    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['cmr10', 'CMU Serif', 'DejaVu Serif'],
                         'mathtext.fontset': 'cm', 'axes.formatter.use_mathtext': True, 'font.size': 23,
                         'axes.linewidth': 2.0, 'xtick.major.width': 2.0, 'ytick.major.width': 2.0,
                         'xtick.minor.width': 1.2, 'xtick.major.size': 8, 'ytick.major.size': 8,
                         'xtick.minor.size': 5})
    fig = plt.figure(figsize=FIGSIZE, dpi=DPI)
    ax = fig.add_axes(AX_RECT)
    nr = LogNorm(a.rho_range[0], a.rho_range[1])
    nt = LogNorm(a.T_range[0], a.T_range[1])
    ir = ax.imshow(rho[:, L], origin='lower', cmap='magma', norm=nr, interpolation='nearest',
                   extent=[x[L][0] - hx, x[L][-1] + hx, z[0] - hz, z[-1] + hz])
    it = ax.imshow(T[:, R], origin='lower', cmap='RdBu_r', norm=nt, interpolation='nearest',
                   extent=[x[R][0] - hx, x[R][-1] + hx, z[0] - hz, z[-1] + hz])
    if com is not None:
        ax.plot(com[0] * U.pc / 1e3, com[1] * U.pc / 1e3, marker='x', color='k', ms=16, mew=2.6, ls='none')
    ax.set_xlim(x[0] - hx, x[-1] + hx)
    ax.set_ylim(z[0] - hz, z[-1] + hz)
    ax.set_aspect('equal')
    ax.set_xticks(a.x_ticks)
    ax.set_xlabel(r'$x$ (kpc)')
    ax.set_ylabel(r'$z$ (kpc)')
    ax.set_title(r'$t$ = %.1f$\,$Myr' % (df.time * U.time_myr))
    if a.label:
        ax.text(0.985, 0.008, a.label, transform=ax.transAxes, ha='right', va='bottom', color='white',
                fontsize=17, bbox=dict(facecolor='0.55', alpha=0.6, edgecolor='none', pad=2.5))
    for rect, im, lab, ticks, minor in ((CB_RHO, ir, r'$\rho$ ($m_\mathrm{p}\,\mathrm{cm}^{-3}$)', a.rho_ticks, False),
                                        (CB_T, it, r'$T$ (K)', a.T_ticks, True)):
        cax = fig.add_axes(rect)
        cb = fig.colorbar(im, cax=cax, orientation='horizontal')
        cb.set_ticks(ticks)
        if minor:
            cax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
        else:
            cax.xaxis.set_minor_locator(NullLocator())
        cb.set_label(lab)
        cb.outline.set_linewidth(2.0)
    fig.savefig(png, dpi=DPI)
    plt.close(fig)
    return png, df.time * U.time_myr, com is not None


def find_ffmpeg():
    """ffmpeg on the PATH, else the static binary of the optional pip package imageio-ffmpeg."""
    exe = shutil.which('ffmpeg')
    if exe is None:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            exe = None
    return exe


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('files', nargs='+', help='.dat files or quoted glob patterns')
    p.add_argument('-o', '--out', default='hvc_movie.mp4', help='movie file (default hvc_movie.mp4)')
    p.add_argument('-j', '--jobs', type=int, default=1, help='parallel processes (default 1)')
    p.add_argument('--fps', type=float, default=15, help='frames per second (default 15, as the paper movie)')
    p.add_argument('--label', default='', help='text in the bottom-right corner, e.g. "AGILE 3D"')
    p.add_argument('--rho-range', type=float, nargs=2, default=[4e-4, 1.9], help='m_p cm^-3 (default 4e-4 1.9)')
    p.add_argument('--T-range', type=float, nargs=2, default=[1e4, 6e6], help='K (default 1e4 6e6)')
    p.add_argument('--rho-ticks', type=float, nargs='+', default=[1e-2, 1.0])
    p.add_argument('--T-ticks', type=float, nargs='+', default=[1e5, 1e6])
    p.add_argument('--x-ticks', type=float, nargs='+', default=[-0.5, 0.0, 0.5], help='kpc')
    p.add_argument('--no-com', action='store_true', help='do not mark the bulk centre of mass')
    p.add_argument('--overwrite', action='store_true', help='redraw frames that already exist')
    H.add_common_args(p)
    a = p.parse_args()

    files = sorted({f for pat in a.files for f in (glob.glob(pat) or [pat])})
    files = [f for f in files if f.endswith('.dat') and os.path.isfile(f)]
    if not files:
        sys.exit('no .dat files found')
    hdr = {f: H.header_time(f) for f in files}
    files.sort(key=lambda f: hdr[f][0])
    if len({hdr[f][1] for f in files}) > 1:
        sys.exit('mixed 2D and 3D files')
    U = H.Units(a.unit_length, a.unit_velocity, a.unit_numberdensity, a.he)

    base = os.path.splitext(a.out)[0]
    fdir = base + '_frames'
    os.makedirs(fdir, exist_ok=True)
    ref, bg, scale = H.setup_reference(files, a, U)
    bgfile = None
    if bg is not None:
        bgfile = os.path.join(fdir, 'background.npz')
        bg.save(bgfile, tracer_scale=scale)

    jobs = []
    for f in files:
        png = os.path.join(fdir, os.path.splitext(os.path.basename(f))[0] + '.png')
        if a.overwrite or not os.path.exists(png):
            jobs.append((f, png, a, bgfile, scale))
    print(f'{len(files)} snapshots, {len(jobs)} frames to draw, {hdr[files[0]][1]}D')
    if jobs:
        if a.jobs > 1:
            with ProcessPoolExecutor(a.jobs) as ex:
                for png, t, c in ex.map(render, jobs):
                    print(f'  {os.path.basename(png)}  t = {t:7.2f} Myr  {"COM" if c else ""}', flush=True)
        else:
            for j in jobs:
                png, t, c = render(j)
                print(f'  {os.path.basename(png)}  t = {t:7.2f} Myr  {"COM" if c else ""}', flush=True)

    seq = os.path.join(fdir, 'seq')
    shutil.rmtree(seq, ignore_errors=True)
    os.makedirs(seq)
    for k, f in enumerate(files):
        png = os.path.abspath(os.path.join(fdir, os.path.splitext(os.path.basename(f))[0] + '.png'))
        os.symlink(png, os.path.join(seq, f'{k:05d}.png'))
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(a.fps), '-i', os.path.join(seq, '%05d.png'),
           '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18',
           a.out]
    exe = find_ffmpeg()
    if exe:
        cmd[0] = exe
    if len(files) < 2 or exe is None:
        print(f'frames in {fdir}/' + ('' if len(files) < 2 else '\nffmpeg not found; make the movie with:\n  '
                                      + ' '.join(cmd)))
        return
    subprocess.run(cmd, check=True)
    print(f'movie: {a.out}  ({len(files)} frames at {a.fps:g} fps)')


if __name__ == '__main__':
    main()
