"""
hvc_dat.py -- shared reader and helpers for the HVC movie and diagnostics scripts.

Reads MPI-AMRVAC and AGILE .dat snapshots (datfile version >= 3, Cartesian, 2D or 3D).
The vertical direction is the last dimension: (x, z) in 2D and (x, y, z) in 3D.
The snapshot must hold rho, m1..m<ndir>, e and one tracer (trc1); the tracer is
stored as a density (flux = trc * v), so the cloud mass fraction is C = trc / rho.

Default code units are those of the HVC cases: unit_length = 1 pc,
unit_velocity = 1 km/s, unit_numberdensity = 0.1 cm^-3, He_abundance = 0.1.
Then rho [m_p cm^-3] = 0.14 rho_code, T [K] = 73.74 p/rho, t [Myr] = 0.9778 t_code.
"""
import os
import struct
import numpy as np

MP_CGS = 1.6726e-24
KB_CGS = 1.3806e-16
PC_CM = 3.0857e18
MYR_S = 3.15576e13
MSUN_G = 1.989e33


# --------------------------------------------------------------------------- units
class Units:
    def __init__(self, length=3.0857e18, velocity=1.0e5, numberdensity=0.1, he=0.1):
        self.length, self.velocity, self.numberdensity, self.he = length, velocity, numberdensity, he
        self.rho_mp = numberdensity * (1.0 + 4.0 * he)                     # code density -> m_p cm^-3
        self.temperature = MP_CGS * (1.0 + 4.0 * he) * velocity**2 / ((2.0 + 3.0 * he) * KB_CGS)  # p/rho -> K
        self.time_myr = length / velocity / MYR_S                          # code time -> Myr
        self.pc = length / PC_CM                                           # code length -> pc
        self.kms = velocity / 1.0e5                                        # code velocity -> km/s
        self.mass_msun = (1.0 + 4.0 * he) * MP_CGS * numberdensity * length**3 / MSUN_G


class Cloud:
    """Initial cloud of the HVC runs, in code units."""
    def __init__(self, units, ndim, n=0.162, radius=100.0, z0=5000.0, v0=-100.0):
        self.ndim = ndim
        self.rho0 = n / units.rho_mp                  # n is the density in m_p cm^-3 (0.162 in the cases)
        self.R0 = radius / units.pc
        self.z0 = z0 / units.pc
        self.v0 = v0 / units.kms
        self.V0 = 4.0 / 3.0 * np.pi * self.R0**3 if ndim == 3 else np.pi * self.R0**2
        self.M0 = self.rho0 * self.V0                 # per unit length in 2D
        self.KE0 = 0.5 * self.M0 * self.v0**2


def add_common_args(p):
    """Command-line options shared by both scripts."""
    g = p.add_argument_group('units and cloud (defaults = the HVC cases)')
    g.add_argument('--unit-length', type=float, default=3.0857e18, help='cm (default 1 pc)')
    g.add_argument('--unit-velocity', type=float, default=1.0e5, help='cm/s (default 1 km/s)')
    g.add_argument('--unit-numberdensity', type=float, default=0.1, help='cm^-3 (default 0.1)')
    g.add_argument('--he', type=float, default=0.1, help='He_abundance (default 0.1)')
    g.add_argument('--gamma', type=float, default=None, help='adiabatic index (default: from the file, else 5/3)')
    g.add_argument('--cloud-n', type=float, default=0.162, help='initial cloud density in m_p cm^-3 (default 0.162)')
    g.add_argument('--cloud-r', type=float, default=100.0, help='initial cloud radius in pc (default 100)')
    g.add_argument('--cloud-z', type=float, default=5000.0, help='initial cloud height in pc (default 5000)')
    g.add_argument('--cloud-v', type=float, default=-100.0, help='initial cloud velocity in km/s (default -100)')
    g = p.add_argument_group('regions (paper sec. 2.7.4)')
    g.add_argument('--tracer-scale', default='auto',
                   help="C = trc/rho/scale. 'auto' (default) takes the cloud value from the reference "
                        "snapshot so that C = 1 in the initial cloud (AGILE: 1, AMRVAC with tracer = 1: 0.864); "
                        "without a reference it is 1")
    g.add_argument('--bulk-contrast', type=float, default=2.0,
                   help='bulk cells must also exceed this multiple of the initial background density at their '
                        'height (default 2; keeps tracer-polluted disc gas out of the bulk). 0 = paper literal')
    g.add_argument('--bulk-zmin', type=float, default=None,
                   help='bulk cells must also lie above this height, pc (default: no cut). Use e.g. 540 if '
                        'tracer-polluted disc gas is counted as bulk late in a run')
    g.add_argument('--y0', type=float, default=0.0, help='3D: slice position in y, pc (default 0)')
    g.add_argument('--ref', default=None,
                   help='initial (t = 0) snapshot used for the background profile and the tracer scale. '
                        'Default: the earliest input file if it is at t = 0')
    return p


# --------------------------------------------------------------------------- reader
class DatFile:
    def __init__(self, path):
        self.path = path
        with open(path, 'rb') as f:
            h = f.read(1 << 16)
        o = 0

        def take(fmt):
            nonlocal o
            v = struct.unpack_from('=' + fmt, h, o)
            o += struct.calcsize('=' + fmt)
            return v
        (self.version,) = take('i')
        if self.version < 3:
            raise IOError(f'{path}: unsupported datfile version {self.version}')
        (self.offset_tree, self.offset_blocks, self.nw, self.ndir, self.ndim, self.levmax,
         self.nleafs, self.nparents, self.it) = take('9i')
        (self.time,) = take('d')
        nd = self.ndim
        self.xmin = np.array(take(f'{nd}d'))
        self.xmax = np.array(take(f'{nd}d'))
        self.domain_nx = np.array(take(f'{nd}i'))
        self.block_nx = np.array(take(f'{nd}i'))
        if self.version >= 5:
            take(f'{nd}i')                                   # periodic
            self.geometry = b''.join(take('16c')).decode().strip()
            take('i')                                        # staggered
        else:
            self.geometry = 'Cartesian'
        self.w_names = [b''.join(take('16c')).decode().strip() for _ in range(self.nw)]
        self.physics = b''.join(take('16c')).decode().strip()
        (npar,) = take('i')
        vals = take(f'{npar}d')
        names = b''.join(take(f'{16 * npar}c')).decode()
        self.params = {names[16 * i:16 * (i + 1)].strip(): vals[i] for i in range(npar)}
        if not (self.geometry.lower().startswith('cartesian') or self.geometry.lower() in ('default', '')):
            raise IOError(f'{path}: geometry {self.geometry} not supported (Cartesian only)')

        mm = np.memmap(path, dtype=np.uint8, mode='r')
        p = self.offset_tree + 4 * (self.nleafs + self.nparents)
        self.lev = np.frombuffer(mm[p:p + 4 * self.nleafs], dtype=np.int32).copy(); p += 4 * self.nleafs
        self.ig = np.frombuffer(mm[p:p + 4 * self.nleafs * nd], dtype=np.int32).reshape(self.nleafs, nd).copy()
        p += 4 * self.nleafs * nd
        self.offsets = np.frombuffer(mm[p:p + 8 * self.nleafs], dtype=np.int64).copy()
        del mm

        self.lmax = int(max(self.levmax, self.lev.max()))
        self.dx1 = (self.xmax - self.xmin) / self.domain_nx                      # level-1 cell size
        self.dx = self.dx1[None, :] / 2.0 ** (self.lev[:, None] - 1)              # (nleafs, ndim)
        self.lo = self.xmin[None, :] + (self.ig - 1) * self.block_nx[None, :] * self.dx
        self.hi = self.lo + self.block_nx[None, :] * self.dx
        self.dxf = self.dx1 / 2.0 ** (self.lmax - 1)                              # finest cell size

        names = [n.lower() for n in self.w_names]

        def idx(cands):
            for c in cands:
                if c in names:
                    return names.index(c)
            return None
        self.irho = idx(['rho'])
        self.imom = [idx([f'm{d + 1}']) for d in range(self.ndir)]
        self.ie = idx(['e'])
        self.itr = next((i for i, n in enumerate(names) if n.startswith('trc') or n.startswith('tr')), None)
        if self.irho is None or None in self.imom or self.ie is None:
            raise IOError(f'{path}: need rho, m1..m{self.ndir}, e; file has {self.w_names}')

        ncell = int(np.prod(self.block_nx))
        rec = 8 * nd + 8 * ncell * self.nw
        self._fast = bool(self.offsets[0] == self.offset_blocks and
                          (self.nleafs == 1 or np.all(np.diff(self.offsets) == rec)))
        if self._fast:
            shp = (self.nw,) + tuple(self.block_nx[::-1])
            self._rec = np.dtype([('g', '<i4', (2 * nd,)), ('w', '<f8', shp)])
            if np.any(self._records(0, min(self.nleafs, 64))['g'] != 0):
                self._fast = False
        self.std_vars = [self.irho] + self.imom + [self.ie] + ([self.itr] if self.itr is not None else [])

    @property
    def gamma(self):
        return self.params.get('gamma', 5.0 / 3.0)

    def _read_slow(self, k, ivars):
        nd = self.ndim
        with open(self.path, 'rb') as f:
            f.seek(self.offsets[k])
            g = np.frombuffer(f.read(8 * nd), dtype=np.int32)
            shp = [int(self.block_nx[d] + g[d] + g[nd + d]) for d in range(nd)]
            a = np.frombuffer(f.read(8 * int(np.prod(shp)) * self.nw), dtype='<f8')
        a = a.reshape([self.nw] + shp[::-1])
        # g = (lower ghost layers per dim, upper ghost layers per dim)
        sl = tuple(slice(int(g[d]), int(g[d]) + int(self.block_nx[d])) for d in range(nd))[::-1]
        return a[(list(ivars),) + sl]

    def _records(self, start, count):
        """`count` consecutive block records from block `start` (plain reads, no memory map)."""
        with open(self.path, 'rb') as f:
            f.seek(self.offset_blocks + start * self._rec.itemsize)
            return np.fromfile(f, dtype=self._rec, count=count)

    def read(self, sel, ivars):
        """Blocks `sel` (slice or index array) -> array (n, len(ivars), [nz,] ny, nx) in float64."""
        ivars = list(ivars)
        if self._fast:
            if isinstance(sel, slice):
                s, e, _ = sel.indices(self.nleafs)
                return np.ascontiguousarray(self._records(s, e - s)['w'][:, ivars])
            sel = np.asarray(sel)
            out = np.empty((len(sel), len(ivars)) + tuple(self.block_nx[::-1]))
            order = np.argsort(sel)
            srt = sel[order]
            runs = np.split(np.arange(len(srt)), np.where(np.diff(srt) != 1)[0] + 1)
            for r in runs:                                   # contiguous runs of blocks, read in one go
                for a in range(0, len(r), 2000):
                    rr = r[a:a + 2000]
                    out[order[rr]] = self._records(int(srt[rr[0]]), len(rr))['w'][:, ivars]
            return out
        ks = range(*sel.indices(self.nleafs)) if isinstance(sel, slice) else sel
        return np.stack([self._read_slow(int(k), ivars) for k in ks])

    def chunks(self, size=1500):
        for s in range(0, self.nleafs, size):
            yield slice(s, min(s + size, self.nleafs))

    def centres(self, sel):
        """Cell-centre coordinates of blocks `sel`, each broadcastable to (n, [nz,] ny, nx)."""
        nd = self.ndim
        lo, dx = self.lo[sel], self.dx[sel]
        out = []
        for d in range(nd):
            c = lo[:, d, None] + (np.arange(self.block_nx[d]) + 0.5)[None, :] * dx[:, d, None]
            shape = [c.shape[0]] + [1] * nd
            shape[nd - d] = self.block_nx[d]
            out.append(c.reshape(shape))
        return out


def header_time(path):
    with open(path, 'rb') as f:
        h = f.read(48)
    ndim = struct.unpack_from('=i', h, 20)[0]
    return struct.unpack_from('=d', h, 40)[0], ndim


def primitives(w, ndir, gamma, tracer_scale=1.0, has_tracer=True):
    """w = (n, nvar, ...) in DatFile.std_vars order -> dict of primitive arrays (code units)."""
    rho = w[:, 0]
    mom = [w[:, 1 + d] for d in range(ndir)]
    e = w[:, 1 + ndir]
    v = [m / rho for m in mom]
    ekin = 0.5 * sum(m * m for m in mom) / rho
    p = (gamma - 1.0) * (e - ekin)
    C = w[:, 2 + ndir] / rho / tracer_scale if has_tracer else np.zeros_like(rho)
    return dict(rho=rho, v=v, p=p, C=C, ekin=ekin)


# --------------------------------------------------------------------------- slices
def _paint(img, data, df, sel_idx, xdim, zdim):
    """Paint block data (n, nv, nzb, nxb) onto img (nv, nzf, nxf) at the finest resolution."""
    lev = df.lev[sel_idx]
    for L in np.unique(lev):
        f = 2 ** (df.lmax - L)
        m = np.where(lev == L)[0]
        up = data[m]
        if f > 1:
            up = up.repeat(f, axis=2).repeat(f, axis=3)
        ix0 = np.rint((df.lo[sel_idx[m], xdim] - df.xmin[xdim]) / df.dxf[xdim]).astype(int)
        iz0 = np.rint((df.lo[sel_idx[m], zdim] - df.xmin[zdim]) / df.dxf[zdim]).astype(int)
        nz, nx = up.shape[2], up.shape[3]
        for k in range(len(m)):
            img[:, iz0[k]:iz0[k] + nz, ix0[k]:ix0[k] + nx] = up[k]


def slice_image(df, y0=0.0, tracer_scale=1.0, gamma=None):
    """Primitive fields on the finest uniform grid of the x-z plane (2D: the whole domain;
    3D: the plane y = y0, averaging the cell layers on both sides when y0 is a cell face).
    Returns dict with rho, vx, vz, (vy), p, C as (nz, nx) arrays plus x, z centres (code units);
    3D also returns 'below' and 'above' layer dicts and their cell sizes for y-derivatives."""
    gamma = gamma or df.gamma
    nd = df.ndim
    xdim, zdim = 0, nd - 1
    nxf = int(round((df.xmax[0] - df.xmin[0]) / df.dxf[0]))
    nzf = int(round((df.xmax[zdim] - df.xmin[zdim]) / df.dxf[zdim]))
    ivars = df.std_vars
    has_tr = df.itr is not None

    def to_img(sel_idx, w2):
        pr = primitives(w2, df.ndir, gamma, tracer_scale, has_tr)
        chans = [pr['rho'], pr['v'][0], pr['v'][nd - 1], pr['p'], pr['C']]
        if nd == 3:
            chans.append(pr['v'][1])
            chans.append(np.broadcast_to(df.dx[sel_idx, 1][:, None, None], pr['rho'].shape))
        data = np.stack(chans, axis=1)
        img = np.full((data.shape[1], nzf, nxf), np.nan)
        _paint(img, data, df, sel_idx, xdim, zdim)
        keys = ['rho', 'vx', 'vz', 'p', 'C'] + (['vy', 'dy'] if nd == 3 else [])
        return {k: img[i] for i, k in enumerate(keys)}

    x = df.xmin[0] + (np.arange(nxf) + 0.5) * df.dxf[0]
    z = df.xmin[zdim] + (np.arange(nzf) + 0.5) * df.dxf[zdim]
    if nd == 2:
        idx = np.arange(df.nleafs)
        out = to_img(idx, df.read(slice(None), ivars))
        out.update(x=x, z=z, dxf=df.dxf[0], dzf=df.dxf[zdim], ndim=2)
        return out
    if nd != 3:
        raise ValueError('1D files are not supported')
    tol = 1e-9 * df.dx1[1]
    lo, hi, dy = df.lo[:, 1], df.hi[:, 1], df.dx[:, 1]
    touch = np.where((lo <= y0 + tol) & (hi >= y0 - tol))[0]
    jb = np.where(y0 > lo[touch] + tol, np.ceil((y0 - lo[touch]) / dy[touch] - 1e-9) - 1, -1).astype(int)
    ja = np.where(y0 < hi[touch] - tol, np.floor((y0 - lo[touch]) / dy[touch] + 1e-9), -1).astype(int)
    w = df.read(touch, ivars)                                       # (n, nv, nz, ny, nx)
    layers = {}
    for name, j in (('below', jb), ('above', ja)):
        ok = j >= 0
        wl = w[np.where(ok)[0], :, :, j[ok], :]                     # (n, nv, nz, nx)
        layers[name] = to_img(touch[ok], wl)
    out = {}
    for k in layers['below']:
        a, b = layers['below'][k], layers['above'][k]
        out[k] = np.where(np.isnan(a), b, np.where(np.isnan(b), a, 0.5 * (a + b)))
    out.update(x=x, z=z, dxf=df.dxf[0], dzf=df.dxf[zdim], ndim=3,
               below=layers['below'], above=layers['above'])
    return out


# --------------------------------------------------------------------------- background
class Background:
    """Initial background column rho_bg(z), p_bg(z) and g_z(z) = (dp/dz)/rho (hydrostatic), code units."""
    def __init__(self, z, rho, p, source=''):
        self.z, self.rho, self.p, self.source = np.asarray(z), np.asarray(rho), np.asarray(p), source
        dpdz = np.gradient(self.p, self.z)
        self.g = dpdz / self.rho

    @classmethod
    def from_slice(cls, sl, far=0.6, source=''):
        x = sl['x']
        cols = np.abs(x) >= far * np.abs(x).max()
        rho = np.nanmedian(sl['rho'][:, cols], axis=1)
        p = np.nanmedian(sl['p'][:, cols], axis=1)
        return cls(sl['z'], rho, p, source)

    def rho_at(self, z):
        return np.interp(z, self.z, self.rho)

    def p_at(self, z):
        return np.interp(z, self.z, self.p)

    def g_at(self, z):
        return np.interp(z, self.z, self.g)

    def cs_at(self, z, gamma):
        return np.sqrt(gamma * self.p_at(z) / self.rho_at(z))

    def save(self, path, **extra):
        np.savez(path, z=self.z, rho=self.rho, p=self.p, source=self.source, **extra)

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        return cls(d['z'], d['rho'], d['p'], str(d['source'])), {k: d[k] for k in d.files}


def tracer_scale_from(sl):
    """Cloud value of trc/rho in an initial slice through the cloud (sl must use tracer_scale = 1)."""
    C = sl['C'][np.isfinite(sl['C'])]
    if C.size == 0 or C.max() <= 0:
        return 1.0
    return float(np.median(C[C > 0.5 * C.max()]))


def bulk_mask(rho, C, zc, cloud, contrast, bg, zmin=None):
    """Paper's bulk region B (C >= 1e-6, rho > rho_cl0/3) plus the optional contrast and height cuts.
    zmin is in code units."""
    m = (C >= 1e-6) & (rho > cloud.rho0 / 3.0)
    if contrast > 0 and bg is not None:
        m &= rho >= contrast * bg.rho_at(zc)
    if zmin is not None:
        m &= zc >= zmin
    return m


def bulk_com(df, cloud, contrast, bg, tracer_scale=1.0, zmin=None):
    """Mass-weighted centre of the bulk cloud (volume integral). Returns (x, z) in code units or None."""
    if df.itr is None:
        return None
    nd = df.ndim
    M = 0.0
    S = np.zeros(nd)
    for sel in df.chunks():
        w = df.read(sel, [df.irho, df.itr])
        rho, C = w[:, 0], w[:, 1] / w[:, 0] / tracer_scale
        cen = df.centres(sel)
        zc = np.broadcast_to(cen[nd - 1], rho.shape)
        b = bulk_mask(rho, C, zc, cloud, contrast, bg, zmin)
        if not b.any():
            continue
        dV = np.broadcast_to(np.prod(df.dx[sel], axis=1).reshape([-1] + [1] * nd), rho.shape)
        m = rho[b] * dV[b]
        M += m.sum()
        for d in range(nd):
            S[d] += (m * np.broadcast_to(cen[d], rho.shape)[b]).sum()
    if M <= 0:
        return None
    c = S / M
    return c[0], c[nd - 1]


def setup_reference(files, args, units, quiet=False):
    """Background profile and tracer scale from --ref or from the earliest file at t = 0."""
    ref = args.ref
    if ref is None:
        t0, f0 = min((header_time(f)[0], f) for f in files)
        if abs(t0) < 1e-12:
            ref = f0
    bg, scale = None, 1.0
    if ref is not None:
        df = DatFile(ref)
        sl = slice_image(df, args.y0 / units.pc, 1.0, args.gamma)
        scale = tracer_scale_from(sl) if df.itr is not None else 1.0
        bg = Background.from_slice(sl, source=os.path.abspath(ref))
        if not quiet:
            print(f'reference: {ref} (t = {df.time:g}); cloud trc/rho = {scale:.4f}')
    elif not quiet:
        print('no t = 0 reference: background taken from the far field of each snapshot')
    if args.tracer_scale != 'auto':
        scale = float(args.tracer_scale)
    return ref, bg, scale
