"""Fork-aware terms for the first laplskel contraction.

Contraction can leave a thin sheet of nodes at a vessel fork instead of three
curves meeting at one point. This module finds reliable forks in the contracted
graph and supplies two local changes to the contraction objective:

- a fork term ``lambda_k * sum_i a_i * dist_mm(Y_i, Gamma_J)**2`` that pulls
  nodes onto the arms of a local branching curve ``Gamma_J``;
- a relaxation of the extra low-EDT movement penalty, whose multiplier
  ``exp(beta / (d + delta))`` becomes ``exp((1 - a_i) * beta / (d + delta))``.

``a_i`` tapers smoothly from 1 in the fork interior to 0 at its boundary, so
both changes vanish outside detected forks. Only the input mask and the
contraction graph are used.

Scale. Every neighbourhood is a multiple of the local vessel radius ``R`` (mm,
from the spacing-aware EDT), with floors in voxels so very thin vessels keep a
few nodes in each shell.

Weight. The existing objective is written in voxel coordinates: a node that
moves one voxel costs ``w_H**2`` in the retention term. The fork term measures
distance in mm, so ``lambda_k = weight * w_H_base**2 / h**2``, where ``h`` is the
geometric mean voxel spacing in mm. Then a node one voxel off its arm costs
``weight * w_H_base**2``, whatever the image resolution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage, optimize, sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

from .utils import _edge_voxels

FORK_MODES = ('off', 'fork', 'edt', 'both')
DEFAULT_FORK_WEIGHT = 1.0

_OFFSETS_26 = np.array(
    [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)]
)


@dataclass(frozen=True)
class ForkObjective:
    """Settings of the fork-aware first contraction.

    mode
        ``off`` (legacy objective), ``fork`` (fork term only), ``edt`` (local
        EDT relaxation only) or ``both``. The three active modes share one
        detector, so they differ only in the terms applied.
    weight
        Dimensionless fork weight; see the module docstring for ``lambda_k``.
    core_scale, boundary_scale, shell_scale
        Radii, in local vessel radii, of the fork interior (``a_i = 1``), its
        boundary (``a_i = 0``) and the outer edge of the exit shell. Exits are
        counted between the boundary and the shell radius.
    persistence
        Scale factors applied to the exit shell; every one must show the same
        three exits for a fork to be accepted.
    min_core_voxels, min_gap_voxels
        Floors in voxels for the interior radius and for the width of the taper
        and of the shell.
    protrusion_tolerance
        A mask voxel inside the fork is unexplained when it lies farther than
        ``(1 + tolerance) * R + one voxel`` from every arm, with ``R`` the vessel
        radius at the nearest arm point. Forks with an unexplained group of at
        least ``protrusion_min_voxels`` voxels are skipped, because the group may
        be a short branch the fork term would erase.
    """

    mode: str = 'off'
    weight: float = DEFAULT_FORK_WEIGHT
    core_scale: float = 1.0
    boundary_scale: float = 2.0
    shell_scale: float = 3.0
    persistence: tuple = (0.85, 1.0, 1.15)
    min_core_voxels: float = 2.0
    min_gap_voxels: float = 2.0
    protrusion_tolerance: float = 0.5
    protrusion_min_voxels: int = 4
    max_direction_change_deg: float = 35.0

    def __post_init__(self):
        if self.mode not in FORK_MODES:
            raise ValueError(f'fork objective mode must be one of {FORK_MODES}.')
        if not math.isfinite(self.weight) or self.weight <= 0:
            raise ValueError('fork weight must be finite and > 0.')
        if not 0 < self.core_scale < self.boundary_scale < self.shell_scale:
            raise ValueError('fork scales must satisfy 0 < core < boundary < shell.')
        if not self.persistence or any(not math.isfinite(f) or f <= 0 for f in self.persistence):
            raise ValueError('fork persistence factors must be positive.')

    @property
    def enabled(self) -> bool:
        return self.mode != 'off'

    @property
    def fork_term(self) -> bool:
        return self.mode in ('fork', 'both')

    @property
    def edt_relaxation(self) -> bool:
        return self.mode in ('edt', 'both')


@dataclass
class ForkModel:
    """One accepted fork: centre, radii (mm) and arm polylines (voxel coordinates)."""

    centre: np.ndarray
    radius_mm: float
    core_mm: float
    boundary_mm: float
    shell_mm: float
    arms: list
    straight: list
    residual_mm: float
    segments: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        starts, ends = [], []
        for arm in self.arms:
            starts.append(arm[:-1])
            ends.append(arm[1:])
        self.segments = np.stack([np.vstack(starts), np.vstack(ends)], axis=1)


def taper(r, inner, outer):
    """Smooth weight: 1 for r <= inner, 0 for r >= outer, cosine in between."""
    r = np.asarray(r, dtype=float)
    t = np.clip((r - inner) / (outer - inner), 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * t))


def fork_lambda(weight, w_H_base, spacing):
    """Fork-term coefficient per mm**2; one voxel off an arm costs weight * w_H_base**2."""
    h = float(np.prod(np.asarray(spacing, dtype=float)) ** (1.0 / 3.0))
    return float(weight) * float(w_H_base) ** 2 / h**2


def _star_closest(points, centre, anchors):
    """Closest point to each row of ``points`` on the segments centre -> anchor."""
    directions = anchors - centre
    lengths = np.maximum((directions**2).sum(axis=1), 1e-24)
    fraction = ((points - centre) @ directions.T) / lengths
    projected = centre + np.clip(fraction, 0, 1)[:, :, None] * directions
    ids = np.argmin(np.sum((projected - points[:, None]) ** 2, axis=2), axis=1)
    return projected[np.arange(len(points)), ids]


def project_to_segments(points, segments, spacing):
    """Nearest point on a set of segments, in mm.

    Returns the nearest point (voxel coordinates), its distance (mm), the unit
    tangent of the segment in mm space, and whether the nearest point lies
    strictly inside that segment (so distance to its line is exact).
    """
    s = np.asarray(spacing, dtype=float)
    p = np.asarray(points, dtype=float) * s
    a = segments[:, 0] * s
    b = segments[:, 1] * s
    d = b - a
    length2 = np.maximum((d**2).sum(axis=1), 1e-24)
    t = ((p[:, None] - a[None]) * d[None]).sum(axis=2) / length2[None]
    t_clip = np.clip(t, 0.0, 1.0)
    nearest = a[None] + t_clip[:, :, None] * d[None]
    dist2 = ((nearest - p[:, None]) ** 2).sum(axis=2)
    best = np.argmin(dist2, axis=1)
    rows = np.arange(len(p))
    point_mm = nearest[rows, best]
    tangent = d[best] / np.sqrt(length2[best])[:, None]
    interior = (t[rows, best] > 0.0) & (t[rows, best] < 1.0)
    return point_mm / s, np.sqrt(dist2[rows, best]), tangent, interior


class ForkDetector:
    """Find forks in a contracted graph and build their guide curves."""

    def __init__(self, X, adjacency, mask, spacing, settings: ForkObjective):
        self.X = np.asarray(X, dtype=float)
        self.adj = sparse.csr_matrix(adjacency, dtype=bool)
        self.adj = (self.adj + self.adj.T).tocsr()
        self.mask = np.asarray(mask, dtype=bool)
        self.spacing = np.asarray(spacing, dtype=float)
        self.settings = settings
        self.h_max = float(self.spacing.max())
        self.edt_mm = ndimage.distance_transform_edt(self.mask, sampling=self.spacing)
        self.P = self.X * self.spacing
        self.tree = cKDTree(self.P)

    # ---- local scale ----
    def vessel_radius(self, x):
        """Largest inscribed radius (mm) of the vessel around voxel position ``x``."""
        shape = np.array(self.mask.shape)
        v = np.clip(np.rint(x).astype(int), 0, shape - 1)
        r = float(self.edt_mm[tuple(v)])
        for _ in range(8):
            reach = r + self.h_max
            half = np.ceil(reach / self.spacing).astype(int)
            lo, hi = np.maximum(v - half, 0), np.minimum(v + half + 1, shape)
            sub = self.edt_mm[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            grid = np.indices(sub.shape).reshape(3, -1).T + lo
            inside = np.linalg.norm((grid - x) * self.spacing, axis=1) <= reach
            new = float(sub.reshape(-1)[inside].max()) if inside.any() else r
            if new <= r + 1e-12:
                break
            r = new
        return max(r, float(self.spacing.min()))

    def radii(self, R):
        s, gap = self.settings, self.settings.min_gap_voxels * self.h_max
        core = max(s.core_scale * R, s.min_core_voxels * self.h_max)
        boundary = max(s.boundary_scale * R, core + gap)
        shell = max(s.shell_scale * R, boundary + gap)
        return core, boundary, shell

    # ---- exits ----
    def exits(self, centre_mm, inner, outer):
        """Graph components in the shell inner <= r <= outer around a centre.

        Returns (through, terminal): lists of node-index arrays. A through exit
        has a graph neighbour beyond the shell, so a vessel path enters the fork
        from outside the broad region; a terminal exit ends inside the shell.
        """
        ball = np.array(self.tree.query_ball_point(centre_mm, outer), dtype=int)
        if not len(ball):
            return [], []
        r = np.linalg.norm(self.P[ball] - centre_mm, axis=1)
        shell = ball[r >= inner]
        if not len(shell):
            return [], []
        sub = self.adj[shell][:, shell]
        n, labels = csgraph.connected_components(sub, directed=False)
        rows = self.adj[shell].tocoo()
        beyond = np.linalg.norm(self.P[rows.col] - centre_mm, axis=1) > outer
        outward = np.zeros(len(shell), bool)
        outward[rows.row[beyond]] = True
        through, terminal = [], []
        for k in range(n):
            members = np.flatnonzero(labels == k)
            (through if outward[members].any() else terminal).append(shell[members])
        return through, terminal

    def _significant_terminal(self, terminal, inner, outer, centre_mm):
        """Terminal pieces that reach across at least half the shell width."""
        out = []
        for nodes in terminal:
            r = np.linalg.norm(self.P[nodes] - centre_mm, axis=1)
            if r.max() - r.min() >= 0.5 * (outer - inner) and len(nodes) >= 3:
                out.append(nodes)
        return out

    def evaluate(self, x):
        """Check one centre (voxel coordinates). Returns (status, info)."""
        centre_mm = np.asarray(x, dtype=float) * self.spacing
        R = self.vessel_radius(np.asarray(x, dtype=float))
        core, boundary, shell = self.radii(R)
        info = dict(R=R, core=core, boundary=boundary, shell=shell)
        through, terminal = self.exits(centre_mm, boundary, shell)
        info['n_through'] = len(through)
        if len(through) < 3:
            return 'not_a_fork', info
        if len(through) > 3:
            return 'more_than_three_exits', info
        if self._significant_terminal(terminal, boundary, shell, centre_mm):
            return 'terminal_exit', info
        directions = []
        for nodes in through:
            v = self.P[nodes].mean(axis=0) - centre_mm
            directions.append(v / max(np.linalg.norm(v), 1e-12))
        directions = np.array(directions)
        limit = math.cos(math.radians(self.settings.max_direction_change_deg))
        for factor in self.settings.persistence:
            if factor == 1.0:
                continue
            t2, term2 = self.exits(centre_mm, factor * boundary, factor * shell)
            if len(t2) != 3 or self._significant_terminal(term2, factor * boundary, factor * shell, centre_mm):
                return 'exits_not_persistent', info
            d2 = np.array([(self.P[n].mean(axis=0) - centre_mm) for n in t2])
            d2 /= np.maximum(np.linalg.norm(d2, axis=1, keepdims=True), 1e-12)
            cos = directions @ d2.T
            match = np.argmax(cos, axis=1)
            if len(set(match.tolist())) != 3 or np.any(cos[np.arange(3), match] < limit):
                return 'exits_not_persistent', info
        # The three exits must be joined through the fork interior.
        ball = np.array(self.tree.query_ball_point(centre_mm, shell), dtype=int)
        r = np.linalg.norm(self.P[ball] - centre_mm, axis=1)
        core_nodes = ball[r <= core]
        if not len(core_nodes):
            return 'empty_interior', info
        n, labels = csgraph.connected_components(self.adj[ball][:, ball], directed=False)
        lookup = dict(zip(ball.tolist(), labels.tolist()))
        core_labels = {lookup[i] for i in core_nodes.tolist()}
        for nodes in through:
            if not ({lookup[i] for i in nodes.tolist()} & core_labels):
                return 'arms_not_joined_through_interior', info
        info.update(through=through, core_nodes=core_nodes, centre_mm=centre_mm)
        return 'ok', info

    def fit_centre(self, x, info):
        """Junction point minimising squared distance of interior nodes to the arm star."""
        c = np.asarray(x, dtype=float) * self.spacing
        anchors = np.array([self.P[n].mean(axis=0) for n in info['through']])
        pts = self.P[info['core_nodes']]
        bound = info['core']

        def residual(z):
            return (_star_closest(pts, c + z, anchors) - pts).ravel()

        z = optimize.least_squares(residual, np.zeros(3), bounds=(-bound, bound)).x
        rms = float(np.sqrt(np.mean(np.sum(residual(z).reshape(-1, 3) ** 2, axis=1))))
        return (c + z) / self.spacing, rms

    # ---- guides ----
    def _inside(self, a, b):
        try:
            _edge_voxels(a, b, self.mask.shape, self.mask)
        except ValueError:
            return False
        return True

    def _polyline_inside(self, line):
        return all(self._inside(line[i], line[i + 1]) for i in range(len(line) - 1))

    def _curved_path(self, start, end, reach_mm):
        """Short medial path through the mask voxels from start to end."""
        shape = np.array(self.mask.shape)
        half = np.ceil(reach_mm / self.spacing).astype(int) + 1
        centre = np.rint(start).astype(int)
        lo, hi = np.maximum(centre - half, 0), np.minimum(centre + half + 1, shape)
        sub = self.mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        edt = self.edt_mm[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        coords = np.argwhere(sub)
        if not len(coords):
            return None
        index = -np.ones(sub.shape, dtype=int)
        index[tuple(coords.T)] = np.arange(len(coords))
        rows, cols, weights = [], [], []
        for off in _OFFSETS_26:
            nb = coords + off
            ok = np.all((nb >= 0) & (nb < sub.shape), axis=1)
            src, nb = np.flatnonzero(ok), nb[ok]
            dst = index[tuple(nb.T)]
            keep = dst >= 0
            src, dst = src[keep], dst[keep]
            step = float(np.linalg.norm(off * self.spacing))
            depth = 0.5 * (edt[tuple(coords[src].T)] + edt[tuple(coords[dst].T)])
            rows.append(src)
            cols.append(dst)
            weights.append(step / np.maximum(depth, 1e-6) ** 2)
        graph = sparse.csr_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
                                  shape=(len(coords), len(coords)))
        s_vox = tuple(np.clip(np.rint(start).astype(int) - lo, 0, np.array(sub.shape) - 1))
        e_vox = tuple(np.clip(np.rint(end).astype(int) - lo, 0, np.array(sub.shape) - 1))
        si, ei = index[s_vox], index[e_vox]
        if si < 0 or ei < 0:
            return None
        _, pred = csgraph.dijkstra(graph, indices=si, return_predecessors=True)
        if pred[ei] < 0 and si != ei:
            return None
        path = [ei]
        while path[-1] != si:
            path.append(pred[path[-1]])
        voxels = (coords[path[::-1]] + lo).astype(float)
        raw = np.vstack([start, voxels[1:-1], end]) if len(voxels) > 2 else np.vstack([start, end])
        smooth = raw.copy()
        for _ in range(2):
            if len(smooth) < 3:
                break
            nxt = smooth.copy()
            nxt[1:-1] = 0.25 * smooth[:-2] + 0.5 * smooth[1:-1] + 0.25 * smooth[2:]
            smooth = nxt
        for line in (smooth, raw):
            if self._polyline_inside(line):
                return line
        return None

    def _centred(self, x, centre, boundary):
        """x if it is near the centreline, else the deepest mask voxel within one vessel radius.

        Contracted nodes are sub-voxel accurate on thin vessels, so a node whose
        EDT is at least 75 % of the local vessel radius is kept. Otherwise the
        anchor moves to the deepest voxel beyond the fork boundary.
        """
        reach = self.vessel_radius(x)
        depth = float(ndimage.map_coordinates(self.edt_mm, np.asarray(x, float)[:, None], order=1, mode='nearest')[0])
        if depth >= 0.75 * reach:
            return np.asarray(x, dtype=float)
        shape = np.array(self.mask.shape)
        half = np.ceil(reach / self.spacing).astype(int) + 1
        v = np.rint(x).astype(int)
        lo, hi = np.maximum(v - half, 0), np.minimum(v + half + 1, shape)
        grid = np.argwhere(self.mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]) + lo
        if not len(grid):
            return x
        ok = ((np.linalg.norm((grid - x) * self.spacing, axis=1) <= reach)
              & (np.linalg.norm((grid - centre) * self.spacing, axis=1) >= boundary))
        grid = grid[ok]
        if not len(grid):
            return x
        depth = self.edt_mm[tuple(grid.T)]
        best = np.flatnonzero(depth == depth.max())
        closest = best[np.argmin(np.linalg.norm((grid[best] - x) * self.spacing, axis=1))]
        return grid[closest].astype(float)

    def build_guide(self, centre, info):
        """Arm polylines from the junction to each exit, kept inside the mask."""
        centre = np.asarray(centre, dtype=float)
        arms, straight = [], []
        for nodes in info['through']:
            # The exit's most medial node: a mean of the shell nodes can fall off
            # the centreline when the exit carries part of a fan or sheet.
            depth = ndimage.map_coordinates(self.edt_mm, self.X[nodes].T, order=1, mode='nearest')
            anchor = self._centred(self.X[nodes[int(np.argmax(depth))]], centre, info['boundary'])
            if self._inside(centre, anchor):
                arms.append(np.vstack([centre, anchor]))
                straight.append(True)
                continue
            path = self._curved_path(centre, anchor, 1.5 * info['shell'])
            if path is None:
                return None, None
            arms.append(path)
            straight.append(False)
        return arms, straight

    def protrusion(self, model):
        """Largest group of mask voxels in the fork interior not explained by the arms."""
        centre_mm = model.centre * self.spacing
        reach = model.boundary_mm
        shape = np.array(self.mask.shape)
        half = np.ceil(reach / self.spacing).astype(int) + 1
        c = np.rint(model.centre).astype(int)
        lo, hi = np.maximum(c - half, 0), np.minimum(c + half + 1, shape)
        sub = self.mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        coords = np.argwhere(sub) + lo
        if not len(coords):
            return 0
        inside = np.linalg.norm(coords * self.spacing - centre_mm, axis=1) <= reach
        coords = coords[inside]
        nearest, dist, _, _ = project_to_segments(coords, model.segments, self.spacing)
        # Vessel radius at guide samples about half a voxel apart, so an arm that
        # runs a little off the centreline still reads the full lumen size.
        samples = []
        for arm in model.arms:
            for a, b in zip(arm[:-1], arm[1:]):
                n = max(2, int(np.ceil(np.linalg.norm(b - a) * 2)) + 1)
                samples.append(a + np.linspace(0, 1, n)[:, None] * (b - a))
        samples = np.vstack(samples)
        sample_r = np.array([self.vessel_radius(x) for x in samples])
        _, nearest_sample = cKDTree(samples * self.spacing).query(nearest * self.spacing)
        local_r = sample_r[nearest_sample]
        bad = dist > (1.0 + self.settings.protrusion_tolerance) * local_r + self.h_max
        if not bad.any():
            return 0
        grid = np.zeros(sub.shape, bool)
        grid[tuple((coords[bad] - lo).T)] = True
        labels, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
        return int(np.bincount(labels.ravel())[1:].max()) if n else 0

    # ---- full detection ----
    def detect(self):
        """Return (accepted models, diagnostics)."""
        cells = np.rint(self.X).astype(np.int64)
        _, first = np.unique(cells, axis=0, return_index=True)
        candidates = np.sort(first)
        passing, failing = [], []
        counts = {}
        for node in candidates:
            status, info = self.evaluate(self.X[node])
            counts[status] = counts.get(status, 0) + 1
            if status == 'not_a_fork':
                continue
            if status != 'ok':
                failing.append((self.X[node], status, info['core']))
                continue
            centre, rms = self.fit_centre(self.X[node], info)
            passing.append((centre, rms, info['core'], int(node)))

        # Group fork-like candidates by position (fitted centre for passing ones).
        points = [p[0] for p in passing] + [f[0] for f in failing]
        reach = [p[2] for p in passing] + [f[2] for f in failing]
        groups = []
        if points:
            pts_mm = np.array(points) * self.spacing
            tree = cKDTree(pts_mm)
            pairs = tree.query_pairs(max(reach))
            rows = [i for i, j in pairs if np.linalg.norm(pts_mm[i] - pts_mm[j]) <= min(reach[i], reach[j])]
            cols = [j for i, j in pairs if np.linalg.norm(pts_mm[i] - pts_mm[j]) <= min(reach[i], reach[j])]
            g = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(points), len(points)))
            n, labels = csgraph.connected_components(g, directed=False)
            groups = [np.flatnonzero(labels == k) for k in range(n)]

        accepted, skipped = [], []
        n_pass = len(passing)
        # Groups with a passing candidate first; a failing-only group inside the
        # boundary of one of those is the same junction and is not reported again.
        groups.sort(key=lambda members: (not np.any(members < n_pass), int(members.min())))
        claimed = []
        absorbed = 0
        for members in groups:
            ok = sorted((passing[i] for i in members if i < n_pass), key=lambda p: (p[1], p[3]))
            bad = [failing[i - n_pass] for i in members if i >= n_pass]
            where = (ok[0][0] if ok else bad[0][0])
            if not ok:
                inside = [np.linalg.norm((np.asarray(f[0]) - c) * self.spacing) <= b
                          for f in bad for c, b in claimed]
                if any(inside):
                    absorbed += 1
                    continue
                reasons = {}
                for _, status, _ in bad:
                    reasons[status] = reasons.get(status, 0) + 1
                reason = max(sorted(reasons), key=lambda k: reasons[k])
                skipped.append(dict(centre=where, reason=reason))
                continue
            # Consensus junction: the medoid of the fitted centres. Most fits agree;
            # a few hit the fit bound. Require half of them near the medoid.
            centres_mm = np.array([p[0] for p in ok]) * self.spacing
            pairwise = np.linalg.norm(centres_mm[:, None] - centres_mm[None], axis=2)
            medoid = int(np.argmin(pairwise.sum(axis=1)))
            near = pairwise[medoid] <= 0.5 * ok[medoid][2]
            where = ok[medoid][0]
            claimed.append((np.asarray(where), self.radii(self.vessel_radius(np.asarray(where)))[1]))
            if near.sum() < 0.5 * len(ok):
                skipped.append(dict(centre=where, reason='unstable_junction_centre'))
                continue
            order = np.argsort(pairwise[medoid], kind='stable')
            trials = [ok[k] for k in order if near[k]][:5]
            reason, model = 'fitted_centre_failed_checks', None
            for centre, rms, _, _ in trials:
                status, info = self.evaluate(centre)
                if status != 'ok':
                    reason = 'fitted_centre_' + status
                    continue
                v = tuple(np.clip(np.rint(centre).astype(int), 0, np.array(self.mask.shape) - 1))
                if not self.mask[v]:
                    reason = 'centre_outside_mask'
                    continue
                arms, straight = self.build_guide(centre, info)
                if arms is None:
                    reason = 'arm_guide_leaves_mask'
                    continue
                model = ForkModel(centre=np.asarray(centre, float), radius_mm=info['R'], core_mm=info['core'],
                                  boundary_mm=info['boundary'], shell_mm=info['shell'], arms=arms,
                                  straight=straight, residual_mm=rms)
                size = self.protrusion(model)
                if size >= self.settings.protrusion_min_voxels:
                    reason, model = 'unexplained_mask_protrusion', None
                    continue
                break
            if model is None:
                skipped.append(dict(centre=where, reason=reason))
            else:
                accepted.append(model)

        # Overlapping fork regions are ambiguous: skip both.
        keep = np.ones(len(accepted), bool)
        for i in range(len(accepted)):
            for j in range(i + 1, len(accepted)):
                d = np.linalg.norm((accepted[i].centre - accepted[j].centre) * self.spacing)
                if d < accepted[i].boundary_mm + accepted[j].boundary_mm:
                    keep[i] = keep[j] = False
        for model, k in zip(accepted, keep):
            if not k:
                skipped.append(dict(centre=model.centre, reason='overlapping_fork_regions'))
        accepted = [m for m, k in zip(accepted, keep) if k]

        reasons = {}
        for s in skipped:
            reasons[s['reason']] = reasons.get(s['reason'], 0) + 1
        diagnostics = dict(
            candidates=int(len(candidates)), candidate_status=counts,
            accepted=len(accepted), skipped=len(skipped), skip_reasons=reasons,
            fragments_absorbed=absorbed,
            accepted_forks=[describe(m) for m in accepted],
            skipped_forks=[dict(centre_voxel=[round(float(v), 3) for v in s['centre']], reason=s['reason'])
                           for s in skipped],
        )
        return accepted, diagnostics


def describe(model: ForkModel) -> dict:
    """JSON-ready summary of one accepted fork."""
    return dict(
        centre_voxel=[round(float(v), 3) for v in model.centre],
        radius_mm=round(model.radius_mm, 4), core_mm=round(model.core_mm, 4),
        boundary_mm=round(model.boundary_mm, 4), shell_mm=round(model.shell_mm, 4),
        arms=len(model.arms), straight_arms=int(sum(model.straight)),
        arm_points=[int(len(a)) for a in model.arms], residual_mm=round(model.residual_mm, 4),
    )


def fork_geometry(X, models, spacing):
    """Per-node fork weight a_i, nearest arm point, arm tangent and exactness flag.

    Computed from the current coordinates and then held fixed for one linear
    solve. Nodes outside every fork get a_i = 0.
    """
    X = np.asarray(X, dtype=float)
    s = np.asarray(spacing, dtype=float)
    n = len(X)
    a = np.zeros(n)
    target = X.copy()
    tangent = np.zeros((n, 3))
    interior = np.zeros(n, bool)
    for model in models:
        r = np.linalg.norm((X - model.centre) * s, axis=1)
        local = np.flatnonzero(r < model.boundary_mm)
        if not len(local):
            continue
        w = taper(r[local], model.core_mm, model.boundary_mm)
        take = w > a[local]
        local, w = local[take], w[take]
        if not len(local):
            continue
        nearest, _, t, inner = project_to_segments(X[local], model.segments, s)
        a[local], target[local], tangent[local], interior[local] = w, nearest, t, inner
    return a, target, tangent, interior


def fork_blocks(a, target, tangent, interior, X, spacing, lam):
    """3x3 per-node matrices M_i and offsets for the fork term in voxel unknowns.

    For a node whose nearest arm point lies inside a segment, the quadratic is
    the exact squared mm distance to that segment's line, so the node may slide
    along the arm. At a segment end (the junction) it is the squared distance
    to the point. Returns (rows, cols, vals) for the 3N system and the gradient
    offset M_i (X_i - P_i).
    """
    s = np.asarray(spacing, dtype=float)
    active = np.flatnonzero(a > 0)
    Q = np.repeat(np.eye(3)[None], len(active), axis=0)
    inner = interior[active]
    t = tangent[active][inner]
    Q[inner] -= t[:, :, None] * t[:, None, :]
    S = np.diag(s)
    M = lam * a[active, None, None] * (S @ Q @ S)
    offset = np.zeros((len(X), 3))
    offset[active] = np.einsum('nij,nj->ni', M, X[active] - target[active])
    return active, M, offset
