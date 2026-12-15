"""Foreground-guided graph refinement with fixed 26/6 digital topology.

Sequential simple-point deletion preserves the foreground's topology. The
26-neighbour graph of the surviving voxels still has filled triangles; removing
those relations over GF(2) leaves exactly the foreground's independent tunnels,
with their correspondence to the mask intact (not just the same cycle count).

Simple-point criterion: Bertrand's T26(foreground) = T6(background) = 1;
T6 counts components in N18 that touch a face neighbour of the deleted voxel.
See https://www.dgtal.org/doc/2.0/moduleDigitalTopology.html.
"""

import heapq
import time
from itertools import product

import numpy as np
from scipy import ndimage, sparse
from scipy.spatial import cKDTree

from .contraction import laplacian_graph_contraction
from .graph import compute_sparse_adjacency_matrix
from .objects import UnionFind
from .pruning import prune_terminal_twigs
from .utils import (
    _edge_voxels,
    _nonincident_intersection_pairs,
    _nonincident_intersections,
)


_FOREGROUND = ndimage.generate_binary_structure(3, 3)
_BACKGROUND = ndimage.generate_binary_structure(3, 1)
_N18 = ndimage.generate_binary_structure(3, 2)
_FACES = _BACKGROUND.copy()
_FACES[1, 1, 1] = False
_OFFSETS = np.array([p for p in product((-1, 0, 1), repeat=3) if p != (0, 0, 0)])


def foreground_topology(mask):
    """Return component, tunnel and cavity counts for closed foreground cubes."""
    mask = np.asarray(mask, dtype=bool)
    coordinates = np.argwhere(mask)
    components = ndimage.label(mask, _FOREGROUND)[1]
    cavities = ndimage.label(~np.pad(mask, 1), _BACKGROUND)[1] - 1
    if not len(coordinates):
        return 0, 0, 0

    def count_cells(offsets):
        points = np.concatenate([coordinates + offset for offset in offsets])
        return len(np.unique(points, axis=0))

    vertices = count_cells(list(product((0, 1), repeat=3)))
    edges = faces = 0
    for axis in range(3):
        # An edge varies along one axis; a face is perpendicular to one axis.
        edges += count_cells([p for p in product((0, 1), repeat=3) if p[axis] == 0])
        offset = np.zeros(3, dtype=int)
        offset[axis] = 1
        faces += count_cells([np.zeros(3, dtype=int), offset])
    euler = vertices - edges + faces - len(coordinates)
    return components, components + cavities - euler, cavities


def _is_simple(neighbourhood):
    """Test one deletion against the current, rather than a cached, neighbourhood."""
    foreground = neighbourhood.copy()
    foreground[1, 1, 1] = False
    if ndimage.label(foreground, _FOREGROUND)[1] != 1:
        return False
    background = ~neighbourhood & _N18
    background[1, 1, 1] = False
    labels, _ = ndimage.label(background, _BACKGROUND)
    touching = np.unique(labels[_FACES])
    return np.count_nonzero(touching) == 1


# Sparse guide guard (--sparse-guide-guard). A contracted node is dropped from the
# thinning tie-break when its fifth-nearest other node lies farther than
# sqrt(2) * min(spacing) (physical units) AND the mask EDT, in voxel units, exceeds
# _GUARD_THICK_EDT somewhere in the 5x5x5 voxel box around its rounded position.
_GUARD_NEIGHBOUR = 5
_GUARD_BOX = 5
_GUARD_THICK_EDT = 2.0
_GUARD_CHUNK = 4096


def filter_sparse_guides(guidance, edt, voxel_spacing, edt_offset=0):
    """Drop isolated contracted nodes that sit inside locally thick vessel.

    Parameters
    ----------
    guidance : (N, 3) array
        Contracted node coordinates in voxel units.
    edt : (D, H, W) array
        Euclidean distance transform of the foreground in voxel units. Voxel
        ``v`` of ``guidance`` space is ``edt[v + edt_offset]``.
    voxel_spacing : sequence of 3 floats
        Physical spacing per axis, used only for the neighbour distances.
    edt_offset : int, optional
        Index shift from guidance coordinates to ``edt`` indices.

    Returns
    -------
    kept : (M, 3) array
        Guide coordinates to use. The input itself when nothing is excluded or
        when every node would be excluded.
    stats : dict
        ``total``, ``sparse``, ``protected`` (sparse but locally thin, kept),
        ``excluded``, ``sparse_radius`` (physical units) and ``fallback``
        (None, or why the original guidance was kept).
    """
    guidance = np.asarray(guidance, dtype=float)
    spacing = np.asarray(voxel_spacing, dtype=float).reshape(-1)
    if spacing.shape != (3,) or not np.all(np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError('voxel_spacing must hold three finite positive values.')
    radius = float(np.sqrt(2.0) * spacing.min())
    stats = dict(total=int(len(guidance)), sparse=0, protected=0, excluded=0,
                 sparse_radius=radius, fallback=None)
    if len(guidance) <= _GUARD_NEIGHBOUR:
        stats['fallback'] = f'fewer than {_GUARD_NEIGHBOUR + 1} guide nodes'
        return guidance, stats
    physical = guidance * spacing
    # Column 0 is the node itself (or a duplicate of it, also at distance 0), so
    # column k is the k-th nearest other node either way.
    neighbour = cKDTree(physical).query(physical, _GUARD_NEIGHBOUR + 1)[0][:, _GUARD_NEIGHBOUR]
    sparse_nodes = np.flatnonzero(neighbour > radius)
    stats['sparse'] = int(len(sparse_nodes))
    if not len(sparse_nodes):
        return guidance, stats
    half = _GUARD_BOX // 2
    offsets = np.indices((_GUARD_BOX,) * 3).reshape(3, -1).T - half
    upper = np.asarray(edt.shape) - 1
    depth = np.empty(len(sparse_nodes))
    # Out-of-image box voxels are clipped to the border; they can only repeat
    # in-box voxels, so the maximum is unchanged.
    for start in range(0, len(sparse_nodes), _GUARD_CHUNK):
        chunk = sparse_nodes[start:start + _GUARD_CHUNK]
        centres = np.rint(guidance[chunk]).astype(int) + edt_offset
        boxes = np.clip(centres[:, None, :] + offsets, 0, upper)
        depth[start:start + len(chunk)] = edt[tuple(boxes.transpose(2, 0, 1))].max(axis=1)
    thick = depth > _GUARD_THICK_EDT
    stats['protected'] = int(np.count_nonzero(~thick))
    excluded = sparse_nodes[thick]
    if len(excluded) == len(guidance):
        stats['fallback'] = 'every guide node would be excluded'
        return guidance, stats
    stats['excluded'] = int(len(excluded))
    if not len(excluded):
        return guidance, stats
    keep = np.ones(len(guidance), dtype=bool)
    keep[excluded] = False
    return guidance[keep], stats


# Thinning removal priority (--thinning-edt-mode, --thinning-edt-sigma). With D the
# foreground EDT, D~ its Gaussian smoothing (sigma in voxels) and d_G the distance to
# the nearest guide node, voxels are removed in increasing order of
#   original: (D, -d_G);   tiebreak: (D, D~, -d_G);   smoothed: (D~, -d_G).
THINNING_EDT_MODES = ('original', 'tiebreak', 'smoothed')


def validate_thinning_edt(mode, sigma):
    """Check a thinning priority setting and return ``(mode, sigma)``.

    ``sigma`` comes back as a float for the smoothing modes and None for
    ``'original'``. The smoothing modes need a finite sigma > 0 (voxels);
    ``'original'`` takes no sigma.
    """
    if not isinstance(mode, str) or mode not in THINNING_EDT_MODES:
        raise ValueError(
            f"thinning_edt_mode must be one of {', '.join(THINNING_EDT_MODES)}; got {mode!r}."
        )
    if mode == 'original':
        if sigma is not None:
            raise ValueError(
                "thinning_edt_sigma applies only to the 'tiebreak' and 'smoothed' thinning modes."
            )
        return mode, None
    if sigma is None:
        raise ValueError(f"thinning_edt_mode {mode!r} requires thinning_edt_sigma.")
    if isinstance(sigma, (bool, np.bool_)) or not isinstance(sigma, (int, float, np.integer, np.floating)):
        raise ValueError(f"thinning_edt_sigma must be a number; got {sigma!r}.")
    sigma = float(sigma)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"thinning_edt_sigma must be finite and > 0; got {sigma!r}.")
    return mode, sigma


def _thin_foreground(mask, guidance, sparse_guard=False, voxel_spacing=(1., 1., 1.),
                     diagnostics=None, edt_mode='original', edt_sigma=None, timing=None):
    """Peel simple voxels from the boundary inward, retaining curve endpoints.

    Removal order is the foreground EDT, ties broken by distance to the nearest
    guide node. With ``sparse_guard``, that distance ignores the nodes
    ``filter_sparse_guides`` excludes; its counts go into ``diagnostics``.
    ``edt_mode`` and ``edt_sigma`` select the priority (see THINNING_EDT_MODES);
    the guard always reads the raw EDT. ``timing``, if given, receives the mode,
    sigma and the smoothing and total thinning seconds.
    """
    edt_mode, edt_sigma = validate_thinning_edt(edt_mode, edt_sigma)
    thinning_started = time.perf_counter()
    work = np.pad(np.asarray(mask, dtype=bool), 1)
    coordinates = np.argwhere(work)
    distance = ndimage.distance_transform_edt(work)
    if sparse_guard:
        started = time.perf_counter()
        # The padded EDT equals the mask's own EDT shifted by one voxel.
        guidance, stats = filter_sparse_guides(guidance, distance, voxel_spacing, edt_offset=1)
        stats['seconds'] = time.perf_counter() - started
        if diagnostics is not None:
            diagnostics.update(stats)
    # The smoothing covers the whole padded EDT, background zeros included. It is
    # computed only after the guard has used the raw EDT; 'smoothed' then replaces
    # the raw EDT, so no second full-volume array is kept.
    smoothing_seconds = 0.0
    secondary = None
    if edt_mode != 'original':
        started = time.perf_counter()
        smoothed = ndimage.gaussian_filter(distance, sigma=edt_sigma)
        smoothing_seconds = time.perf_counter() - started
        if edt_mode == 'smoothed':
            distance = smoothed
        else:
            secondary = smoothed
        del smoothed
    guide_distance = cKDTree(guidance).query(coordinates - 1)[0]
    if secondary is None:
        priorities = {
            tuple(p): (float(distance[tuple(p)]), -float(np.round(d, 12)))
            for p, d in zip(coordinates, guide_distance)
        }
    else:
        priorities = {
            tuple(p): (
                float(distance[tuple(p)]),
                round(float(secondary[tuple(p)]), 10),
                -float(np.round(d, 12)),
            )
            for p, d in zip(coordinates, guide_distance)
        }
    del distance, secondary
    queue = [(priorities[tuple(p)], tuple(p)) for p in coordinates]
    heapq.heapify(queue)
    queued = set(priorities)
    while queue:
        _, p = heapq.heappop(queue)
        queued.remove(p)
        if not work[p]:
            continue
        patch = work[tuple(slice(v - 1, v + 2) for v in p)]
        # A curve tip may be simple but deleting it shortens a branch.
        if np.count_nonzero(patch) <= 2 or not _is_simple(patch):
            continue
        work[p] = False
        for neighbour in np.asarray(p) + _OFFSETS:
            q = tuple(neighbour)
            if work[q] and q not in queued:
                heapq.heappush(queue, (priorities[q], q))
                queued.add(q)
    if timing is not None:
        timing.update(
            mode=edt_mode, sigma=edt_sigma, smoothing_seconds=smoothing_seconds,
            thinning_seconds=time.perf_counter() - thinning_started,
        )
    return np.argwhere(work) - 1


def _insert_binary_row(row, basis):
    """Insert an independent GF(2) row, represented by a Python integer."""
    while row:
        pivot = row.bit_length() - 1
        if pivot not in basis:
            basis[pivot] = row
            return True
        row ^= basis[pivot]
    return False


def _tunnel_graph(coordinates):
    """Keep a forest plus independent cycles modulo filled voxel triangles.

    Pairwise touching axis-aligned voxel cubes have a common intersection.
    Consequently their nerve is the clique complex of the 26-neighbour graph.
    Its triangle boundaries generate all relations needed for first homology.
    Projection onto non-forest edges gives coordinates for the graph cycle space.
    Choosing a basis modulo these boundaries preserves each tunnel class.
    """
    adjacency = compute_sparse_adjacency_matrix(cKDTree(coordinates), 26)
    rows, cols = sparse.triu(adjacency, k=1).nonzero()
    edges = sorted(
        zip(rows.tolist(), cols.tolist()),
        key=lambda e: (np.sum((coordinates[e[0]] - coordinates[e[1]]) ** 2), e),
    )
    forest = UnionFind(len(coordinates))
    kept = []
    chords = {}
    for edge in edges:
        if forest.union(*edge)[0]:
            kept.append(edge)
        else:
            chords[edge] = len(chords)
    neighbours = [
        set(adjacency.indices[adjacency.indptr[i] : adjacency.indptr[i + 1]])
        for i in range(len(coordinates))
    ]
    boundaries = {}
    for u, v in edges:
        for w in sorted(neighbours[u] & neighbours[v]):
            if w <= v:
                continue
            row = 0
            for edge in ((u, v), (u, w), (v, w)):
                if edge in chords:
                    row ^= 1 << chords[edge]
            _insert_binary_row(row, boundaries)
    tunnels = len(chords) - len(boundaries)
    for edge, index in chords.items():
        if _insert_binary_row(1 << index, boundaries):
            kept.append(edge)
    return np.asarray(kept, dtype=int).reshape(-1, 2), tunnels


def _edges_leaving_foreground(coordinates, edges, mask):
    """Flag edges whose straight segment leaves the closed foreground voxel cubes."""
    edges = np.asarray(edges, dtype=int).reshape(-1, 2)
    start, end = coordinates[edges[:, 0]], coordinates[edges[:, 1]]
    # Fast certificate: every voxel of the box covering the segment is foreground.
    lower = np.ceil(np.minimum(start, end) - 0.5 - 1e-10).astype(int)
    upper = np.floor(np.maximum(start, end) + 0.5 + 1e-10).astype(int)
    small = np.all(upper - lower <= 2, axis=1)
    certified = small & np.all(lower >= 0, axis=1) & np.all(
        upper < np.asarray(mask.shape), axis=1
    )
    for offset in product(range(3), repeat=3):
        voxel = lower + np.asarray(offset)
        inside_box = np.all(voxel <= upper, axis=1) & certified
        clipped = np.clip(voxel, 0, np.asarray(mask.shape) - 1)
        certified &= ~inside_box | mask[tuple(clipped.T)]
    leaving = np.zeros(len(edges), dtype=bool)
    for index in np.flatnonzero(~certified):
        try:
            _edge_voxels(start[index], end[index], mask.shape, mask)
        except ValueError:
            leaving[index] = True
    return leaving


_PIN_WEIGHT = 1e3
# Default retention weights of the second fit (--fit_w_H, --fit_w_H_medial), tuned on
# synthetic trees F01-F12 (odd cases for tuning, even cases held out) against the
# generating centreline; see
# tests/test_output/flow_fitting_20261106/run_20261106_161705/RESULTS.md. Contraction
# keeps its own w_H and medial boost; the other free flow settings are shared with it.
DEFAULT_FIT_W_H = 0.16
DEFAULT_FIT_W_H_MEDIAL = 3.0


def _repair_step(previous, proposed, edges, mask):
    """Return nodes to their previous positions until no edge leaves or crosses.

    Both ends of every offending edge go back, repeatedly. A valid previous state
    guarantees termination, since reverting everything restores it.
    """
    accepted = np.array(proposed, dtype=float)
    reverted = np.zeros(len(accepted), dtype=bool)
    check = np.arange(len(edges))
    while True:
        bad = check[_edges_leaving_foreground(accepted, edges[check], mask)]
        if not len(bad):
            crossing = {index for pair in _nonincident_intersection_pairs(
                accepted, edges, np.ones(3)) for index in pair}
            if not crossing:
                break
            bad = np.fromiter(crossing, dtype=int)
        nodes = np.unique(edges[bad])
        fresh = nodes[~reverted[nodes]]
        if not len(fresh):
            raise RuntimeError('Flow fitting could not restore a valid step.')
        accepted[fresh] = previous[fresh]
        reverted[fresh] = True
        # Only edges touching a reverted node changed since the last in-mask check.
        check = np.flatnonzero(np.any(np.isin(edges, fresh), axis=1))
    return accepted, int(reverted.sum())


def _flow_fit_graph(coordinates, edges, mask, flow_settings=None, pin_weight=_PIN_WEIGHT):
    """Smooth an extracted graph with the contraction flow, keeping its edges.

    Runs the Laplacian contraction on the graph with EDT retention, the anisotropic
    Laplacian and containment on, and merging off. Endpoints and junctions keep their positions through a very large
    retention weight; the direct LU solver is always used because CG does not
    converge with weights this large. After each step, both ends of any edge leaving the
    foreground, or crossing another edge, return to their previous accepted positions,
    repeatedly, so every accepted step keeps all nodes and edges inside the
    foreground cubes and free of crossings.
    Returns voxel coordinates, unchanged edges, and diagnostics.
    """
    reference = np.asarray(coordinates, dtype=float).copy()
    edges = np.asarray(edges, dtype=int).reshape(-1, 2).copy()
    mask = np.asarray(mask, dtype=bool)
    settings = dict(flow_settings or {})
    forced = {'use_edt', 'use_anisotropic', 'enforce_containment', 'min_edge_length',
              'provisional', 'anchor_scale', 'step_repair', 'binary_segmentation',
              'solver'}
    if forced & set(settings):
        raise ValueError(f'flow_settings cannot set {sorted(forced & set(settings))}.')
    if not np.isfinite(pin_weight) or pin_weight < 1:
        raise ValueError('pin_weight must be finite and >= 1.')
    diagnostics = {'steps': 0, 'repaired_nodes': 0, 'max_pinned_drift': 0.,
                   'pin_weight': float(pin_weight)}
    degree = np.bincount(edges.ravel(), minlength=len(reference))
    if not len(edges) or not np.any(degree == 2):
        return reference, edges, diagnostics
    if _nonincident_intersections(reference, edges, np.ones(3)):
        raise ValueError('Initial graph contains an unintended intersection.')
    if np.any(_edges_leaving_foreground(reference, edges, mask)):
        raise ValueError('Initial graph leaves the foreground mask.')
    n_vertices = len(reference)
    adjacency = sparse.csr_matrix(
        (np.ones(2 * len(edges), dtype=bool),
         (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
        shape=(n_vertices, n_vertices),
    )
    anchor_scale = np.where(degree == 2, 1., float(pin_weight))

    def repair(previous, proposed):
        accepted, count = _repair_step(previous, proposed, edges, mask)
        diagnostics['steps'] += 1
        diagnostics['repaired_nodes'] += count
        return accepted, count

    output, output_adjacency = laplacian_graph_contraction(
        reference, adjacency, binary_segmentation=mask, use_edt=True,
        use_anisotropic=True, enforce_containment=True, min_edge_length=0.,
        provisional=True, anchor_scale=anchor_scale,
        step_repair=repair, solver='LU', **settings,
    )
    if len(output) != n_vertices or (output_adjacency != adjacency).nnz:
        raise RuntimeError('Flow fitting changed the graph structure.')
    if np.any(_edges_leaving_foreground(output, edges, mask)):
        raise RuntimeError('Flow fitting left the foreground mask.')
    if _nonincident_intersections(output, edges, np.ones(3)):
        raise RuntimeError('Flow fitting introduced an intersection.')
    pinned = degree != 2
    if np.any(pinned):
        diagnostics['max_pinned_drift'] = float(
            np.max(np.linalg.norm(output[pinned] - reference[pinned], axis=1))
        )
    return output, edges, diagnostics


def refine_graph(
    mask,
    contracted_coordinates,
    return_paths=False,
    *,
    voxel_spacing=(1., 1., 1.),
    second_fitting=True,
    auto_prune=False,
    flow_settings=None,
    sparse_guide_guard=False,
    guide_diagnostics=None,
    thinning_edt_mode='original',
    thinning_edt_sigma=None,
):
    """Extract a graph with every foreground tunnel and optionally fit its geometry.

    Parameters
    ----------
    mask : (D, H, W) array
        Original foreground, interpreted with fixed 26-connectivity.
    contracted_coordinates : (N, 3) array
        Laplacian contraction result in the mask's voxel coordinate system.
        Guides which medial voxels survive; never determines tunnel removal.
    return_paths : bool, optional
        Also return reference voxels and the retained edge polylines for export.
    voxel_spacing : tuple of float, optional
        Axis spacing for optional pruning. The flow fit uses voxel units.
    auto_prune : bool, optional
        Prune covered terminal twigs on the digital skeleton before fitting.
    second_fitting : bool, optional
        Smooth degree-two node positions with the contraction flow; endpoints
        and junctions are held by a very large retention weight. Every extracted
        skeleton node is kept either way, joined by straight edges; without
        fitting, nodes stay at their voxel centres. Default is True.
    flow_settings : dict, optional
        Contraction keyword arguments for the fit: w_L, w_H_base, w_H_medial,
        beta_edt, tol, tol_mean_drift, max_iter and local_pca_hops. EDT retention,
        the anisotropic Laplacian and containment are always on, merging always
        off and the solver always LU. Unset values use the contraction defaults.
    sparse_guide_guard : bool, optional
        Ignore isolated contracted nodes inside locally thick vessel when breaking
        equal-EDT ties during thinning (see ``filter_sparse_guides``). The input
        coordinates are not changed. Default False.
    guide_diagnostics : dict, optional
        Filled with the guard's counts when ``sparse_guide_guard`` is set.
    thinning_edt_mode : {'original', 'tiebreak', 'smoothed'}, optional
        Thinning removal priority. 'original' (default) removes voxels by the
        foreground EDT, then by negative distance to the nearest guide node.
        'tiebreak' inserts the Gaussian-smoothed EDT as a second key; 'smoothed'
        uses the smoothed EDT in place of the EDT. The guard, pruning and the
        second fit always use the unsmoothed EDT.
    thinning_edt_sigma : float, optional
        Gaussian sigma in voxels; required (finite, > 0) for the smoothing modes
        and not allowed for 'original'.

    Returns
    -------
    coordinates : (M, 3) array
        Refined graph coordinates in voxel units.
    adjacency : sparse.csr_matrix
        Symmetric adjacency with no redundant independent cycles.
    reference_voxels : (K, 3) array, optional
        Topology-preserving digital skeleton, returned when return_paths is True.
    edge_paths : dict, optional
        Straight edge paths keyed by sorted node-index pairs, returned when
        return_paths is True; each path holds only its two end nodes.
    """
    thinning_edt_mode, thinning_edt_sigma = validate_thinning_edt(thinning_edt_mode, thinning_edt_sigma)
    mask = np.asarray(mask, dtype=bool)
    guidance = np.asarray(contracted_coordinates, dtype=float)
    if mask.ndim != 3 or not np.any(mask):
        raise ValueError('Refinement requires a nonempty 3D foreground mask.')
    if (
        guidance.ndim != 2
        or guidance.shape[1] != 3
        or not len(guidance)
        or not np.all(np.isfinite(guidance))
    ):
        raise ValueError(
            'Contracted coordinates must be a finite nonempty (N, 3) array.'
        )
    # A curve graph cannot represent an enclosed three-dimensional cavity.
    expected_components, expected_tunnels, cavities = foreground_topology(mask)
    if cavities:
        raise ValueError(
            'Foreground contains enclosed cavities; a curve graph cannot preserve their topology.'
        )
    timing = {}
    thin_options = dict(edt_mode=thinning_edt_mode, edt_sigma=thinning_edt_sigma, timing=timing)
    if sparse_guide_guard:
        stats = {}
        coordinates = _thin_foreground(
            mask, guidance, sparse_guard=True, voxel_spacing=voxel_spacing,
            diagnostics=stats, **thin_options,
        ).astype(float)
        if guide_diagnostics is not None:
            guide_diagnostics.update(stats)
        print(
            f"Sparse guide guard: {stats['total']} guide nodes, {stats['sparse']} sparse, "
            f"{stats['protected']} protected, {stats['excluded']} excluded"
            + (f" (fallback: {stats['fallback']})" if stats['fallback'] else '') + '.'
        )
    else:
        coordinates = _thin_foreground(mask, guidance, **thin_options).astype(float)
    thinned_voxels = len(coordinates)
    reference_voxels = coordinates.astype(int)
    edges, tunnels = _tunnel_graph(coordinates)
    prune_seconds = fit_seconds = 0.0
    if auto_prune:
        started = time.perf_counter()
        coordinates, edges = prune_terminal_twigs(
            mask, reference_voxels, edges, voxel_spacing, _is_simple
        )
        prune_seconds = time.perf_counter() - started
        reference_voxels = coordinates
        coordinates = coordinates.astype(float)
    print(
        f"Thinning priority: mode {timing['mode']}, sigma "
        + ('none' if timing['sigma'] is None else f"{timing['sigma']:g}")
        + f"; {thinned_voxels} voxels after thinning, {len(reference_voxels)} after pruning; "
        f"EDT smoothing {timing['smoothing_seconds']:.3f} s, thinning {timing['thinning_seconds']:.3f} s, "
        f"auto-prune {prune_seconds:.3f} s."
    )
    if second_fitting:
        started = time.perf_counter()
        # Fitting moves node positions only; it never changes the edge set.
        coordinates, edges, diagnostics = _flow_fit_graph(
            coordinates, edges, mask, flow_settings
        )
        fit_seconds = time.perf_counter() - started
        print(
            f"Flow fit: {diagnostics['steps']} steps; "
            f"{diagnostics['repaired_nodes']} node moves repaired; "
            f"pin weight {diagnostics['pin_weight']:g}, max endpoint/junction "
            f"drift {diagnostics['max_pinned_drift']:.3g} voxels; {fit_seconds:.3f} s."
        )
    else:
        print('Second fitting disabled; keeping voxel-centre node positions.')
    # Keep every extracted skeleton node; each edge is its own straight path.
    edges = np.asarray(sorted(map(tuple, edges.tolist())), dtype=int).reshape(-1, 2)
    paths = {(int(u), int(v)): coordinates[[u, v]] for u, v in edges}
    for (u, v), path in paths.items():
        if (not np.array_equal(path[0], coordinates[u])
                or not np.array_equal(path[-1], coordinates[v])):
            raise RuntimeError('Refinement edge path endpoints are inconsistent.')
        for start, end in zip(path[:-1], path[1:]):
            _edge_voxels(start, end, mask.shape, mask)
    if len(edges):
        rows = np.concatenate((edges[:, 0], edges[:, 1]))
        cols = np.concatenate((edges[:, 1], edges[:, 0]))
    else:
        rows = cols = np.array([], dtype=int)
    adjacency = sparse.csr_matrix(
        (np.ones(len(rows), dtype=bool), (rows, cols)),
        shape=(len(coordinates), len(coordinates)),
    )
    components = sparse.csgraph.connected_components(adjacency, directed=False)[0]
    if (
        components != expected_components
        or tunnels != expected_tunnels
        or len(edges) - len(coordinates) + components != expected_tunnels
    ):
        raise RuntimeError('Refinement failed its foreground topology checks.')
    print(
        f'Refined graph: {len(coordinates)} nodes, {len(edges)} edges, '
        f'{components} components, {tunnels} independent tunnels preserved.'
    )
    if return_paths:
        return coordinates, adjacency, reference_voxels, paths
    return coordinates, adjacency
