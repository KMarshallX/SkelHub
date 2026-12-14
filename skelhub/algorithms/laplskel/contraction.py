"""Laplacian graph contraction algorithm."""

import warnings

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import cg, spsolve
from scipy.spatial import cKDTree

from .forks import ForkDetector, fork_blocks, fork_geometry, fork_lambda
from .graph import compute_laplacian_matrix
from .medial import compute_medialness
from .objects import UnionFind


def edge_collapse_decimation(
    X, adjacency_matrix, min_edge_length, medialness=None, w_H_medial=1.0
):
    """
    Perform structural decimation (E-collapse).

    Merge short edges to reduce crowding, bounding each complete cluster by
    min_edge_length. This intermediate operation does not certify foreground
    topology; the workflow's final foreground-guided refinement does that.

    When medialness scores are supplied, merged coordinates are averaged with
    medial weighting so the surviving vertex is drawn toward the most medial of its
    members rather than to their unweighted centroid, and the surviving vertex
    inherits the highest score among them.

    Parameters
    ----------
    X : numpy.ndarray
        An (N, 3) float array containing the 3D spatial coordinates of the
        graph's vertices, where N is the number of vertices.
    adjacency_matrix : scipy.sparse.spmatrix
        A square, sparse adjacency matrix (e.g., CSR or COO format) of shape (N, N)
        representing the structural connectivity between nodes.
    min_edge_length : float
        Maximum bounding-box diagonal of a merged cluster, in voxel units.
    medialness : numpy.ndarray, optional
        An (N,) array of medialness scores in [0, 1] used to weight merged coordinates.
        Default is None, which averages merged coordinates uniformly.
    w_H_medial : float, optional
        The medial retention boost whose profile also weights merged coordinates.
        A value of 1.0 reproduces uniform averaging exactly. Default is 1.0.

    Returns
    -------
    new_X : numpy.ndarray
        A (M, 3) float array containing the updated spatial coordinates of the remaining
        M unique vertices after simplification.
    new_adj : scipy.sparse.csr_matrix
        A simplified sparse CSR adjacency matrix of shape (M, M) with self-loops
        and duplicate edges removed.
    new_medialness : numpy.ndarray or None
        An (M,) array of inherited medialness scores, or None when `medialness`
        was not supplied.
    """
    n_vertices = X.shape[0]
    rows, cols = adjacency_matrix.nonzero()

    # Only process upper triangle of the symmetric matrix (unique undirected edges)
    edge_mask = rows < cols
    u_nodes = rows[edge_mask]
    v_nodes = cols[edge_mask]

    # Calculate Euclidean distances for all unique edges at once
    edge_dists = np.linalg.norm(X[u_nodes] - X[v_nodes], axis=1)

    # Filter edges that are shorter than the threshold
    collapse_mask = edge_dists < min_edge_length
    short_u = u_nodes[collapse_mask]
    short_v = v_nodes[collapse_mask]

    uf = UnionFind(n_vertices)

    # Medial vertices carry more weight into a merge, so the surviving position sits
    # nearer the inscribed-sphere centre instead of the plain centroid. Unit boost
    # leaves every weight at one, which is exactly uniform averaging.
    if medialness is None:
        merge_weights = np.ones(n_vertices, dtype=float)
    else:
        merge_weights = float(w_H_medial) ** np.asarray(medialness, dtype=float)

    # Track merged positions without mutating X during the loop
    # We maintain running coordinate sums and vertex weights for each root
    coord_sums = X * merge_weights[:, None]
    weight_sums = merge_weights.copy()

    # Bound whole clusters, not just individual links in a potentially long chain.
    lower_bounds = X.copy()
    upper_bounds = X.copy()
    for edge_index in np.argsort(edge_dists[collapse_mask], kind='stable'):
        u, v = short_u[edge_index], short_v[edge_index]
        root_u, root_v = uf.find(u), uf.find(v)
        lower = np.minimum(lower_bounds[root_u], lower_bounds[root_v])
        upper = np.maximum(upper_bounds[root_u], upper_bounds[root_v])
        if np.linalg.norm(upper - lower) >= min_edge_length:
            continue
        merged, root_u, root_v = uf.union(u, v)
        if merged:
            # Accumulate positions into the new combined root
            coord_sums[root_u] += coord_sums[root_v]
            weight_sums[root_u] += weight_sums[root_v]
            lower_bounds[root_u] = lower
            upper_bounds[root_u] = upper

    # Resolve final root assignments for every vertex
    final_roots = np.array([uf.find(i) for i in range(n_vertices)])

    # Compute averaged coordinates for each root
    unique_roots, inverse_indices = np.unique(final_roots, return_inverse=True)
    new_X = coord_sums[unique_roots] / weight_sums[unique_roots][:, None]

    # Each surviving vertex keeps the highest medialness among its merged members
    new_medialness = None
    if medialness is not None:
        new_medialness = np.zeros(len(unique_roots), dtype=float)
        np.maximum.at(new_medialness, inverse_indices, medialness)

    # Rebuild the simplified adjacency matrix using remapped indices
    new_rows = inverse_indices[rows]
    new_cols = inverse_indices[cols]

    # Remove self-loops
    valid_mask = new_rows != new_cols
    new_rows = new_rows[valid_mask]
    new_cols = new_cols[valid_mask]

    new_data = np.ones(len(new_rows), dtype=bool)
    new_adj = sparse.csr_matrix(
        (new_data, (new_rows, new_cols)), shape=(len(unique_roots), len(unique_roots))
    )

    return new_X, new_adj, new_medialness


def _project_escaped_nodes(points, foreground_tree):
    """Snap points outside closed foreground voxel cubes to nearest centres."""
    if not np.all(np.isfinite(points)):
        raise ValueError('Containment requires finite node coordinates.')

    # The nearest centre under the maximum-coordinate distance identifies cube
    # membership, including face, edge and corner contacts.
    cube_distances, _ = foreground_tree.query(points, p=np.inf, eps=0)
    escaped = cube_distances > 0.5 + 1e-9
    count = int(np.count_nonzero(escaped))
    if not count:
        return points, 0

    projected = points.copy()
    _, nearest = foreground_tree.query(points[escaped], p=2, eps=0)
    projected[escaped] = foreground_tree.data[nearest]
    return projected, count


def edt_retention_multiplier(node_distances, beta_edt, delta, fork_a=None):
    """Low-EDT multiplier of the retention weight, before squaring.

    Legacy: ``exp(beta / (d + delta))``. With fork weights ``a`` it is
    ``exp((1 - a) * beta / (d + delta))``: exactly 1 at ``a = 1`` and the legacy
    value at ``a = 0``.
    """
    if fork_a is None:
        return np.exp(beta_edt / (node_distances + delta))
    return np.exp((1.0 - fork_a) * beta_edt / (node_distances + delta))


def _solve_with_fork_term(A, B, active, M, offset, solver):
    """Solve the step with the fork term, which couples the three axes.

    The unknowns are stacked axis by axis. Off the fork nodes the system is the
    legacy one on every axis. LU uses SuperLU; CG and AMGCG use conjugate
    gradients with a Jacobi preconditioner, since the fork blocks make the
    diagonal uneven. Returns the (N, 3) displacement and whether it converged.
    """
    n = A.shape[0]
    base = sparse.kron(sparse.identity(3, format='csr'), A, format='csr')
    axes = np.arange(3)
    rows = axes[None, :, None] * n + active[:, None, None]
    cols = axes[None, None, :] * n + active[:, None, None]
    rows, cols = np.broadcast_to(rows, M.shape), np.broadcast_to(cols, M.shape)
    fork = sparse.coo_matrix((M.ravel(), (rows.ravel(), cols.ravel())), shape=(3 * n, 3 * n))
    system = (base + fork).tocsr()
    rhs = (B - offset).T.ravel()
    if solver == 'LU':
        return spsolve(system.tocsc(), rhs).reshape(3, n).T, True
    preconditioner = sparse.diags(1.0 / system.diagonal(), format='csr')
    sol, info = cg(system, rhs, x0=np.zeros(3 * n), M=preconditioner, rtol=1e-6, maxiter=500)
    if info != 0:
        warnings.warn(
            f'CG did not converge on the fork-coupled step (info={info}); the '
            'contraction step may be inaccurate.',
            RuntimeWarning,
            stacklevel=3,
        )
    return sol.reshape(3, n).T, info == 0


def laplacian_graph_contraction(
    X_init,
    adj_init,
    binary_segmentation=None,
    use_edt=True,
    use_anisotropic=True,
    enforce_containment=False,
    w_L=0.5,
    w_H_base=0.5,
    w_H_medial=1.0,
    beta_edt=1.0,
    delta=0.5,
    max_iter=2000,
    tol=0.05,
    tol_mean_drift=0.0,
    decimate_ratio=0.93,
    min_edge_length=0.01,
    alpha_norm=1.5,
    alpha_tang=0.1,
    local_pca_hops=1,
    solver='CG',
    provisional=False,
    anchor_scale=None,
    step_repair=None,
    fork_objective=None,
    voxel_spacing=(1.0, 1.0, 1.0),
    fork_diagnostics=None,
):
    """
    Carry out Laplacian Flow Dynamics.

    It uses optimization using 3D Euclidean Distance Transform (EDT) to dynamically
    scale retention forces and optionally enforces hard-voxel mask boundary containment.

    Parameters
    ----------
    X_init : numpy.ndarray
        Initial 3D coordinates of the graph vertices as an (N, 3) array.
    adj_init : scipy.sparse.csr_matrix
        Boolean sparse adjacency matrix representing initial network connectivity of shape (N, N).
    binary_segmentation : numpy.ndarray, optional
        The binary segmentation mask volume used to calculate the EDT profile. Default is None.
    use_edt : bool, optional
        If True, enables the Euclidean Distance Transform boundary potential constraint to prevent
        implosive collapse beyond true anatomy boundaries. Default is True.
    use_anisotropic : bool, optional
        If True, applies directionally weighted affinity rules prioritizing cross-sectional
        radial contraction over structural longitudinal shrinkage. Default is True.
    enforce_containment : bool, optional
        If True, snaps nodes outside the continuous foreground voxel cubes to the
        nearest foreground voxel centre before and during contraction. Default is False.
    w_L : float, optional
        Contraction weight coefficient forcing nodes toward localized neighborhood geometric centers.
        Default is 0.5.
    w_H_base : float, optional
        The baseline structural positional anchor retention weight coefficient. Default is 0.5.
    w_H_medial : float, optional
        Multiplicative retention boost applied to nodes at or around inscribed-sphere
        centres, stacked on top of the baseline and EDT weights. The boost is raised to
        the power of each node's medialness score, so fully medial nodes receive the
        whole factor while boundary nodes receive none. A value of 1.0 disables the
        boost and reproduces the unweighted behaviour exactly. Must be >= 1.0.
        Default is 1.0.
    beta_edt : float, optional
        Scaling parameter modulate exponent behavior of the EDT boundary attraction potential.
        Default is 1.0.
    delta : float, optional
        A smoothing stabilizer parameter added to the denominator to avoid division-by-zero errors
        at exact boundary contours. Default is 0.5.
    max_iter : int, optional
        Maximum allowed iteration steps for the contraction flow solver. Default is 2000.
    tol : float, optional
        Maximum vertex displacement tolerance in voxel units. Contraction stops
        after three consecutive solved steps whose largest displacement is below
        it without structural changes. Also the small-step decimation threshold.
        Default is 0.05.
    tol_mean_drift : float, optional
        Mean vertex displacement tolerance in voxel units. Contraction also stops
        after three consecutive solved steps whose mean drift is below it without
        structural changes. Drift is measured after containment projection.
        Zero disables this test. Default is 0.0.
    decimate_ratio : float, optional
        Adaptive decimation threshold in (0, 1]. Drift is the mean node displacement
        after containment projection. Edge-collapse decimation runs once three
        consecutive drift ratios (current / previous) lie in [decimate_ratio, 1],
        i.e. on the fourth valid drift. Failed solves and zero drift clear the ratio
        history, and every decimation attempt resets it. Small-step and final-iteration
        decimation are unchanged. Default is 0.93.
    min_edge_length : float, optional
        The Euclidean spatial threshold criteria below which two connected nodes undergo structural merging.
        A nonpositive value disables merging and the adaptive trigger. Default is 0.01.
    alpha_norm : float, optional
        The normal/cross-sectional penalty parameter used during anisotropic calculation phases.
        Default is 1.5.
    alpha_tang : float, optional
        The tangential/longitudinal orientation penalty parameter used during anisotropic calculation phases.
        Default is 0.1.
    local_pca_hops : int, optional
        Number of graph hops included in each node's neighborhood when estimating
        local tangent directions. Default is 1.
    solver : ['LU', 'CG', 'AMGCG'], string, optional
        The solver to use to solve the linear system Ax = b. LU uses SuperLU, a direct
        solver, CG uses Conjugate Gradient (iterative solver), better for memory on big
        data, AMGCG constructs an Algebraic Multigrid (AMG) preconditioner before
        running CG, which makes it faster, but may require a tad more memory.
        Default is CG.
    provisional : bool, optional
        If True, treat ``max_iter`` as an intentional bounded contraction stage and
        do not warn when that stage ends before geometric convergence. Default is
        False. This does not change the numerical update or convergence test.
    anchor_scale : numpy.ndarray, optional
        An (N,) array of positive factors multiplying each node's retention weight,
        stacked on the baseline, EDT and medial weights. Requires a nonpositive
        `min_edge_length`, so node indices never change. Default is None.
    step_repair : callable, optional
        Called as ``step_repair(previous, proposed)`` after containment projection
        in every step; returns the accepted (N, 3) coordinates and the number of
        nodes it changed. Drift is measured after it. Requires a nonpositive
        `min_edge_length`. Default is None.
    fork_objective : ForkObjective, optional
        Fork-aware terms (see ``forks.py``). When its mode is not ``off``, the
        flow first runs unchanged until the usual stop test passes. Forks are
        then detected on that graph. If none is accepted the flow stops there,
        exactly as without this option. Otherwise the fork term and/or the local
        EDT relaxation are switched on and the flow continues until the stop test
        passes again and, for three consecutive steps, the mean drift of the
        fork nodes (a_i > 0) is also below `tol_mean_drift` (or the max-drift
        test uses `tol` when that is zero). Requires `binary_segmentation`.
        Default is None (off).
    voxel_spacing : tuple of float, optional
        Voxel spacing in mm, used only by `fork_objective`. Default (1, 1, 1).
    fork_diagnostics : dict, optional
        Filled in place with what the fork detector did. Default is None.

    Returns
    -------
    X : numpy.ndarray
        Contracted centerline coordinates as an (M, 3) matrix.
    adj : scipy.sparse.csr_matrix
        Decimated skeleton topology graph connectivity representation of shape (M, M).

    Raises
    ------
    ValueError
        If `w_H_medial` is smaller than 1.0, `decimate_ratio` is outside (0, 1],
        or `tol_mean_drift` is negative or non-finite.
    """
    if not np.isfinite(w_H_medial) or w_H_medial < 1.0:
        raise ValueError('w_H_medial must be finite and >= 1.0.')
    if solver not in ('CG', 'AMGCG', 'LU'):
        raise ValueError('solver must be CG, AMGCG, or LU.')
    if max_iter < 1:
        raise ValueError('max_iter must be positive.')
    if not np.isfinite(decimate_ratio) or not 0 < decimate_ratio <= 1:
        raise ValueError('decimate_ratio must be finite and in (0, 1].')
    if not np.isfinite(tol_mean_drift) or tol_mean_drift < 0:
        raise ValueError('tol_mean_drift must be finite and >= 0.')
    if (anchor_scale is not None or step_repair is not None) and min_edge_length > 0:
        raise ValueError('anchor_scale and step_repair require min_edge_length <= 0.')
    if anchor_scale is not None:
        anchor_scale = np.asarray(anchor_scale, dtype=float)
        if (anchor_scale.shape != (len(X_init),) or not np.all(np.isfinite(anchor_scale))
                or np.any(anchor_scale <= 0)):
            raise ValueError('anchor_scale must hold one positive finite value per node.')

    if fork_objective is not None and fork_objective.enabled and binary_segmentation is None:
        raise ValueError('fork_objective requires binary_segmentation.')
    fork_on = fork_objective is not None and fork_objective.enabled
    fork_models = None
    fork_lam = 0.0
    fork_report = fork_diagnostics if fork_diagnostics is not None else {}
    if fork_on:
        fork_lam = fork_lambda(fork_objective.weight, w_H_base, voxel_spacing)
        fork_report.update(
            mode=fork_objective.mode, weight=float(fork_objective.weight),
            lambda_per_mm2=fork_lam, activated=False, activation_iteration=None,
            post_activation_iterations=0, accepted=0, skipped=0,
        )

    X = X_init.copy().astype(float)
    adj = adj_init.copy()

    # Prepare containment and optional EDT guidance.
    edt_volume = None
    foreground_tree = None
    medialness = None

    needs_edt = use_edt or w_H_medial > 1.0

    if binary_segmentation is not None:
        if enforce_containment:
            foreground_centres = np.argwhere(binary_segmentation)
            if not len(foreground_centres):
                raise ValueError('Containment requires a nonempty foreground mask.')
            foreground_tree = cKDTree(foreground_centres)
            X, initial_count = _project_escaped_nodes(X, foreground_tree)
            if initial_count:
                print(f'Projected {initial_count} initial escaped nodes to foreground centres.')

        if needs_edt:
            print('Computing 3D EDT Map...')
            edt_volume = ndimage.distance_transform_edt(binary_segmentation)
        if w_H_medial > 1.0:
            medialness = compute_medialness(edt_volume, X)
    elif needs_edt or enforce_containment:
        print(
            'Warning: No segmentation mask provided. Falling back to classic approach.'
        )
        use_edt = False
        enforce_containment = False
        w_H_medial = 1.0

    edt_string = f' beta_edt (EDT scale factor)={beta_edt},' if use_edt else ''

    print(
        f'Starting contraction with {X.shape[0]} nodes \n\n'
        f'Params:\n'
        f' - w_L (\u03b1)={w_L}, w_H_base (\u03b2)={w_H_base}, tol (\u03b3)={tol},'
        f' tol_mean_drift={tol_mean_drift}, max_iter={max_iter},\n'
        f' -{edt_string} min_edge_length (collapse threshold)={min_edge_length}\n\n'
        f'Options:\n'
        f' - Anisotropic={use_anisotropic}\n'
        f' - EDT={use_edt}\n'
        f' - Medial Boost={w_H_medial if medialness is not None else False}\n'
        f' - Hard Containment={enforce_containment}\n'
        f' - Decimation ratio={decimate_ratio}\n'
    )

    stable_steps = 0
    mean_stable_steps = 0
    fork_stable_steps = 0
    previous_drift = None
    qualifying_ratios = []
    for i in range(max_iter):
        n_vertices = X.shape[0]

        # 1. Compute chosen Laplacian variant
        L = compute_laplacian_matrix(
            X,
            adj,
            use_anisotropic=use_anisotropic,
            alpha_norm=alpha_norm,
            alpha_tang=alpha_tang,
            local_pca_hops=local_pca_hops,
        )
        L_squared = L.T.dot(L)

        # 2. Extract localized retention matrix mapping
        max_pull = ''

        # Fork weights a_i and nearest arm points, held fixed for this solve.
        fork_a = None
        if fork_models:
            fork_a, fork_target, fork_tangent, fork_interior = fork_geometry(
                X, fork_models, voxel_spacing
            )

        if use_edt:
            # Find value of EDT_volume by trilinear interpolation of new coordinates.
            # map_coordinates expects shape (ndim, N), so pass X.T
            node_distances = ndimage.map_coordinates(
                edt_volume, X.T, order=1, mode='nearest'
            )

            # Prevent divide-by-zero/negative issues from interpolation near boundary
            node_distances = np.maximum(node_distances, 0.0)

            relax = fork_a if fork_a is not None and fork_objective.edt_relaxation else None
            w_H_per_node = w_H_base * edt_retention_multiplier(
                node_distances, beta_edt, delta, relax
            )
        else:
            w_H_per_node = np.full(n_vertices, w_H_base, dtype=float)

        if medialness is not None:
            # Raising the boost to the medialness score leaves boundary nodes at their
            # baseline weight while holding inscribed-sphere centres in place.
            w_H_per_node = w_H_per_node * (w_H_medial**medialness)

        if anchor_scale is not None:
            w_H_per_node = w_H_per_node * anchor_scale

        W_H_sq = sparse.diags(w_H_per_node**2, format='csr')

        if use_edt:
            max_pull = f' - Max EDT w_H Pull: {np.max(w_H_per_node):.4f}'
        elif medialness is not None:
            max_pull = f' - Max Medial w_H Pull: {np.max(w_H_per_node):.4f}'
        if fork_a is not None:
            max_pull += f' [Fork nodes: {int(np.count_nonzero(fork_a))}]'

        # 3. Solve Implicit Update System equations
        A = (w_L**2) * L_squared + W_H_sq
        # Solve for motion, so large anchors or coordinate offsets cannot make
        # CG accept the previous coordinates without taking an accurate step.
        B = -(w_L**2) * L.T.dot(L.dot(X - X.mean(axis=0)))
        step_solved = True

        # Select solver between LU, AMGCG, and CG.
        if solver == 'AMGCG':
            # Prepare fallback to CG if AMGCG cannot run due to too many voxels.
            try:
                import pyamg
            except ImportError:
                warnings.warn(
                    'PyAMG is unavailable; switching to CG.',
                    RuntimeWarning,
                    stacklevel=2,
                )
                solver = 'CG'

            if solver == 'AMGCG' and (
                A.indptr.dtype == np.int64 or A.indices.dtype == np.int64
            ):
                max_idx = max(A.shape[0], A.nnz)
                if max_idx <= np.iinfo(np.int32).max:
                    A = A.copy()
                    A.indptr = A.indptr.astype(np.int32)
                    A.indices = A.indices.astype(np.int32)
                else:
                    # NNZ or shape exceeds int32 max limit (pyAMG C++ extensions will fail)
                    warnings.warn(
                        'AMGCG does not support this matrix index range; switching '
                        'to CG.',
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    solver = 'CG'

        fork_step = (
            fork_a is not None and fork_objective.fork_term and np.any(fork_a > 0)
        )

        preconditioner = None
        if solver == 'AMGCG' and not fork_step:
            try:
                hierarchy = pyamg.ruge_stuben_solver(A)
                preconditioner = hierarchy.aspreconditioner(cycle='V')
            except (MemoryError, RuntimeError, TypeError, ValueError) as error:
                warnings.warn(
                    f'AMGCG setup failed ({error}); switching to CG.',
                    RuntimeWarning,
                    stacklevel=2,
                )
                solver = 'CG'

        if fork_step:
            active, M, offset = fork_blocks(
                fork_a, fork_target, fork_tangent, fork_interior, X,
                voxel_spacing, fork_lam,
            )
            motion, step_solved = _solve_with_fork_term(
                A, B, active, M, offset, solver
            )
            X_next = X + motion

        elif solver == 'LU':
            X_next = np.zeros_like(X)
            for dim in range(3):
                X_next[:, dim] = X[:, dim] + spsolve(A, B[:, dim])

        elif solver == 'AMGCG':
            X_next = np.zeros_like(X)
            for dim in range(3):
                sol, info = cg(
                    A,
                    B[:, dim],
                    x0=np.zeros(n_vertices),
                    M=preconditioner,
                    rtol=1e-6,
                    maxiter=500,
                )
                if info != 0:
                    step_solved = False
                    warnings.warn(
                        f'CG did not converge on axis {dim} (info={info}); the '
                        'contraction step may be inaccurate.',
                        RuntimeWarning,
                        stacklevel=2,
                    )
                X_next[:, dim] = X[:, dim] + sol

        elif solver == 'CG':
            X_next = np.zeros_like(X)
            for dim in range(3):
                sol, info = cg(
                    A, B[:, dim], x0=np.zeros(n_vertices), rtol=1e-6, maxiter=500
                )
                if info != 0:
                    step_solved = False
                    warnings.warn(
                        f'CG did not converge on axis {dim} (info={info}); the '
                        'contraction step may be inaccurate.',
                        RuntimeWarning,
                        stacklevel=2,
                    )
                X_next[:, dim] = X[:, dim] + sol

        if not np.all(np.isfinite(X_next)):
            raise RuntimeError('Contraction produced non-finite coordinates.')

        # 4. Project nodes that have left the continuous foreground cubes.
        if enforce_containment:
            X_next, escaped_count = _project_escaped_nodes(X_next, foreground_tree)
            if escaped_count:
                max_pull += f' [Projected: {escaped_count} escaped nodes to centres]'

        if step_repair is not None:
            X_next, repaired_count = step_repair(X, X_next)
            if repaired_count:
                max_pull += f' [Repaired: {repaired_count} nodes]'

        movements = np.linalg.norm(X_next - X, axis=1)
        displacement = np.mean(movements)
        max_displacement = np.max(movements)
        fork_settled = True
        if fork_a is not None:
            # Fork nodes are a small share of the graph, so the global drift can
            # fall below tolerance while they are still moving onto their arms.
            in_fork = fork_a > 0
            if np.any(in_fork):
                fork_drift = float(np.mean(movements[in_fork]))
                limit = tol_mean_drift if tol_mean_drift > 0 else tol
                fork_settled = step_solved and fork_drift < limit
                max_pull += f' [Fork mean drift: {fork_drift:.5f}]'
        X = X_next

        # Adaptive decimation waits for the mean drift to plateau. Neither side of a
        # ratio may come from a failed solve, and zero drift gives no ratio at all.
        ratio_string = ''
        if not step_solved or displacement == 0:
            previous_drift, qualifying_ratios = None, []
        else:
            if previous_drift is not None:
                ratio = displacement / previous_drift
                if decimate_ratio <= ratio <= 1:
                    qualifying_ratios.append(ratio)
                else:
                    qualifying_ratios = []
                ratio_string = (
                    f' - Drift Ratio: {ratio:.5f} (streak {len(qualifying_ratios)})'
                )
            previous_drift = displacement

        print(
            f'Iter {i + 1}/{max_iter} - Remaining Nodes: {X.shape[0]} - '
            f'Mean Drift: {displacement:.5f} - Max Drift: {max_displacement:.5f}'
            f'{ratio_string}{max_pull}'
        )

        small_step = max_displacement < tol and step_solved
        # Without a positive merge length no edge can collapse, so a plateau gives
        # adaptive decimation nothing to remove.
        triggers = {
            'adaptive': len(qualifying_ratios) >= 3 and min_edge_length > 0,
            'small-step': small_step,
            'final-iteration': i + 1 == max_iter,
        }
        if any(triggers.values()):
            reasons = ', '.join(name for name, hit in triggers.items() if hit)
            if triggers['adaptive']:
                reasons += ' - Ratios: ' + ', '.join(
                    f'{ratio:.5f}' for ratio in qualifying_ratios[-3:]
                )
            X, adj, medialness = edge_collapse_decimation(
                X, adj, min_edge_length, medialness=medialness, w_H_medial=w_H_medial
            )
            if enforce_containment:
                X, decimated_count = _project_escaped_nodes(X, foreground_tree)
                if decimated_count:
                    print(
                        f'Projected {decimated_count} escaped nodes after decimation '
                        'to foreground centres.'
                    )
            print(
                f'Decimation at iter {i + 1} [{reasons}] - Removed Nodes: '
                f'{n_vertices - X.shape[0]} - Remaining Nodes: {X.shape[0]}'
            )
            previous_drift, qualifying_ratios = None, []
        unchanged = len(X) == n_vertices
        stable_steps = stable_steps + 1 if small_step and unchanged else 0
        # A few snapped or sliding nodes can hold the maximum above tol long after
        # the bulk has settled, so a low mean drift is an alternative stop.
        small_mean = displacement < tol_mean_drift and step_solved
        mean_stable_steps = mean_stable_steps + 1 if small_mean and unchanged else 0
        fork_stable_steps = fork_stable_steps + 1 if fork_settled else 0
        if fork_models:
            fork_report['post_activation_iterations'] += 1
        if (stable_steps >= 3 or mean_stable_steps >= 3) and (not fork_models or fork_stable_steps >= 3):
            criteria = []
            if stable_steps >= 3:
                criteria.append(f'max drift < {tol}')
            if mean_stable_steps >= 3:
                criteria.append(f'mean drift < {tol_mean_drift}')
            print(f'Contraction geometry stable. [{", ".join(criteria)}]')
            if fork_on and fork_models is None:
                # Late contraction: the arms are identifiable on the settled graph.
                detector = ForkDetector(
                    X, adj, binary_segmentation, voxel_spacing, fork_objective
                )
                fork_models, found = detector.detect()
                fork_report.update(found)
                fork_report['activation_iteration'] = i + 1
                fork_report['nodes_at_activation'] = int(len(X))
                fork_report['activated'] = bool(fork_models)
                print(
                    f'Fork objective ({fork_objective.mode}): '
                    f'{found["accepted"]} accepted, {found["skipped"]} skipped '
                    f'{found["skip_reasons"]} at iter {i + 1}.'
                )
                if fork_models:
                    stable_steps = mean_stable_steps = fork_stable_steps = 0
                    previous_drift, qualifying_ratios = None, []
                    continue
            break
    else:
        if fork_on and fork_models is None:
            fork_report['not_activated_reason'] = 'max_iter reached before stable geometry'
        if provisional:
            return X, adj
        warnings.warn(
            'Contraction reached max_iter without stable geometry; these coordinates '
            'are provisional and require foreground-guided refinement.',
            RuntimeWarning,
            stacklevel=2,
        )

    return X, adj
