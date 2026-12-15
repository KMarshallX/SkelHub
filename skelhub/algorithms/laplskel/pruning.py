"""Single-pass terminal branch pruning on the unfitted digital graph."""

import numpy as np
from scipy import ndimage


def _trace(neighbours, junction, first):
    path = [junction, first]
    while len(neighbours[path[-1]]) == 2:
        left, right = neighbours[path[-1]]
        path.append(right if left == path[-2] else left)
    return np.asarray(path)


def _position_at(points, distances, distance):
    index = np.searchsorted(distances[1:], distance)
    fraction = (distance - distances[index]) / (distances[index + 1] - distances[index])
    return points[index] + fraction * (points[index + 1] - points[index])


def _covered_length(points, centres, radii):
    """Sum segment lengths inside the union of balls, counting overlaps once."""
    covered = 0.
    for start, end in zip(points, points[1:]):
        delta = end - start
        length = np.linalg.norm(delta)
        direction = delta / length
        offsets = centres - start
        along = offsets @ direction
        perpendicular = offsets - along[:, None] * direction
        squared_half_width = radii**2 - np.sum(perpendicular**2, axis=1)
        hit = squared_half_width > 0
        half_width = np.sqrt(squared_half_width[hit])
        lower = np.maximum(0., along[hit] - half_width)
        upper = np.minimum(length, along[hit] + half_width)
        covered_to = 0.
        for i in np.argsort(lower):
            covered += max(0., upper[i] - max(lower[i], covered_to))
            covered_to = max(covered_to, upper[i])
    return covered


def _candidate(paths, physical, radii, degree, window):
    points = [physical[path] for path in paths]
    distances = [np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
                 for p in points]
    twig, a, b = sorted(range(3), key=lambda i: distances[i][-1])
    length = distances[twig][-1]
    if degree[paths[twig][-1]] != 1 or length >= distances[a][-1]:
        return None
    reach = min(length, window)
    directions = [p[-1] - p[0] for p in points]
    # Only the twig uses its local direction at the junction.
    directions[twig] = _position_at(points[twig], distances[twig], reach) - points[twig][0]
    norms = np.linalg.norm(directions, axis=1)
    if np.any(norms == 0):
        return None
    directions = np.asarray(directions) / norms[:, None]
    # Travel enters along one branch and exits along the other.
    def turn(i, j):
        return np.degrees(np.arccos(np.clip(-directions[i] @ directions[j], -1., 1.)))
    margin = min(turn(twig, a), turn(twig, b)) - turn(a, b)
    if margin <= 0:
        return None
    # Estimate radius across the attachment from flanking samples on A and B.
    anchors = [min(radii[path[0]], d[-1]) for path, d in zip(paths, distances)]
    ra, rb = [np.interp(anchors[i], distances[i], radii[paths[i]]) for i in (a, b)]
    junction_radius = np.interp(0., [-anchors[a], anchors[b]], [ra, rb])
    parent_radii = []
    for i, radius in ((a, ra), (b, rb)):
        d = distances[i]
        parent_radii.append(np.where(d < anchors[i],
                                     np.interp(d, [0., anchors[i]], [junction_radius, radius]),
                                     radii[paths[i]]))
    covered = _covered_length(points[twig], np.vstack([points[a], points[b]]),
                              np.concatenate(parent_radii))
    if covered > 0.8 * length:
        return paths[twig], covered / length, margin
    return None


def prune_terminal_twigs(mask, voxels, edges, spacing, is_simple):
    """Select twigs on the original graph and remove them tip-first from both outputs."""
    spacing = np.asarray(spacing, dtype=float)
    if spacing.shape != (3,) or not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError('Auto-pruning requires three finite positive voxel spacings.')
    neighbours = [[] for _ in voxels]
    for u, v in edges:
        neighbours[u].append(v)
        neighbours[v].append(u)
    degree = np.array([len(row) for row in neighbours])
    junctions = np.flatnonzero(degree == 3)
    if not len(junctions):
        return voxels, edges
    padded = voxels + 1
    edt = ndimage.distance_transform_edt(np.pad(mask, 1), sampling=spacing)
    radii = edt[tuple(padded.T)]
    del edt
    physical = voxels * spacing
    skeleton = np.zeros(tuple(np.asarray(mask.shape) + 2), dtype=bool)
    skeleton[tuple(padded.T)] = True
    keep = np.ones(len(voxels), dtype=bool)
    for junction in junctions:
        paths = [_trace(neighbours, junction, first) for first in neighbours[junction]]
        if any(path[-1] == junction for path in paths):
            continue  # Two arms of the same returning loop are one branch.
        candidate = _candidate(paths, physical, radii, degree, 2 * min(spacing))
        if candidate is None:
            continue
        path, overlap, margin = candidate
        removed = []
        for node in path[:0:-1]:
            point = padded[node]
            patch = skeleton[tuple(slice(v - 1, v + 2) for v in point)]
            if not is_simple(patch):
                skeleton[tuple(padded[removed].T)] = True
                break
            skeleton[tuple(point)] = False
            removed.append(node)
        else:
            keep[removed] = False
            print(f'Pruned twig at {voxels[path[-1]].tolist()} (crop coordinates), '
                  f'overlap {overlap:.3%}, angle difference {margin:.6g} degrees.')
    new_index = np.cumsum(keep) - 1
    return voxels[keep], new_index[edges[keep[edges].all(axis=1)]]
