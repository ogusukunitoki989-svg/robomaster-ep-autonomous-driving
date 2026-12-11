"""Utilities for repairing short gaps in current-frame paint masks."""
import cv2
import numpy as np


def repair_straight_gaps(mask, max_gap=45):
    """Bridge short aligned gaps between elongated components, without extending ends.

    PCA estimates each fragment's direction. Repairs are inferred geometry,
    not newly observed yellow pixels, and must not feed temporal color history.
    """
    repaired = mask.copy()
    added = np.zeros_like(mask)
    if max_gap <= 0:
        return repaired, added
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    fragments = []
    # Bound work in noisy images; use the largest supported components.
    ids = sorted(range(1, count), key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True)[:64]
    for label in ids:
        if stats[label, cv2.CC_STAT_AREA] < 30:
            continue
        x, y, w, h = stats[label, :4]
        yy, xx = np.nonzero(labels[y:y+h, x:x+w] == label)
        points = np.column_stack((xx+x, yy+y)).astype(np.float64)
        center = points.mean(axis=0)
        values, vectors = np.linalg.eigh(np.cov(points-center, rowvar=False))
        if values[1] < 4*max(values[0], 1):
            continue
        direction = vectors[:, 1]
        projection = (points-center) @ direction
        lo, hi = projection.min(), projection.max()
        if hi-lo < 15:
            continue
        thickness = float(np.clip(len(points)/max(hi-lo, 1), 2, 12))
        fragments.append((center+lo*direction, center+hi*direction, direction, thickness))
    candidates = []
    cosine = np.cos(np.deg2rad(15))
    for i, first in enumerate(fragments):
        for j in range(i+1, len(fragments)):
            second = fragments[j]
            if abs(first[2] @ second[2]) < cosine:
                continue
            for a in (0, 1):
                for b in (0, 1):
                    delta = second[b]-first[a]
                    distance = np.linalg.norm(delta)
                    if not 1 < distance <= max_gap:
                        continue
                    unit = delta/distance
                    if min(abs(unit @ first[2]), abs(unit @ second[2])) < cosine:
                        continue
                    # The connector must leave each fragment through its end.
                    outward_first = first[a]-first[1-a]
                    outward_second = second[b]-second[1-b]
                    if delta @ outward_first <= 0 or -delta @ outward_second <= 0:
                        continue
                    candidates.append((distance, i, a, j, b))
    choices = {}
    for item in sorted(candidates):
        _, i, a, j, b = item
        choices.setdefault((i, a), item)
        choices.setdefault((j, b), item)
    for item in candidates:
        _, i, a, j, b = item
        if choices[(i, a)] != item or choices[(j, b)] != item:
            continue
        p = tuple(np.rint(fragments[i][a]).astype(int))
        q = tuple(np.rint(fragments[j][b]).astype(int))
        thickness = max(2, round(min(fragments[i][3], fragments[j][3])))
        cv2.line(repaired, p, q, 255, thickness)
    added[(repaired != 0) & (mask == 0)] = 255
    return repaired, added


def repair_curve_gaps(mask, max_gap=45):
    """Bridge mutually matched fragment ends with local-tangent Bezier curves.

    Nearly aligned tangents naturally produce a nearly straight bridge. This
    is a short-gap geometric estimate, not proof of road connectivity.
    """
    output = mask.copy()
    if max_gap <= 0:
        return output
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    ends = []
    ids = sorted(range(1, count), key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True)[:48]
    for label in ids:
        if stats[label, cv2.CC_STAT_AREA] < 40:
            continue
        x, y, w, h = stats[label, :4]
        yy, xx = np.nonzero(labels[y:y+h, x:x+w] == label)
        points = np.column_stack((xx+x, yy+y)).astype(float)
        origin = points.mean(axis=0)
        values, vectors = np.linalg.eigh(np.cov(points-origin, rowvar=False))
        if values[1] < 3*max(values[0], 1):
            continue
        axis = vectors[:, 1]
        normal = np.array([-axis[1], axis[0]])
        t, v = (points-origin) @ axis, (points-origin) @ normal
        lo, hi = t.min(), t.max()
        if hi-lo < 20:
            continue
        thickness = float(np.clip(len(points)/(hi-lo), 2, 12))
        # Average across line width to obtain local centerline samples.
        bins = np.floor((t-lo)/3).astype(int)
        ts, vs = [], []
        for index in np.unique(bins):
            selected = bins == index
            ts.append(float(np.mean(t[selected])))
            vs.append(float(np.mean(v[selected])))
        ts, vs = np.array(ts), np.array(vs)
        for sign in (-1, 1):
            tip = ts[0] if sign == -1 else ts[-1]
            local = abs(ts-tip) <= 35
            if np.count_nonzero(local) < 5:
                continue
            # Fit only near the end, rather than using the entire fragment slope.
            coefficients = np.polyfit(ts[local]-tip, vs[local], 2)
            point = origin + tip*axis + coefficients[2]*normal
            tangent = sign*(axis+coefficients[1]*normal)
            tangent /= np.linalg.norm(tangent)
            ends.append((label, point, tangent, thickness))
    candidates = []
    for i, first in enumerate(ends):
        for j in range(i+1, len(ends)):
            second = ends[j]
            if first[0] == second[0]:
                continue
            delta = second[1]-first[1]
            distance = np.linalg.norm(delta)
            if not 2 < distance <= max_gap:
                continue
            direction = delta/distance
            # Each local tangent must point into the gap, not back into paint.
            if first[2] @ direction < .5 or second[2] @ -direction < .5:
                continue
            if max(first[3], second[3])/min(first[3], second[3]) > 2:
                continue
            p0, p3 = first[1], second[1]
            p1 = p0+first[2]*distance/3
            p2 = p3+second[2]*distance/3
            u = np.linspace(0, 1, max(16, int(distance*2)))[:, None]
            curve = (1-u)**3*p0+3*(1-u)**2*u*p1+3*(1-u)*u**2*p2+u**3*p3
            pixels = np.rint(curve).astype(np.int32)
            if (np.any(pixels[:, 0] < 0) or np.any(pixels[:, 0] >= mask.shape[1])
                    or np.any(pixels[:, 1] < 0) or np.any(pixels[:, 1] >= mask.shape[0])):
                continue
            thickness = max(2, round(min(first[3], second[3])))
            bridge = np.zeros_like(mask)
            cv2.polylines(bridge, [pixels], False, 255, thickness)
            touched = set(np.unique(labels[bridge != 0]))
            if touched - {0, first[0], second[0]}:
                continue
            candidates.append((distance, i, j, pixels, thickness))
    choices = {}
    for index, candidate in enumerate(candidates):
        for endpoint in candidate[1:3]:
            choices.setdefault(endpoint, []).append((candidate[0], index))
    best = {}
    for endpoint, options in choices.items():
        options.sort()
        # Leave ambiguous forks unconnected.
        if len(options) == 1 or options[1][0] > options[0][0]*1.25:
            best[endpoint] = options[0][1]
    for index, (_, i, j, pixels, thickness) in enumerate(candidates):
        if best.get(i) == index and best.get(j) == index:
            cv2.polylines(output, [pixels], False, 255, thickness)
    return output
