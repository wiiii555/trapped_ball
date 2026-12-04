"""Trapped-ball fill: minimal implementation (Python + OpenCV + NumPy/SciPy).

Two entry points:
  - trapped_ball_segment(line_img)        -> label map for the whole image
  - trapped_ball_bucket(line_img, seed)   -> fill mask for one click (paint bucket)

Idea: a ball of radius r can only move where a whole disk fits inside the
fillable area, so gaps narrower than 2r block it. Radii go from large to small,
so big regions are found first and smaller gaps/regions are handled later.
"""
import cv2
import numpy as np
from scipy import ndimage


def disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def to_gray(img: np.ndarray) -> np.ndarray:
    """Any image -> uint8 grayscale line art on white.

    Transparent PNGs (line art exported on a transparent layer) are put on a
    white background first; read as plain grayscale their transparent area
    would turn black and the whole image would look like one big line.
    """
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        a = img[..., 3:4].astype(np.float32) / 255.0
        img = (img[..., :3].astype(np.float32) * a + 255.0 * (1.0 - a)).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def load_line_art(path: str) -> np.ndarray:
    """Read a line-art image file (PNG/JPG/..., with or without alpha) as grayscale."""
    data = np.fromfile(path, np.uint8)          # works with non-ASCII (日本語/中文) paths too
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"cannot read image: {path}")
    return to_gray(img)


def binarize(line_img: np.ndarray, thresh: int = 200) -> np.ndarray:
    """True = fillable (paper), False = line."""
    return to_gray(line_img) > thresh


def _opening_components(free: np.ndarray, r: int, min_area: int):
    """Connected components of the region a ball of radius r can reach.

    erode(free, disk) = positions where the ball's centre can be.
    Each component of that, dilated back by r, is the area the ball sweeps.
    The swept area never leaves `free` (it is a morphological opening),
    so paint cannot leak through gaps narrower than 2r.

    Yields (window, swept) with swept a bool mask inside that window. Working in
    each component's bounding box keeps this fast on large images with many
    regions (dilating the full image once per region would be O(regions * pixels)).
    """
    k = disk(r)
    H, W = free.shape
    centres = cv2.erode(free.astype(np.uint8), k, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    n, comp, stats, _ = cv2.connectedComponentsWithStats(centres, connectivity=8)
    for i in range(1, n):
        x, y, w, h = stats[i, :4]
        y0, y1, x0, x1 = max(y - r, 0), min(y + h + r, H), max(x - r, 0), min(x + w + r, W)
        win = (slice(y0, y1), slice(x0, x1))
        c = (comp[win] == i).astype(np.uint8)
        swept = cv2.dilate(c, k).astype(bool) & free[win]
        if swept.sum() >= min_area:
            yield win, swept


def _is_fragment(labels, win, swept, D, H, W, thick) -> bool:
    """Is this component (found by a smaller ball) just a corner/tip of a neighbour?

    It must touch an already-labelled region, and then either
      * it never gets wider than where it touches (a corner or a tip only
        narrows towards its point; a real region behind a bottleneck widens
        again after it), judged by `thick` = distance to the nearest line, or
      * it is shallow: every pixel is within D of the neighbour.
    """
    ys, xs = win
    # look D px further out so the distance sees the neighbour, not the window edge
    y0, y1, x0, x1 = max(ys.start - D, 0), min(ys.stop + D, H), max(xs.start - D, 0), min(xs.stop + D, W)
    big = labels[y0:y1, x0:x1] > 0
    sw = np.zeros(big.shape, bool)
    sw[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0] = swept
    k = np.ones((3, 3), np.uint8)
    ring = cv2.dilate(sw.astype(np.uint8), k).astype(bool) & ~sw
    if not big[ring].any():
        return False                              # touches nothing: an isolated region
    contact = sw & cv2.dilate(big.astype(np.uint8), k).astype(bool)
    th = thick[y0:y1, x0:x1]
    if th[sw].max() <= th[contact].max() + 1.0:
        return True                               # only narrows: a corner or a tip
    dist = ndimage.distance_transform_edt(~big)
    return float(dist[sw].max()) <= D


def _merge_tips(labels: np.ndarray, free: np.ndarray, thick: np.ndarray) -> np.ndarray:
    """Merge regions that are only a narrowing continuation of a neighbour.

    For neighbours A, B (touching through fillable pixels, not across a line),
    let t_AB = how wide the opening between them is (max distance-to-line on
    the interface) and T_B = the widest point inside B. If T_B <= t_AB + 1, B
    never widens past the opening: it is a tip, a wedge piece or a corner of A,
    cut off only by jaggies in the line art. Merge it into A (smaller into
    larger, smallest first, so chains of pieces collapse into the main region).
    A region behind a real bottleneck is wider inside than at the gap and is
    kept.
    """
    n = int(labels.max())
    if n < 2:
        return labels
    lab = np.where(free, labels, 0)
    area = np.bincount(lab.ravel(), minlength=n + 1).astype(np.int64)
    T = np.zeros(n + 1, np.float32)
    np.maximum.at(T, lab.ravel(), thick.ravel())

    # interfaces between 4-neighbours with different labels, inside the fillable area
    nbr = {}
    for a, b, ta, tb in ((lab[:, :-1], lab[:, 1:], thick[:, :-1], thick[:, 1:]),
                         (lab[:-1, :], lab[1:, :], thick[:-1, :], thick[1:, :])):
        m = (a != b) & (a > 0) & (b > 0)
        if not m.any():
            continue
        pa, pb, t = a[m], b[m], np.maximum(ta[m], tb[m])
        lo, hi = np.minimum(pa, pb), np.maximum(pa, pb)
        key = lo.astype(np.int64) * (n + 1) + hi
        order = np.argsort(key)
        key, t = key[order], t[order]
        uniq, start = np.unique(key, return_index=True)
        tmax = np.maximum.reduceat(t, start)
        for k, tv in zip(uniq.tolist(), tmax.tolist()):
            i, j = divmod(k, n + 1)
            if tv > nbr.setdefault(i, {}).get(j, -1.0):
                nbr[i][j] = tv
                nbr.setdefault(j, {})[i] = tv

    parent = np.arange(n + 1)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for b in np.argsort(area).tolist():
        if b == 0 or find(b) != b or b not in nbr:
            continue
        # neighbours of b's current group, keyed by their group root
        best_a, best_t = None, -1.0
        for j, tv in nbr[b].items():
            a = find(j)
            if a != b and tv > best_t:
                best_a, best_t = a, tv
        if best_a is None or area[best_a] < area[b]:
            continue
        if T[b] <= best_t + 1.0:
            parent[b] = best_a
            area[best_a] += area[b]
            T[best_a] = max(T[best_a], T[b])
            for j, tv in nbr[b].items():              # b's neighbours become a's
                if find(j) != best_a and tv > nbr.setdefault(best_a, {}).get(j, -1.0):
                    nbr[best_a][j] = tv
    roots = np.array([find(i) for i in range(n + 1)])
    return roots[labels]


def _grow_leftovers(labels: np.ndarray, free: np.ndarray | None = None) -> np.ndarray:
    """Give every unlabeled pixel (corners, tips, gaps, line pixels) a label.

    1. Inside the fillable area, labels grow outwards one pixel per step, never
       crossing a line (geodesic nearest). A sharp tip is filled by the region
       it belongs to, even when the region on the other side of a thin line is
       closer in a straight line. Two fronts meeting in a gap split it halfway.
    2. Whatever is left (line pixels, unreachable specks) takes the nearest
       label in a straight line, so lines are split between their two sides.
    """
    labels = labels.copy()
    if free is not None:
        lab = labels.astype(np.float32)           # cv2.dilate has no int32; float32 is exact here
        todo = free & (labels == 0)
        cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        rect = np.ones((3, 3), np.uint8)
        i = 0
        while todo.any():
            nb = cv2.dilate(lab, cross if i % 2 == 0 else rect)   # alternate -> octagonal fronts
            new = todo & (nb > 0)
            if not new.any():
                break
            lab[new] = nb[new]
            todo &= ~new
            i += 1
        labels = lab.astype(np.int32)
    unl = labels == 0
    if not unl.any():
        return labels
    _, (iy, ix) = ndimage.distance_transform_edt(unl, return_indices=True)
    return labels[iy, ix]


def trapped_ball_segment(line_img, radii=(8, 5, 3, 2, 1), min_area=30, thresh=200):
    """Segment the whole line drawing into flat-fill regions.

    Fragment rule: after a big ball has swept a region, its sharp corners are
    left over, and a smaller ball fits into them. Without care each corner
    becomes its own tiny "region". A component found by a smaller ball is
    treated as a fragment of its neighbour (left for _grow_leftovers) when it
    touches an already-labelled region AND lies entirely within D = max(radii)
    of it. In words: anything shallower than the biggest ball, hanging off an
    existing region, is part of that region. A real region behind a narrow gap
    reaches further than D and is kept; a pupil or other closed speck touches
    nothing and is kept.
    """
    free = binarize(line_img, thresh)
    H, W = free.shape
    labels = np.zeros(free.shape, np.int32)
    nxt = 1
    D = max(radii)
    thick = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 3)   # distance to nearest line
    first = True
    for r in radii:
        remaining = free & (labels == 0)
        for win, swept in _opening_components(remaining, r, min_area):
            if not first and _is_fragment(labels, win, swept, D, H, W, thick):
                continue
            lw = labels[win]
            lw[swept & (lw == 0)] = nxt
            nxt += 1
        first = False
    labels = _grow_leftovers(labels, free)
    labels = _merge_tips(labels, free, thick)
    # relabel to 1..n without holes
    _, inv = np.unique(labels, return_inverse=True)
    return (inv.reshape(labels.shape) + 1).astype(np.int32)


def trapped_ball_bucket(line_img, seed, radius=5, thresh=200, labels=None):
    """Paint-bucket version: fill mask for a click at seed=(x, y).

    `radius` = gap-closing strength: gaps narrower than ~2*radius are closed.
    The whole image is segmented once (radii radius..1); a click just picks the
    label under the cursor. Pass a cached `labels` to make every click O(1),
    and recompute only when the line art changes (GIMP does the same).

    Note: filling only "the ball region around the seed" and then growing it
    locally does NOT work -- the growing step leaks through the very gap the
    ball stopped at. Leftover pixels must be shared out among *all* regions,
    which is why we segment globally.
    """
    if labels is None:
        radii = tuple(range(radius, 0, -1))
        labels = trapped_ball_segment(line_img, radii=radii, min_area=1, thresh=thresh)
    x, y = seed
    return labels == labels[y, x]


def plain_bucket(line_img, seed, thresh=200):
    """Ordinary paint bucket (4-connected flood fill), for comparison."""
    free = binarize(line_img, thresh).astype(np.uint8)
    h, w = free.shape
    m = np.zeros((h + 2, w + 2), np.uint8)
    img = free * 255
    cv2.floodFill(img, m, seed, 128, flags=4)
    return img == 128