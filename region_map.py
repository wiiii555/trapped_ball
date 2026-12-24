"""Editable region map bound to a line-art layer.

Workflow:  line art -> auto segmentation (trapped ball) -> cut / merge regions
           -> click to fill -> export flats

* labels[y, x] = region id of every pixel, line pixels included (each line is
  split between the regions on its two sides), so fills meet under the lines
  without white seams.
* Colours belong to regions: col[id], filled[id].
* A cut is a stroke with zero width: it separates the regions it crosses, and
  its own pixels are then handed to the pieces on either side. Both pieces keep
  the colour of the region they came from, so fixing a leak is: cut, then
  click the wrong piece with the right colour.
* Cut strokes are also kept as vector data, so after re-segmenting (new line
  art, new radius) they can be applied again. Colours are carried over by
  overlap; merges are not.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from scipy import ndimage

from trapped_ball import _grow_leftovers, binarize, to_gray, trapped_ball_segment

UNDO_LIMIT = 60


class _StrokeSide:
    """Which side of a drawn polyline a pixel centre lies on (+1 left, -1 right).

    For a point nearest to a vertex, both segments meeting there decide: on the
    convex side of a turn a point must be on that side of both segments, on the
    reflex side of either. That keeps the inside of a sharp V 'inside' right up
    to its tip.
    """

    def __init__(self, pts, offset=(0, 0)):
        p = np.asarray(pts, np.float64) - np.asarray(offset, np.float64)   # (x, y) in window coords
        keep = np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 1e-6]
        self.p = p[keep]

    def sides(self, shape, origin, reach):
        """Side per pixel of a window (shape, origin = (y0, x0) inside the crop);
        0 where the pixel is farther than reach from the stroke or exactly on it."""
        H, W = shape
        out = np.zeros(shape, np.int8)
        if len(self.p) < 2:
            return out != 0, out
        p = self.p - np.array([origin[1], origin[0]], np.float64)
        A, B = p[:-1], p[1:]
        S = len(A)
        # each segment drawn with its own index: the nearest drawn pixel tells which
        # few segments can be nearest, so the exact test only looks at those
        seg_img = np.full(shape, -1, np.int32)
        ia, ib = np.round(A).astype(np.int64), np.round(B).astype(np.int64)
        lim = 1 << 20
        for i in range(S):
            a, b = np.clip(ia[i], -lim, lim), np.clip(ib[i], -lim, lim)
            cv2.line(seg_img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), i, 1, cv2.LINE_8)
        drawn = seg_img >= 0
        if not drawn.any():
            return out != 0, out
        d, (iy, ix) = ndimage.distance_transform_edt(~drawn, return_indices=True)
        ys, xs = np.nonzero(d <= reach + 1.5)
        j0 = seg_img[iy[ys, xs], ix[ys, xs]]
        cand = np.clip(j0[:, None] + np.arange(-3, 4)[None], 0, S - 1)        # (N, 7)
        P = np.stack([xs, ys], 1).astype(np.float64)
        out[ys, xs] = self._side_of(P, A, B, cand)
        return out != 0, out

    @staticmethod
    def _side_of(P, A, B, cand):
        a, b = A[cand], B[cand]                        # (N, K, 2)
        D = b - a
        L2 = np.maximum((D ** 2).sum(2), 1e-12)
        AP = P[:, None, :] - a
        t = np.clip((AP * D).sum(2) / L2, 0.0, 1.0)
        diff = AP - t[..., None] * D
        k = (diff ** 2).sum(2).argmin(1)
        n = np.arange(len(P))
        seg = cand[n, k]
        tj = t[n, k]
        cross = lambda d, v: d[..., 0] * v[..., 1] - d[..., 1] * v[..., 0]
        s = np.sign(cross(B[seg] - A[seg], P - A[seg]))
        S = len(A)
        # nearest point is a shared vertex: decide with both segments
        for at, ia, ib in ((tj >= 1 - 1e-9, seg, seg + 1), (tj <= 1e-9, seg - 1, seg)):
            m = at & (ia >= 0) & (ib < S)
            if not m.any():
                continue
            ia_, ib_ = ia[m], ib[m]
            v = B[ia_]
            Da, Db = B[ia_] - A[ia_], B[ib_] - A[ib_]
            sa, sb = cross(Da, P[m] - v), cross(Db, P[m] - v)
            turn = cross(Da, Db)
            left = np.where(turn > 0, (sa > 0) & (sb > 0), (sa > 0) | (sb > 0))
            on = (sa == 0) & (sb == 0)
            s[m] = np.where(on, 0, np.where(left, 1, -1))
        return s.astype(np.int8)


# Colours for the region view. Adjacent regions get different entries
# (greedy map colouring), chosen to be as far apart as possible in Lab.
VIEW_PALETTE = np.array([
    (240, 110, 110), (250, 170, 70), (240, 220, 90), (160, 215, 90),
    (80, 180, 120), (90, 205, 210), (100, 150, 235), (165, 125, 230),
    (235, 130, 205), (175, 125, 85), (70, 130, 150), (170, 70, 100)], np.uint8)
_PAL_LAB = cv2.cvtColor(VIEW_PALETTE[None], cv2.COLOR_RGB2LAB)[0].astype(np.float32)
_PAL_DIST = np.sqrt(((_PAL_LAB[:, None] - _PAL_LAB[None]) ** 2).sum(-1))


class RegionMap:
    def __init__(self, line_img: np.ndarray, radius: int = 5, thresh: int = 200, segment: bool = True):
        self.line = to_gray(line_img)
        self.radius = int(radius)
        self.thresh = int(thresh)
        self.cuts: list[np.ndarray] = []           # each (N, 2) int32 of (x, y)
        self.undo_stack: list = []
        self.redo_stack: list = []
        self.dirty = "all"                         # what the last operation changed (for redraw)
        self._vcol = None                          # region-view palette index per label (derived, not saved)
        self._vcol_check = True                    # labels changed -> re-check neighbour colours
        self.free = binarize(self.line, self.thresh)
        if segment:
            self.labels = self._segment()
            n = int(self.labels.max())
            self.col = np.zeros((n + 1, 3), np.uint8)
            self.filled = np.zeros(n + 1, bool)
            self.next_label = n + 1

    # ------------------------------------------------------------------ basics
    @property
    def shape(self):
        return self.labels.shape

    def _segment(self) -> np.ndarray:
        return trapped_ball_segment(self.line, radii=tuple(range(self.radius, 0, -1)),
                                    min_area=1, thresh=self.thresh)

    def _ensure(self, size: int) -> None:
        if size > len(self.col):
            cap = max(size, 2 * len(self.col))
            col = np.zeros((cap, 3), np.uint8)
            col[:len(self.col)] = self.col
            fil = np.zeros(cap, bool)
            fil[:len(self.filled)] = self.filled
            self.col, self.filled = col, fil

    def _new_label(self) -> int:
        lab = self.next_label
        self.next_label += 1
        self._ensure(self.next_label)
        return lab

    def label_at(self, x: int, y: int) -> int | None:
        H, W = self.shape
        if 0 <= x < W and 0 <= y < H:
            return int(self.labels[y, x])
        return None

    def region_bbox(self, label: int):
        ys, xs = np.nonzero(self.labels == label)
        if len(ys) == 0:
            return None
        return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1

    def _bbox_of(self, labels) -> tuple | None:
        m = np.isin(self.labels, np.atleast_1d(labels))
        ys = np.nonzero(m.any(axis=1))[0]
        if len(ys) == 0:
            return None
        xs = np.nonzero(m.any(axis=0))[0]
        return (slice(ys[0], ys[-1] + 1), slice(xs[0], xs[-1] + 1))

    # ------------------------------------------------------------------ undo
    def _state(self, bb):
        return dict(lab=None if bb is None else self.labels[bb].copy(),
                    col=self.col.copy(), fil=self.filled.copy(), nxt=self.next_label,
                    cuts=list(self.cuts), radius=self.radius, thresh=self.thresh)

    def _restore(self, bb, st):
        if st["thresh"] != self.thresh or st["radius"] != self.radius:
            self.radius, self.thresh = st["radius"], st["thresh"]
            self.free = binarize(self.line, self.thresh)
        if bb is not None:
            self.labels[bb] = st["lab"]
            self._vcol_check = True
        self.col, self.filled, self.next_label = st["col"].copy(), st["fil"].copy(), st["nxt"]
        self.cuts = list(st["cuts"])

    def _record(self, bb, before):
        self.undo_stack.append((bb, before, self._state(bb)))
        if len(self.undo_stack) > UNDO_LIMIT:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def undo(self) -> bool:
        if not self.undo_stack:
            return False
        bb, before, after = self.undo_stack.pop()
        self._restore(bb, before)
        self.redo_stack.append((bb, before, after))
        self._set_dirty(bb, before, after)
        return True

    def redo(self) -> bool:
        if not self.redo_stack:
            return False
        bb, before, after = self.redo_stack.pop()
        self._restore(bb, after)
        self.undo_stack.append((bb, before, after))
        self._set_dirty(bb, before, after)
        return True

    def _set_dirty(self, bb, a, b):
        if bb is not None:
            self.dirty = bb
            return
        n = min(len(a["col"]), len(b["col"]))
        changed = np.nonzero((a["col"][:n] != b["col"][:n]).any(1) | (a["fil"][:n] != b["fil"][:n]))[0]
        self.dirty = self._bbox_of(changed) if len(changed) else None

    # ------------------------------------------------------------------ colour
    def fill(self, x: int, y: int, color) -> int | None:
        lab = self.label_at(x, y)
        if lab is None:
            return None
        before = self._state(None)
        self.col[lab] = color
        self.filled[lab] = True
        self._record(None, before)
        self.dirty = self._bbox_of(lab)
        return lab

    def clear_fill(self, x: int, y: int) -> int | None:
        lab = self.label_at(x, y)
        if lab is None or not self.filled[lab]:
            return None
        before = self._state(None)
        self.filled[lab] = False
        self._record(None, before)
        self.dirty = self._bbox_of(lab)
        return lab

    def pick(self, x: int, y: int):
        lab = self.label_at(x, y)
        if lab is None or not self.filled[lab]:
            return None
        return tuple(int(v) for v in self.col[lab])

    # ------------------------------------------------------------------ cut
    def cut(self, points, record: bool = True) -> dict:
        """Split every region the stroke crosses.

        The stroke's two ends are extended in their drawing direction until they
        meet the region's boundary (up to ~2*radius px), so a cut that stops a
        little short of a line still closes. An end that overshoots across a
        line into the next region is not extended unless that region's far
        side is just as close, so it does not cut the neighbour.
        Returns {'split': number of regions split, 'new': new piece count}.
        """
        pts = np.asarray(points, np.float64)
        if len(pts) < 2:
            return dict(split=0, new=0)
        pts = self._extend_ends(pts)
        H, W = self.shape
        C = np.zeros((H, W), np.uint8)
        ipts = np.round(pts).astype(np.int32)
        cv2.polylines(C, [ipts.reshape(-1, 1, 2)], False, 1, 1, cv2.LINE_8)
        on = C.astype(bool)
        if not on.any():
            return dict(split=0, new=0)
        affected = np.unique(self.labels[on])
        aff_mask = np.isin(self.labels, affected)
        ys, xs = np.nonzero(aff_mask)
        bb = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        before = self._state(bb) if record else None

        lab_c, cut_c, free_c = self.labels[bb], on[bb], self.free[bb]
        min_piece = max(20, self.radius * self.radius)
        n_split = n_new = 0
        for L in affected.tolist():
            # work inside this region's own bounding box
            Mfull = lab_c == L
            rows, cols = np.nonzero(Mfull.any(1))[0], np.nonzero(Mfull.any(0))[0]
            rw = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
            side = _StrokeSide(pts, offset=(bb[1].start + rw[1].start, bb[0].start + rw[0].start))
            k = self._split_region(L, Mfull[rw], lab_c[rw], cut_c[rw], free_c[rw], side, min_piece)
            if k:
                n_split += 1
                n_new += k

        if n_split:
            self._vcol_check = True
            self.cuts.append(ipts)
            if record:
                self._record(bb, before)
            self.dirty = bb
        return dict(split=n_split, new=n_new)

    def _split_region(self, L, M, lab, cut, free, side, min_piece) -> int:
        """Split region L (mask M inside the window `lab`) along the cut. Returns new pieces.

        A region can already consist of several separate parts: a merge joins
        regions that a line keeps apart. Only a part that this cut divides is
        split; the other parts keep label L, so merges survive a nearby cut.
        Connectivity goes through fillable pixels only: the region's own line
        pixels would otherwise connect the two sides around the end of a cut.
        """
        fm = M & free
        _, pre = cv2.connectedComponents(fm.astype(np.uint8), connectivity=4)
        pieces = fm & ~cut
        n_post, post = cv2.connectedComponents(pieces.astype(np.uint8), connectivity=4)
        sizes = np.bincount(post[pieces], minlength=n_post)
        n_new = 0
        for P in np.unique(pre[cut & fm]).tolist():
            if P == 0:
                continue
            inP = pre == P
            real = [c for c in np.unique(post[inP & pieces]).tolist() if c and sizes[c] >= min_piece]
            if len(real) < 2:
                continue                              # the cut does not divide this part
            seed = np.zeros(post.shape, np.int32)
            for k, c in enumerate(real, 1):
                seed[post == c] = k
            assign = self._assign_rest(seed, inP, side)
            keep = max(range(1, len(real) + 1), key=lambda k: sizes[real[k - 1]])
            for k in range(1, len(real) + 1):
                if k == keep:
                    continue
                nl = self._new_label()
                self.col[nl], self.filled[nl] = self.col[L], self.filled[L]
                lab[inP & (assign == k)] = nl
                n_new += 1
        if n_new:
            # the region's line pixels next to the new pieces follow the nearest
            # fillable pixel of the region (only near what changed)
            ys, xs = np.nonzero(fm & (lab != L))
            Hc, Wc = lab.shape
            pad = 16
            w = (slice(max(ys.min() - pad, 0), min(ys.max() + 1 + pad, Hc)),
                 slice(max(xs.min() - pad, 0), min(xs.max() + 1 + pad, Wc)))
            Mw, fmw, labw = M[w], fm[w], lab[w]
            line_px = Mw & ~fmw
            if line_px.any() and fmw.any():
                _, (iy, ix) = ndimage.distance_transform_edt(~fmw, return_indices=True)
                labw[line_px] = labw[iy[line_px], ix[line_px]]
        return n_new

    @staticmethod
    def _assign_rest(seed, part, side, reach=12):
        """Give every pixel of `part` not yet in a piece (the cut's own pixels, dust at
        a sharp tip) to a piece. Pixels near the stroke go to the nearest piece on the
        SAME side of the drawn line as their centre, so the boundary follows the
        stroke and sharp corners stay sharp. Anything left falls back to growing."""
        assign = seed.copy()
        todo = part & (seed == 0)
        if not todo.any():
            return assign
        # work only around the pixels to assign (they lie along the stroke)
        ys, xs = np.nonzero(todo)
        H, W = seed.shape
        pad = reach + 3
        y0, y1 = max(ys.min() - pad, 0), min(ys.max() + 1 + pad, H)
        x0, x1 = max(xs.min() - pad, 0), min(xs.max() + 1 + pad, W)
        w = (slice(y0, y1), slice(x0, x1))
        S, T = seed[w], todo[w]
        near, s_px = side.sides(S.shape, (y0, x0), reach)      # side of the stroke per pixel (0 = far / on it)
        for sgn in (1, -1):
            known = (S > 0) & (s_px == sgn)
            want = T & (s_px == sgn)
            if not known.any() or not want.any():
                continue
            d, (iy, ix) = ndimage.distance_transform_edt(~known, return_indices=True)
            ok = want & (d <= reach)
            assign[w][ok] = S[iy[ok], ix[ok]]
        A_w, part_w = assign[w], part[w]
        left = part_w & (A_w == 0)
        if left.any():                                         # centre exactly on the stroke: nearest piece
            known = A_w > 0
            if known.any():
                d, (iy, ix) = ndimage.distance_transform_edt(~known, return_indices=True)
                ok = left & (d <= reach)
                A_w[ok] = A_w[iy[ok], ix[ok]]
            left = part_w & (A_w == 0)
            if left.any():                                     # rare: grow inside the window
                grown = _grow_leftovers(A_w, part_w)
                A_w[left] = grown[left]
        return assign

    def _extend_ends(self, pts: np.ndarray) -> np.ndarray:
        max_ext = 2 * self.radius + 3
        out = [pts]
        for at_end, seq in ((True, pts), (False, pts[::-1])):
            end, prev = seq[-1], self._back_point(seq)
            d = end - prev
            nd = math.hypot(*d)
            if nd < 1e-6:
                continue
            ray = self._march(end, d / nd, max_ext)
            if ray is not None:
                if at_end:
                    out.append(ray)
                else:
                    out.insert(0, ray[::-1])
        return np.concatenate(out, 0)

    @staticmethod
    def _back_point(seq, back_px=6.0):
        """A point about back_px before seq[-1] along the stroke (for its direction)."""
        end = seq[-1]
        for p in seq[-2::-1]:
            if math.hypot(*(end - p)) >= back_px:
                return p
        return seq[0]

    def _march(self, start, d, max_ext):
        """Walk from a stroke end until a wall: a line pixel or another region."""
        H, W = self.shape
        x0, y0 = int(round(start[0])), int(round(start[1]))
        if not (0 <= x0 < W and 0 <= y0 < H) or not self.free[y0, x0]:
            return None                              # already on a line: nothing to extend
        L0 = self.labels[y0, x0]
        ray = []
        for t in range(1, max_ext + 1):
            p = start + d * t
            x, y = int(round(p[0])), int(round(p[1]))
            if not (0 <= x < W and 0 <= y < H):
                return np.array(ray) if ray else None
            ray.append(p)
            if not self.free[y, x] or self.labels[y, x] != L0:
                return np.array(ray)
        return None                                  # nothing within reach: leave the end as drawn

    # ------------------------------------------------------------------ merge
    def merge(self, points) -> int:
        """Merge every region the stroke passes over into the one where it starts."""
        pts = np.round(np.asarray(points, np.float64)).astype(np.int32)
        if len(pts) == 0:
            return 0
        H, W = self.shape
        P = np.zeros((H, W), np.uint8)
        if len(pts) == 1:
            P[np.clip(pts[0, 1], 0, H - 1), np.clip(pts[0, 0], 0, W - 1)] = 1
        else:
            cv2.polylines(P, [pts.reshape(-1, 1, 2)], False, 1, 1, cv2.LINE_8)
        target = self.label_at(*pts[0])
        if target is None:
            return 0
        others = np.setdiff1d(np.unique(self.labels[P.astype(bool)]), [target])
        if len(others) == 0:
            return 0
        m = np.isin(self.labels, others)
        ys, xs = np.nonzero(m)
        y0, y1 = ys.min(), ys.max() + 1
        x0, x1 = xs.min(), xs.max() + 1
        tb = self.region_bbox(target)
        bb = (slice(min(y0, tb[0]), max(y1, tb[1])), slice(min(x0, tb[2]), max(x1, tb[3])))
        before = self._state(bb)
        self.labels[m] = target
        self._vcol_check = True
        self._record(bb, before)
        self.dirty = bb
        return len(others)

    # ------------------------------------------------------------------ re-segment
    def resegment(self, radius: int | None = None, thresh: int | None = None,
                  replay_cuts: bool = True, line_img: np.ndarray | None = None) -> None:
        """Segment again (new parameters or new line art), re-apply cuts, carry colours by overlap."""
        full = (slice(None), slice(None))
        before = self._state(full)
        old_labels, old_col, old_fil = self.labels.copy(), self.col.copy(), self.filled.copy()
        if line_img is not None:
            self.line = to_gray(line_img)
            if self.line.shape != old_labels.shape:
                raise ValueError("new line art must have the same size")
        self.radius = int(radius or self.radius)
        self.thresh = int(thresh or self.thresh)
        self.free = binarize(self.line, self.thresh)
        self.labels = self._segment()
        n = int(self.labels.max())
        self.col = np.zeros((n + 1, 3), np.uint8)
        self.filled = np.zeros(n + 1, bool)
        self.next_label = n + 1
        cuts, self.cuts = self.cuts, []
        if replay_cuts:
            for c in cuts:
                n0 = len(self.cuts)
                self.cut(c, record=False)                        # stores the cut itself when it splits
                if len(self.cuts) == n0:
                    self.cuts.append(np.asarray(c, np.int32))    # keep it even if it split nothing now
        self._carry_colors(old_labels, old_col, old_fil)
        self._vcol = None
        self.undo_stack.append((full, before, self._state(full)))
        self.redo_stack.clear()
        self.dirty = "all"

    def _carry_colors(self, old_labels, old_col, old_fil) -> None:
        sub = (slice(None, None, 2), slice(None, None, 2))
        new_s = self.labels[sub].ravel().astype(np.int64)
        old_s = old_labels[sub].ravel().astype(np.int64)
        base = int(old_s.max()) + 1
        keys, cnt = np.unique(new_s * base + old_s, return_counts=True)
        nl, ol = keys // base, keys % base
        order = np.lexsort((-cnt, nl))               # per new label, biggest overlap first
        nl, ol = nl[order], ol[order]
        first = np.r_[True, nl[1:] != nl[:-1]]
        for a, b in zip(nl[first].tolist(), ol[first].tolist()):
            if old_fil[b]:
                self.col[a], self.filled[a] = old_col[b], True

    # ------------------------------------------------------------------ output
    def _adjacency(self) -> dict:
        """label -> array of labels it touches (4-neighbour pixel pairs)."""
        L = self.labels
        a = np.concatenate([L[:, :-1][L[:, :-1] != L[:, 1:]], L[:-1][L[:-1] != L[1:]]])
        b = np.concatenate([L[:, 1:][L[:, :-1] != L[:, 1:]], L[1:][L[:-1] != L[1:]]])
        lo, hi = np.minimum(a, b).astype(np.int64), np.maximum(a, b).astype(np.int64)
        key = np.unique(lo * (int(L.max()) + 1) + hi)
        lo, hi = key // (int(L.max()) + 1), key % (int(L.max()) + 1)
        both = np.concatenate([lo, hi]), np.concatenate([hi, lo])
        order = np.argsort(both[0], kind="stable")
        src, dst = both[0][order], both[1][order]
        ids, start = np.unique(src, return_index=True)
        return dict(zip(ids.tolist(), np.split(dst, start[1:])))

    def update_view_colors(self):
        """Give touching regions different region-view colours.

        Only regions that are new or now touch a same-coloured neighbour are
        recoloured, so the rest of the view stays stable. Returns the bounding
        box of what changed colour (None if nothing did)."""
        cap = len(self.col)
        fresh = self._vcol is None
        if fresh:
            self._vcol = np.full(cap, -1, np.int16)
        elif len(self._vcol) < cap:
            self._vcol = np.r_[self._vcol, np.full(cap - len(self._vcol), -1, np.int16)]
        if not (fresh or self._vcol_check):
            return None
        self._vcol_check = False
        v = self._vcol
        adj = self._adjacency()
        present = np.nonzero(np.bincount(self.labels.ravel(), minlength=cap))[0]
        if fresh:
            todo = sorted(present.tolist(), key=lambda k: -len(adj.get(k, ())))  # most neighbours first
        else:
            todo = set(present[v[present] < 0].tolist())
            for a, nb in adj.items():
                if v[a] >= 0:
                    clash = nb[(nb > a) & (v[nb] == v[a])]
                    todo.update(clash.tolist())          # the newer region gives way
            todo = sorted(todo)
        old = v.copy()
        v[todo] = -1
        use = np.bincount(v[v >= 0], minlength=len(VIEW_PALETTE)).astype(np.float64)
        for k in todo:
            nc = v[adj.get(k, np.zeros(0, np.int64))]
            nc = nc[nc >= 0]
            if len(nc):
                score = _PAL_DIST[:, nc].min(1)           # distance to the closest neighbour colour
            else:
                score = np.full(len(VIEW_PALETTE), 1000.0)
            score = score - 1e-3 * use                     # tie-break: spread colours evenly
            if old[k] >= 0 and (len(nc) == 0 or old[k] not in nc):
                score[old[k]] += 1e6                       # keep the old colour when it still works
            c = int(np.argmax(score))
            v[k] = c
            use[c] += 1
        if fresh:
            return None
        changed = [k for k in todo if v[k] != old[k]]
        return self._bbox_of(changed) if changed else None

    def region_colors(self) -> np.ndarray:
        """Colour per region id for the region view (neighbours differ)."""
        self.update_view_colors()
        return VIEW_PALETTE[np.maximum(self._vcol, 0)]

    def view_rgb(self, mode: str = "fill", bb=None) -> np.ndarray:
        """Display colours (no line art) for the whole image or a window.

        mode 'fill': filled colours on white. mode 'regions': a colour per region."""
        lab = self.labels if bb is None else self.labels[bb]
        if mode == "regions":
            return self.region_colors()[lab]
        return np.where(self.filled[lab][..., None], self.col[lab], np.uint8(255)).astype(np.uint8)

    def flats_rgba(self) -> np.ndarray:
        """Filled colours, transparent where not filled. Lines are NOT drawn."""
        out = np.zeros(self.shape + (4,), np.uint8)
        f = self.filled[self.labels]
        out[..., :3] = self.col[self.labels]
        out[..., 3] = np.where(f, 255, 0)
        return out

    def composite_rgb(self) -> np.ndarray:
        """Flats on white with the line art multiplied on top."""
        f = self.filled[self.labels]
        rgb = np.where(f[..., None], self.col[self.labels], 255).astype(np.float32)
        rgb *= (self.line.astype(np.float32) / 255.0)[..., None]
        return rgb.astype(np.uint8)

    # ------------------------------------------------------------------ project file
    def save(self, path: str) -> None:
        lens = np.array([len(c) for c in self.cuts], np.int32)
        flat = np.concatenate(self.cuts, 0) if self.cuts else np.zeros((0, 2), np.int32)
        with open(path, "wb") as f:
            np.savez_compressed(f, line=self.line, labels=self.labels,
                                col=self.col[:self.next_label], filled=self.filled[:self.next_label],
                                radius=self.radius, thresh=self.thresh, cut_lens=lens, cut_pts=flat,
                                version=1)

    @classmethod
    def load(cls, path: str) -> "RegionMap":
        with open(path, "rb") as f:
            d = np.load(f)
            rm = cls(d["line"], int(d["radius"]), int(d["thresh"]), segment=False)
            rm.labels = d["labels"].astype(np.int32)
            rm.col, rm.filled = d["col"].copy(), d["filled"].copy()
            rm.next_label = len(rm.col)
            rm.cuts, i = [], 0
            for n in d["cut_lens"].tolist():
                rm.cuts.append(d["cut_pts"][i:i + n].astype(np.int32))
                i += n
        return rm