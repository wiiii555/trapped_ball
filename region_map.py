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

from trapped_ball import _grow_leftovers, binarize, to_gray, trapped_ball_segment

UNDO_LIMIT = 60


class RegionMap:
    def __init__(self, line_img: np.ndarray, radius: int = 5, thresh: int = 200, segment: bool = True):
        self.line = to_gray(line_img)
        self.radius = int(radius)
        self.thresh = int(thresh)
        self.cuts: list[np.ndarray] = []           # each (N, 2) int32 of (x, y)
        self.undo_stack: list = []
        self.redo_stack: list = []
        self.dirty = "all"                         # what the last operation changed (for redraw)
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

        lab_c, cut_c = self.labels[bb], on[bb]
        min_piece = max(20, self.radius * self.radius)
        n_split = n_new = 0
        free_c = self.free[bb]
        for L in affected.tolist():
            M = lab_c == L
            # connectivity only through fillable pixels: the region's own line pixels
            # would otherwise connect the two sides around the end of the cut
            pieces = M & free_c & ~cut_c
            n, comp = cv2.connectedComponents(pieces.astype(np.uint8), connectivity=4)
            if n <= 2:
                continue
            sizes = np.bincount(comp[pieces], minlength=n)
            real = [i for i in range(1, n) if sizes[i] >= min_piece]
            if len(real) < 2:
                continue
            # seeds = the real pieces; everything else in M (cut pixels, dust) goes to
            # the nearest piece without leaving M -> the cut ends up zero-width
            seed = np.zeros(comp.shape, np.int32)
            for k, i in enumerate(real, 1):
                seed[comp == i] = k
            # grow inside M's fillable pixels (cut pixels count as fillable here),
            # then line pixels go to the nearest piece
            assign = _grow_leftovers(seed, M & (free_c | cut_c))
            keep = max(range(1, len(real) + 1), key=lambda k: sizes[real[k - 1]])
            for k in range(1, len(real) + 1):
                if k == keep:
                    continue
                nl = self._new_label()
                self.col[nl], self.filled[nl] = self.col[L], self.filled[L]
                lab_c[M & (assign == k)] = nl
                n_new += 1
            n_split += 1

        if n_split:
            self.cuts.append(ipts)
            if record:
                self._record(bb, before)
            self.dirty = bb
        return dict(split=n_split, new=n_new)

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
                self.cut(c, record=False)
                if not self.cuts or self.cuts[-1] is not c:
                    self.cuts.append(np.asarray(c, np.int32))    # keep it even if it split nothing now
        self._carry_colors(old_labels, old_col, old_fil)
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
    def region_colors(self) -> np.ndarray:
        """Stable pseudo-random colour per region id (for the region view)."""
        ids = np.arange(self.next_label, dtype=np.float64)
        hsv = np.stack([(ids * 0.61803398875 % 1.0) * 180,
                        110 + (ids * 0.3819660113 % 1.0) * 80,
                        np.full_like(ids, 235)], 1).astype(np.uint8)
        rgb = cv2.cvtColor(hsv[None], cv2.COLOR_HSV2RGB)[0]
        return rgb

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