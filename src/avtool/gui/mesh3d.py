"""Interactive model viewport: a small software rasterizer plus a QWidget (no OpenGL).

An outfit model is 60k-350k triangles.  Drawing one QPainter polygon per triangle costs about 4 s
per frame at 512x512 (measured on Hulkbuster's 329k-triangle body), which cannot support dragging,
so the triangles are rasterized here with numpy and painted as a single image.

    scene = scene_from_nesh(nesh)                     # plain data, safe in a worker thread
    arr   = render_array(scene, yaw, pitch, zoom, pan, 512)     # (512, 512, 3) uint8
    w     = ModelViewport(); w.set_scene(scene)

Rasterizing: back faces are dropped, then every triangle is walked row by row (a horizontal line
crosses a triangle at two edges, so each row is one span); each span is written into the pixel
buffer in far-to-near triangle order, so a nearer triangle simply overwrites a farther one.  Cost
is proportional to the drawn area, not to the bounding boxes or the triangle count alone.

The camera is orthographic: left-drag rotates, wheel zooms, right/middle-drag pans, double-click
(or R) resets.  While the mouse moves the view is drawn at half resolution, then re-rendered at
full resolution with 2x supersampling when it settles.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

# material-slot colours (index modulo the table); shading multiplies them
BASE_COLOURS = np.array([[196, 198, 205], [188, 156, 128], [146, 168, 200], [162, 196, 158],
                         [208, 178, 138], [178, 158, 192], [150, 190, 190], [206, 168, 166],
                         [176, 176, 150], [160, 170, 180]], np.float32)
SHADES = 12                       # brightness steps per slot
LIGHT = np.array([0.30, 0.42, 0.86], np.float32)
LIGHT /= np.linalg.norm(LIGHT)
BACKGROUND = np.array([22, 24, 28], np.uint8)


@dataclass
class Scene:
    """Model geometry ready for the viewport (game space, centred on its own bounds)."""
    verts: np.ndarray                  # (n, 3) float32
    tris: np.ndarray                   # (m, 3) int32
    slot: np.ndarray                   # (m,) int16  material slot per triangle
    radius: float                      # half the larger extent, in the same units
    meshes: int = 0
    parts: int = 0
    tris_total: int = 0                # triangles in the model (all LODs, no shadows)
    lod_note: str = ""
    extra: Dict[str, object] = field(default_factory=dict)


# ------------------------------------------------------------------ scene building
def scene_from_nesh(nesh, *, include_shadow: bool = False) -> Optional[Scene]:
    """Every mesh at its own highest LOD (level 0 parts always, they ignore distance).

    LOD levels are per mesh: a body can hold L1..L10 while a prop only ever has L4/L5, so a single
    global "highest level" drops every mesh whose ladder starts lower -- that is why the old
    preview showed one submesh.  Static far-LOD copies and the shadow pass are skipped.
    """
    from ..export.models import to_gltf_space
    V: List[np.ndarray] = []
    T: List[np.ndarray] = []
    S: List[np.ndarray] = []
    base = 0
    parts = total = 0
    for mi, m in enumerate(nesh.meshes):
        total += sum(p.num_triangles for p in m.parts if not p.is_shadow)
        lods = sorted({p.lod for p in m.parts if not p.is_shadow})
        nz = [x for x in lods if x > 0]
        keep = {0, min(nz)} if nz else {0}
        D = nesh.decode(mi)
        if "Position" not in D:
            continue
        P = to_gltf_space(np.asarray(D["Position"], np.float64)).astype(np.float32)
        k = 0
        for p in m.parts:
            if p.lod not in keep or (p.is_shadow and not include_shadow):
                continue
            t = nesh.triangles(mi, p, D["Position"])
            if not len(t):
                continue
            T.append(t.astype(np.int32) + base)
            S.append(np.full(len(t), p.material_slot, np.int16))
            k += len(t)
            parts += 1
        if k:
            V.append(P)
            base += len(P)
    if not T:
        return None
    verts = np.concatenate(V)
    tris = np.concatenate(T)
    lo, hi = verts.min(0), verts.max(0)
    verts = verts - (lo + hi) / 2
    return Scene(verts, tris, np.concatenate(S), float(np.max(hi - lo)) / 2 or 1.0,
                 meshes=len(V), parts=parts, tris_total=total,
                 lod_note=", ".join(str(x) for x in sorted({p.lod for m in nesh.meshes
                                                            for p in m.parts if not p.is_shadow})))


# ------------------------------------------------------------------ palette
def _palette() -> np.ndarray:
    table = np.zeros((len(BASE_COLOURS) * SHADES, 3), np.uint8)
    for s in range(len(BASE_COLOURS)):
        for k in range(SHADES):
            table[s * SHADES + k] = np.clip(BASE_COLOURS[s] * (0.26 + 0.74 * k / (SHADES - 1)), 0, 255)
    return table


PALETTE = _palette()


def _rotation(yaw: float, pitch: float) -> np.ndarray:
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    rz = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], np.float32)
    return rx @ rz


# ------------------------------------------------------------------ rasterizer
def _ragged_offsets(counts: np.ndarray) -> np.ndarray:
    """0..n-1 restarting per span: the offset inside each run of ``counts``."""
    total = int(counts.sum())
    if not total:
        return np.zeros(0, np.int64)
    starts = np.cumsum(counts) - counts
    return np.arange(total, dtype=np.int64) - np.repeat(starts, counts)


def _fill(buf: np.ndarray, width: int, height: int, f: np.ndarray) -> int:
    """Write one screen-space face list (rows: ax, ay, az, bx, by, bz, cx, cy, cz, palette)
    into ``buf`` (palette indices, raveled) far to near.  Returns the number of spans drawn."""
    ax, ay, az, bx, by, bz, cx, cy, cz = (f[:, i].astype(np.float32) for i in range(9))
    pal = f[:, 9]
    # rows this triangle can touch
    ylo = np.clip(np.ceil(np.minimum(np.minimum(ay, by), cy)), 0, height - 1).astype(np.int32)
    yhi = np.clip(np.floor(np.maximum(np.maximum(ay, by), cy)), 0, height - 1).astype(np.int32)
    cnt = (yhi - ylo + 1).astype(np.int64)
    live = cnt > 0
    if not live.any():
        return 0
    idx = np.nonzero(live)[0]
    cnt = cnt[idx]
    total = int(cnt.sum())
    tri = np.repeat(idx, cnt)
    row = (np.repeat(ylo[idx], cnt) + _ragged_offsets(cnt)).astype(np.float32)

    def edge_x(x0, y0, x1, y1):
        dy = y1 - y0
        t = (row - y0) / np.where(np.abs(dy) > 1e-9, dy, 1e-9)
        return np.where((np.abs(dy) > 1e-9) & (t >= 0) & (t <= 1), x0 + t * (x1 - x0), np.nan)

    xs = np.stack([edge_x(ax[tri], ay[tri], bx[tri], by[tri]),
                   edge_x(bx[tri], by[tri], cx[tri], cy[tri]),
                   edge_x(cx[tri], cy[tri], ax[tri], ay[tri])])
    # a row crosses the outline at two edges; rows without two crossings do not touch the triangle
    hit = np.isfinite(xs)
    n_hit = hit.sum(0)
    xl = np.where(hit, xs, np.inf).min(0)
    xr = np.where(hit, xs, -np.inf).max(0)
    ok = (n_hit >= 2) & np.isfinite(xl) & np.isfinite(xr)   # 3 when the row hits a vertex
    if not ok.any():
        return 0
    xl, xr, tri, row = xl[ok], xr[ok], tri[ok], row[ok]
    x0 = np.clip(np.ceil(xl - 0.5), 0, width - 1).astype(np.int32)
    x1 = np.clip(np.floor(xr + 0.5), 0, width - 1).astype(np.int32)
    npx = (x1 - x0 + 1).astype(np.int64)
    good = npx > 0
    if not good.any():
        return 0
    x0, npx, tri, row = x0[good], npx[good], tri[good], row[good]

    # depth of the span's centre decides the drawing order (far first, near overwrites)
    den = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
    den = np.where(np.abs(den) < 1e-9, 1e-9, den)
    # depth of every span from the triangle's plane: z = az + zx*(x-ax) + zy*(y-ay)
    zx = ((bz - az) * (cy - ay) - (cz - az) * (by - ay)) / den
    zy = ((bx - ax) * (cz - az) - (cx - ax) * (bz - az)) / den
    cx_px = x0 + npx / 2.0
    depth = (az[tri] + zx[tri] * (cx_px - ax[tri]) + zy[tri] * (row - ay[tri])).astype(np.float32)
    order = np.argsort(depth, kind="stable")
    x0, npx, row, tri = x0[order], npx[order], row[order], tri[order]

    offs = _ragged_offsets(npx)
    flat = np.repeat(row.astype(np.int64) * width + x0, npx) + offs   # +1 per pixel along the row
    inside = (flat >= 0) & (flat < width * height)
    buf[flat[inside]] = np.repeat(pal[tri], npx)[inside].astype(np.uint16)
    return len(npx)


def render_array(scene: Scene, yaw: float, pitch: float, zoom: float, pan: Sequence[float],
                 width: int, ss: int = 2, height: Optional[int] = None) -> np.ndarray:
    """Render to a (height, width, 3) uint8 array; ``pan`` is in output pixels."""
    width, height = int(width), int(height or width)
    ss = max(1, int(ss))
    W, H = width * ss, height * ss                             # draw big, then box-filter down
    R = _rotation(yaw, pitch)
    P = scene.verts @ R.T
    scale = zoom * (0.5 * min(W, H) - 10 * ss) / scene.radius
    x = W / 2 + P[:, 0] * scale + pan[0] * ss
    y = H / 2 - P[:, 1] * scale - pan[1] * ss
    z = P[:, 2]

    t = scene.tris
    ax, bx, cx = x[t[:, 0]], x[t[:, 1]], x[t[:, 2]]
    ay, by, cy = y[t[:, 0]], y[t[:, 1]], y[t[:, 2]]
    area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    keep = np.isfinite(area) & (area < 0)                      # back faces (screen y points down)
    if not keep.any():
        keep = np.isfinite(area)
    t = t[keep]
    # flat shading from the face normal in view space (two-sided)
    n = np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]])
    ln = np.linalg.norm(n, axis=1)
    ln[ln == 0] = 1
    lam = np.abs((n / ln[:, None]) @ LIGHT)
    shade = np.clip((0.30 + 0.70 * lam) * (SHADES - 1), 0, SHADES - 1).astype(np.float32)
    pal = (scene.slot[keep].astype(np.int32) % len(BASE_COLOURS)) * SHADES + shade
    face = np.stack([x[t[:, 0]], y[t[:, 0]], z[t[:, 0]],
                     x[t[:, 1]], y[t[:, 1]], z[t[:, 1]],
                     x[t[:, 2]], y[t[:, 2]], z[t[:, 2]], pal], 1).astype(np.float32)

    buf = np.full(W * H, len(PALETTE), np.uint16)              # len(PALETTE) = background
    _fill(buf, W, H, face)

    rgb = np.empty((W * H, 3), np.uint8)
    drawn = buf != len(PALETTE)
    rgb[drawn] = PALETTE[buf[drawn]]
    rgb[~drawn] = BACKGROUND
    out = rgb.reshape(H, W, 3)
    if ss > 1:
        out = out.reshape(height, ss, width, ss, 3).mean((1, 3)).astype(np.uint8)
    return out


# ------------------------------------------------------------------ widget
try:                                    # Qt is optional: the rasterizer above stays importable
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtGui import QColor, QFont, QImage, QPainter
    from PySide6.QtWidgets import QWidget
except Exception:                       # pragma: no cover - headless without PySide6
    QWidget = None                      # type: ignore[assignment]


def _qimage(arr: np.ndarray):
    """A QImage that owns its pixels (the numpy buffer can be released)."""
    h, w, _c = arr.shape
    return QImage(np.ascontiguousarray(arr).data, w, h, 3 * w, QImage.Format_RGB888).copy()


if QWidget is not None:

    class ModelViewport(QWidget):
        """Rotatable, zoomable model view; shows a hint when there is no scene."""

        def __init__(self, parent=None):
            super().__init__(parent)
            self.setMinimumSize(320, 320)
            self.setFocusPolicy(Qt.StrongFocus)
            self._scene: Optional[Scene] = None
            self._yaw, self._pitch, self._zoom = 0.55, -0.12, 1.0
            self._pan = [0.0, 0.0]
            self._drag: Optional[tuple] = None
            self._image = None
            self._key = None
            self._quality = 2                            # 2 = full + supersampled, 1 = draft

        # -- public
        def set_scene(self, scene: Optional[Scene]) -> None:
            self._scene = scene
            self.reset()
            if scene is None:
                self._image = None
                self.update()

        def reset(self) -> None:
            self._yaw, self._pitch, self._zoom = 0.55, -0.12, 1.0
            self._pan = [0.0, 0.0]
            self._invalidate()

        def _invalidate(self) -> None:
            self._image = None
            self._key = None
            self.update()

        # -- input
        def mousePressEvent(self, ev) -> None:
            self._drag = ("pan" if ev.button() in (Qt.RightButton, Qt.MiddleButton) else "rotate",
                          ev.position().toPoint())
            ev.accept()

        def mouseMoveEvent(self, ev) -> None:
            if self._drag is None or self._scene is None:
                return
            mode, last = self._drag
            p = ev.position().toPoint()
            dx, dy = p.x() - last.x(), p.y() - last.y()
            if mode == "rotate":
                self._yaw += dx * 0.012
                self._pitch = max(-1.5, min(1.5, self._pitch + dy * 0.012))
            else:
                self._pan[0] += dx
                self._pan[1] += dy
            self._drag = (mode, p)
            self._quality = 1                            # draft while the mouse moves
            self._invalidate()

        def mouseReleaseEvent(self, ev) -> None:
            if self._drag is not None:
                self._drag = None
                self._quality = 2
                self._invalidate()
            ev.accept()

        def mouseDoubleClickEvent(self, ev) -> None:
            self.reset()
            ev.accept()

        def wheelEvent(self, ev) -> None:
            if self._scene is None:
                return
            self._zoom = max(0.2, min(12.0, self._zoom * (1.0015 ** ev.angleDelta().y())))
            self._invalidate()

        def keyPressEvent(self, ev) -> None:
            if ev.key() == Qt.Key_R:
                self.reset()
            else:
                super().keyPressEvent(ev)

        # -- painting
        def paintEvent(self, _ev) -> None:
            p = QPainter(self)
            p.fillRect(self.rect(), QColor(int(BACKGROUND[0]), int(BACKGROUND[1]), int(BACKGROUND[2])))
            if self._scene is None or self._image is None:
                p.setPen(QColor(150, 155, 165))
                p.drawText(self.rect(), Qt.AlignCenter,
                           "No 3D preview" if self._scene is None else "Rendering…")
                if self._scene is None:
                    return
            img = self._render(self.width(), self.height())
            if img is not None:
                p.drawImage(0, 0, img)
            s = self._scene
            if s is None:
                return
            p.setPen(QColor(150, 156, 166))
            f = QFont(self.font())
            f.setPointSizeF(max(7.5, f.pointSizeF() - 1.0))
            p.setFont(f)
            p.drawText(8, self.height() - 8,
                       f"{s.meshes} mesh(es) · {len(s.tris):,} of {s.tris_total:,} triangles · "
                       f"drag rotate · wheel zoom · right-drag pan · double-click reset")

        def _render(self, w: int, h: int):
            s = self._scene
            if s is None:
                return None
            key = (w, h, round(self._yaw, 3), round(self._pitch, 3), round(self._zoom, 3),
                   round(self._pan[0], 1), round(self._pan[1], 1), self._quality)
            if self._image is not None and self._key == key:
                return self._image
            try:
                if self._quality == 1:                       # half resolution, upscaled
                    sw, sh = max(64, w // 2), max(64, h // 2)
                    arr = render_array(s, self._yaw, self._pitch, self._zoom,
                                       (self._pan[0] / 2, self._pan[1] / 2), sw, ss=1, height=sh)
                    img = _qimage(arr).scaled(w, h, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
                else:
                    arr = render_array(s, self._yaw, self._pitch, self._zoom,
                                       (self._pan[0], self._pan[1]), w, ss=2, height=h)
                    img = _qimage(arr)
            except Exception:                                # never lose the browser on a preview
                import logging
                logging.getLogger("avtool.gui").exception("3D preview failed")
                return None
            self._image = img
            self._key = key
            return img
else:                                   # pragma: no cover - PySide6 missing
    class ModelViewport:                # type: ignore[no-redef]
        def __init__(self, *a, **kw):
            raise RuntimeError("PySide6 is not available")
