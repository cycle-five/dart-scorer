"""Board effects: light up the dartboard cell each dart landed in.

Pure drawing from (frame, calibration, the round's darts, time), so it can be
tested without a camera by checking which pixels changed. Board coordinates
are millimetres, centre origin, x right, y down, 20 at the top; the mapping
takes canonical coordinates (board mm + ``config.CANONICAL_CENTER``).

Nothing here raises into the caller: on the first internal failure one line
is printed and the object becomes a no-op.
"""

import math
import os
import subprocess
import time

import cv2
import numpy as np

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import config
from .board import as_mapping

RING_BOUNDS_MM = {
    "bull": (0.0, config.INNER_BULL_RADIUS),
    "outer_bull": (config.INNER_BULL_RADIUS, config.OUTER_BULL_RADIUS),
    "inner_single": (config.OUTER_BULL_RADIUS, config.TRIPLE_INNER_RADIUS),
    "triple": (config.TRIPLE_INNER_RADIUS, config.TRIPLE_OUTER_RADIUS),
    "outer_single": (config.TRIPLE_OUTER_RADIUS, config.DOUBLE_INNER_RADIUS),
    "double": (config.DOUBLE_INNER_RADIUS, config.DOUBLE_OUTER_RADIUS),
}

# Singles split into inner/outer by the stored position's radius against the
# middle of the triple ring.
_SINGLE_SPLIT_MM = (config.TRIPLE_INNER_RADIUS + config.TRIPLE_OUTER_RADIUS) / 2
_MAX_ALPHA = 0.97
_PULSE_GAIN = 2.0  # pulse level (config.FX_PULSE_EXTRA_ALPHA) -> alpha multiplier
_PX_LIMIT = 1e7


def cells_for(segment, board_xy):
    """The cells a dart with this segment (and stored position) lights."""
    if not isinstance(segment, str) or not segment:
        return []
    if segment == "D_BULL":
        return [("bull", None)]
    if segment == "S_BULL":
        return [("outer_bull", None)]
    kind, digits = segment[0], segment[1:]
    if kind not in "SDT" or not digits.isdigit():
        return []
    number = int(digits)
    if number not in config.SECTOR_ORDER:
        return []
    if kind == "T":
        return [("triple", number)]
    if kind == "D":
        return [("double", number)]
    if board_xy is None:
        return [("inner_single", number), ("outer_single", number)]
    try:
        r = math.hypot(float(board_xy[0]), float(board_xy[1]))
    except (TypeError, ValueError):
        return [("inner_single", number), ("outer_single", number)]
    if not math.isfinite(r):
        return [("inner_single", number), ("outer_single", number)]
    return [("inner_single" if r < _SINGLE_SPLIT_MM else "outer_single", number)]


def _arc(r, a0, a1, step_deg):
    n = max(2, int(math.ceil(abs(a1 - a0) / step_deg)) + 1)
    a = np.radians(np.linspace(a0, a1, n))
    return np.c_[r * np.sin(a), -r * np.cos(a)]


def cell_polygon_mm(ring, number, step_deg=3.0):
    """Outline of a cell in board mm, as one fillable path: the outer arc one
    way, then the inner arc back (bull cells over the full circle)."""
    r_in, r_out = RING_BOUNDS_MM[ring]
    if number is None:
        outer = _arc(r_out, 0.0, 360.0, step_deg)
        if r_in == 0.0:
            return outer
        return np.vstack([outer, _arc(r_in, 360.0, 0.0, step_deg)])
    k = config.SECTOR_ORDER.index(number)
    a0, a1 = 18.0 * k - 9.0, 18.0 * k + 9.0
    return np.vstack([_arc(r_out, a0, a1, step_deg), _arc(r_in, a1, a0, step_deg)])


def _polygon_float(mapping, ring, number):
    if not hasattr(mapping, "to_image_many"):
        mapping = as_mapping(mapping)
    canon = cell_polygon_mm(ring, number) + np.array(config.CANONICAL_CENTER, dtype=np.float64)
    return np.asarray(mapping.to_image_many(canon), dtype=np.float64).reshape(-1, 2)


def cell_polygon_px(mapping, ring, number):
    """Cell outline in image pixels, (N, 2) int32; empty if any point is not
    finite."""
    pts = _polygon_float(mapping, ring, number)
    if not np.all(np.isfinite(pts)) or np.abs(pts).max() > _PX_LIMIT:
        return np.zeros((0, 2), np.int32)
    return np.round(pts).astype(np.int32)


def tier_for(total):
    if total >= 180:
        return "max"
    if total >= 140:
        return "high"
    if total >= 100:
        return "ton"
    if total >= 60:
        return "good"
    return "low"


def find_font_path():
    """A heavy sans font: the config override, else fontconfig's black then
    bold weight. Any failure gives None (Pillow's default font is used)."""
    if config.FX_FONT_PATH:
        return config.FX_FONT_PATH
    for pattern in ("sans:weight=black", "sans:bold"):
        try:
            res = subprocess.run(["fc-match", "-f", "%{file}", pattern], capture_output=True,
                                 text=True, timeout=2, check=True)
            path = res.stdout.strip()
            if path and os.path.exists(path):
                return path
        except Exception:  # noqa: BLE001 - fc-match is optional
            continue
    return None


def _load_font(font_path, size):
    if font_path:
        try:
            return ImageFont.truetype(font_path, size)
        except Exception:  # noqa: BLE001 - fall back to the built-in font
            pass
    return ImageFont.load_default(size=size)


def _shade(rgb, k):
    """Move a colour toward white (k > 0) or black (k < 0)."""
    a = np.array(rgb, np.float32)
    a = a + (255.0 - a) * k if k > 0 else a * (1.0 + k)
    return tuple(int(v) for v in np.clip(a, 0, 255))


def render_text(text, height_px, fill_bgr, font_path=None):
    """The text as a tightly cropped BGRA image about ``height_px`` tall: a
    top-lit gradient fill, a dark outline (~6% of the height), a soft drop
    shadow and a glow in the fill colour."""
    height_px = max(8, int(height_px))
    font = _load_font(font_path, height_px)
    left, top, right, bottom = font.getbbox(text)
    if bottom - top > 0:  # make the ink (not the em box) about height_px tall
        font = _load_font(font_path, max(6, int(round(height_px * height_px / (bottom - top)))))
        left, top, right, bottom = font.getbbox(text)
    outline = max(2, int(round(0.06 * height_px)))
    pad = int(0.3 * height_px) + outline
    tw, th = right - left, bottom - top
    size = (tw + 2 * pad, th + 2 * pad)
    origin = (pad - left, pad - top)

    ink = Image.new("L", size, 0)
    ImageDraw.Draw(ink).text(origin, text, font=font, fill=255)
    rim = Image.new("L", size, 0)
    ImageDraw.Draw(rim).text(origin, text, font=font, fill=255, stroke_width=outline)

    rgb = (fill_bgr[2], fill_bgr[1], fill_bgr[0])
    canvas = Image.new("RGBA", size, rgb + (0,))
    glow = rim.filter(ImageFilter.GaussianBlur(0.10 * height_px)).point(lambda v: min(255, int(v * 1.6)))
    canvas.alpha_composite(Image.merge("RGBA", [Image.new("L", size, c) for c in rgb] + [glow.point(lambda v: v * 3 // 4)]))
    shadow = rim.filter(ImageFilter.GaussianBlur(0.03 * height_px)).point(lambda v: int(v * 0.7))
    shifted = Image.new("L", size, 0)
    shifted.paste(shadow, (0, int(0.04 * height_px)))
    canvas.alpha_composite(Image.merge("RGBA", [Image.new("L", size, 0)] * 3 + [shifted]))
    canvas.alpha_composite(Image.merge("RGBA", [Image.new("L", size, 15)] * 3 + [rim]))
    grad = np.linspace(0.0, 1.0, size[1], dtype=np.float32)[:, None, None]
    top_rgb = np.array(_shade(rgb, 0.22), np.float32)
    bot_rgb = np.array(_shade(rgb, -0.28), np.float32)
    body = (top_rgb * (1 - grad) + bot_rgb * grad) * np.ones((1, size[0], 1), np.float32)
    body_img = Image.fromarray(np.clip(body, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    body_img.putalpha(ink)
    canvas.alpha_composite(body_img)

    arr = np.asarray(canvas)
    ys, xs = np.nonzero(arr[..., 3] > 3)
    if len(xs):
        arr = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return np.ascontiguousarray(arr[..., [2, 1, 0, 3]])


def _blend_bgra(frame, img, cx, cy, opacity):
    """Alpha-blend a BGRA image centred on (cx, cy), clipped to the frame."""
    h, w = frame.shape[:2]
    ih, iw = img.shape[:2]
    x0, y0 = int(round(cx - iw / 2)), int(round(cy - ih / 2))
    fx0, fy0, fx1, fy1 = max(x0, 0), max(y0, 0), min(x0 + iw, w), min(y0 + ih, h)
    if fx1 <= fx0 or fy1 <= fy0:
        return
    part = img[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0]
    a = part[..., 3:4].astype(np.float32) * (opacity / 255.0)
    region = frame[fy0:fy1, fx0:fx1]
    out = region + (part[..., :3].astype(np.float32) - region) * a
    region[:] = np.clip(out + 0.5, 0, 255).astype(np.uint8)


class BoardFX:
    def __init__(self, mapping, clock=time.monotonic, out=print):
        self._clock = clock
        self._out = out
        self._mapping = None
        self._cache = {}
        self._layers = {}
        self._ppm = None
        self._darts = []
        self._first_seen = {}
        self.enabled = False
        self._announced = False
        self.flash = None
        self._flash_scale = 1.0
        self._texts = {}
        self._font = None
        self._ids = set()
        self._total = None
        if mapping is None:
            return
        try:
            if hasattr(mapping, "to_image_many"):
                self._mapping = mapping
            else:
                self._mapping = as_mapping(mapping)
            self.enabled = True
            self._font = find_font_path()  # once, here: no subprocess on the camera thread
        except Exception as e:  # noqa: BLE001 - must never raise into the caller
            self._disable(e)

    def _disable(self, error):
        if self.enabled or not self._announced:
            self._out(f"board effects: disabled ({error})")
            self._announced = True
        self.enabled = False

    def set_round(self, darts):
        if not self.enabled or darts is None:
            return
        try:
            now = self._clock()
            live = [d for d in darts]
            ids = {d["id"] for d in live}
            if ids and self._ids and ids.isdisjoint(self._ids):
                self._total = None  # a new round
            for d in live:
                self._first_seen.setdefault(d["id"], now)
            for gone in set(self._first_seen) - ids:
                del self._first_seen[gone]
            self._darts = live
            if ids:
                self._ids = ids
            if len(live) < 3 and self._total is not None:
                # A deletion took a full round below three darts: the old total is stale.
                if self.flash is not None and self.flash.get("total") == self._total:
                    self.flash = None
                self._total = None
            if len(live) >= 3:
                total = self._total_of(live)
                if total != self._total:
                    self._total = total
                    self._start_flash(total, 1.0, now)
        except Exception as e:  # noqa: BLE001
            self._disable(e)

    @staticmethod
    def _total_of(darts):
        return int(sum(d.get("score") or 0 for d in darts))

    def _start_flash(self, total, scale, now):
        tier = tier_for(total)
        self.flash = {"text": f"{total}!" if tier == "max" else str(total), "tier": tier,
                      "started": now, "total": total}
        self._flash_scale = scale

    def round_ended(self, flash=True):
        """The darts were pulled: flash a short round's total (unless
        ``flash`` is False, as for a reset) and clear the lights."""
        if not self.enabled:
            return
        try:
            if flash and 1 <= len(self._darts) < 3 and self._total is None:
                self._start_flash(self._total_of(self._darts), 0.7, self._clock())
            self._darts = []
            self._first_seen = {}
            self._ids = set()
            self._total = None
        except Exception as e:  # noqa: BLE001
            self._disable(e)

    def _polygon(self, ring, number):
        key = (ring, number)
        if key not in self._cache:
            self._cache[key] = cell_polygon_px(self._mapping, ring, number)
        return self._cache[key]

    def _px_per_mm(self):
        if self._ppm is None:
            pts = np.array([config.CANONICAL_CENTER,
                            (config.CANONICAL_CENTER[0], config.CANONICAL_CENTER[1] - 100.0)])
            a, b = np.asarray(self._mapping.to_image_many(pts), dtype=np.float64).reshape(-1, 2)
            d = float(np.hypot(*(a - b))) / 100.0
            self._ppm = d if math.isfinite(d) and 0.05 < d < 1e4 else 1.5
        return self._ppm

    def _layer(self, cell, hits):
        """Cached light for one cell at one hit level: (x0, y0, colour, alpha)
        where colour is (h, w, 3) float32 and alpha (h, w, 1) float32 holds the
        fill, the soft halo spilling past the wires and the bright outline.
        Built once per (cell, hits); the per-frame work is a blend."""
        key = (cell, hits)
        if key in self._layers:
            return self._layers[key]
        poly = self._polygon(*cell)
        layer = None
        if len(poly) >= 3:
            ring = cell[0]
            base = np.array(config.FX_RING_COLORS[ring], np.float32)
            rim = base + (255.0 - base) * config.FX_OUTLINE_LIGHTEN
            sigma = max(1.5, config.FX_HALO_MM * self._px_per_mm())
            pad = int(math.ceil(3 * sigma)) + 3
            lo = poly.min(axis=0) - pad
            hi = poly.max(axis=0) + pad + 1
            if np.abs(lo).max() < _PX_LIMIT and hi[0] - lo[0] < 4000 and hi[1] - lo[1] < 4000:
                local = poly - lo.astype(np.int32)
                size = (int(hi[1] - lo[1]), int(hi[0] - lo[0]))
                fill = np.zeros(size, np.uint8)
                cv2.fillPoly(fill, [local], 255, cv2.LINE_AA)
                edge = np.zeros(size, np.uint8)
                if ring == "outer_bull":
                    half = len(local) // 2
                    outlines = [local[:half], local[half:]]
                else:
                    outlines = [local]
                cv2.polylines(edge, outlines, True, 255, config.FX_OUTLINE_PX, cv2.LINE_AA)
                fill_a = fill.astype(np.float32) / 255.0
                halo_a = cv2.GaussianBlur(fill_a, (0, 0), sigma)
                edge_a = edge.astype(np.float32) / 255.0
                body = config.FX_HIT_ALPHAS[hits - 1]
                alpha = np.maximum(fill_a * body, halo_a * body * config.FX_HALO_STRENGTH)
                rim_a = edge_a * config.FX_OUTLINE_ALPHA
                alpha = np.maximum(alpha, rim_a)
                mix = (edge_a * (alpha > 0))[..., None]
                colour = base * (1.0 - mix) + rim * mix
                ys, xs = np.nonzero(alpha > 0.004)
                if len(xs):
                    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                    layer = (int(lo[0]) + int(x0), int(lo[1]) + int(y0),
                             np.ascontiguousarray(colour[y0:y1, x0:x1]),
                             np.ascontiguousarray(alpha[y0:y1, x0:x1, None]))
        self._layers[key] = layer
        return layer

    def _pulse(self, dart_id, now):
        age = now - self._first_seen.get(dart_id, now)
        return config.FX_PULSE_EXTRA_ALPHA * max(0.0, 1.0 - age / config.FX_PULSE_SECONDS)

    def draw(self, frame):
        if not self.enabled:
            return frame
        try:
            self._draw(frame)
            self._draw_flash(frame)
        except Exception as e:  # noqa: BLE001
            self._disable(e)
        return frame

    def _draw(self, frame):
        now = self._clock()
        counts = {}
        pulses = {}
        misses = []
        for d in self._darts:
            xy = None
            if d.get("board_x_mm") is not None and d.get("board_y_mm") is not None:
                xy = (d["board_x_mm"], d["board_y_mm"])
            if d.get("segment") == "MISS":
                tip = (d.get("tip_x"), d.get("tip_y"))
                if None not in tip and math.isfinite(tip[0]) and math.isfinite(tip[1]):
                    misses.append(tip)
                continue
            for cell in cells_for(d.get("segment"), xy):
                counts[cell] = counts.get(cell, 0) + 1
                pulses[cell] = max(pulses.get(cell, 0.0), self._pulse(d["id"], now))

        h, w = frame.shape[:2]
        for cell, n in counts.items():
            layer = self._layer(cell, min(n, 3))
            if layer is None:
                continue
            lx, ly, colour, alpha = layer
            x0, y0 = max(lx, 0), max(ly, 0)
            x1, y1 = min(lx + alpha.shape[1], w), min(ly + alpha.shape[0], h)
            if x1 <= x0 or y1 <= y0:
                continue
            sl = (slice(y0 - ly, y1 - ly), slice(x0 - lx, x1 - lx))
            a = alpha[sl]
            if pulses[cell] > 0.0:
                a = np.minimum(a * (1.0 + _PULSE_GAIN * pulses[cell]), _MAX_ALPHA)
            region = frame[y0:y1, x0:x1]
            blended = region + (colour[sl] - region) * a
            region[:] = np.clip(blended + 0.5, 0, 255).astype(np.uint8)

        for tx, ty in misses:
            cv2.putText(frame, "miss", (int(round(tx)) + 6, int(round(ty)) + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    def _text_image(self, text, height_px, fill):
        key = (text, height_px, fill)
        img = self._texts.get(key)
        if img is None:
            img = render_text(text, height_px, fill, self._font)
            if len(self._texts) > 16:
                self._texts.clear()
            self._texts[key] = img
        return img

    def _flash_center(self, frame):
        h, w = frame.shape[:2]
        try:
            x, y = np.asarray(self._mapping.to_image_many(
                np.array([config.CANONICAL_CENTER], np.float64)), np.float64).reshape(-1, 2)[0]
            if math.isfinite(x) and math.isfinite(y) and 0 <= x < w and 0 <= y < h:
                return x, y
        except Exception:  # noqa: BLE001 - fall back to the frame centre
            pass
        return w / 2.0, h / 2.0

    def _draw_flash(self, frame):
        if self.flash is None:
            return
        age = self._clock() - self.flash["started"]
        if age >= config.FX_FLASH_SECONDS:
            self.flash = None
            return
        h, w = frame.shape[:2]
        frac, fill = config.FX_TIERS[self.flash["tier"]]
        img = self._text_image(self.flash["text"], int(round(frac * h * self._flash_scale)), tuple(fill))
        x = min(1.0, max(0.0, age / config.FX_FLASH_IN_SECONDS))
        scale = 0.6 + 0.4 * (1.0 - (1.0 - x) ** 3)
        scale = min(scale, 0.9 * w / img.shape[1])
        if abs(scale - 1.0) > 1e-3:
            size = (max(1, int(round(img.shape[1] * scale))), max(1, int(round(img.shape[0] * scale))))
            img = cv2.resize(img, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        left = config.FX_FLASH_SECONDS - age
        opacity = 1.0 if left >= config.FX_FLASH_OUT_SECONDS else max(0.0, left / config.FX_FLASH_OUT_SECONDS)
        cx, cy = self._flash_center(frame)
        _blend_bgra(frame, img, cx, cy, opacity)
