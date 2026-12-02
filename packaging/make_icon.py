"""Generate BiletScan's app icon: a verified ticket on a teal app tile.

Renders at 4x and downsamples for crisp edges, then writes a multi-size .ico
(plus a PNG preview). Run with the project venv's Python."""

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SS = 4                       # supersample factor
SIZE = 256
W = SIZE * SS

TEAL_TOP = (37, 126, 156)
TEAL_BOT = (19, 85, 109)
TEAL = (31, 111, 139)
WHITE = (255, 255, 255, 255)
GRAY = (176, 184, 188, 255)
GREEN = (46, 125, 50, 255)


def teal_tile():
    """Rounded square with a vertical teal gradient."""
    t = np.linspace(0, 1, W).reshape(W, 1)
    r = TEAL_TOP[0] + (TEAL_BOT[0] - TEAL_TOP[0]) * t
    g = TEAL_TOP[1] + (TEAL_BOT[1] - TEAL_TOP[1]) * t
    b = TEAL_TOP[2] + (TEAL_BOT[2] - TEAL_TOP[2]) * t
    rgb = np.concatenate([np.repeat(r, W, 1)[..., None],
                          np.repeat(g, W, 1)[..., None],
                          np.repeat(b, W, 1)[..., None]], 2).astype("uint8")
    grad = Image.fromarray(rgb, "RGB").convert("RGBA")
    mask = Image.new("L", (W, W), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, W - 1, W - 1],
                                           radius=int(W * 0.225), fill=255)
    tile = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    tile.paste(grad, (0, 0), mask)
    return tile


def build():
    img = teal_tile()

    # ticket geometry
    tw, th = int(W * 0.64), int(W * 0.47)
    tx, ty = (W - tw) // 2, (W - th) // 2 + int(W * 0.015)
    tr = int(W * 0.055)
    cy = ty + th // 2
    nr = int(th * 0.17)                       # perforation notch radius

    # soft drop shadow under the ticket
    sh = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle(
        [tx, ty + int(W * 0.012), tx + tw, ty + th + int(W * 0.012)],
        radius=tr, fill=(0, 0, 0, 95))
    img = Image.alpha_composite(img, sh.filter(ImageFilter.GaussianBlur(W * 0.014)))

    # ticket on its own layer so notches can be cut out (show the tile through)
    tk = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    td = ImageDraw.Draw(tk)
    td.rounded_rectangle([tx, ty, tx + tw, ty + th], radius=tr, fill=WHITE)
    td.ellipse([tx - nr, cy - nr, tx + nr, cy + nr], fill=(0, 0, 0, 0))
    td.ellipse([tx + tw - nr, cy - nr, tx + tw + nr, cy + nr], fill=(0, 0, 0, 0))

    # dashed perforation between the notches
    dash = int(th * 0.05)
    yy = ty + int(th * 0.10)
    while yy < ty + th - int(th * 0.10):
        td.line([tx + tw // 2, yy, tx + tw // 2, yy + dash], fill=(206, 212, 215, 255),
                width=max(1, int(W * 0.006)))
        yy += dash * 2

    # content lines on the left half of the ticket
    lx = tx + int(tw * 0.11)
    lh = int(th * 0.085)
    rows = [(int(tw * 0.30), TEAL + (255,)), (int(tw * 0.40), GRAY), (int(tw * 0.34), GRAY)]
    ly = ty + int(th * 0.24)
    gap = int(th * 0.20)
    for i, (wdt, col) in enumerate(rows):
        y = ly + i * gap
        td.rounded_rectangle([lx, y, lx + wdt, y + lh], radius=lh // 2, fill=col)
    img = Image.alpha_composite(img, tk)

    # green "verified" check badge, bottom-right of the ticket
    d = ImageDraw.Draw(img)
    br = int(W * 0.135)
    bx, by = tx + tw - int(tw * 0.04), ty + th - int(th * 0.02)
    d.ellipse([bx - br, by - br, bx + br, by + br], fill=GREEN,
              outline=WHITE, width=int(W * 0.014))
    c = br * 0.92
    d.line([(bx - c * 0.46, by + c * 0.02),
            (bx - c * 0.08, by + c * 0.38),
            (bx + c * 0.52, by - c * 0.40)],
           fill=WHITE, width=int(W * 0.024), joint="curve")

    return img.resize((SIZE, SIZE), Image.LANCZOS)


if __name__ == "__main__":
    icon = build()
    here = __file__.rsplit("\\", 1)[0] if "\\" in __file__ else "."
    icon.save(here + "\\biletscan_preview.png")
    icon.save(here + "\\biletscan.ico",
              sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("wrote biletscan.ico and biletscan_preview.png")
