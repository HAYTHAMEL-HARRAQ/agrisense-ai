"""Image d'aperçu pour le README : fond Sentinel-2 + parcelles colorées par stress hydrique."""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
COLORS = {"élevé": (214, 64, 43), "moyen": (233, 162, 59), "faible": (63, 157, 90)}


def main(out=DOCS / "img" / "apercu.jpg", width=1400):
    s = json.loads((DOCS / "data" / "summary.json").read_text(encoding="utf-8"))
    state = json.loads((DOCS / "data" / "parcels_state.json").read_text(encoding="utf-8"))
    geo = json.loads((DOCS / "data" / "parcels.geojson").read_text(encoding="utf-8"))
    base = Image.open(DOCS / "img" / "basemap.jpg").convert("RGBA")
    south, west, north, east = s["basemap_bounds"]
    W, H = base.size
    xy = lambda lon, lat: ((lon - west) / (east - west) * W, (north - lat) / (north - south) * H)  # noqa: E731
    over = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    for f in geo["features"]:
        lvl = state[str(f["properties"]["id"])]["stress_level"]
        rings = f["geometry"]["coordinates"]
        d.polygon([xy(*p) for p in rings[0]], fill=COLORS[lvl] + (190,), outline=(255, 255, 255, 230))
    img = Image.alpha_composite(base, over).convert("RGB")
    img = img.resize((width, int(H * width / W)))
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 26)
    except OSError:
        font = ImageFont.load_default()
    d.rectangle([0, 0, width, 92], fill=(15, 59, 44))
    d.text((18, 10), f"AgriSense AI - stress hydrique des vergers d'agrumes, Sentinel-2 du {s['satellite']['last']}",
           fill=(255, 255, 255), font=font)
    x = 18
    for lvl, col in COLORS.items():
        d.rectangle([x, 54, x + 24, 78], fill=col)
        d.text((x + 32, 52), f"stress {lvl}", fill=(255, 255, 255), font=font)
        x += 230
    img.save(out, quality=85)
    print(out)


if __name__ == "__main__":
    main(*sys.argv[1:])
