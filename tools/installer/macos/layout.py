"""Render the Finder install instructions in points at both display scales."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
FONTS = ROOT / "workbench/assets/fonts"
OUT = ROOT / "build/macos"


def layout():
    scale = 4
    surface = Image.new("RGB", (660 * scale, 412 * scale), "#FAF9FD")
    draw = ImageDraw.Draw(surface)

    def rect(x, y, w, h, radius, color):
        draw.rounded_rectangle((scale*x, scale*y, scale*(x+w), scale*(y+h)), radius*scale, fill=color)

    def line(y, text, weight, size, color):
        font = ImageFont.truetype(FONTS / f"Inter-{weight}.ttf", size * scale)
        draw.text((330 * scale, y * scale), text, anchor="mm", font=font, fill=color)

    line(51, "Install DIVA", "Bold", 30, "#2F2140")
    line(89, "Drag DIVA into Applications.", "Regular", 17, "#564A63")
    for x in (154, 506):
        rect(x - 98, 128, 196, 178, 24, "#EBE7F2")
        rect(x - 97, 129, 194, 176, 23, "#FFFFFF")
    purple = "#6C5191"
    rect(294, 196, 70, 6, 3, purple)
    for dy in (-20, 20):
        draw.line([(344*scale, (199+dy)*scale), (364*scale, 199*scale)], fill=purple, width=6*scale)
        rect(341, 196+dy, 6, 6, 3, purple)
    rect(361, 196, 6, 6, 3, purple)
    line(353, "Open DIVA and choose Help → Guided demo", "SemiBold", 15, purple)
    line(377, "Explore the included sample slide.", "Regular", 14, "#564A63")
    for factor, suffix in ((1, ""), (2, "@2x")):
        surface.resize((660*factor, 412*factor), Image.Resampling.LANCZOS).save(OUT / f"install{suffix}.png")


if __name__ == "__main__":
    layout()
