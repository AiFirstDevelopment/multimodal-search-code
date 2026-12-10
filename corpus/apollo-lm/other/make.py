"""Makes the chart and the slide in this folder from figures in the handbook's tables (pages 366 and 386).
Run once by the author; the images are committed. uv run corpus/apollo-lm/other/make.py"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent
FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


# A bar chart: engine thrust in pounds (handbook pages 366 and 386).
bars = [("Descent engine,\nfull throttle", 9870), ("Descent engine,\nminimum", 1050), ("Ascent engine", 3500)]
img = Image.new("RGB", (1200, 800), "white")
d = ImageDraw.Draw(img)
d.text((60, 40), "Lunar Module engine thrust (pounds)", font=font(44, True), fill="black")
base, top, left = 690, 150, 140
d.line([(left, base), (1140, base)], fill="black", width=3)
for i, (label, value) in enumerate(bars):
    x = left + 60 + i * 330
    h = (base - top) * value / 10000
    d.rectangle([x, base - h, x + 200, base], fill=(60, 110, 190))
    d.text((x + 100, base - h - 40), f"{value:,}", font=font(34, True), fill="black", anchor="ma")
    d.multiline_text((x + 100, base + 15), label, font=font(28), fill="black", anchor="ma", align="center")
img.save(HERE / "chart.png")

# A slide: three facts about the engines (handbook pages 366 and 386).
img = Image.new("RGB", (1280, 720), (24, 40, 72))
d = ImageDraw.Draw(img)
d.text((80, 70), "The Lunar Module's two engines", font=font(56, True), fill="white")
facts = [
    "Descent engine throttles from 1,050 to 9,870 pounds of thrust",
    "Ascent engine has a fixed thrust of 3,500 pounds",
    "Ascent engine reaches 90% thrust 0.310 second after start",
]
for i, fact in enumerate(facts):
    y = 230 + i * 130
    d.ellipse([90, y + 14, 112, y + 36], fill=(250, 190, 60))
    d.text((140, y), fact, font=font(38), fill="white")
img.save(HERE / "slide.png")
print("chart.png, slide.png")
