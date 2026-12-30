from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor as col
from pathlib import Path
from math import cos, sin, pi

base = Path(__file__).resolve().parent
ink = "#172e43"
blue = "#0b716c"
muted = "#4e6576"
grey = "#c0cbd1"
pale = "#e5f4f0"
orange = "#b34723"


def line(a, b, sw=1.4, color=ink):
    c.setLineWidth(sw)
    c.setStrokeColor(col(color))
    c.line(*a, *b)


def point(p, fill="#ffffff", r=3.4, stroke=ink):
    c.setStrokeColor(col(stroke))
    c.setFillColor(col(fill))
    c.setLineWidth(1)
    c.circle(*p, r, fill=1)


def text(x, y, label, size=9, color=ink, bold=False, center=True):
    c.setFillColor(col(color))
    c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    (c.drawCentredString if center else c.drawString)(x, y, label)


def end():
    c.showPage()
    c.save()


c = canvas.Canvas(str(base / "gateway.pdf"), pagesize=(460, 122))
c.setTitle("Two-dimensional clusters attached at single gateways")
nodes = [(25, 59), (84, 59), (143, 95), (153, 26), (253, 85), (256, 27)]
for k, l in [(0, 1), (1, 2), (1, 3), (2, 4), (3, 5), (4, 5)]:
    line(nodes[k], nodes[l], 1.7)
for j, angle in [(2, 2.9), (3, -2.9), (4, 0.4), (5, -0.45)]:
    a, b = nodes[j]
    x = a + 25 * cos(angle)
    y = b + 14 * sin(angle)
    c.setFillColor(col(pale))
    c.setStrokeColor(col(blue))
    c.setLineWidth(0.8)
    c.ellipse(x - 25, y - 14, x + 25, y + 14, fill=1)
    for dx, dy in [(-12, 3), (-6, -7), (-4, 6), (6, 3), (13, -3), (4, -6)]:
        point((x + dx, y + dy), blue, 1.45, blue)
for a in nodes[2:]:
    point(a, r=3.3)
c.setFillColor(col(ink))
c.rect(21, 55, 8, 8, fill=1, stroke=0)
text(25, 44, "Depot", 9, ink, True)
point(nodes[1], ink, 2)
text(170, 57, "Backbone", 9, ink, True)
line((324, 10), (324, 111), 0.5, grey)
for ix, (name, desc) in enumerate(
    [
        ("Cluster", "Continuous 2D demand"),
        ("Gateway", "One entry and exit"),
        ("Backbone", "Two-way road distances"),
    ]
):
    y = 98 - ix * 34
    if ix == 0:
        point((341, y), pale, 5, blue)
    if ix == 1:
        point((341, y))
    if ix == 2:
        line((335, y), (347, y), 1.7)
    text(354, y - 2, name, 9, ink, True, False)
    text(354, y - 14, desc, 8.2, muted, False, False)
end()
c = canvas.Canvas(str(base / "obstruction.pdf"), pagesize=(460, 108))
c.setTitle("A unit-length K2,3 backbone")
nodes = [(17, 53), (162, 53), (89, 94), (89, 53), (89, 12)]
for j in range(2, 5):
    for i in range(2):
        line(nodes[i], nodes[j], 1.7, blue if j == 2 else muted)
for j, a in enumerate(nodes):
    if j:
        point(a, blue if j in (1, 2) else "#ffffff", 4, blue if j in (1, 2) else ink)
c.setFillColor(col(ink))
c.rect(13, 49, 8, 8, fill=1, stroke=0)
for x, y, s in [(10, 40, "o"), (169, 40, "a"), (89, 80, "u"), (89, 39, "v"), (89, 0, "w")]:
    text(x, y, s, 10, ink, True)
line((192, 3), (192, 105), 0.6, grey)
text(211, 91, "Required gateways", 9.5, ink, True, False)
text(414, 91, "Tour length", 9.5, ink, True)
for j, (label, cost) in enumerate([("a, u", 4), ("a, u, v", 4), ("a, u, w", 4), ("a, u, v, w", 6)]):
    y = 69 - j * 20
    line((211, y + 13), (449, y + 13), 0.4, grey)
    text(211, y, label, 10, ink, False, False)
    text(414, y, str(cost), 10, (orange if j == 3 else ink), True)
end()
