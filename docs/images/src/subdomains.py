"""Regenerate: python3 subdomains.py  (writes ../subdomains.svg)."""

from pathlib import Path

FIRM, YEAR, INK, ACCENT = "#bbbbff", "#ffffaa", "#333333", "#cc6666"
W, H, R = 720, 290, 20
out = [
    f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" font-family="Arial, Helvetica, sans-serif">',
    f'  <rect width="{W}" height="{H}" fill="white" rx="4"/>',
    f'  <text x="{W / 2}" y="22" text-anchor="middle" font-size="13" fill="{INK}" font-weight="600">'
    "The example's three subdomains on the kept DOFs F1, F2, Y1, Y2</text>",
]


def panel(px, title, subtitle):
    out.append(
        f'  <rect x="{px}" y="38" width="220" height="200" rx="8" fill="none" stroke="#999" stroke-width="1.2"/>'
    )
    out.append(
        f'  <text x="{px + 110}" y="58" text-anchor="middle" font-size="11" fill="{INK}" font-weight="600">{title}</text>'
    )
    out.append(
        f'  <text x="{px + 110}" y="73" text-anchor="middle" font-size="10" fill="#666">{subtitle}</text>'
    )


def edge(a, b, label, at=0.5, dx=0, dy=-6, color="#555", width=2):
    (x1, y1), (x2, y2) = a, b
    out.append(
        f'  <line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>'
    )
    lx, ly = x1 + (x2 - x1) * at + dx, y1 + (y2 - y1) * at + dy
    out.append(
        f'  <text x="{lx:.1f}" y="{ly:.1f}" text-anchor="middle" font-size="11" fill="{color if color != "#555" else INK}">{label}</text>'
    )


def node(p, name, fill):
    x, y = p
    out.append(
        f'  <circle cx="{x}" cy="{y}" r="{R}" fill="{fill}" stroke="#555" stroke-width="1.5"/>'
    )
    out.append(
        f'  <text x="{x}" y="{y + 4.5}" text-anchor="middle" font-size="12" font-weight="bold" fill="{INK}">{name}</text>'
    )


# (W, F): complement onto the firms, S's firm block: one edge, W1's move
px = 15
panel(px, "(W, F): complement onto F", "S's firm block")
f1, f2 = (px + 55, 155), (px + 165, 155)
edge(f1, f2, "0.5", color=ACCENT, width=2.5)
out.append(
    f'  <text x="{px + 110}" y="182" text-anchor="middle" font-size="10" fill="{ACCENT}">W1\'s move</text>'
)
node(f1, "F1", FIRM)
node(f2, "F2", FIRM)

# (W, Y): complement onto the years, S's year block
px = 250
panel(px, "(W, Y): complement onto Y", "S's year block")
y1, y2 = (px + 55, 155), (px + 165, 155)
edge(y1, y2, "1.5")
node(y1, "Y1", YEAR)
node(y2, "Y2", YEAR)

# (F, Y): kept pair, G's block without e's Schur term
px = 485
panel(px, "(F, Y): kept pair", "G's block, without e's Schur term")
cf1, cf2, cy1, cy2 = (px + 55, 115), (px + 55, 200), (px + 165, 115), (px + 165, 200)
edge(cf1, cy1, "2")
edge(cf2, cy2, "2", dy=16)
edge(cf1, cy2, "1", at=0.25, dx=-2, dy=12)
edge(cf2, cy1, "1", at=0.25, dx=-2, dy=-6)
for p, n, c in (
    (cf1, "F1", FIRM),
    (cf2, "F2", FIRM),
    (cy1, "Y1", YEAR),
    (cy2, "Y2", YEAR),
):
    node(p, n, c)

out.append(
    f'  <text x="{W / 2}" y="268" text-anchor="middle" font-size="11" fill="{ACCENT}" font-weight="600">'
    "Every kept DOF lies in two subdomains, so every weight is 1/√2.</text>"
)
out.append("</svg>")
(Path(__file__).resolve().parent.parent / "subdomains.svg").write_text(
    "\n".join(out) + "\n"
)
