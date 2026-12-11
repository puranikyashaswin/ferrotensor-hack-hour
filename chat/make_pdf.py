#!/usr/bin/env python3
"""Draws the page that a chat model wrote: one A4 page, by hand, no library and no font files. Standard library only.

The model's reply is one line: `[pdf: Title] 1. First point. 2. Second point. 3. Third point. 4. Fourth point. 5. Fifth point.`
parse_reply() reads it, write_pdf() draws it (PDF 1.4, the standard fonts Helvetica and Helvetica-Bold): a dark page (#0c1014),
an amber bar (#e8a13c) at the left of the title, the title in white bold (40 pt), the points (22 pt, #e9edf1) with their
numbers in amber, and a small foot line.

usage: make_pdf.py "REPLY" OUT.pdf [--foot "TEXT"]     draw one reply
"""
import re
import sys
import textwrap

PAGE_W, PAGE_H = 595, 842  # A4 in points
BACKGROUND, AMBER, WHITE, INK, GREY = "#0c1014", "#e8a13c", "#ffffff", "#e9edf1", "#8b95a0"
TITLE_SIZE, POINT_SIZE, FOOT_SIZE = 40, 22, 9
TITLE_WRAP, POINT_WRAP, FOOT_WRAP = 20, 46, 96  # characters per line: safe for capitals too
LEFT, TITLE_X, TEXT_X, POINT_X, FOOT_X = 40, 62, 52, 86, 40
TITLE_LEAD, POINT_LEAD, POINT_GAP = 48, 30, 26   # line steps in points (title, a point's lines, between two points)
POINTS = 5
REPLY = re.compile(r"^\s*\[pdf: ([^\]\n]+?)\]\s*1\. (.+?) 2\. (.+?) 3\. (.+?) 4\. (.+?) 5\. (.+?)\s*$", re.S)


def parse_reply(text):
    """(title, [five points]) from a reply of the fixed form, else None. The whole reply must be the page: a reply that is cut
    short, has a missing point or carries more than one line is not one."""
    if not isinstance(text, str) or "\n" in text.strip():
        return None
    m = REPLY.match(text)
    if not m:
        return None
    title, points = m.group(1).strip(), [p.strip() for p in m.groups()[1:]]
    if not title or not all(points) or points[-1][-1] not in ".!?":   # a reply cut short ends in the middle of a word
        return None
    return title, points


def slug(title):
    """A file name from a title: lower case letters and digits, one dash between words."""
    s = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return s or "page"


def colour(hex_code):
    """A PDF colour (three numbers from 0 to 1) from #rrggbb."""
    h = hex_code.lstrip("#")
    return " ".join(("%.4f" % (int(h[i:i + 2], 16) / 255.0)).rstrip("0").rstrip(".") for i in (0, 2, 4))


def latin1(text):
    """Bytes that the standard fonts can draw (WinAnsi): a character outside Latin-1, or a control, becomes '?' or a space."""
    out = bytearray()
    for ch in text:
        code = ord(ch)
        if code < 32 or code == 127:
            out.append(32)
        elif code > 255 or 128 <= code < 160:
            out.append(ord("?"))
        else:
            out.append(code)
    return bytes(out)


def escape(raw):
    """Escapes the three characters that end or open a PDF string: backslash and the two round brackets."""
    return raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


def show(font, size, x, y, rgb, text):
    return b"BT /%s %d Tf %s rg %d %d Td (%s) Tj ET\n" % (font, size, colour(rgb).encode(), x, y, escape(latin1(text)))


def rect(rgb, x, y, w, h):
    return b"%s rg %d %d %d %d re f\n" % (colour(rgb).encode(), x, y, w, h)


def wrap(text, width):
    """Lines of at most `width` characters; a tab counts as one character, like the space it is drawn as."""
    return textwrap.wrap(text, width, expand_tabs=False)


def content(title, points, foot):
    """The page's drawing commands."""
    tlines = wrap(title, TITLE_WRAP) or [""]
    out = bytearray(rect(BACKGROUND, 0, 0, PAGE_W, PAGE_H))
    top = PAGE_H - 110  # baseline of the first title line
    lead = TITLE_LEAD
    out += rect(AMBER, LEFT, top - lead * (len(tlines) - 1) - 12, 8, lead * len(tlines) - 4)
    for i, line in enumerate(tlines):
        out += show(b"F2", TITLE_SIZE, TITLE_X, top - lead * i, WHITE, line)
    y = top - lead * (len(tlines) - 1) - 80
    for n, point in enumerate(points, 1):
        lines = wrap(point, POINT_WRAP) or [""]
        out += show(b"F2", POINT_SIZE, TEXT_X, y, AMBER, "%d." % n)
        for line in lines:
            if y < 70:
                raise ValueError("the points do not fit on one page")
            out += show(b"F1", POINT_SIZE, POINT_X, y, INK, line)
            y -= POINT_LEAD
        y -= POINT_GAP
    for i, line in enumerate(reversed(wrap(foot, FOOT_WRAP) or [""])):
        out += show(b"F1", FOOT_SIZE, FOOT_X, 36 + 13 * i, GREY, line)
    return bytes(out)


def write_pdf(path, title, points, foot):
    """Writes one A4 page to `path`: PDF 1.4 with a cross-reference table whose offsets are exact."""
    stream = content(title, points, foot)
    info = b"(" + escape(latin1(title)) + b")"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %d %d] /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>"
        % (PAGE_W, PAGE_H),
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"endstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
        b"<< /Title " + info + b" /Producer (chat/make_pdf.py) >>",
    ]
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root 1 0 R /Info 7 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    with open(path, "wb") as fh:
        fh.write(bytes(out))


def main(argv):
    if len(argv) < 2 or argv[0] in ("-h", "--help"):
        print(__doc__.strip().splitlines()[-1])
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    foot = argv[argv.index("--foot") + 1] if "--foot" in argv else "Text: the chat model. Page: chat/make_pdf.py."
    page = parse_reply(argv[0])
    if page is None:
        print("make_pdf.py: the reply is not a page of the form [pdf: Title] 1. ... 2. ... 3. ... 4. ... 5. ...", file=sys.stderr)
        return 1
    write_pdf(argv[1], page[0], page[1], foot)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
