"""Tests for chat/make_pdf.py (list H): the reply of the chat model, and the one A4 page drawn from it.

Run: python3 -I -m unittest discover -s tests (from the kit folder). Standard library only. On macOS the page is also opened by
Spotlight's reader (mdls) or Quick Look (qlmanage) when the tool exists; elsewhere those tests are skipped.
"""

import importlib.util
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CHAT = Path(__file__).resolve().parent.parent / "chat"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m = load("make_pdf_under_test", CHAT / "make_pdf.py")
g = load("gen_chat_for_pdf_tests", CHAT / "gen_chat.py")
REPLY = ("[pdf: Hack Hour] 1. We start with a model that knows nothing. 2. Every laptop trains its own chat model. "
         "3. The loss falls as the model learns to reply. 4. Then each model learns the style of its owner. "
         "5. Everyone goes home with a model they trained.")
POINTS = ["One.", "Two.", "Three.", "Four.", "Five."]


class Parse(unittest.TestCase):
    def test_a_page_reply_gives_its_title_and_five_points(self):
        title, points = m.parse_reply(REPLY)
        self.assertEqual(title, "Hack Hour")
        self.assertEqual(points, ["We start with a model that knows nothing.", "Every laptop trains its own chat model.",
                                  "The loss falls as the model learns to reply.", "Then each model learns the style of its owner.",
                                  "Everyone goes home with a model they trained."])

    def test_the_reply_of_every_topic_gives_back_its_title_and_points(self):
        for t in g.PAGE_TOPICS:
            self.assertEqual(m.parse_reply(g.page_reply(t)), (t["title"], t["points"]), t["key"])

    def test_spaces_around_the_reply_are_allowed(self):
        self.assertEqual(m.parse_reply("  " + REPLY + " \n")[0], "Hack Hour")

    def test_a_reply_that_is_not_a_whole_page_gives_none(self):
        bad = ["", "Hello! I am Ferro.", "I can write a page only on what I learned. Try the hack hour, Ferrotensor, Rust, training, tokens or me.",
               REPLY[:-30],                                         # cut short by the reply length
               REPLY.replace(" 3. The loss falls as the model learns to reply.", ""),   # a point is missing
               REPLY.replace("[pdf: Hack Hour]", "[pdf: ]"),        # no title
               REPLY.replace("[pdf: ", "[pdf "),
               "Sure! " + REPLY,                                    # text before the page
               REPLY + "\nThanks.",                                 # more than one line
               REPLY.replace("5. Everyone goes home with a model they trained.", "5. "),
               None, 5]
        for text in bad:
            self.assertIsNone(m.parse_reply(text), repr(text))

    def test_slug_makes_a_file_name(self):
        self.assertEqual(m.slug("Hack Hour"), "hack-hour")
        self.assertEqual(m.slug("Hack Summit 2026"), "hack-summit-2026")
        self.assertEqual(m.slug("The graphics chip"), "the-graphics-chip")
        self.assertEqual(m.slug("AI"), "ai")
        self.assertEqual(m.slug("../../etc/passwd"), "etc-passwd")
        self.assertEqual(m.slug("???"), "page")
        self.assertEqual(len({m.slug(t["title"]) for t in g.PAGE_TOPICS}), 12)


class Pdf(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def write(self, title="Hack Hour", points=None, foot="Text: the chat model in out/chat. Page: chat/make_pdf.py.", name="a.pdf"):
        path = self.dir / name
        m.write_pdf(str(path), title, points or POINTS, foot)
        return path, path.read_bytes()

    def test_the_file_is_pdf_1_4_with_a_cross_reference_table_whose_offsets_are_exact(self):
        _, data = self.write()
        self.assertTrue(data.startswith(b"%PDF-1.4\n"))
        self.assertTrue(data.endswith(b"%%EOF\n"))
        start = int(re.search(rb"startxref\n(\d+)\n%%EOF\n$", data).group(1))
        self.assertTrue(data[start:].startswith(b"xref\n0 8\n"))
        entries = re.findall(rb"(\d{10}) (\d{5}) ([nf]) \n", data[start:])
        self.assertEqual(len(entries), 8)
        self.assertEqual(entries[0], (b"0000000000", b"65535", b"f"))
        for number, (offset, gen, kind) in enumerate(entries[1:], 1):
            self.assertEqual((gen, kind), (b"00000", b"n"))
            self.assertTrue(data[int(offset):].startswith(b"%d 0 obj\n" % number), number)
        self.assertIn(b"trailer\n<< /Size 8 /Root 1 0 R /Info 7 0 R >>", data)
        self.assertEqual(len(re.findall(rb"\d{10} \d{5} [nf] \n", data[start:])), 8)

    def test_the_stream_length_is_exact(self):
        _, data = self.write()
        length = int(re.search(rb"/Length (\d+) >>\nstream\n", data).group(1))
        body = data.split(b"stream\n", 1)[1]
        self.assertEqual(body[length:length + 9], b"endstream")

    def test_one_a4_page_with_two_standard_fonts_and_no_font_file(self):
        _, data = self.write()
        self.assertIn(b"/MediaBox [0 0 595 842]", data)
        self.assertEqual(data.count(b"/Type /Page "), 1)
        self.assertIn(b"/BaseFont /Helvetica ", data)
        self.assertIn(b"/BaseFont /Helvetica-Bold ", data)
        self.assertNotIn(b"FontFile", data)
        self.assertNotIn(b"/Subtype /TrueType", data)

    def test_the_colours_and_sizes_are_the_ones_asked_for(self):
        _, data = self.write()
        self.assertIn(b".0471 .0627 .0784 rg 0 0 595 842 re f", data.replace(b"0.0471 0.0627 0.0784", b".0471 .0627 .0784"))
        self.assertEqual(m.colour("#0c1014"), "0.0471 0.0627 0.0784")
        self.assertEqual(m.colour("#e8a13c"), "0.9098 0.6314 0.2353")
        self.assertEqual(m.colour("#e9edf1"), "0.9137 0.9294 0.9451")
        self.assertEqual(m.colour("#ffffff"), "1 1 1")
        self.assertIn(b"0.9098 0.6314 0.2353 rg 40 ", data)             # the bar at the left of the title
        self.assertIn(b"/F2 40 Tf 1 1 1 rg 62 732 Td (Hack Hour) Tj", data)   # the title: white, bold, 40 pt
        self.assertEqual(data.count(b"/F1 22 Tf 0.9137 0.9294 0.9451 rg"), 5)   # five points in 22 pt
        self.assertEqual(data.count(b"/F2 22 Tf 0.9098 0.6314 0.2353 rg"), 5)   # their numbers in amber
        for n in b"12345":
            self.assertIn(b"(%c.) Tj" % n, data)
        self.assertIn(b"/F1 9 Tf", data)

    def test_the_foot_line_is_drawn_and_the_title_is_in_the_file_info(self):
        _, data = self.write(foot="Text: the chat model in out/chat. Page: chat/make_pdf.py.")
        self.assertIn(b"(Text: the chat model in out/chat. Page: chat/make_pdf.py.) Tj", data)
        self.assertIn(b"/Title (Hack Hour)", data)

    def test_backslashes_and_round_brackets_are_escaped(self):
        _, data = self.write(title="A (b) \\ c", points=["Open ( and close ) and \\ here."] * 5, foot="a (b) c")
        self.assertIn(b"(A \\(b\\) \\\\ c) Tj", data)
        self.assertIn(b"(Open \\( and close \\) and \\\\ here.) Tj", data)
        self.assertIn(b"(a \\(b\\) c) Tj", data)
        self.assertIn(b"/Title (A \\(b\\) \\\\ c)", data)
        stream = data.split(b"stream\n", 1)[1].split(b"endstream", 1)[0]
        for text in re.findall(rb"\((.*)\) Tj", stream):   # every string is balanced once the escapes are taken away
            plain = text.replace(b"\\\\", b"").replace(b"\\(", b"").replace(b"\\)", b"")
            self.assertEqual((plain.count(b"("), plain.count(b")")), (0, 0))

    def test_characters_outside_latin_1_are_replaced_and_latin_1_ones_are_kept(self):
        _, data = self.write(title="Café 漢字 \U0001F44B", points=["Naïve € “quote” \x85 tab\there"] * 5)
        self.assertIn(b"(Caf\xe9 ?? ?) Tj", data)
        self.assertIn(b"(Na\xefve ? ?quote? ? tab here) Tj", data)
        self.assertNotIn(b"\t", data.split(b"stream\n", 1)[1].split(b"endstream", 1)[0])

    def test_long_titles_and_points_wrap_and_no_line_is_longer_than_its_limit(self):
        _, data = self.write(title="A very long title that goes on and on and on", points=["word " * 10] * 5,
                             foot="Text: the chat model in " + "folder/" * 30 + ". Page: chat/make_pdf.py.")
        stream = data.split(b"stream\n", 1)[1]
        for size, limit in ((b"40", m.TITLE_WRAP), (b"22", m.POINT_WRAP), (b"9", m.FOOT_WRAP)):
            lines = re.findall(rb"/F\d " + size + rb" Tf [\d. ]+ rg \d+ \d+ Td \((.*)\) Tj", stream)
            self.assertTrue(lines)
            for line in lines:
                self.assertLessEqual(len(line), limit + 4, line)   # four more for a point's number line
        self.assertGreaterEqual(len(re.findall(rb"/F2 40 Tf", stream)), 3)

    def test_a_page_that_is_too_long_is_refused_and_every_real_reply_fits(self):
        with self.assertRaises(ValueError):
            m.write_pdf(str(self.dir / "x.pdf"), "T", ["word " * 120] * 5, "foot")
        for t in g.PAGE_TOPICS:
            m.write_pdf(str(self.dir / (t["key"] + ".pdf")), t["title"], t["points"], "Text: the chat model in out/chat. Page: chat/make_pdf.py.")

    def test_the_widest_line_of_the_twelve_topics_stays_inside_the_page_with_a_margin(self):
        """Helvetica widths (1/1000 em) of the characters that the topics use; the points are drawn in regular, the titles in bold (about 8 percent wider)."""
        w = {" ": 278, "!": 278, ",": 278, ".": 278, "-": 333, "'": 191, "?": 556, ":": 278, "%": 889, "(": 333, ")": 333}
        w.update({c: 556 for c in "0123456789"})
        w.update(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", [667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611]))
        w.update(zip("abcdefghijklmnopqrstuvwxyz", [556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500]))
        width = lambda text, size: sum(w[c] for c in text) * size / 1000.0  # noqa: E731
        edge = m.PAGE_W - 30   # at least 30 points of margin at the right
        widest = 0
        for t in g.PAGE_TOPICS:
            for point in t["points"]:
                for line in m.wrap(point, m.POINT_WRAP):
                    widest = max(widest, m.POINT_X + width(line, m.POINT_SIZE))
            for line in m.wrap(t["title"], m.TITLE_WRAP):
                self.assertLessEqual(m.TITLE_X + width(line, m.TITLE_SIZE) * 1.08, edge, line)
        self.assertLessEqual(widest, edge)
        self.assertGreater(widest, 500, "the check must see the real widest line")

    def test_the_same_input_gives_the_same_bytes(self):
        a = self.write(name="a.pdf")[1]
        b = self.write(name="b.pdf")[1]
        self.assertEqual(a, b)

    def test_the_command_line_draws_a_reply_and_refuses_a_bad_one(self):
        out = self.dir / "cli.pdf"
        run = subprocess.run([sys.executable, "-I", str(CHAT / "make_pdf.py"), REPLY, str(out), "--foot", "Foot (x)"],
                              capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertTrue(out.read_bytes().startswith(b"%PDF-1.4"))
        self.assertIn(b"(Foot \\(x\\)) Tj", out.read_bytes())
        bad = subprocess.run([sys.executable, "-I", str(CHAT / "make_pdf.py"), "Hello", str(self.dir / "no.pdf")],
                             capture_output=True, text=True)
        self.assertEqual(bad.returncode, 1)
        self.assertFalse((self.dir / "no.pdf").exists())
        self.assertIn("not a page", bad.stderr)

    @unittest.skipUnless(sys.platform == "darwin" and shutil.which("qlmanage"), "needs macOS Quick Look")
    def test_quick_look_draws_a_thumbnail_of_the_page(self):
        path, _ = self.write()
        run = subprocess.run(["qlmanage", "-t", "-s", "400", "-o", str(self.dir), str(path)], capture_output=True, text=True, timeout=60)
        png = self.dir / "a.pdf.png"
        self.assertTrue(png.exists(), run.stdout + run.stderr)
        self.assertTrue(png.read_bytes().startswith(b"\x89PNG"))

    @unittest.skipUnless(sys.platform == "darwin" and shutil.which("mdls"), "needs macOS mdls")
    def test_spotlight_reads_one_page_or_the_tool_cannot_index_this_folder(self):
        path, _ = self.write()
        run = subprocess.run(["mdls", "-name", "kMDItemNumberOfPages", str(path)], capture_output=True, text=True, timeout=60)
        self.assertEqual(run.returncode, 0, run.stderr)
        # A temporary folder is often not indexed: then the value is "(null)". When it is indexed it must be 1.
        self.assertRegex(run.stdout, r"kMDItemNumberOfPages = (1|\(null\))")


if __name__ == "__main__":
    unittest.main()
