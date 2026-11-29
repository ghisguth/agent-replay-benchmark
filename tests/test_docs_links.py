"""Offline checks for documentation links, README size, and methodology page presence."""
import os
import re
import unittest

import replay_bench

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
FENCE_RE = re.compile(r"^\s*```")


def _slugify(heading):
    """GitHub-Flavored Markdown heading anchor slug."""
    text = heading.strip().lower()
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[^\w\s-]", "", text)
    return text.replace(" ", "-")


def _headings(path):
    """Return the set of GFM anchor slugs in a Markdown file, handling duplicate headings."""
    slugs = set()
    counts = {}
    in_fence = False
    with open(path, encoding="utf-8") as f:
        for line in f:
            if FENCE_RE.match(line):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            m = HEADING_RE.match(line)
            if not m:
                continue
            base = _slugify(m.group(2))
            n = counts.get(base, 0)
            counts[base] = n + 1
            slugs.add(base if n == 0 else "%s-%d" % (base, n))
    return slugs


def _doc_files():
    """Return README.md and every Markdown file under docs/."""
    files = [os.path.join(ROOT, "README.md")]
    docs_dir = os.path.join(ROOT, "docs")
    for dirpath, _dirnames, filenames in os.walk(docs_dir):
        for name in sorted(filenames):
            if name.endswith(".md"):
                files.append(os.path.join(dirpath, name))
    return sorted(files)


class DocsLinks(unittest.TestCase):
    # passes-at-base: guards all docs links against future regressions
    def test_relative_links_and_anchors_resolve(self):
        heading_cache = {}
        broken = []
        for path in _doc_files():
            rel_src = os.path.relpath(path, ROOT)
            in_fence = False
            with open(path, encoding="utf-8") as f:
                for lineno, line in enumerate(f, 1):
                    if FENCE_RE.match(line):
                        in_fence = not in_fence
                        continue
                    if in_fence:
                        continue
                    for m in LINK_RE.finditer(line):
                        target = m.group(1).strip().split()[0]
                        if target.startswith(("http://", "https://", "mailto:")):
                            continue
                        file_part, _, anchor = target.partition("#")
                        if file_part:
                            dest = os.path.normpath(os.path.join(os.path.dirname(path), file_part))
                        else:
                            dest = path
                        if not os.path.exists(dest):
                            broken.append("%s:%d: missing target %r" % (rel_src, lineno, target))
                            continue
                        if anchor:
                            if os.path.isdir(dest):
                                dest = os.path.join(dest, "README.md")
                            if not os.path.isfile(dest):
                                broken.append("%s:%d: anchor on non-file %r" % (rel_src, lineno, target))
                                continue
                            if dest not in heading_cache:
                                heading_cache[dest] = _headings(dest)
                            if anchor not in heading_cache[dest]:
                                broken.append("%s:%d: missing anchor #%s in %s"
                                              % (rel_src, lineno, anchor, os.path.relpath(dest, ROOT)))
        self.assertEqual(broken, [], "\n".join(broken))

    def test_readme_under_250_lines_and_links_methodology(self):
        with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
            lines = f.read().splitlines()
        self.assertLess(len(lines), 250, "README.md has %d lines (target < 250)" % len(lines))
        first_screen = "\n".join(lines[:30])
        self.assertIn("docs/methodology.md", first_screen)

    def test_split_pages_exist(self):
        for rel in ("docs/methodology.md", "docs/results.md", "docs/comparing.md",
                    "docs/states.md", "docs/fixtures.md", "docs/servers/README.md"):
            self.assertTrue(os.path.isfile(os.path.join(ROOT, rel)), "missing %s" % rel)

    def test_help_points_to_split_docs(self):
        help_text = replay_bench.build_parser().format_help()
        self.assertNotIn("see README,", help_text)
        self.assertIn("docs/states.md", help_text)
        self.assertIn("docs/comparing.md", help_text)


if __name__ == "__main__":
    unittest.main()
