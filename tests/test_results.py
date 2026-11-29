"""bench/results.py: the formatting helpers of the results tables.

    python3 -m unittest tests.test_results
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolation  # noqa: F401 imported for its effect on every test

from bench import results as R


class CodeNamesTest(unittest.TestCase):
    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_no_leading_space_in_markdown_tool_names(self):
        self.assertEqual(R.code_names("bash, read"), "`bash`, `read`")
        self.assertEqual(R.code_names("bash,read"), "`bash`, `read`")
        self.assertEqual(R.code_names("none"), "none")


if __name__ == "__main__":
    unittest.main()
