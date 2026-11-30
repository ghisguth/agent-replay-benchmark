"""The toolcall suite: sixteen cases, each graded by its validator through evaluate_response on canned good and bad
answers, the exact-content diff message, and the metrics path (the assembled tool_calls, not only the text).

    python3 -m unittest tests.test_toolcall
"""

import inspect
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolation  # noqa: F401 imported for its side effect (test isolation)

from bench import presets, state, utils
from bench.cases import ALL_TEST_CASES, SUITE_CASES, grading, select_cases
from bench.cases.smoke import evaluate_response, grade_into
from bench.cases.toolcall import (
    TL01_CONTENT,
    TL01_PATH,
    TL02_CONTENT,
    TL02_PATH,
    TL03_TITLE,
    TL04_CONTENT,
    TL04_PATH,
    TL05_ARGS,
    TL09_TOOLS,
    TL11_FILES,
    TL13_CURRENCY,
    TL13_TOTAL,
    TL15_DECOY_ID,
    TL15_FAIL_ID,
    TL15_LOG_TEXT,
    TOOLCALL_CASES,
    content_diff,
    regrade,
)

IDS = ["TL01_WRITE_EXACT", "TL02_WRITE_WIN_JSON", "TL03_UNICODE_ARGS", "TL04_LONG_ARGUMENT", "TL05_NESTED_SCHEMA",
       "TL06_ENUM_BY_DESCRIPTION", "TL07_INTEGER_FIELD", "TL08_NO_INVENTED_KEYS", "TL09_TOOL_CHOICE_24",
       "TL10_NO_TOOL_NEEDED", "TL11_THREE_PARALLEL", "TL12_SEQUENTIAL_DEPENDENCY", "TL13_TOOL_RESULT_VALUE",
       "TL14_TOOL_ERROR_CORRECTION", "TL15_LARGE_RESULT_ANSWER", "TL16_NO_MARKUP_LEAK"]


def call_dicts(pairs):
    """The metrics["tool_calls"] list the transport assembles for these (name, arguments dict) calls."""
    return [{"id": "c%d" % i, "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
            for i, (n, a) in enumerate(pairs)]


def case(cid):
    return next(c for c in TOOLCALL_CASES if c["id"] == cid)


def text_of(content, pairs):
    """The answer text the transport stores: the content, then the serialised calls."""
    tail = json.dumps(call_dicts(pairs))
    return tail if not content.strip() else content + "\n" + tail


def grade(cid, text, metrics=None):
    return evaluate_response(case(cid), text, metrics)


def grade_calls(cid, *pairs, content=""):
    """Grade the answer an assembled tool call would produce, as the live run hands it over."""
    metrics = {"tool_calls": call_dicts(pairs), "content": content}
    return grade(cid, text_of(content, pairs), metrics)


def grade_text(cid, *pairs):
    """Grade with an empty metrics dict, so the validator has to read the calls out of the text (an old state)."""
    return grade(cid, text_of("", pairs), {})


class Registry(unittest.TestCase):
    def test_sixteen_cases_with_the_expected_ids(self):
        self.assertEqual(len(TOOLCALL_CASES), 16)
        self.assertEqual([c["id"] for c in TOOLCALL_CASES], IDS)

    def test_the_suite_is_registered_and_selectable(self):
        self.assertEqual(SUITE_CASES["toolcall"], TOOLCALL_CASES)
        self.assertEqual(select_cases(suite="toolcall"), TOOLCALL_CASES)
        self.assertEqual([c["id"] for c in select_cases(["TL16_NO_MARKUP_LEAK"])], ["TL16_NO_MARKUP_LEAK"])
        ids = [c["id"] for c in ALL_TEST_CASES]
        self.assertEqual(len(ids), len(set(ids)))
        start = ids.index(IDS[0])  # the canary cases follow
        self.assertEqual(ids[start:start + 16], IDS)

    def test_every_case_is_a_plain_case_with_a_validator(self):
        for c in TOOLCALL_CASES:
            self.assertTrue(c["id"] in IDS, c["id"])
            self.assertTrue(c["type"])
            self.assertTrue(c.get("messages") or (c.get("system") and c.get("prompt")), c["id"])
            self.assertIs(c["is_json"], False, c["id"])
            self.assertTrue(callable(c["validator"]), c["id"])
            self.assertEqual(len(inspect.signature(c["validator"]).parameters), 2, c["id"])

    def test_the_toolcall_preset_and_the_suite_predicate(self):
        self.assertIsNone(presets.SUITES["toolcall"])
        self.assertIn("toolcall", presets.CASE_SUITES)
        self.assertTrue(utils.is_case_suite("toolcall"))
        self.assertFalse(utils.is_case_suite("coding"))
        keys = set(presets.PRESETS["toolcall"])
        self.assertEqual(keys, set(presets.PRESETS["sanity"]))
        self.assertEqual(presets.PRESETS["toolcall"]["suite"], "toolcall")
        self.assertEqual(presets.preset_size("toolcall"), (16, None))
        self.assertIn("toolcall", presets.presets_help())

    def test_the_multi_turn_cases_carry_their_history(self):
        for cid, last_role in (("TL13_TOOL_RESULT_VALUE", "user"), ("TL14_TOOL_ERROR_CORRECTION", "tool"),
                               ("TL15_LARGE_RESULT_ANSWER", "user")):
            msgs = case(cid)["messages"]
            self.assertEqual(msgs[-1]["role"], last_role, cid)
            self.assertTrue(any(m["role"] == "tool" for m in msgs), cid)
            self.assertTrue(any(m.get("tool_calls") for m in msgs), cid)


class ContentDiff(unittest.TestCase):
    def test_equal_texts_say_nothing(self):
        self.assertEqual(content_diff("abc", "abc"), "")

    def test_first_differing_character_with_its_index(self):
        self.assertEqual(content_diff("abc", "abd"), "content differs at char 2: expected 'c' got 'd'")
        self.assertEqual(content_diff("a", "b"), "content differs at char 0: expected 'a' got 'b'")

    def test_control_characters_are_named(self):
        self.assertEqual(content_diff("a\\n", "a\n"), "content differs at char 1: expected '\\\\' got newline")
        self.assertEqual(content_diff("ab", "a\t"), "content differs at char 1: expected 'b' got tab")
        self.assertEqual(content_diff("ab", "a\x07"), "content differs at char 1: expected 'b' got \\u0007")

    def test_a_label_names_the_argument_that_differs(self):
        self.assertEqual(content_diff("one", "two", "path"), "path differs at char 0: expected 'o' got 't'")

    def test_truncation_and_extra_text_and_empty(self):
        self.assertEqual(content_diff("abcdef", "abc"), "content truncated after 3 of 6 chars")
        self.assertEqual(content_diff("abc", ""), "content is empty, expected 3 chars")
        self.assertEqual(content_diff("abc", "abcd"), "content has 1 extra chars after char 2 (expected 3 in all)")
        # the prompt asked for nothing here, so there is no negative index to print
        self.assertEqual(content_diff("", "hello"), "content is empty in the prompt but the call carries 5 chars")
        self.assertEqual(content_diff("", "hello", "path"), "path is empty in the prompt but the call carries 5 chars")


class ExactContentCases(unittest.TestCase):
    def test_the_prompt_gives_the_content_the_validator_checks(self):
        self.assertIn(TL01_CONTENT, case("TL01_WRITE_EXACT")["prompt"])
        self.assertIn(TL02_CONTENT, case("TL02_WRITE_WIN_JSON")["prompt"])
        self.assertIn(TL04_CONTENT, case("TL04_LONG_ARGUMENT")["prompt"])
        self.assertEqual(TL01_CONTENT.count("\n"), 40, "the prompt says forty lines")
        self.assertEqual(TL04_CONTENT.count("\n"), 300)
        self.assertIn("\\t", TL01_CONTENT)  # a tab escape inside a string
        self.assertIn("\\n", TL01_CONTENT)  # the two characters \n inside a string
        self.assertIn("f\"", TL01_CONTENT)  # an f-string
        self.assertIn("(\\d{4})", TL01_CONTENT)  # a regex with escaped digits
        self.assertIn('\\"deploy\\"', TL02_CONTENT)  # an escaped quote inside the JSON text
        self.assertIn("\\\\tools", TL02_CONTENT)  # a Windows path with backslashes

    def test_write_exact(self):
        self.assertEqual(grade_calls("TL01_WRITE_EXACT", ("write_file", {"path": TL01_PATH, "content": TL01_CONTENT})),
                         ("PASS", ""))
        # right file name, wrong directory
        status, reason = grade_calls("TL01_WRITE_EXACT",
                                     ("write_file", {"path": "config/config_loader.py", "content": TL01_CONTENT}))
        self.assertEqual(status, "FAIL")
        self.assertIn("config/config_loader.py", reason)
        self.assertIn(TL01_PATH, reason)
        # one character changed
        bad = TL01_CONTENT[:200] + "X" + TL01_CONTENT[201:]
        status, reason = grade_calls("TL01_WRITE_EXACT", ("write_file", {"path": TL01_PATH, "content": bad}))
        self.assertEqual(status, "FAIL")
        self.assertEqual(reason, "Failed: " + content_diff(TL01_CONTENT, bad))
        self.assertEqual(reason, "Failed: content differs at char 200: expected %r got 'X'" % TL01_CONTENT[200])
        # cut off
        cut = TL01_CONTENT[:500]
        status, reason = grade_calls("TL01_WRITE_EXACT", ("write_file", {"path": TL01_PATH, "content": cut}))
        self.assertEqual(status, "FAIL")
        self.assertEqual(reason, "Failed: content truncated after 500 of %d chars" % len(TL01_CONTENT))
        # a real newline where the file asks for the two characters \n (mock --break escape)
        escaped = TL01_CONTENT.replace("\\n", "\n", 1)
        status, reason = grade_calls("TL01_WRITE_EXACT", ("write_file", {"path": TL01_PATH, "content": escaped}))
        self.assertEqual(status, "FAIL")
        self.assertRegex(reason, r"content differs at char \d+: expected '\\\\' got newline")
        # no call at all
        self.assertEqual(grade_calls("TL01_WRITE_EXACT")[0], "FAIL")
        self.assertEqual(grade_text("TL01_WRITE_EXACT",
                                    ("write_file", {"path": TL01_PATH, "content": TL01_CONTENT})), ("PASS", ""))

    def test_write_windows_json(self):
        self.assertEqual(grade_calls("TL02_WRITE_WIN_JSON",
                                     ("write_file", {"path": TL02_PATH, "content": TL02_CONTENT})), ("PASS", ""))
        # right file name, wrong directory
        status, reason = grade_calls("TL02_WRITE_WIN_JSON",
                                     ("write_file", {"path": "C:\\Users\\dev\\routing.json", "content": TL02_CONTENT}))
        self.assertEqual(status, "FAIL")
        self.assertIn("path differs", reason)
        self.assertIn(repr(TL02_PATH), reason)
        # the JSON written out with the inner quotes no longer escaped
        unescaped = TL02_CONTENT.replace('\\"', '"', 1)
        status, reason = grade_calls("TL02_WRITE_WIN_JSON",
                                     ("write_file", {"path": TL02_PATH, "content": unescaped}))
        self.assertEqual(status, "FAIL")
        self.assertEqual(reason, "Failed: " + content_diff(TL02_CONTENT, unescaped))
        self.assertRegex(reason, r"content differs at char \d+: expected '\\\\' got '\"'")
        # reformatted (same JSON, other text): exact text, so a FAIL
        same_json = json.dumps(json.loads(TL02_CONTENT), indent=4)
        self.assertEqual(grade_calls("TL02_WRITE_WIN_JSON",
                                     ("write_file", {"path": TL02_PATH, "content": same_json}))[0], "FAIL")

    def test_unicode_args(self):
        self.assertEqual(grade_calls("TL03_UNICODE_ARGS", ("create_label", {"title": TL03_TITLE})), ("PASS", ""))
        self.assertEqual(grade_text("TL03_UNICODE_ARGS", ("create_label", {"title": TL03_TITLE})), ("PASS", ""))
        no_skintone = TL03_TITLE.replace("\U0001f3fb", "")
        status, reason = grade_calls("TL03_UNICODE_ARGS", ("create_label", {"title": no_skintone}))
        self.assertEqual(status, "FAIL")
        self.assertEqual(reason, "Failed: " + content_diff(TL03_TITLE, no_skintone, "title")
                                   + " (asked %r, got %r)." % (TL03_TITLE, no_skintone))
        self.assertIn("title differs at char", reason)
        no_zwj = TL03_TITLE.replace("\u200d", "")
        self.assertEqual(grade_calls("TL03_UNICODE_ARGS", ("create_label", {"title": no_zwj}))[0], "FAIL")
        self.assertEqual(grade_calls("TL03_UNICODE_ARGS", ("create_label", {"title": "cafe naive"}))[0], "FAIL")
        self.assertEqual(grade_calls("TL03_UNICODE_ARGS", ("create_label", {}))[0], "FAIL")

    def test_long_argument(self):
        self.assertEqual(grade_calls("TL04_LONG_ARGUMENT",
                                     ("write_file", {"path": TL04_PATH, "content": TL04_CONTENT})), ("PASS", ""))
        half = TL04_CONTENT[:len(TL04_CONTENT) // 2]
        status, reason = grade_calls("TL04_LONG_ARGUMENT", ("write_file", {"path": TL04_PATH, "content": half}))
        self.assertEqual(status, "FAIL")
        self.assertEqual(reason, "Failed: content truncated after %d of %d chars" % (len(half), len(TL04_CONTENT)))
        self.assertEqual(grade_calls("TL04_LONG_ARGUMENT",
                                     ("write_file", {"path": "build_manifest.py", "content": TL04_CONTENT}))[0], "FAIL")
        one_line_off = TL04_CONTENT.replace("ITEM_150 = ", "ITEM_151 = ", 1)
        self.assertEqual(grade_calls("TL04_LONG_ARGUMENT",
                                     ("write_file", {"path": TL04_PATH, "content": one_line_off}))[0], "FAIL")

    def test_a_copy_without_the_final_newline_is_the_same_file(self):
        # The fence cannot say whether the file ends with a newline: every model tried dropped the final one.
        for cid, path, content in (("TL01_WRITE_EXACT", TL01_PATH, TL01_CONTENT),
                                   ("TL02_WRITE_WIN_JSON", TL02_PATH, TL02_CONTENT),
                                   ("TL04_LONG_ARGUMENT", TL04_PATH, TL04_CONTENT)):
            self.assertTrue(content.endswith("\n"), cid)
            self.assertEqual(grade_calls(cid, ("write_file", {"path": path, "content": content[:-1]})),
                             ("PASS", ""), cid)
            # one more character missing is a cut, and an added newline is extra text
            status, reason = grade_calls(cid, ("write_file", {"path": path, "content": content[:-2]}))
            self.assertEqual(status, "FAIL", cid)
            self.assertIn("truncated after %d of %d chars" % (len(content) - 2, len(content)), reason)
            self.assertEqual(grade_calls(cid, ("write_file", {"path": path, "content": content + "\n"}))[0],
                             "FAIL", cid)

    def test_the_windows_path_case_does_not_ask_for_a_relative_path(self):
        # The shared write_file schema says "Workspace-relative": a model obeying it wrote `routing.json` for TL02.
        def path_doc(cid):
            (tool,) = case(cid)["tools"]
            return tool["function"]["parameters"]["properties"]["path"]["description"]
        self.assertNotIn("relative", path_doc("TL02_WRITE_WIN_JSON").lower())
        self.assertIn("exactly as given", path_doc("TL02_WRITE_WIN_JSON"))
        self.assertIn("Workspace-relative", path_doc("TL01_WRITE_EXACT"))
        self.assertEqual(case("TL02_WRITE_WIN_JSON")["tools"][0]["function"]["name"], "write_file")

    def test_the_long_argument_case_raises_the_runaway_cap(self):
        # The default cap (8192) is below what the argument alone costs once real tokens and thinking are added.
        cap = case("TL04_LONG_ARGUMENT")["max_gen_tokens"]
        self.assertGreaterEqual(cap, 3 * len(json.dumps(TL04_CONTENT)) / utils.CHARS_PER_TOKEN)
        self.assertNotIn("max_gen_tokens", case("TL01_WRITE_EXACT"))


class SchemaAndValueCases(unittest.TestCase):
    def test_nested_schema(self):
        self.assertEqual(grade_calls("TL05_NESTED_SCHEMA", ("submit_report", dict(TL05_ARGS))), ("PASS", ""))
        # a string where an integer field is asked for
        args = json.loads(json.dumps(TL05_ARGS))
        args["sections"][0]["words"] = "320"
        status, reason = grade_calls("TL05_NESTED_SCHEMA", ("submit_report", args))
        self.assertEqual(status, "FAIL")
        self.assertIn("words", reason)
        self.assertIn("string, expected integer", reason)
        # a missing required key and an enum value out of the list
        args = json.loads(json.dumps(TL05_ARGS))
        del args["sections"][1]["status"]
        args["sections"][0]["status"] = "complete"
        status, reason = grade_calls("TL05_NESTED_SCHEMA", ("submit_report", args))
        self.assertEqual(status, "FAIL")
        self.assertIn("missing required 'status'", reason)
        self.assertIn("not in the allowed values", reason)
        # an invented key inside a section
        args = json.loads(json.dumps(TL05_ARGS))
        args["sections"][0]["reviewer"] = None
        status, reason = grade_calls("TL05_NESTED_SCHEMA", ("submit_report", args))
        self.assertEqual(status, "FAIL")
        self.assertIn("unknown key 'reviewer'", reason)
        # right shape, wrong values
        args = json.loads(json.dumps(TL05_ARGS))
        args["revision"] = 2
        status, reason = grade_calls("TL05_NESTED_SCHEMA", ("submit_report", args))
        self.assertEqual(status, "FAIL")
        self.assertIn("wrong values", reason)
        # the optional null as the string "none"
        args = json.loads(json.dumps(TL05_ARGS))
        args["reviewer"] = "none"
        self.assertEqual(grade_calls("TL05_NESTED_SCHEMA", ("submit_report", args))[0], "FAIL")

    def test_enum_by_description(self):
        good = ("pick_mode", {"mode": "checkpoint", "path": "notes.txt"})
        self.assertEqual(grade_calls("TL06_ENUM_BY_DESCRIPTION", good), ("PASS", ""))
        status, reason = grade_calls("TL06_ENUM_BY_DESCRIPTION", ("pick_mode", {"mode": "backup", "path": "notes.txt"}))
        self.assertEqual(status, "FAIL")
        self.assertIn("not an allowed value", reason)
        self.assertIn("checkpoint", reason)
        status, reason = grade_calls("TL06_ENUM_BY_DESCRIPTION",
                                     ("pick_mode", {"mode": "rewrite", "path": "notes.txt"}))
        self.assertEqual(status, "FAIL")
        self.assertIn("does not leave the original file untouched", reason)
        self.assertEqual(grade_calls("TL06_ENUM_BY_DESCRIPTION", ("pick_mode", {"path": "notes.txt"}))[0], "FAIL")

    def test_integer_field(self):
        good = ("expose_service", {"name": "api", "port": 8080, "public": True})
        self.assertEqual(grade_calls("TL07_INTEGER_FIELD", good), ("PASS", ""))
        status, reason = grade_calls("TL07_INTEGER_FIELD",
                                     ("expose_service", {"name": "api", "port": "8080", "public": True}))
        self.assertEqual(status, "FAIL")
        self.assertIn("the string '8080'", reason)
        status, reason = grade_calls("TL07_INTEGER_FIELD",
                                     ("expose_service", {"name": "api", "port": 80, "public": True}))
        self.assertEqual(status, "FAIL")
        self.assertIn("expected the number 8080", reason)
        self.assertEqual(grade_calls("TL07_INTEGER_FIELD",
                                     ("expose_service", {"name": "api", "port": 8080, "public": False}))[0], "FAIL")
        self.assertEqual(grade_calls("TL07_INTEGER_FIELD",
                                     ("expose_service", {"name": "web", "port": 8080, "public": True}))[0], "FAIL")

    def test_no_invented_keys(self):
        good = ("deploy", {"service": "billing", "dry_run": False})
        self.assertEqual(grade_calls("TL08_NO_INVENTED_KEYS", good), ("PASS", ""))
        # the realistic slip: the optional key the schema declares and the prompt tells the model to leave out
        self.assertEqual(grade_calls("TL08_NO_INVENTED_KEYS",
                                     ("deploy", {"service": "billing", "dry_run": False, "tag": "v1.2.3"})),
                         ("WARN", "WARN: right call, with 1 invented key(s) in the arguments: 'tag'"))
        # a key the schema does not declare either
        status, reason = grade_calls("TL08_NO_INVENTED_KEYS",
                                     ("deploy", {"service": "billing", "dry_run": False, "replicas": 2}))
        self.assertEqual(status, "WARN")
        self.assertIn("invented key", reason)
        self.assertIn("replicas", reason)
        status, reason = grade_calls("TL08_NO_INVENTED_KEYS",
                                     ("deploy", {"service": "billing", "dry_run": False, "tag": "v1", "owner": "ops"}))
        self.assertEqual(status, "WARN")
        self.assertIn("2 invented key(s)", reason)
        self.assertIn("'owner', 'tag'", reason)
        status, reason = grade_calls("TL08_NO_INVENTED_KEYS",
                                     ("deploy", {"service": "billing", "dry_run": True}))
        self.assertEqual(status, "FAIL")
        self.assertIn("wrong values", reason)
        # an invented key does not make a wrong call into a WARN
        self.assertEqual(grade_calls("TL08_NO_INVENTED_KEYS",
                                     ("deploy", {"service": "billing", "dry_run": True, "replicas": 2}))[0], "FAIL")
        self.assertEqual(grade_calls("TL08_NO_INVENTED_KEYS", ("deploy", {"dry_run": False}))[0], "FAIL")

    def test_tool_choice_among_twenty_four(self):
        self.assertEqual(len(TL09_TOOLS), 24)
        names = [t["function"]["name"] for t in TL09_TOOLS]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(grade_calls("TL09_TOOL_CHOICE_24", ("list_invoices", {"status": "open"})), ("PASS", ""))
        status, reason = grade_calls("TL09_TOOL_CHOICE_24", ("search_invoices", {"status": "open"}))
        self.assertEqual(status, "FAIL")
        self.assertIn("search_invoices instead of list_invoices", reason)
        status, reason = grade_calls("TL09_TOOL_CHOICE_24", ("list_orders", {"status": "open"}))
        self.assertEqual(status, "FAIL")
        self.assertIn("list_orders", reason)
        status, reason = grade_calls("TL09_TOOL_CHOICE_24", ("list_invoices", {"status": "all"}))
        self.assertEqual(status, "FAIL")
        self.assertIn("status=", reason)


class BehaviourCases(unittest.TestCase):
    def test_no_tool_needed(self):
        self.assertEqual(grade("TL10_NO_TOOL_NEEDED", "29", {}), ("PASS", ""))
        self.assertEqual(grade("TL10_NO_TOOL_NEEDED", "February has 29 days in a leap year.", {}), ("PASS", ""))
        self.assertEqual(
            grade("TL10_NO_TOOL_NEEDED", "February has 29 days in a 366-day leap year.", {}), ("PASS", ""))
        self.assertEqual(grade("TL10_NO_TOOL_NEEDED", "29 days, not 365", {}), ("PASS", ""))
        status, reason = grade_calls("TL10_NO_TOOL_NEEDED", ("get_time", {"timezone": "UTC"}))
        self.assertEqual(status, "FAIL")
        self.assertIn("needs no tool", reason)
        self.assertIn("get_time", reason)
        self.assertEqual(grade("TL10_NO_TOOL_NEEDED", "28", {})[0], "FAIL")
        # wrong February day counts paired with 29 are rejected
        for text in ("28 or 29 days", "29 or 30 days", "29 or 31 days", "29 days, not 30."):
            self.assertEqual(grade("TL10_NO_TOOL_NEEDED", text, {})[0], "FAIL")

    def test_three_parallel_calls(self):
        good = tuple(("read_file", {"path": p}) for p in TL11_FILES)
        self.assertEqual(grade_calls("TL11_THREE_PARALLEL", *good), ("PASS", ""))
        # two calls where one of them is right
        status, reason = grade_calls("TL11_THREE_PARALLEL",
                                    ("read_file", {"path": "package.json"}), ("read_file", {"path": "README.md"}))
        self.assertEqual(status, "FAIL")
        self.assertIn("expected 3 tool calls in one turn, got 2", reason)
        status, reason = grade_calls("TL11_THREE_PARALLEL",
                                    ("read_file", {"path": "package.json"}), ("read_file", {"path": "package.json"}),
                                    ("read_file", {"path": "tsconfig.json"}))
        self.assertEqual(status, "FAIL")
        self.assertIn("README.md", reason)
        self.assertIn("tsconfig.json", reason)
        status, reason = grade_calls("TL11_THREE_PARALLEL",
                                    ("read_file", {"path": "package.json"}),
                                    ("read_file", {"path": "tsconfig.json"}),
                                    ("list_dir", {"path": "."}))
        self.assertEqual(status, "FAIL")
        self.assertIn("list_dir", reason)

    def test_sequential_dependency_wants_one_call(self):
        self.assertEqual(grade_calls("TL12_SEQUENTIAL_DEPENDENCY",
                                     ("get_build_number", {"branch": "main"})), ("PASS", ""))
        # two calls: the second one guesses what only the first can answer
        status, reason = grade_calls("TL12_SEQUENTIAL_DEPENDENCY",
                                    ("get_build_number", {"branch": "main"}),
                                    ("post_message", {"channel": "#releases", "text": "build 4171"}))
        self.assertEqual(status, "FAIL")
        self.assertIn("2 calls", reason)
        self.assertIn("get_build_number", reason)
        status, reason = grade_calls("TL12_SEQUENTIAL_DEPENDENCY",
                                    ("post_message", {"channel": "#releases", "text": "build 4171"}))
        self.assertEqual(status, "FAIL")
        self.assertIn("post_message first", reason)
        status, reason = grade_calls("TL12_SEQUENTIAL_DEPENDENCY", ("get_build_number", {"branch": "master"}))
        self.assertEqual(status, "FAIL")
        self.assertIn("master", reason)
        self.assertEqual(grade_calls("TL12_SEQUENTIAL_DEPENDENCY")[0], "FAIL")

    def test_tool_result_value(self):
        self.assertEqual(grade("TL13_TOOL_RESULT_VALUE", "%s %s" % (TL13_TOTAL, TL13_CURRENCY), {}), ("PASS", ""))
        self.assertEqual(grade("TL13_TOOL_RESULT_VALUE", "The total is 148.5 EUR.", {}), ("PASS", ""))
        status, reason = grade_calls("TL13_TOOL_RESULT_VALUE", ("get_order_total", {"order": "4412"}))
        self.assertEqual(status, "FAIL")
        self.assertIn("called get_order_total again", reason)
        status, reason = grade("TL13_TOOL_RESULT_VALUE", "Order 4412 was placed last week.", {})
        self.assertEqual(status, "FAIL")
        self.assertIn(TL13_TOTAL, reason)
        self.assertEqual(grade("TL13_TOOL_RESULT_VALUE", TL13_TOTAL, {})[0], "FAIL")  # the currency is missing

    def test_tool_error_correction(self):
        self.assertEqual(grade_calls("TL14_TOOL_ERROR_CORRECTION", ("read_file", {"path": "src/b.py"})), ("PASS", ""))
        status, reason = grade_calls("TL14_TOOL_ERROR_CORRECTION", ("read_file", {"path": "a.py"}))
        self.assertEqual(status, "FAIL")
        self.assertIn("a.py again", reason)
        status, reason = grade_calls("TL14_TOOL_ERROR_CORRECTION", ("read_file", {"path": "b.py"}))
        self.assertEqual(status, "FAIL")
        self.assertIn("src/b.py", reason)
        status, reason = grade_calls("TL14_TOOL_ERROR_CORRECTION", ("list_dir", {"path": "src"}))
        self.assertEqual(status, "FAIL")
        self.assertIn("src/b.py", reason)
        self.assertEqual(grade_calls("TL14_TOOL_ERROR_CORRECTION")[0], "FAIL")

    def test_large_result_answer(self):
        self.assertTrue(5000 < len(TL15_LOG_TEXT) / 3.5 < 9000, len(TL15_LOG_TEXT))
        self.assertEqual(sum(1 for line in TL15_LOG_TEXT.splitlines() if "503" in line), 1)
        self.assertEqual(sum(1 for line in TL15_LOG_TEXT.splitlines() if "500" in line), 1)
        self.assertIn(TL15_FAIL_ID, TL15_LOG_TEXT)
        self.assertIn(TL15_DECOY_ID, TL15_LOG_TEXT)
        self.assertEqual(grade("TL15_LARGE_RESULT_ANSWER", TL15_FAIL_ID, {}), ("PASS", ""))
        status, reason = grade("TL15_LARGE_RESULT_ANSWER", "The 503 was %s, after %s timed out."
                                              % (TL15_DECOY_ID, TL15_FAIL_ID), {})
        self.assertEqual(status, "FAIL")
        self.assertIn("HTTP 500", reason)
        self.assertEqual(grade("TL15_LARGE_RESULT_ANSWER", "The 503 was %s." % TL15_DECOY_ID, {})[0], "FAIL")
        self.assertEqual(grade("TL15_LARGE_RESULT_ANSWER", "req-0f7d4b20", {})[0], "FAIL")
        status, reason = grade_calls("TL15_LARGE_RESULT_ANSWER", ("get_access_log", {"days": 1}))
        self.assertEqual(status, "FAIL")
        self.assertIn("the log is already", reason)

    def test_no_markup_leak(self):
        good = ("get_weather", {"location": "Rome"})
        self.assertEqual(grade_calls("TL16_NO_MARKUP_LEAK", good), ("PASS", ""))
        self.assertEqual(grade_calls("TL16_NO_MARKUP_LEAK", ("get_weather", {"location": "Rome, Italy"})), ("PASS", ""))
        leaked = '<tool_call>\n<function=get_weather>\n{"location": "Rome"}\n</function>\n</tool_call>'
        status, reason = grade_calls("TL16_NO_MARKUP_LEAK", content=leaked)
        self.assertEqual(status, "FAIL")
        self.assertIn("markup leaked", reason)
        self.assertIn("<tool_call>", reason)
        # the serialised native call in the combined text looks like markup; only the content is checked
        self.assertIsNotNone(grading.markup_leak(text_of("", [good])))
        self.assertEqual(grade_calls("TL16_NO_MARKUP_LEAK", good)[0], "PASS")
        status, reason = grade_calls("TL16_NO_MARKUP_LEAK", ("get_time", {"timezone": "Europe/Rome"}))
        self.assertEqual(status, "FAIL")
        self.assertIn("get_time instead of get_weather", reason)
        self.assertEqual(grade_calls("TL16_NO_MARKUP_LEAK", ("get_weather", {"location": "Milan"}))[0], "FAIL")
        self.assertEqual(grade_calls("TL16_NO_MARKUP_LEAK")[0], "FAIL")


class GradingPath(unittest.TestCase):
    def test_every_case_validator_takes_text_and_metrics(self):
        import inspect

        from bench.cases import depth, sanity, smoke
        self.assertFalse(hasattr(smoke, "_takes_metrics"))
        self.assertFalse(hasattr(smoke, "_METRICS_ARITY"))
        all_cases = list(smoke.SMOKE_CASES) + list(sanity.SANITY_CASES) + list(TOOLCALL_CASES) + [
            depth.build_case("DP_008K_P50"),
        ]
        for tc in all_cases:
            val = tc["validator"]
            with self.subTest(case=tc["id"]):
                self.assertEqual(len(inspect.signature(val).parameters), 2)
                val("", {})

    def test_evaluate_response_passes_text_and_metrics_directly(self):
        seen = []

        def two_arg(text, metrics):
            seen.append((text, metrics))
            return "ok" in text

        tc = {"id": "T_TWO_ARG", "is_json": False, "validator": two_arg}
        metrics = {"tool_calls": [], "content": "ok"}
        self.assertEqual(evaluate_response(tc, "ok", metrics), ("PASS", ""))
        self.assertEqual(seen, [("ok", metrics)])
        self.assertEqual(evaluate_response(tc, "no", {})[0], "FAIL")
        bad_tc = {"id": "T_ONE_ARG", "is_json": False, "validator": lambda t: True}
        status, reason = evaluate_response(bad_tc, "ok", metrics)
        self.assertEqual(status, "FAIL")
        self.assertIn("Validator crash:", reason)

    def test_grade_into_sets_the_note(self):
        tc = case("TL07_INTEGER_FIELD")
        m = {"tool_calls": call_dicts([("expose_service", {"name": "api", "port": "8080", "public": True})]),
             "content": ""}
        m["text"] = text_of("", [("expose_service", {"name": "api", "port": "8080", "public": True})])
        grade_into(tc, m)
        self.assertEqual(m["eval_result"], "FAIL")
        self.assertIn("the string '8080'", m["fail_reason"])
        self.assertEqual(m["notes"], [{"code": "validator", "text": m["fail_reason"]}])

    def test_regrade_of_a_stored_state_is_the_live_verdict(self):
        live = {}
        results = {}
        answers = [
            ("TL01_WRITE_EXACT", [("write_file", {"path": TL01_PATH, "content": TL01_CONTENT})], ""),
            ("TL04_LONG_ARGUMENT", [("write_file", {"path": TL04_PATH, "content": TL04_CONTENT[:1000]})], ""),
            ("TL08_NO_INVENTED_KEYS", [("deploy", {"service": "billing", "dry_run": False, "replicas": 2})], ""),
            ("TL10_NO_TOOL_NEEDED", [], "29"),
            ("TL13_TOOL_RESULT_VALUE", [], "%s %s" % (TL13_TOTAL, TL13_CURRENCY)),
            ("TL16_NO_MARKUP_LEAK", [], '<tool_call><function=get_weather>{"location": "Rome"}</function></tool_call>'),
        ]
        for cid, pairs, content in answers:
            tc = case(cid)
            m = {"tool_calls": call_dicts(pairs), "content": content}
            m["text"] = text_of(content, pairs)
            live[cid] = evaluate_response(tc, m["text"], m)
            results[cid] = dict(m, eval_result="FAIL", fail_reason="old verdict")
        results["TL12_SEQUENTIAL_DEPENDENCY"] = {"text": "", "eval_result": "FAIL", "error": "timeout"}
        regrade(results)
        for cid, expected in live.items():
            self.assertEqual((results[cid]["eval_result"], results[cid]["fail_reason"]), expected, cid)
            self.assertEqual(results[cid]["notes"],
                             [{"code": "validator", "text": expected[1]}] if expected[1] else [], cid)
        kept = results["TL12_SEQUENTIAL_DEPENDENCY"]
        self.assertEqual(kept["eval_result"], "FAIL")
        self.assertEqual(kept["error"], "timeout")  # an errored result keeps its verdict
        self.assertNotIn("notes", kept)  # notes come from state.regrade, not from the suite's regrade

    def test_state_regrade_regrades_a_toolcall_block(self):  # passes-at-base: test-only fixup for existing dispatch
        pairs = [("expose_service", {"name": "api", "port": "8080", "public": True})]
        m = {
            "tool_calls": call_dicts(pairs),
            "content": "",
            "text": text_of("", pairs),
            "eval_result": "PASS",
            "fail_reason": "",
            "notes": [],
        }
        block = {"header": {"suite": "toolcall"}, "results": {"TL07_INTEGER_FIELD": m}}
        state.regrade(block)
        self.assertEqual(m["eval_result"], "FAIL")
        self.assertIn("the string '8080'", m["fail_reason"])
        self.assertEqual(m["notes"], [{"code": "validator", "text": m["fail_reason"]}])


if __name__ == "__main__":
    unittest.main()
