"""The vision suite: synthetic PNGs, validators, the refusal of a server without image input, and no image data in
anything the run stores or shows."""

import io
import json
import os
import struct
import subprocess
import sys
import unittest
import zlib
from unittest import mock

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolation  # noqa: E402,F401 imported for its side effect (test isolation)

from bench import runner, state, transport  # noqa: E402 sys.path is set up above
from bench.cases import SUITE_CASES, case_count, select_cases, vision  # noqa: E402 sys.path is set up above
from bench.cases import replay as replay_cases  # noqa: E402 sys.path is set up above
from bench.cases.vision_img import Canvas, data_uri  # noqa: E402 sys.path is set up above
from bench.utils import CASE_SUITES  # noqa: E402 sys.path is set up above
from tools import mock_server  # noqa: E402 sys.path is set up above

IDS = ["VS01_OCR_CODE", "VS02_COLOR_COUNT", "VS03_BAR_CHART", "VS04_GRID_LETTERS", "VS05_MULTI_IMAGE_DIFF"]
LLAMA_REFUSAL = ('{"error":{"code":500,"message":"image input is not supported - hint: if this is unexpected, you may '
                 'need to provide the mmproj","type":"server_error"}}')


def chunks(png):
    """[(type, data)] of a PNG, its signature checked and each CRC verified."""
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    out, i = [], 8
    while i < len(png):
        (n,) = struct.unpack(">I", png[i:i + 4])
        kind, data = png[i + 4:i + 8], png[i + 8:i + 8 + n]
        (crc,) = struct.unpack(">I", png[i + 8 + n:i + 12 + n])
        assert crc == zlib.crc32(kind + data) & 0xFFFFFFFF
        out.append((kind, data))
        i += 12 + n
    return out


def pixels(png):
    """(width, height, set of RGB tuples) of an 8-bit RGB PNG with filter 0 on every row."""
    parts = chunks(png)
    w, h = struct.unpack(">II", parts[0][1][:8])
    raw = zlib.decompress(b"".join(d for k, d in parts if k == b"IDAT"))
    stride = 3 * w + 1
    colors = set()
    for y in range(h):
        row = raw[y * stride:(y + 1) * stride]
        assert row[0] == 0
        colors.update(tuple(row[1 + 3 * x:4 + 3 * x]) for x in range(w))
    return w, h, colors


class Images(unittest.TestCase):
    def test_every_image_is_a_valid_png_of_its_size(self):
        for tid in IDS:
            pngs = vision.images(tid)
            self.assertEqual(len(pngs), len(vision.IMAGE_SIZES[tid]), tid)
            for png, size in zip(pngs, vision.IMAGE_SIZES[tid]):
                parts = chunks(png)
                self.assertEqual([k for k, _ in parts], [b"IHDR", b"IDAT", b"IEND"], tid)
                self.assertEqual(struct.unpack(">IIBBBBB", parts[0][1]), size + (8, 2, 0, 0, 0), tid)

    def test_sizes_are_the_specified_ones(self):
        self.assertEqual(vision.IMAGE_SIZES, {
            "VS01_OCR_CODE": ((560, 280),), "VS02_COLOR_COUNT": ((448, 448),), "VS03_BAR_CHART": ((560, 364),),
            "VS04_GRID_LETTERS": ((448, 448),), "VS05_MULTI_IMAGE_DIFF": ((336, 224), (336, 224))})

    def test_two_builds_are_byte_identical(self):
        for tid in IDS:
            self.assertEqual(vision.images(tid), vision.images(tid), tid)

    def test_no_image_is_blank_and_the_colour_case_has_its_colours(self):
        for tid in IDS:
            for png in vision.images(tid):
                self.assertGreater(len(pixels(png)[2]), 1, tid)
        colors = pixels(vision.images("VS02_COLOR_COUNT")[0])[2]
        for rgb in (vision.RED, vision.BLUE, vision.GREEN, vision.PAPER):
            self.assertIn(rgb, colors)

    def test_the_two_panels_differ(self):
        a, b = vision.images("VS05_MULTI_IMAGE_DIFF")
        self.assertNotEqual(a, b)

    def test_a_canvas_clips_and_draws(self):
        c = Canvas(4, 3, (0, 0, 0))
        c.rect(-5, -5, 2, 1, (255, 0, 0))
        c.line(0, 2, 3, 2, (0, 255, 0))
        self.assertEqual(pixels(c.png())[2], {(0, 0, 0), (255, 0, 0), (0, 255, 0)})
        self.assertTrue(data_uri(c.png()).startswith("data:image/png;base64,iVBORw0KGgo"))

    def test_importing_the_cases_draws_nothing(self):
        code = ("import bench.cases.vision_img as vi\n"
                "calls = []\n"
                "vi.Canvas.png = lambda self: calls.append(1)\n"
                "vi.Canvas.__init__ = lambda self, *a, **k: calls.append(1)\n"
                "import bench.cases, bench.runner, bench.state, bench.presets\n"
                "from bench.cases import vision\n"
                "print(len(calls), len(bench.cases.SUITE_CASES['vision']), len(vision.built()))\n")
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(out.stdout.split(), ["0", "5", "0"], out.stderr)


class Cases(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(CASE_SUITES[-1], "vision")
        self.assertEqual(case_count("vision"), 5)
        self.assertEqual([c["id"] for c in SUITE_CASES["vision"]], IDS)
        self.assertEqual([c["id"] for c in select_cases(["VS04_GRID_LETTERS"])], ["VS04_GRID_LETTERS"])
        self.assertIsNone(vision.build_case("VS99_NOPE"))

    def test_messages_carry_the_text_and_the_images(self):
        for tid in IDS:
            system, user = vision.build_case(tid)["messages"]
            self.assertEqual(system, {"role": "system", "content": vision.VISION_SYSTEM})
            parts = user["content"]
            self.assertEqual(parts[0], {"type": "text", "text": vision.PROMPTS[tid]})
            urls = [p["image_url"]["url"] for p in parts[1:]]
            self.assertEqual([p["type"] for p in parts[1:]], ["image_url"] * len(vision.IMAGE_SIZES[tid]))
            self.assertTrue(all(u.startswith("data:image/png;base64,iVBORw0KGgo") for u in urls), tid)
            self.assertIn("Answer briefly, with no preamble.", vision.PROMPTS[tid])
        parts = vision.build_case("VS05_MULTI_IMAGE_DIFF")["messages"][1]["content"]
        self.assertEqual(sum(p["type"] == "image_url" for p in parts), 2)

    def test_the_expected_answers_are_the_specified_ones(self):
        self.assertEqual((vision.OCR_CODE, vision.OCR_PORT), ("ERR-7492", "8443"))
        self.assertEqual(vision.COLOR_COUNTS, {"red": 4, "blue": 3, "green": 2})
        self.assertEqual((vision.HIGHEST, vision.LOWEST, vision.ASKED_BAR, vision.ASKED_VALUE),
                         ("CACHE", "AUTH", "QUEUE", 60))
        self.assertEqual((vision.TOP_RIGHT, vision.LEFT_OF_ANCHOR), ("T", "H"))
        self.assertEqual((vision.CHANGED_SERVICE, vision.CHANGED_STATUS), ("BILLING", "FAIL"))

    def test_the_cap_is_2048_whatever_thinking_says(self):
        self.assertEqual(vision.ANSWER_CAP, 2048)
        for thinking in ("off", False, "on", True, None):
            self.assertEqual(runner._suite_max_tokens("vision", thinking), 2048, thinking)

    def test_the_estimate_counts_an_image_not_its_base64(self):
        for tid in IDS:
            case = vision.build_case(tid)
            b64 = sum(len(p["image_url"]["url"]) for p in case["messages"][1]["content"] if p["type"] == "image_url")
            self.assertGreater(b64, 1000)
            text = len(vision.VISION_SYSTEM) + len(vision.PROMPTS[tid])
            n = len(vision.IMAGE_SIZES[tid])
            self.assertEqual(replay_cases.need_tokens(case), int(text / 3.5) + n * vision.IMAGE_TOKENS_EST, tid)
            self.assertEqual(mock_server._prompt_tokens({"messages": case["messages"]}),
                             len(json.dumps([case["messages"][0], {"role": "user", "content": [
                                 case["messages"][1]["content"][0]]}])) // 4 + n * vision.IMAGE_TOKENS_EST)
        self.assertEqual(replay_cases.skip_reason(vision.build_case(IDS[0]), {"n_ctx": 2048}),
                         "prompt ~1092 + %d reserve > ctx 2048" % replay_cases.SKIP_RESERVE)
        self.assertEqual(mock_server._prompt_tokens({"messages": [{"role": "user", "content": "x" * 40}]}),
                         len(json.dumps([{"role": "user", "content": "x" * 40}])) // 4)


def grade(tid, text):
    status, reason = vision.SPECS[tid]["validator"](text)
    return ("PASS" if status is True else "FAIL"), reason


class Validators(unittest.TestCase):
    def test_the_canonical_answer_passes(self):
        for tid in IDS:
            self.assertEqual(grade(tid, vision.ANSWERS[tid]), ("PASS", ""), tid)

    def test_format_is_lenient(self):
        ok = ("PASS", "")
        self.assertEqual(grade("VS01_OCR_CODE", "**Code:** err-7492\n**Port:** 8443"), ok)
        self.assertEqual(grade("VS01_OCR_CODE", "The code is ERR-7492 on port 8443."), ok)
        self.assertEqual(grade("VS02_COLOR_COUNT", '```json\n{"Red": 4, "BLUE": "3", "green": 2}\n```'), ok)
        self.assertEqual(grade("VS03_BAR_CHART", "highest: cache\nlowest: Auth\nqueue = 60"), ok)
        self.assertEqual(grade("VS04_GRID_LETTERS", "Top-right: t\nLeft of R: h"), ok)
        self.assertEqual(grade("VS05_MULTI_IMAGE_DIFF", "Service: Billing\nStatus: fail"), ok)

    def test_wrong_facts_fail_with_what_was_expected(self):
        cases = (
            ("VS01_OCR_CODE", "CODE: ERR-7942\nPORT: 8443", "expected code ERR-7492, got ERR-7942"),
            ("VS01_OCR_CODE", "CODE: ERR-7492\nPORT: 8434", "expected port 8443, got 8434"),
            ("VS01_OCR_CODE", "I see an alert.",
             "expected code ERR-7492, got nothing; expected port 8443, got nothing"),
            ("VS02_COLOR_COUNT", '{"red": 3, "blue": 4, "green": 2}',
             "expected red 4, got 3; expected blue 3, got 4"),
            ("VS02_COLOR_COUNT", '{"red": 5, "blue": 3, "green": 2}', "expected red 4, got 5"),
            ("VS02_COLOR_COUNT", '{"red": 4, "blue": 3}', "expected green 2, got nothing"),
            ("VS02_COLOR_COUNT", "four red, three blue",
             "expected a JSON object with the red, blue and green counts, got 'four red, three blue'"),
            ("VS03_BAR_CHART", "HIGHEST: CACHE\nLOWEST: MAIL\nQUEUE: 60", "expected lowest AUTH, got MAIL"),
            ("VS03_BAR_CHART", "HIGHEST: CACHE\nLOWEST: AUTH\nQUEUE: 55", "expected QUEUE 60, got 55"),
            ("VS04_GRID_LETTERS", "TOP RIGHT: F\nLEFT OF R: H", "expected top right T, got F"),
            ("VS04_GRID_LETTERS", "TOP RIGHT: T\nLEFT OF R: W", "expected left of R H, got W"),
            ("VS05_MULTI_IMAGE_DIFF", "SERVICE: AUTH\nSTATUS: FAIL", "expected service BILLING, got AUTH"),
            ("VS05_MULTI_IMAGE_DIFF", "SERVICE: BILLING\nSTATUS: OK", "expected status FAIL, got OK"),
        )
        for tid, text, reason in cases:
            self.assertEqual(grade(tid, text), ("FAIL", reason), text)

    def test_regrade_turns_a_stored_pass_with_a_wrong_answer_into_a_fail(self):
        results = {
            "VS02_COLOR_COUNT": {"id": "VS02_COLOR_COUNT", "text": '{"red": 4, "blue": 4, "green": 2}',
                                 "eval_result": "PASS", "fail_reason": "", "notes": []},
            "VS01_OCR_CODE": {"id": "VS01_OCR_CODE", "text": "", "eval_result": "SKIP", "fail_reason": "not sent"},
            "TC01_GIT_COMMIT": {"id": "TC01_GIT_COMMIT", "text": "nonsense", "eval_result": "PASS"},
        }
        vision.regrade(results)
        self.assertEqual((results["VS02_COLOR_COUNT"]["eval_result"], results["VS02_COLOR_COUNT"]["fail_reason"]),
                         ("FAIL", "expected blue 3, got 4"))
        self.assertEqual(results["VS01_OCR_CODE"]["eval_result"], "SKIP")
        self.assertEqual(results["TC01_GIT_COMMIT"]["eval_result"], "PASS")
        self.assertEqual(vision.built().keys() - set(IDS), set())

    def test_the_grid_uses_unambiguous_glyphs_and_a_row_column_swap_fails(self):
        letters = "".join(vision.GRID)
        self.assertEqual(len(set(letters)), 9)
        self.assertEqual(set(letters) & set("WMNQODBI0123456789"), set())
        self.assertEqual(grade("VS04_GRID_LETTERS", "TOP RIGHT: H\nLEFT OF R: T"),
                         ("FAIL", "expected top right T, got H; expected left of R H, got T"))

    def test_a_state_saved_with_the_old_grid_id_keeps_its_verdict(self):  # passes-at-base: old id kept
        old = {"VS04_SPATIAL_GRID": {"id": "VS04_SPATIAL_GRID", "text": "TOP RIGHT: T\nLEFT OF R: W",
                                     "eval_result": "PASS", "fail_reason": "", "notes": []}}
        vision.regrade(old)
        self.assertEqual((old["VS04_SPATIAL_GRID"]["eval_result"], old["VS04_SPATIAL_GRID"]["fail_reason"]),
                         ("PASS", ""))

    def test_a_saved_vision_state_regrades(self):
        results = {"VS04_GRID_LETTERS": {"id": "VS04_GRID_LETTERS", "text": "TOP RIGHT: F\nLEFT OF R: H",
                                         "eval_result": "PASS", "fail_reason": "", "notes": []}}
        state.regrade({"header": {"suite": "vision"}, "results": results})
        self.assertEqual((results["VS04_GRID_LETTERS"]["eval_result"], results["VS04_GRID_LETTERS"]["fail_reason"]),
                         ("FAIL", "expected top right T, got F"))


class Refusal(unittest.TestCase):
    def test_llama_cpp_and_other_refusals_are_recognised(self):
        ok = transport.vision_refusal(500, LLAMA_REFUSAL)
        self.assertEqual(ok, "vision not supported by server/model: image input is not supported - hint: if this is "
                             "unexpected, you may need to provide the mmproj")
        cut = transport.vision_refusal(500, LLAMA_REFUSAL[:150])  # a body cut short is shown as it is
        self.assertTrue(cut.startswith('vision not supported by server/model: {"error":{"code":500,'), cut)
        long = transport.vision_refusal(400, '{"error": "image input is not supported %s"}' % ("x" * 300))
        self.assertEqual(len(long), len("vision not supported by server/model: ") + 120)
        for status, body in ((400, '{"error": "this model does not support image input"}'),
                             (415, "Unsupported Media Type: multimodal input is not supported"),
                             (422, '{"detail": "vision is not supported by this model"}'),
                             (500, '{"error":"model doesn\'t support images"}')):
            self.assertIsNotNone(transport.vision_refusal(status, body), body)

    def test_unrelated_errors_are_not_refusals(self):
        for status, body in ((500, '{"error":{"message":"out of memory"}}'), (500, ""),
                             (503, LLAMA_REFUSAL), (404, LLAMA_REFUSAL), (400, '{"error":"max_tokens too large"}')):
            self.assertIsNone(transport.vision_refusal(status, body), (status, body))

    def test_echoed_image_data_is_scrubbed(self):
        uri = data_uri(vision.images("VS05_MULTI_IMAGE_DIFF")[0])
        body = '{"error": "image input is not supported", "url": "%s' % uri[:300]  # cut short, as a body is
        for text in (transport.vision_refusal(400, body), transport._error("HTTP 400: " + body, "http", 400)["error"],
                     transport.scrub_image_data('{"images": ["%s"]}' % uri[len("data:image/png;base64,"):])):
            self.assertNotIn("data:image", text)
            self.assertNotIn("iVBORw0KGgo", text)
            self.assertIn("[image data]", text)

    def send_refused(self, payload, body=LLAMA_REFUSAL):
        err = transport.urllib.error.HTTPError("http://x", 500, "Internal Server Error", {},
                                               io.BytesIO(body.encode()))
        with mock.patch.object(transport.urllib.request, "urlopen", side_effect=err):
            return transport._send("http://127.0.0.1:1/v1/chat/completions", payload, {}, {})["error"]

    def test_an_http_500_refusing_the_images_says_so(self):
        payload = {"stream": True, "messages": vision.build_case("VS01_OCR_CODE")["messages"]}
        err = self.send_refused(payload)
        self.assertTrue(str(err).startswith("vision not supported by server/model: "), err)
        self.assertEqual((err.kind, err.status), ("http", 500))
        self.assertFalse(transport.is_transient(err))
        plain = self.send_refused({"stream": True, "messages": [{"role": "user", "content": "hi"}]})
        self.assertTrue(str(plain).startswith("HTTP 500 Internal Server Error: "), plain)

    def test_a_refusal_stops_the_vision_cases_only(self):
        tc = vision.SPECS["VS01_OCR_CODE"]
        refused = {"error": transport.vision_refusal(500, LLAMA_REFUSAL)}
        self.assertEqual(vision.refusal_stop(tc, refused), "not sent: the server refused the images of VS01_OCR_CODE")
        self.assertNotIn("vision not supported", vision.refusal_stop(tc, refused))
        self.assertIsNone(vision.refusal_stop(tc, {"error": "HTTP 500 Internal Server Error: out of memory"}))
        self.assertIsNone(vision.refusal_stop(tc, {"text": "CODE: ERR-7492"}))
        self.assertIsNone(vision.refusal_stop({"id": "TC01_GIT_COMMIT"}, refused))
        self.assertEqual(runner._send_stop(tc, refused, None),
                         ("vision", "not sent: the server refused the images of VS01_OCR_CODE"))
        self.assertEqual(runner._send_stop(tc, {"text": "x"}, None), (None, None))


class MockServer(unittest.TestCase):
    def payload(self, tid, drop_image=False):
        messages = vision.build_case(tid)["messages"]
        if drop_image:
            messages = [messages[0], dict(messages[1], content=messages[1]["content"][:-1])]
        return {"messages": messages}

    def test_the_mock_answers_right_only_with_every_png(self):
        for tid in IDS:
            self.assertEqual(mock_server._sanity_answer(self.payload(tid), []), (vision.ANSWERS[tid], []), tid)
        wrong = mock_server._sanity_answer(self.payload("VS05_MULTI_IMAGE_DIFF", drop_image=True), [])[0]
        self.assertEqual(grade("VS05_MULTI_IMAGE_DIFF", wrong)[0], "FAIL")
        bad = self.payload("VS01_OCR_CODE")
        bad["messages"][1]["content"][1] = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        self.assertEqual(grade("VS01_OCR_CODE", mock_server._sanity_answer(bad, [])[0])[0], "FAIL")

    def test_break_vision_spoils_the_colour_count(self):
        self.assertIn("vision", mock_server.BREAK_NAMES)
        text = mock_server._sanity_answer(self.payload("VS02_COLOR_COUNT"), [], frozenset({"vision"}))[0]
        self.assertEqual(grade("VS02_COLOR_COUNT", text), ("FAIL", "expected blue 3, got 4"))


if __name__ == "__main__":
    unittest.main()
