#!/usr/bin/env python3
"""Agent-replay benchmark - CLI entry point.

Endpoints are OpenAI-compatible base URLs given with --endpoint; test cases live under bench/cases/.
Run `python replay_bench.py --help` for usage, or `--list` to preview the
endpoints/models the current selection resolves to.
"""

import argparse
import os
import sys
import textwrap

from bench import auth, device, gate, leaderboard, paths, reference, report, scrub, state
from bench.cases import depth as depth_cases
from bench.cases import replay as replay_cases
from bench.cli_args import (
    parse_max_context,
    parse_parallel,
    parse_repeat,
    parse_run_note,
    parse_server_version,
    parse_turns_range,
)
from bench.colors import Clr
from bench.discovery import describe_targets, discover_and_report
from bench.endpoints import DEFAULT_ENDPOINT, parse_endpoint, resolve_endpoints
from bench.outputs import output
from bench.presets import (
    DEFAULT_PRESET,
    PRESETS,  # noqa: F401
    SUITES,
    UNSET,
    case_suites_refusing,
    parse_preset,
    preset_line,
    preset_size,
    presets_help,
    resolve_selection,
    suite_accepts_flag,
)
from bench.progress import ProgressAnimation
from bench.resume import apply_resume, resolve_state
from bench.runner import run_benchmark
from bench.tls import configure as configure_tls
from bench.utils import CASE_SUITES_TEXT, UserError, degrade_stdio, version_string


def parse_suite(value):
    v = str(value).strip().lower()
    if v not in SUITES:
        raise argparse.ArgumentTypeError("invalid suite %r (choose from %s)" % (value, ", ".join(SUITES)))
    return v


REPO = paths.ROOT
STATES_DIR = paths.default_states_dir()  # gitignored; every live run saves its JSONL state here


def dry_run(replay, suite="coding", mdcat=False):
    """Print the selected replay requests (no discovery, no network). Returns the exit code."""
    try:
        fixture = replay_cases.load_fixture(replay["fixture"], suite=suite)
    except (OSError, ValueError) as e:
        raise UserError("cannot read fixture %s: %s" % (replay["fixture"], getattr(e, "strerror", None) or e))
    selected = replay_cases.select_entries(
        fixture, max_context=replay["max_context"], no_subagents=replay["no_subagents"],
        turns=replay["turns"])
    if not selected:
        raise UserError("the selection is empty (check --max-context, --turns and --no-subagents)")
    if replay.get("own_compaction"):  # the checks a live run makes before it sends anything
        replay_cases.OwnCompaction(fixture, [replay_cases.make_case(fixture, p, e) for p, e in selected],
                                   name=replay_cases.fixture_stem(replay["fixture"]))
    output().dry_run(selected, "%s selection: %s" % (suite, replay_cases.summary_line(selected)), mdcat)
    return 0


def _prog_name():
    """The command as the user typed it; the launcher and `python3 replay_bench.py` show as replay-bench."""
    name = os.path.basename(sys.argv[0] or "")
    return "replay-bench" if not name or name.endswith(".py") else name


def main(argv=None):
    """Run the CLI. A UserError (a missing file, a bad option combination, no reachable server) is one line on stderr
    and exit code 2; any other unexpected exception is one line and exit code 1. REPLAY_BENCH_DEBUG=1 shows the
    traceback instead."""
    degrade_stdio()
    try:
        _main(argv)
    except UserError as e:
        if os.environ.get("REPLAY_BENCH_DEBUG"):
            raise
        report.error(str(e))
        sys.exit(2)
    except KeyboardInterrupt:
        sys.exit(130)
    except BrokenPipeError:
        # The reader of our output (`| head`) went away: leave quietly. Point stdout at devnull so the flush at
        # interpreter exit does not fail again.
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        except (OSError, ValueError):
            pass
        sys.exit(0)
    except SystemExit:
        raise
    except Exception as e:
        if os.environ.get("REPLAY_BENCH_DEBUG"):
            raise
        report.error("%s: %s (REPLAY_BENCH_DEBUG=1 shows the traceback)" % (type(e).__name__, e))
        sys.exit(1)


class BenchmarkHelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Keeps explicit newlines and indentation in option help, and raw description/epilog."""

    def _split_lines(self, text, width):
        lines = []
        for line in text.splitlines():
            if not line.strip():
                lines.append("")
                continue
            indent = line[: len(line) - len(line.lstrip())]
            lines.extend(textwrap.wrap(line, width, subsequent_indent=indent, break_on_hyphens=False))
        return lines


class VersionAction(argparse.Action):
    """--version: the version is looked up (and git asked) only when the option is given."""

    def __init__(self, option_strings, dest="version", default=argparse.SUPPRESS, help=None):
        super().__init__(option_strings, dest=dest, default=default, nargs=0, help=help)

    def __call__(self, parser, namespace, values, option_string=None):
        print("%s %s" % (parser.prog, version_string()))
        parser.exit()


class BenchmarkParser(argparse.ArgumentParser):
    def error(self, message):
        sys.stderr.write("error: %s (see --help)\n" % message)
        sys.exit(2)


DESCRIPTION = """\
Replay a real coding-agent session turn by turn against OpenAI-compatible servers
(llama.cpp, Splash, Kapitsa, MTPLX, vLLM, LM Studio, ...). Every request of the
recorded session (main agent, subagents, compactions) is sent with the recorded
history, so the server always sees a realistic long context; each answer is graded
against what the agent did and what the reference models did at the same point;
speed (TTFT, prefill, decode), cache use and failures are measured per request.
Runs are saved as state files that can be shown again and compared with another run:
another model, quant, server or server version.
"""

EXAMPLES = """\
Examples:

  Quick sanity check of a server, four small generic cases:
    replay_bench.py --suite smoke --endpoint http://localhost:8080/v1

  The default (--preset large: main agent up to 128k) against llama.cpp, state saved to states:
    replay_bench.py --endpoint http://localhost:8080/v1

  A router serving several models: pick by substring (case-insensitive), or take the first:
    replay_bench.py --endpoint http://localhost:8080/v1 --model Qwen3.8-27B --model Q4_K_M
    replay_bench.py --endpoint http://localhost:8080/v1 --first-model

  Check what a server reports (models, quant, context, version, device), no chat request:
    replay_bench.py --discover --endpoint http://localhost:8080/v1 --model Qwen3.8-27B

  What a preset or a custom selection would send, without a server:
    replay_bench.py --preset medium --dry-run
    replay_bench.py --suite coding --max-context 128k --no-subagents --turns 1-40 --dry-run

  Save to a named file, continue it after Ctrl+C or a crash (graded cases not sent again):
    replay_bench.py --endpoint http://localhost:8080/v1 --state-file states/run.jsonl
    replay_bench.py --resume states/run.jsonl

  Show a saved run again, as a markdown report written to a file:
    replay_bench.py --state run.jsonl
    replay_bench.py --state run.jsonl --report-format markdown > report.md

  Compare two runs case by case (another model, quant, server or server version):
    replay_bench.py --state new.jsonl --compare-state base.jsonl
    replay_bench.py --endpoint http://localhost:8080/v1 --compare-state base.jsonl

  What the model does once it works from its own compaction summary, not the recorded one:
    replay_bench.py --endpoint http://localhost:8080/v1 --preset compaction --own-compaction
    replay_bench.py --state run_owncomp.jsonl --compare-state run.jsonl

  Judge quants against one reference run (temperature 0 for both):
    replay_bench.py --endpoint http://localhost:8080/v1 --temperature 0 \\
        --reference ref_q8.jsonl --match targets
    replay_bench.py --state quant_a.jsonl --compare-state quant_b.jsonl \\
        --reference ref_q8.jsonl --match targets

  Compare many saved runs side by side in a grouped leaderboard:
    replay_bench.py --leaderboard fixtures/samples fixtures/refs
    replay_bench.py --leaderboard fixtures/samples --reference ref_q8.jsonl \\
        --match targets --by-band

  Label what the server cannot tell (speculative decoding, build) so runs stay apart:
    replay_bench.py --endpoint http://localhost:8080/v1 --run-note MTP --server-version 1.6.0-m1\
"""


def build_epilog():
    presets_section = "Presets (--preset NAME; default: %s):\n%s" % (DEFAULT_PRESET, presets_help())
    notes_section = (
        "Notes:\n"
        "  Endpoints are http:// or https:// base URLs ending in /v1 (/v1 is appended when missing).\n"
        "  Environment variables:\n"
        "    OPENAI_API_KEY          Bearer token for endpoints that require authentication\n"
        "    NO_COLOR                Disable colors (also when stdout is not a terminal)\n"
        "    REPLAY_BENCH_DEBUG=1    Show tracebacks on error, and log every request URL\n"
        "    REPLAY_BENCH_STALL_SECONDS  Seconds without data from a streaming server before the request is\n"
        "                            given up as stalled (default 300)\n"
        "    REPLAY_BENCH_SERVER_WAIT  Seconds to wait for a vanished server per retry (default 900)\n"
        "    REPLAY_BENCH_NERD_FONT  1 to enable Nerd Font icons (same as --icons; 0 forces them off)\n"
        "    REPLAY_BENCH_STATES_DIR  Folder for saved runs (default: the checkout's states/ when run from a\n"
        "                            checkout, else $XDG_DATA_HOME/replay-bench/states or\n"
        "                            ~/.local/share/replay-bench/states; LOCALAPPDATA on Windows)\n"
        "  Saved runs: states: " + paths.tilde(paths.user_states_dir()) + "\n"
        "  Exit codes: 0 done, 2 usage or input error, 1 unexpected error, or --list found no model.\n"
        "  Exit codes: 3 when a --gate rule fails.\n"
        "  Docs: README.md, docs/methodology.md, docs/results.md, docs/comparing.md,\n"
        "        docs/states.md, docs/fixtures.md, docs/capture-traces.md and docs/servers/."
    )
    return "\n\n".join([presets_section, notes_section, EXAMPLES])


def build_parser():
    parser = BenchmarkParser(
        prog=_prog_name(),
        usage="%(prog)s [options]",
        description=DESCRIPTION,
        formatter_class=BenchmarkHelpFormatter,
        add_help=False,
        epilog=build_epilog(),
    )
    g = parser.add_argument_group("Server & model")
    g.add_argument("--endpoint", action="append", type=parse_endpoint, metavar="URL", dest="endpoint",
                   help="OpenAI-compatible base URL (repeatable)\ndefault: %s" % DEFAULT_ENDPOINT)
    g.add_argument(state.API_KEY_OPTION, metavar="KEY", dest="api_key", default=None,
                   help="Bearer token for the server\ndefault: $OPENAI_API_KEY, else none")
    g.add_argument("--model", action="append", metavar="SUBSTRING",
                   help="Only models whose id contains this (case-insensitive, repeatable);\n"
                        "exact:NAME matches the whole id instead (so exact:Foo skips Foo:xxx)\ndefault: every model served")
    g.add_argument("--first-model", action="store_true", dest="first_model",
                   help="Only the first model each endpoint lists (after --model)")
    g.add_argument("--ca-file", metavar="FILE", dest="ca_file",
                   help="Extra CA bundle (PEM) to trust for https:// endpoints; ~ is expanded\n"
                        "default: system trust store only")
    g.add_argument("--insecure", action="store_true",
                   help="Do not verify the certificate of https:// endpoints")
    g.add_argument("--device", metavar="TEXT",
                   help="The server's hardware, e.g. \"MacBook Pro M2 Max 64GB\"\ndefault: detected when the server runs on this machine")
    g.add_argument("--server-version", metavar="VERSION", dest="server_version", type=parse_server_version,
                   help="Override the detected server version (e.g. 1.6.0-m1)\ndefault: detected from the server")
    g.add_argument("--run-note", metavar="TEXT", dest="run_note", type=parse_run_note,
                   help="A short note on the run, e.g. MTP or DFlash2\ndefault: none")

    g = parser.add_argument_group("Suite & selection")
    # One string for all the options that a case suite (bench/presets.CASE_SUITES) takes none of.
    case_suites_not_with = "not with: %s suites" % CASE_SUITES_TEXT
    toolcall_n = preset_size("toolcall")[0] or 16
    g.add_argument("--preset", default=None, metavar="NAME", type=parse_preset,
                   help="Named suite + selection (table under \"Presets\" below)\ndefault: %s\nAn explicit option that contradicts the preset is an error" % DEFAULT_PRESET)
    coding_n = preset_size("full")[0] or 470
    # The names `--fixture NAME` stands for, read off fixtures/ so a third fixture cannot make the help stale.
    shipped_names = ", ".join(replay_cases.shipped_fixtures()) or "none"
    g.add_argument("--suite", default=None, metavar="NAME", type=parse_suite,
                   help="What to replay:\n  smoke    the first four sanity cases\n"
                        "  sanity   ten generic cases: format, JSON, tools, math, recall (no replay)\n"
                        "  toolcall %d tool-call stress cases: exact arguments, schema, restraint, tool results"
                        " (no replay)\n"
                        "  depth    %d generated needle cases at 8k to 192k nominal (8k to 1M with --preset"
                        " depth-1m / depth-1m-full): recall at depth and cold prefill (no replay)\n"
                        "  math     %d GSM8K-Platinum arithmetic cases, exact answers (no replay)\n"
                        "  reasoning %d BIG-Bench-Hard logic cases, exact answers (no replay)\n"
                        "  canary   math plus reasoning, %d cases: a saturated quant-degradation check (no replay)\n"
                        "  vision   %d synthetic-image cases: OCR, colour, chart, grid, two images (no replay)\n"
                        "  coding   the recorded coding session (%d requests)\n"
                        "  judge    one recorded match-judge case"
                        % (toolcall_n, preset_size("depth")[0] or 18, preset_size("math")[0],
                           preset_size("reasoning")[0], preset_size("canary")[0],
                           preset_size("vision")[0], coding_n))
    g.add_argument("--fixture", metavar="NAME|FILE", default=None,
                   help="Replay this fixture instead of the suite's own\ndefault: the suite's fixture\n"
                        "a name under fixtures/ (%s) or a file path; --list-fixtures lists them\n" % shipped_names
                        + "with --state: the fixture the saved run was made on\n(its sha256 must match the run's)\n"
                        + case_suites_not_with)
    g.add_argument("--max-context", type=parse_max_context, default=UNSET, metavar="LIMIT",
                   dest="max_context",
                   help="Only turns that fit a server with this much context\ndefault: full (no limit; k=1024)\n"
                        "choices: 32k, 64k, 128k, 236k, full, or a token count\n"
                        "with --suite depth: SKIP the sizes that do not fit\n"
                        "(reserve 512 tokens, 4096 with --thinking on)\n"
                        "not with: %s suites" % case_suites_refusing("--max-context"))
    g.add_argument("--no-subagents", action="store_true", dest="no_subagents",
                   help="Skip subagent sessions (replay only the main agent)\n" + case_suites_not_with)
    g.add_argument("--turns", type=parse_turns_range, default=None, metavar="A-B",
                   help="Only requests A through B of the selection (inclusive, 1-based)\n"
                        "default: all requests of the selection\n" + case_suites_not_with)
    g.add_argument("--own-compaction", action="store_true", dest="own_compaction",
                   help="Continue after the compaction on the summary the model wrote, not the recorded one:\n"
                        "the one non-teacher-forced mode; needs a selection that holds a compaction request and\n"
                        "requests after it (--preset compaction, main or full, or --turns covering both)\n"
                        "a compaction that FAILs SKIPs the requests whose prompt would carry its summary\n"
                        + case_suites_not_with + "\n(see docs/comparing.md, Testing a model's own compaction)")
    g.add_argument("--test", action="append", metavar="ID",
                   help="Run a specific %s case by id (repeatable)\nnot with: replay suites" % CASE_SUITES_TEXT)
    g.add_argument("--warmup-first-test", action="store_true",
                   help="Warm up with the first scored case of the suite instead of a generic one\n"
                        "not with: replay suites")
    g.add_argument("--depth-warm", action="store_true", dest="depth_warm",
                   help="With --suite depth: after each case, ask a second question about the same prompt (the DW_\n"
                        "family) to measure the cached time to first token at that depth\n"
                        "default: off (the run stays short)")

    g = parser.add_argument_group("Sampling")
    g.add_argument("--temperature", type=float, default=None, metavar="T",
                   help="Sampling temperature to send\ndefault: 0.0 for %s, none for replay suites\n"
                        "not with: --no-temperature" % CASE_SUITES_TEXT)
    g.add_argument("--no-temperature", action="store_true",
                   help="Send no temperature field (server default applies)\ndefault for replay suites\nnot with: --temperature")
    g.add_argument("--reasoning-effort", metavar="LEVEL", dest="reasoning_effort", default=None,
                   help="reasoning_effort to send (e.g. low, medium, high)\ndefault: no field sent")
    g.add_argument("--thinking", choices=["on", "off"], default=None,
                   help="on/off sets chat_template_kwargs.enable_thinking (llama.cpp, vLLM, SGLang, Splash)\n"
                        "default: as recorded; off for depth\n"
                        "on with depth sends max_tokens 4096 and keeps the 4096 reserve")
    g.add_argument("--seed", type=int, default=None, metavar="N",
                   help="Sampling seed sent as `seed` (servers that ignore it give unseeded sampling)\n"
                        "with --repeat N, pass i sends seed S + i - 1\ndefault: no field sent")
    g.add_argument("--repeat", type=parse_repeat, default=None, metavar="N",
                   help="Run the selection N times per model into separate state files (_r1, _r2, ...);\n"
                        "warms up once per model and summarizes pass agreement (and determinism at\n"
                        "temperature 0)\nnot with: --resume, --state, --dry-run\ndefault: 1")
    g.add_argument("--parallel", type=parse_parallel, default=None, metavar="N",
                   help="Load mode: run up to N streams concurrently (N >= 2, replay suites only);\n"
                        "measures batching throughput, slot contention and cache behaviour under load\n"
                        "not with: %s suites, --state, --leaderboard" % CASE_SUITES_TEXT)
    g.add_argument("--parallel-streams", choices=["recorded", "clone"], default=None, dest="parallel_streams",
                   metavar="MODE",
                   help="Stream source for --parallel:\n"
                        "  recorded  run the fixture's main and subagent streams concurrently (default when\n"
                        "            the selection has subagents)\n"
                        "  clone     N copies of the main stream with distinct system-prompt markers (default\n"
                        "            when there are no subagents)\n"
                        "with: --parallel")
    g.add_argument("--cache-salt", choices=["on", "off"], default="on", dest="cache_salt",
                   help="Per-run cache isolation: on gives Splash a cache_salt no earlier run used, so every run,\n"
                        "--repeat pass and clone stream starts as cold as a fresh server, while requests within a\n"
                        "run still share it. Servers that ignore the field get none (off sends none anywhere).\n"
                        "default: on")

    g = parser.add_argument_group("State files & resume")
    g.add_argument("--state-file", metavar="FILE", dest="state_file",
                   help="Save results to FILE instead of the automatic path in the states folder "
                        "(REPLAY_BENCH_STATES_DIR)\nnot with: --state, --no-save-state, --resume\n"
                        "(see docs/states.md)")
    g.add_argument("--no-save-state", action="store_true", dest="no_save_state",
                   help="Do not save a state file (a live run saves in the states folder otherwise)\nnot with: --state-file, --resume")
    g.add_argument("--save-reasoning", action="store_true", dest="save_reasoning",
                   help="Store each request's reasoning text in the state file (off by default)\n"
                        "with --report-format chat: shown dimmed above the answer")
    g.add_argument("--state", metavar="FILE", dest="load_state", action="append",
                   help="Show one saved run again without sending anything (schema 1 JSONL); FILE is a path or a name "
                        "(substring) in the states folder, ./states (when it differs), fixtures/refs/ or "
                        "fixtures/samples/\nnot with: --state-file, --no-save-state, --resume\n"
                        "(see docs/comparing.md)")
    g.add_argument("--resume", metavar="FILE",
                   help="Continue an interrupted run from its state file\n"
                        "not with: --state, --state-file, --no-save-state, --compare-state, --reference, "
                        "--dry-run, --list\n(see docs/states.md)")
    g.add_argument("--resend-skipped", action="store_true", dest="resend_skipped",
                   help="Send the SKIP cases of the resumed run again (after raising the server's context); every "
                        "other graded case stays as it is\nwith: --resume\nnot with: --own-compaction")
    g.add_argument("--export-state", metavar="NAME", dest="export_state", default=None,
                   help="Write a scrubbed copy of a saved state file for sharing (NAME resolves like --state); "
                        "replaces host names, shortens argv paths, strips home/user paths and scans for PII\n"
                        "default output: <name>.shared.jsonl in the current directory (use -o FILE or -o - for stdout)")
    g.add_argument("-o", metavar="FILE", dest="export_output", default=None,
                   help="Output path for --export-state (`-` for stdout; never overwrites the source)")
    g.add_argument("--no-device", action="store_true", dest="no_device",
                   help="Drop device and client_device from the header (with: --export-state)")
    g.add_argument("--no-answers", action="store_true", dest="no_answers",
                   help="Drop model content and tool_calls from every result, keeping timings and verdicts "
                        "(with: --export-state)")

    g = parser.add_argument_group("Comparison")
    g.add_argument("--compare-state", metavar="FILE", dest="compare_state",
                   help="Compare this run with a saved baseline run FILE (a path or a name in the states folder, "
                        "./states (when it differs), fixtures/refs/ or fixtures/samples/)\n"
                        "not with: --resume, --report-format chat, chat-compact (tabular)\n"
                        "(see docs/comparing.md)")

    g.add_argument("--reference", metavar="FILE", dest="reference",
                   help="Judge every answer against this saved run FILE (a path or a name in the states folder, "
                        "./states (when it differs), fixtures/refs/ or fixtures/samples/) instead of the "
                        "recording: PASS where the answer matches the reference's at that request (see --match), "
                        "WARN with the first difference otherwise; broken answers stay FAIL. Adds a "
                        "`vs reference` line and the agreement rows to Metrics. With --state it judges the saved "
                        "run, and the --compare-state baseline too\n"
                        "same suite and fixture as the run; replay suites only\nnot with: --resume\n"
                        "(see docs/comparing.md, Comparing quants against one reference)")
    g.add_argument("--match", choices=reference.MATCHES, default=None, metavar="RULE",
                   help="What counts as the same answer as the reference's\n  step   the same kind of first step (look, change, ...) (default)\n  targets  the same tools in the same order on the same targets: read/write/edit the file (line range ignored), bash the set of programs, grep/find/glob/ls the path\n  calls  the same tool calls in the same order with the same arguments (the intent argument i ignored), the same text after whitespace normalisation\n  exact  as calls, with i and the exact text; reasoning text is never compared, and is stored only when --save-reasoning is passed\nwith: --reference (sampling noise dominates unless both runs use --temperature 0)")  # noqa: E501 exact help text
    g.add_argument("--noise-floor", metavar="FILE", dest="noise_floor", default=None,
                   help="Noise-floor JSON from tools/noise_floor.py --write: shows agreement as a share of the "
                        "reference's self-agreement and adds a Same calls on stable turns %% row\n"
                        "with: --reference; same suite and fixture as the run\nnot with: --resume")
    g.add_argument("--gate", action="append", type=gate.parse_rule, metavar="RULE", dest="gate",
                   help="Evaluate gate rules (repeatable, comma-separated) against this run or its --compare-state "
                        "baseline; a relative rule needs --compare-state, an agreement rule needs --reference\n"
                        "exit 3 when a rule fails, 0 when none does (see docs/comparing.md, Using it in CI)")

    g = parser.add_argument_group("Leaderboard")
    g.add_argument("--leaderboard", nargs="*", default=None, metavar="NAME",
                   help="Rank saved runs side by side in grouped tables (paths, dirs, globs, or names in the states "
                        "folder, ./states, fixtures/refs/, fixtures/samples/; omit names for the states folder)")
    g.add_argument("--sort", choices=leaderboard.SORT_KEYS, default=None, metavar="KEY",
                   help="Sort order for --leaderboard: quality (default), decode, prefill, ttft, date, model")
    g.add_argument("--latest", action="store_true",
                   help="Keep only the newest run per (model, server, sampling, note) in --leaderboard")
    g.add_argument("--common", action="store_true",
                   help="Restrict every run in each --leaderboard group to their common request IDs")
    g.add_argument("--by-band", action="store_true", dest="by_band",
                   help="Show an extra runs-by-context-band table per --leaderboard group")
    g.add_argument("--metric", choices=leaderboard.BAND_METRICS, default=None, metavar="NAME",
                   help="Cell metric for --by-band: decode (default), prefill, ttft, targets, calls, fail")

    g = parser.add_argument_group("Output")
    g.add_argument("--report-format", choices=report.FORMATS, default="tui", dest="report_format", metavar="F",
                   help="tui (default)  tables with colors\n"
                        "markdown       everything as markdown (> out.md gives a clean file)\n"
                        "json           one JSON document on stdout (> out.json)\n"
                        "html           one self-contained HTML report with charts (> out.html)\n"
                        "chat           the replay as an agent transcript, then the tables\n"
                        "chat-compact   compact transcript with one live line")
    g.add_argument("--html", metavar="FILE", dest="html_path", default=None,
                   help="Write an HTML report with charts to FILE (overwrites; works with any --report-format)")
    g.add_argument("--export-cases", metavar="FILE", dest="export_cases", default=None,
                   help="Write per-case rows as CSV (overwrites; works with --state and live runs)")
    g.add_argument("--all-anomalies", action="store_true", dest="all_anomalies",
                   help="List every WARN and FAIL request under the Anomalies by kind table\n"
                        "default: every FAIL, plus the first three requests of each WARN kind")
    g.add_argument("--no-baseline", action="store_true", dest="no_baseline",
                   help="Do not pick the shipped baseline of the run's model family for the token view of a "
                        "case-suite run (canary, math, reasoning)\n"
                        "default: pick it by itself; a --compare-state run is still the token view's baseline")
    g.add_argument("--no-mdcat", action="store_true", dest="no_mdcat",
                   help="Do not render markdown through mdcat/glow on a terminal\ndefault: mdcat when installed and stdout is a terminal")
    g.add_argument("--icons", action="store_true", dest="icons",
                   help="Use Nerd Font icons in chat formats on a color terminal (needs a Nerd Font)\ndefault: off, plain Unicode (or env REPLAY_BENCH_NERD_FONT=1)")
    g.add_argument("--no-nerd-font", action="store_true", dest="no_nerd_font",
                   help="Force plain Unicode, even if REPLAY_BENCH_NERD_FONT=1\ndefault: plain Unicode")
    g.add_argument("--no-prompt-progress", action="store_true", dest="no_prompt_progress",
                   help="Do not ask servers that report prefill progress for it\ndefault: on (Splash, llama.cpp, Kapitsa, MTPLX)")

    g = parser.add_argument_group("Diagnostics")
    g.add_argument("-h", "--help", action="help", help="Show this help and exit")
    g.add_argument("--version", action=VersionAction,
                   help="Show the version (and the git commit in a checkout) and exit")
    g.add_argument("--dry-run", action="store_true", dest="dry_run",
                   help="Print selected requests and exit (no network, no server needed)")
    g.add_argument("--list", "--discover", action="store_true", dest="list",
                   help="Probe endpoints, show what the servers report for the selected models, then exit\nshows: quant, context, family, runner per model; version, build, device, prefill progress per server\nsends no chat request; exit code 1 when no model matched, else 0")
    g.add_argument("--list-fixtures", action="store_true", dest="list_fixtures",
                   help="Show the fixtures shipped under fixtures/ (name, description or title, requests, largest\n"
                        "prompt, streams, model, plus agent and language once a fixture carries them),\n"
                        "then exit; a name there is what --fixture NAME addresses\n"
                        "sends no request and needs no server")

    return parser


_LEADERBOARD_INCOMPATIBLE = (
    ("endpoint", "--endpoint"), ("api_key", "--api-key"), ("model", "--model"), ("first_model", "--first-model"),
    ("ca_file", "--ca-file"), ("insecure", "--insecure"), ("device", "--device"),
    ("server_version", "--server-version"), ("run_note", "--run-note"), ("preset", "--preset"),
    ("suite", "--suite"), ("no_subagents", "--no-subagents"), ("turns", "--turns"),
    ("own_compaction", "--own-compaction"), ("test", "--test"),
    ("warmup_first_test", "--warmup-first-test"), ("temperature", "--temperature"),
    ("no_temperature", "--no-temperature"), ("reasoning_effort", "--reasoning-effort"), ("thinking", "--thinking"),
    ("seed", "--seed"), ("repeat", "--repeat"), ("parallel", "--parallel"),
    ("parallel_streams", "--parallel-streams"), ("load_state", "--state"), ("state_file", "--state-file"),
    ("no_save_state", "--no-save-state"), ("save_reasoning", "--save-reasoning"),
    ("compare_state", "--compare-state"), ("noise_floor", "--noise-floor"),
    ("export_cases", "--export-cases"), ("html_path", "--html"), ("dry_run", "--dry-run"), ("list", "--list"),
    ("list_fixtures", "--list-fixtures"),
)


def _check_leaderboard_flags(parser, args):
    """The usage errors of the flags that only apply with --leaderboard or --by-band."""
    if args.leaderboard is None:
        for attr, flag in (("sort", "--sort"), ("latest", "--latest"), ("common", "--common"),
                           ("by_band", "--by-band")):
            if getattr(args, attr):
                parser.error("%s needs --leaderboard" % flag)
    if args.metric is not None and not args.by_band:
        parser.error("--metric needs --by-band")


def _run_leaderboard(parser, args):
    """--leaderboard: rank saved runs, offline."""
    if args.report_format in report.CHAT_FORMATS or args.report_format == "html":
        parser.error("--leaderboard is not supported with --report-format %s (use tui, markdown or json)"
                     % args.report_format)
    bad = [flag for attr, flag in _LEADERBOARD_INCOMPATIBLE if getattr(args, attr)]
    if args.max_context is not UNSET:
        bad.append("--max-context")
    if bad:
        parser.error("--leaderboard cannot be combined with %s" % ", ".join(bad))
    if args.match and not args.reference:
        parser.error("--match needs --reference")
    metric = args.metric or "decode"
    if metric in leaderboard.REF_BAND_METRICS and not args.reference:
        parser.error("--metric %s needs --reference" % metric)
    state.set_explicit_fixture(None)
    if args.fixture:
        given = replay_cases.resolve_fixture_arg(args.fixture)
        if not os.path.isfile(given):
            raise UserError("fixture file not found: %s" % given)
        state.set_explicit_fixture(given, checked=False)
    ref_path = resolve_state(args.reference, states_dir=STATES_DIR) if args.reference else None
    report.configure(args.report_format)
    leaderboard.run_leaderboard(
        args.leaderboard,
        sort_key=args.sort or "quality",
        latest=args.latest,
        common=args.common,
        reference_path=ref_path,
        match=args.match or "step",
        by_band=args.by_band,
        metric=metric,
        mdcat=not args.no_mdcat,
        states_dir=STATES_DIR,
    )


def _list_fixtures():
    """--list-fixtures: what is there to replay, offline, before anything is resolved or contacted."""
    state.set_explicit_fixture(None)
    print("fixtures: %s" % paths.tilde(paths.FIXTURES_DIR))
    print(replay_cases.fixtures_table() or "no fixtures to show (see docs/capture-traces.md to build one)")


def _resolve_state_flags(parser, args):
    """Validate incompatible flag combos and resolve the state names --state, --compare-state, --reference."""
    if args.compare_state and args.report_format in report.CHAT_FORMATS:
        parser.error("--compare-state is not supported with --report-format %s (use tui, markdown or json)"
                     % args.report_format)
    if args.load_state and len(args.load_state) > 1:
        parser.error("--state takes one file (it shows one saved run); "
                     "to compare two runs use --state A --compare-state B")
    state.set_explicit_fixture(None)  # _main runs many times in one process (the tests): never inherit a fixture
    if args.load_state:
        if (args.preset is not None or args.turns is not None
                or args.max_context is not UNSET or args.no_subagents
                or args.own_compaction or args.suite is not None
                or args.parallel is not None or args.parallel_streams is not None):
            parser.error("selection options don't apply to --state; the saved run is shown as recorded")
        args.load_state = resolve_state(args.load_state[0], states_dir=STATES_DIR)
    if args.parallel_streams is not None and args.parallel is None:
        parser.error("--parallel-streams needs --parallel")
    if args.compare_state:
        args.compare_state = resolve_state(args.compare_state, states_dir=STATES_DIR)
    if args.match and not args.reference:
        parser.error("--match needs --reference")
    if args.noise_floor and not args.reference:
        parser.error("--noise-floor needs --reference")
    if args.reference:
        args.reference = resolve_state(args.reference, states_dir=STATES_DIR)
    if args.load_state and args.state_file:
        parser.error("--state and --state-file are mutually exclusive.")
    if args.state_file:
        state.refuse_gzipped(args.state_file)
    if args.state_file and args.no_save_state:
        parser.error("--state-file and --no-save-state are mutually exclusive.")
    if args.repeat and args.load_state:
        parser.error("--repeat cannot be combined with --state")
    if args.repeat and args.dry_run:
        parser.error("--repeat cannot be combined with --dry-run")


def _gate_rules(parser, args):
    """The --gate rules, checked against the other flags."""
    gate_rules = []
    for group in args.gate or []:
        gate_rules += group
    for rule in gate_rules:
        if rule.relative and not args.compare_state:
            parser.error("gate rule %r is relative, so it needs --compare-state" % rule.text)
        if rule.metric == "token_ratio" and rule.relative:
            parser.error("gate rule %r: token_ratio is already a ratio, use an absolute rule like token_ratio<=1.2"
                         % rule.text)
        if rule.metric in gate.GATE_REFERENCE_METRICS and not args.reference:
            parser.error("gate metric %s needs --reference" % rule.metric)
        if rule.significant and not (rule.relative and rule.metric in gate.GATE_RELATIVE_METRICS):
            parser.error("gate rule %r: `!` is only allowed on a relative rule "
                         "(wall, ttft_p50, decode_tps, prefill_tps)" % rule.text)
    return gate_rules


def _resolve_suite(parser, args):
    """(preset, suite_key, suite) of the run, with the selection options validated and stored on args."""
    # No suite, preset or fixture: the default preset (the smoke suite for --test, --state, --list, which need no replay).
    preset, suite_key, max_context, no_subagents, turns = resolve_selection(
        args, default=not (args.load_state or args.list))
    # A --test selection of only depth ids is the depth suite: what a bare --test resolves to ("smoke") says nothing
    # about what is being measured, and the mode is what the thinking default, the recorded request block, the Depth
    # table, the --compare-state grouping and --max-context all follow from. A mixed selection (depth ids plus a
    # smoke, sanity or toolcall id) keeps today's behaviour: it runs as the suite the selection resolved to.
    if args.test and SUITES[suite_key] is None and suite_key != depth_cases.SUITE and \
            all(depth_cases.is_case_id(tid) for tid in args.test):
        suite_key = depth_cases.SUITE
    suite = SUITES[suite_key]  # None: smoke

    # A flag a case suite does not take (presets.suite_accepts_flag says which ones it does: --max-context for depth).
    selection_given = [flag for flag, given in (
        ("--max-context", args.max_context is not UNSET), ("--no-subagents", args.no_subagents),
        ("--turns", args.turns is not None), ("--own-compaction", args.own_compaction),
        ("--parallel", args.parallel is not None), ("--parallel-streams", args.parallel_streams is not None),
        ("--fixture", args.fixture is not None and not args.load_state),  # with --state it names the run's fixture
        ("--dry-run", args.dry_run)) if given and not suite_accepts_flag(suite_key, flag)]
    if selection_given:
        parser.error("%s can only be used with a replay suite (--suite coding or judge, or a replay preset), "
                     "not with the %s suites / --test." % (
                         ", ".join(selection_given),
                         case_suites_refusing(selection_given[0]) if len(selection_given) == 1 else CASE_SUITES_TEXT))
    if suite and args.test:
        parser.error("--test selects %s cases and cannot be combined with --suite %s (use --turns)."
                     % (CASE_SUITES_TEXT, suite_key))
    if args.depth_warm and suite_key != "depth" and not args.test:
        parser.error("--depth-warm only applies to the depth suite (--suite depth, or --preset depth)")
    args.max_context, args.no_subagents, args.turns = max_context, no_subagents, turns
    return preset, suite_key, suite


def _set_fixture(args):
    """--fixture names the fixture to replay, by name or by path, and the one saved runs are looked up on: a state
    records the fixture it ran on by name and sha256 only, so --compare-state and --reference files made on it are
    found through here as well."""
    if args.fixture:
        given = replay_cases.resolve_fixture_arg(args.fixture)
        if args.load_state and not os.path.isfile(given):
            raise UserError("fixture file not found: %s" % given)
        args.fixture = given
        state.set_explicit_fixture(given, checked=bool(args.load_state))  # with --state, its sha256 must be the run's


def _replay_request(args, suite, preset):
    """(replay, fixture_path) of a replay suite ((None, None) for the others); --dry-run prints the plan and exits."""
    if not suite:
        return None, None
    fixture_path = args.fixture or replay_cases.default_fixture(suite)
    replay = {"fixture": fixture_path,
              "max_context": args.max_context, "no_subagents": args.no_subagents,
              "turns": args.turns, "own_compaction": args.own_compaction}
    if args.dry_run:
        report.configure(args.report_format)
        if preset:
            print(preset_line(preset, fixture_path), file=sys.stderr)
        sys.exit(dry_run(replay, suite, mdcat=not args.no_mdcat))
    return replay, fixture_path


def _list_models(args, endpoints):
    """--list: probe the servers and print their models; exits 1 when nothing matched."""
    print(f"states: {paths.tilde(STATES_DIR)}")
    targets = discover_and_report(endpoints, args.model, spinner=ProgressAnimation(), first_model=args.first_model)
    if not targets:
        print(f"{Clr.BYEL}No reachable models matched the current selection.{Clr.RST}")
        sys.exit(1)
    describe_targets(targets)
    sys.exit(0)


def _temperature(args, replay):
    """The temperature to send: none with --no-temperature or on a replay unless given, else 0."""
    if args.no_temperature:
        return None
    if args.temperature is not None:
        return args.temperature
    return None if replay else 0.0


def _main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    auth.set_api_key(args.api_key)
    resume = None
    if args.resend_skipped and not args.resume:
        parser.error("--resend-skipped needs --resume")
    if args.resume:
        args, resume = apply_resume(parser, args, argv)
    report.set_nerd_font(True if args.icons else (False if args.no_nerd_font else None))
    report.set_all_anomalies(args.all_anomalies)  # _main runs many times in one process (the tests): never inherit

    if args.export_state is not None:
        src = resolve_state(args.export_state, STATES_DIR)
        scrub.export_state_file(src, args.export_output, path_options=scrub.path_options(parser),
                                no_device=args.no_device, no_answers=args.no_answers)
        return
    if args.export_output is not None:
        parser.error("-o needs --export-state")
    if args.no_device:
        parser.error("--no-device needs --export-state")
    if args.no_answers:
        parser.error("--no-answers needs --export-state")

    _check_leaderboard_flags(parser, args)
    if args.leaderboard is not None:
        _run_leaderboard(parser, args)
        return

    if args.list_fixtures:
        _list_fixtures()
        return

    _resolve_state_flags(parser, args)
    gate_rules = _gate_rules(parser, args)
    preset, suite_key, suite = _resolve_suite(parser, args)
    _set_fixture(args)
    replay, fixture_path = _replay_request(args, suite, preset)
    if preset and not args.load_state and not args.list:
        print(preset_line(preset, fixture_path), file=sys.stderr)

    configure_tls(ca_file=args.ca_file, insecure=args.insecure)
    device.configure(args.device)
    try:
        endpoints = resolve_endpoints(args.endpoint)
    except argparse.ArgumentTypeError as e:
        parser.error(str(e))

    report.configure(args.report_format)
    if args.list:
        _list_models(args, endpoints)

    # smoke is the default suite; sanity is the other one without a replay
    mode = suite or suite_key
    temperature = _temperature(args, replay)
    # The depth suite measures cold prefill, and its number is time to first token: a thinking phase would sit in
    # front of it and measure the wrong thing, so enable_thinking is sent false unless --thinking on asks for it.
    # The value chosen here is what the header's `request` records, as for the other request options. The answer is
    # one code, so with thinking off the run caps the generation at 64 tokens and with it on at 4096 (cases/depth.py,
    # answer_budget), which is also the max_tokens the header records.
    if mode == "depth" and args.thinking is None:
        args.thinking = "off"
    # The math, reasoning and canary suites leave thinking as given, on purpose: a model needs its scratchpad to reach
    # the near-100% they expect. Their cap is 8192 tokens either way (cases/canary.py).

    gate_failed = run_benchmark(
        mode,
        target_test_ids=args.test,
        endpoints=endpoints,
        model_filters=args.model,
        first_model=args.first_model,
        state_file=args.state_file,
        save_state=not args.no_save_state,
        resume=resume,
        states_dir=STATES_DIR,
        cmdline=list(sys.argv[1:] if argv is None else argv),
        compare_state_path=args.compare_state,
        reference_path=args.reference, match=args.match or "step",
        noise_floor_path=args.noise_floor,
        load_state_path=args.load_state,
        mdcat=not args.no_mdcat,
        warmup_first_test=args.warmup_first_test,
        reasoning_effort=args.reasoning_effort,
        thinking=args.thinking,
        temperature=temperature,
        seed=args.seed,
        repeat=args.repeat or 1,
        parallel=args.parallel,
        parallel_streams=args.parallel_streams,
        save_reasoning=args.save_reasoning,
        replay=replay,
        max_context=args.max_context if args.max_context is not UNSET else None,
        depth_warm=args.depth_warm,
        resend_skipped=args.resend_skipped,
        preset=preset,
        report_format=args.report_format,
        export_cases_path=args.export_cases,
        html_path=args.html_path,
        prompt_progress=not args.no_prompt_progress,
        run_note=args.run_note,
        server_version=args.server_version,
        rules=gate_rules,
        no_baseline=args.no_baseline,
        cache_salt=args.cache_salt == "on",
    )
    if gate_failed:
        sys.exit(gate.GATE_EXIT)


if __name__ == "__main__":
    main()
