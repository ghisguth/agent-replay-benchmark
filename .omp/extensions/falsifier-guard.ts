// Oh My Pi extension: keep the falsifier's changes in its scratch worktree.
//
// On Claude Code `.claude/settings.json` puts a human prompt in front of a falsifier command outside
// /tmp/agent-replay-benchmark/<checkout>/worktrees/falsify-<id>; on OMP nothing did. For every tool call of the
// `arb-falsify` agent except read, grep and glob, this asks tools/falsifier_guard.py (stdlib Python, the tested
// decision) and blocks on its answer. It fails closed: no working directory, a guard that cannot run, or any exit
// other than 0 blocks the call.
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const AGENT = "arb-falsify";
const READ_TOOLS = new Set(["read", "grep", "glob"]);
const REPO = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const GUARD = join(REPO, "tools", "falsifier_guard.py");
const VENV_PYTHON = join(REPO, ".venv", "bin", "python");
const ADVICE =
  "Mutations belong in /tmp/agent-replay-benchmark/<checkout>/worktrees/falsify-<id>; make the change there and " +
  "rerun. Answer BLOCKED <run id> permission: <command> only if the experiment cannot run in that worktree.";

function block(reason: string) {
  return { block: true, reason: `falsifier-guard: ${reason.trim()}. ${ADVICE}` };
}

export default function falsifierGuard(pi: any) {
  pi.on("tool_call", (event: any, ctx: any) => {
    if (ctx?.agent?.name !== AGENT) return undefined;
    const tool = String(event?.toolName ?? "");
    if (READ_TOOLS.has(tool)) return undefined;
    const input = event?.input ?? {};
    const cwd = typeof input.cwd === "string" ? input.cwd : ctx?.cwd;
    if (typeof cwd !== "string" || cwd === "") return block("no working directory for the call");
    const python = existsSync(VENV_PYTHON) ? VENV_PYTHON : "python3";
    const run = spawnSync(python, [GUARD], {
      cwd: REPO,
      input: JSON.stringify({ tool, input, cwd }),
      encoding: "utf8",
      timeout: 15000,
    });
    if (run.error) return block(`the guard did not run (${run.error.message})`);
    if (run.status === 0) return undefined;
    return block(run.stdout || run.stderr || `the guard exited ${run.status}`);
  });
}
