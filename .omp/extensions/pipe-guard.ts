// Oh My Pi extension: a verdict command is never piped, for a pipe hides its exit status.
//
// For every bash call of every agent this asks tools/pipe_guard.py (stdlib Python, the tested decision). Exit 3: the
// command runs with `set -o pipefail` in front, so its status is right and no turn is lost. Exit 1: blocked, and the
// answer names the unpiped form. It is advice, not a boundary: no Python, a guard that does not run, or any other exit
// allows the call as it is.
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const REPO = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const GUARD = join(REPO, "tools", "pipe_guard.py");
const VENV_PYTHON = join(REPO, ".venv", "bin", "python");

export default function pipeGuard(pi: any) {
  pi.on("tool_call", (event: any, ctx: any) => {
    if (String(event?.toolName ?? "") !== "bash") return undefined;
    const python = existsSync(VENV_PYTHON) ? VENV_PYTHON : "python3";
    const run = spawnSync(python, [GUARD, "--fix"], {
      cwd: REPO,
      input: JSON.stringify({ tool: "bash", input: event?.input ?? {}, cwd: ctx?.cwd ?? "" }),
      encoding: "utf8",
      timeout: 15000,
    });
    if (run.error || !run.stdout) return undefined;
    if (run.status === 3) return { input: { ...event.input, command: run.stdout } };
    if (run.status !== 1) return undefined;
    return { block: true, reason: run.stdout.trim() };
  });
}
