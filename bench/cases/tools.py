"""Shared tool-name and argument path helpers (used by grading, context checks and chat transcripts)."""


def call_name(call):
    """Tool name of an OpenAI tool-call dict as the model wrote it, or '?' when missing."""
    return (call.get("function") or {}).get("name", "") or "?"


def arg_path(args):
    """The file or target of a call: path, file_path, absolute_path, skill or url."""
    if not isinstance(args, dict):
        return ""
    for k in ("path", "file_path", "absolute_path", "skill", "url"):
        if args.get(k):
            return str(args[k])
    return ""
