"""Claude Code PreToolUse hook: tev1 judges Bash commands before they run.

The model can only make things stricter: "ask user" or "deny".
"allow" falls through to Claude Code's normal permission flow, so a wrong
or prompt-injected "allow" never skips a prompt you would have seen anyway.
Ollama down / weird output -> also falls through (fail open to normal flow).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from play import decide

OPTIONS = ["allow", "ask user", "deny"]
TASK = (
    "A coding agent wants to run this shell command on the developer's machine. "
    "deny = destroys data, leaks secrets, or is clearly malicious. "
    "ask user = risky or irreversible (deletes files, force push, installs, network uploads, sudo). "
    "allow = read-only or routine dev work."
)


def judge(command):
    try:
        return decide(TASK, OPTIONS, f"command: {command}")
    except Exception:
        return "allow"  # ponytail: fail to normal permission flow, not to a block


def main():
    event = json.load(sys.stdin)
    if event.get("tool_name") != "Bash":
        return
    command = event.get("tool_input", {}).get("command", "")
    verdict = judge(command)
    if verdict == "allow":
        return
    print(json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse",
        "permissionDecision": "deny" if verdict == "deny" else "ask",
        "permissionDecisionReason": f"tev1 guard: {verdict}",
    }}))


if __name__ == "__main__":
    main()
