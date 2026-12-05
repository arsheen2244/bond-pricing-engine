"""Windows / no-make equivalent of the Makefile: ``python tasks.py run|test|lint|bench|parity|sample|ci``."""

import os
import subprocess
import sys

ENV = {**os.environ, "PYTHONPATH": "src", "PYTHONHASHSEED": "0"}
PY = sys.executable
TASKS = {
    "run": [[PY, "-m", "yubi_bond", "run"]],
    "test": [[PY, "-m", "pytest"]],
    "lint": [[PY, "-m", "ruff", "check", "src", "tests"]],
    "bench": [[PY, "-m", "yubi_bond", "bench"]],
    "parity": [[PY, "-m", "yubi_bond", "parity", "-n", os.environ.get("PARITY_N", "100000")]],
    "sample": [[PY, "-m", "yubi_bond", "sample", "-n", "200"]],
    "api": [[PY, "-m", "yubi_bond", "api"]],
}
TASKS["ci"] = TASKS["lint"] + TASKS["test"] + TASKS["run"]

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "help"
    if name not in TASKS:
        sys.exit(f"usage: python tasks.py [{'|'.join(TASKS)}]")
    for cmd in TASKS[name]:
        print("+", " ".join(cmd), flush=True)
        if subprocess.call(cmd, env=ENV) != 0:
            sys.exit(1)
