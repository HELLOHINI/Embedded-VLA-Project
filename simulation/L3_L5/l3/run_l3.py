"""Open the validated L3 scenarios using this Python environment."""
import os
from pathlib import Path
import subprocess
import sys


def main():
    backend = Path(__file__).resolve().parent / "_backend"
    env = os.environ.copy()
    env.setdefault("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    command = [
        sys.executable, "-X", "utf8", "-u", str(backend / "l3_demo_viewer_v1.py"),
        *sys.argv[1:],
    ]
    try:
        return subprocess.run(command, cwd=backend, env=env, check=False).returncode
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
