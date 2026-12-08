"""Run the canonical simulation test without duplicating sources."""
from pathlib import Path
import subprocess
import sys

SCRIPT = Path(__file__).resolve().parents[3] / "simulation" / "L3_L5" / "compare_ollama_models.py"
if not SCRIPT.is_file():
    raise SystemExit(f"원본 시험 스크립트를 찾을 수 없음: {SCRIPT}")
raise SystemExit(subprocess.call([sys.executable, str(SCRIPT), *sys.argv[1:]], cwd=SCRIPT.parent))
