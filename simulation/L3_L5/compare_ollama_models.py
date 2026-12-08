"""Compare text-command planning with the simulator's production prompt and checks."""

from argparse import ArgumentParser
import json
from queue import Queue
from statistics import median
from time import perf_counter
from unittest.mock import patch
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

import dofbot_sim as sim
from scene_language import ScenePlan


CASES = (
    ("지우개를 오른쪽에 넣고 큐브는 왼쪽에 놓아줘",
     ("eraser", "wood_cube", "defect_pingpong"), (("eraser", "red"), ("wood_cube", "blue"))),
    ("지우개와 원목 큐브를 왼쪽에 모으고, 공은 우측에 놓아줘",
     ("eraser", "wood_cube", "defect_pingpong"), (("eraser", "blue"), ("wood_cube", "blue"), ("defect_pingpong", "red"))),
    ("먼저 AA 건전지를 우측에 놓고, 그다음 병은 좌측에 넣어",
     ("battery", "defect_vita500_label", "paper_cup"), (("battery", "red"), ("defect_vita500_label", "blue"))),
    ("탁구공 두 개를 오른쪽에 넣고, 건전지는 왼쪽에 놓아줘",
     ("pingpong", "defect_pingpong", "battery"), (("pingpong", "red"), ("defect_pingpong", "red"), ("battery", "blue"))),
    ("불량품은 좌측에 모으고 정상품은 우측에 정리해",
     ("wood_cube", "defect_pingpong", "eraser"), (("defect_pingpong", "blue"), ("wood_cube", "red"), ("eraser", "red"))),
    ("정상 비타500만 오른쪽에 넣고, 불량품은 왼쪽에 모아",
     ("vita500", "defect_vita500_label", "eraser"), (("vita500", "red"), ("defect_vita500_label", "blue"))),
    ("배터리 하나만 오른쪽에 넣고 나머지는 그대로 둬",
     ("battery", "paper_cup", "defect_pingpong"), (("battery", "red"),)),
    ("빨간 박스에 얼룩 묻은 큐브를 놓고, 왼쪽에 종이컵을 넣어줘",
     ("defect_wood_cube", "paper_cup", "pingpong"), (("defect_wood_cube", "red"), ("paper_cup", "blue"))),
)


def trial(case):
    text, scene, expected = case
    replies = Queue()
    request = sim.request_plan
    start = perf_counter()
    # Exercise model inference for each fixed benchmark case even if the
    # simulator can now resolve its wording locally.
    with (patch.object(sim, "request_plan", wraps=request) as call,
          patch.object(sim.source_command_validation, "explicit_scene_plan", return_value=None)):
        sim.translate(text, replies, (scene, None), use_team_rules=False)
        used_model = bool(call.call_count)
    command, message = replies.get_nowait()
    steps = command.steps if isinstance(command, ScenePlan) else ()
    return {
        "input": text,
        "scene": scene,
        "expected": expected,
        "actual": steps,
        "seconds": round(perf_counter() - start, 3),
        "used_model": used_model,
        "passed": used_model and steps == tuple(("sort", *item) for item in expected),
        "feedback": str(message),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs=2, default=("qwen3:4b-instruct", "qwen3-vl:8b-instruct"))
    args = parser.parse_args()
    tags_url = sim.OLLAMA_CHAT_URL.rsplit("/", 1)[0] + "/tags"
    try:
        with build_opener(ProxyHandler({})).open(tags_url, timeout=5) as response:
            installed = {model["name"] for model in json.load(response)["models"]}
    except (OSError, URLError) as error:
        parser.exit(2, f"Ollama 연결 실패: {error}\n")
    missing = [name for name in args.models if name not in installed]
    if missing:
        parser.exit(2, f"설치되지 않은 모델: {', '.join(missing)}\n")
    for name in args.models:
        with patch.object(sim, "MODEL", name):
            warmup = trial(CASES[0])
            results = [trial(case) for case in CASES]
        durations = [row["seconds"] for row in results if row["used_model"]]
        print(json.dumps({
            "model": name,
            "passed": sum(row["passed"] for row in results),
            "total": len(results),
            "median_seconds": round(median(durations), 3) if durations else None,
            "warmup_passed": warmup["passed"],
            "cases": results,
        }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
