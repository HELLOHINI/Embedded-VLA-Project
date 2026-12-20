# -*- coding: utf-8 -*-
"""규칙이 모르는 말만 Ollama 에게 묻기 (language/l345/words.py) — 실제 모델 dry-run. 로봇·카메라·GUI 없음.

  DOFBOT_OLLAMA_URL=http://127.0.0.1:11435 python3 tests/l345_words_dryrun.py ["문장" ...]
  python3 tests/l345_words_dryrun.py --mock        가짜 모델 (서버 없이 처리 순서만: 아래 FAKE 사전대로 답하고 나머지는 모름)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import l345_dryrun as D   # noqa: E402

E = D.E
L, R = "left", "right"
W1, W2, V1, V2, V3, P1, P2, C1, C2, B1, E1 = ("wood_cube-1", "wood_cube-2", "vita500-1", "vita500-2", "vita500-3", "pingpong-1", "pingpong-2",
                                              "paper_cup-1", "paper_cup-2", "battery-1", "eraser-1")
NO = "NO"          # 움직이지 않아야 함 (거부 또는 되묻기)
# (문장, 기대 대상 또는 NO, 모델 사용 기대: True / False / None = 상관없음)
CASES = [
    # 아는 물체를 꾸미는 모르는 말 -> Ollama 가 뜻을 풀어 실행
    ("깨끗한 큐브 오른쪽에 넣어줘", [(W1, R)], True), ("깨끗한큐브를 오른쪽에 넣어줘", [(W1, R)], True), ("더러운 나무큐브를 왼쪽에 넣어줘", [(W2, L)], True),
    ("구겨진 종이컵을 오른쪽으로 옮겨줘", [(C2, R)], True), ("상태가 좋은 탁구공을 왼쪽에 넣어줘", [(P1, L)], True), ("하자 있는 비타500을 왼쪽에 넣어줘", [(V2, L), (V3, L)], True),
    ("망가진 탁구공을 왼쪽에 넣어줘", [(P2, L)], True), ("이상한 탁구공을 왼쪽에 넣어줘", [(P2, L)], True), ("깔끔한 종이컵을 왼쪽에 넣어줘", [(C1, L)], True), ("깨끗한 거 전부 왼쪽에 넣어줘", None, True),
    ("깨끗한 큐브는 왼쪽에 넣고 더러운 큐브는 오른쪽에 넣어", [(W1, L), (W2, R)], True),
    # 꾸미는 말이지만 상태가 아님 -> Ollama 가 '모름' -> 거부
    ("커다란 큐브를 왼쪽에 넣어줘", NO, True), ("가까운 큐브를 왼쪽에 넣어줘", NO, True), ("플라스틱 큐브를 왼쪽에 넣어줘", NO, True), ("초록색 큐브를 왼쪽에 넣어줘", NO, False),
    
    # 생김새 (2026-12-08): 색·모양은 규칙으로 바로, 나머지는 Ollama 가 실제 생김새와 비교
    ("오렌지색 공을 오른쪽에 넣어", [(P1, R), (P2, R)], False), ("오랜지색 공을 오른쪽에 넣어", [(P1, R), (P2, R)], False), ("분홍색 큐브를 왼쪽에 넣어", [(W2, L)], False),
    ("둥근 공을 왼쪽에 넣어", [(P1, L)], False), ("동그란 오렌지색 탁구공을 왼쪽에 넣어", [(P1, L)], False), ("둥근 종이컵을 오른쪽에 넣어", [(C1, R)], False),
    ("둥글지 않은 공을 왼쪽에 넣어", [(P2, L)], False), ("안 둥근 공을 오른쪽에 넣어", [(P2, R)], False), ("납작한 공을 왼쪽에 넣어", [(P2, L)], True), ("움푹 들어간 공을 왼쪽에 넣어", [(P2, L)], True),
    ("둥근 공은 왼쪽에 넣고 찌그러진 공은 오른쪽에 넣어", [(P1, L), (P2, R)], False), ("둥근 큐브를 왼쪽에 넣어", NO, False),
    ("하얀 공을 왼쪽에 넣어", NO, False), ("오렌지색 드라이버를 왼쪽에 넣어", NO, False), ("귀여운 스마트폰을 왼쪽에 넣어", NO, False),
    ("감귤색 공을 오른쪽에 넣어", [(P1, R), (P2, R)], True), ("가벼운 공을 왼쪽에 넣어", [(P1, L), (P2, L)], False), ("나무로 만든 큐브를 왼쪽에 넣어", [(W1, L), (W2, L)], True),
    ("글씨 지우는 지우개를 왼쪽에 넣어", [(E1, L)], True), ("달콤한 비타500을 왼쪽에 넣어", None, True), ("작은 종이컵을 오른쪽에 넣어", [(C1, R), (C2, R)], True),
    ("에너자이저 건전지를 왼쪽에 넣어", [(B1, L)], True), ("유리로 된 컵을 왼쪽에 넣어", NO, None), ("무거운 공을 왼쪽에 넣어", NO, False), ("세모난 큐브를 왼쪽에 넣어", NO, False), ("금속 큐브를 왼쪽에 넣어", NO, True),
    ("깨끗한 오렌지색 공을 왼쪽에 넣어", [(P1, L)], True), ("친구의 큐브를 왼쪽에 넣어줘", NO, None),
    # 물체·동작·장소 자리의 모르는 말 -> Ollama 없이 바로 거부
    ("드라이버를 치워줘", NO, False), ("드라이버를 왼쪽으로 옮겨줘", NO, False), ("드라이버 왼쪽으로 옮겨줘", NO, False), ("드라이버랑 큐브를 왼쪽에 넣어줘", NO, False),
    ("큐브랑 드라이버를 왼쪽에 넣어줘", NO, False), ("깨끗한 드라이버를 왼쪽에 넣어줘", NO, False), ("공책을 왼쪽에 넣어줘", NO, False), ("컵라면을 오른쪽에 넣어줘", NO, False),
    ("골프공을 왼쪽에 넣어줘", NO, False), ("유리컵을 왼쪽에 넣어줘", NO, False), ("큐브를 흔들어줘", NO, False), ("큐브를 왼쪽에 쌓아줘", NO, False), ("큐브를 뒤쪽에 넣어줘", NO, False),
    ("오늘 날씨 어때", NO, False), ("비타500을 던져서 오른쪽에 넣어줘", NO, False), ("건전지를 건드리지 마", NO, False), ("건전지는 냅두고 큐브를 왼쪽에 넣어", [(W1, L), (W2, L)], False),
    ("깨끗하지 않은 큐브를 왼쪽에 넣어줘", NO, False), ("지우개를 가운데 상자에 넣어", NO, False), ("나무큐브 옮겨줘", NO, False), ("이거 왼쪽에 넣어줘", NO, False),
    ("큐브 아니면 탁구공을 왼쪽에 넣어", NO, False),
    # 규칙으로 되는 명령 -> Ollama 없이 바로 실행
    ("나무큐브를 왼쪽에 넣어줘", [(W1, L), (W2, L)], False), ("비타오백 불량품을 오른쪽으로 옮겨줘", [(V2, R), (V3, R)], False), ("건전지를 왼편으로 옮겨줘", [(B1, L)], False),
    ("건전지를 오른쪽에 집어넣어줘", [(B1, R)], False), ("건전지를 왼쪽으로 옮겨주고 지우개를 오른쪽으로 옮겨줘", [(B1, L), (E1, R)], False),
    ("건전지가 있으면 왼쪽에 넣고 아니면 지우개를 오른쪽에 넣어", [(B1, L)], False), ("건전지가 없으면 지우개를 왼쪽에 넣고 아니면 건전지를 오른쪽에 넣어", [(B1, R)], False),
    ("탁구공 불량품을 오른쪽에 먼저 옮기고 정상 큐브를 왼쪽으로 옮겨줘", [(P2, R), (W1, L)], False),
    ("건전지가 있으면 지우개를 오른쪽으로 옮기고 건전지가 없으면 불량품을 왼쪽으로 옮겨줘", [(E1, R)], False),
    ("비타500 빼고 전부 오른쪽에 넣어", None, False), ("불량품은 왼쪽에 넣고 나머지는 오른쪽에 넣어", None, False),
]


FAKE = {"깨끗한": "정상", "깔끔한": "정상", "상태가 좋은": "정상", "더러운": "얼룩진", "구겨진": "찌그러진", "하자 있는": "불량", "망가진": "불량", "이상한": "불량", "납작한": "찌그러진", "움푹": "찌그러진", "감귤색": "맞는설명", "가벼운": "맞는설명", "글씨": "맞는설명", "달콤한": "맞는설명", "작은": "맞는설명", "에너자이저": "맞는설명",
        "커다란": "다른설명", "플라스틱": "다른설명", "무거운": "다른설명", "세모난": "다른설명", "금속": "다른설명", "나무로": "맞는설명", "유리로": "다른설명"}


class FakeModel(object):
    def generate(self, tag, messages, schema, budget, timeout):
        if tag == "steps":
            return {"command": "no", "steps": []}
        w = messages[-1]["content"].split("표현: '")[1][:-1]
        m = next((m for k, m in FAKE.items() if w.startswith(k)), "모름")
        return {"meaning": m if m in schema["properties"]["meaning"]["enum"] else "모름"}


def main(argv):
    mock = "--mock" in argv
    argv = [a for a in argv if a != "--mock"]
    url = os.environ.get("DOFBOT_OLLAMA_URL", "").strip()
    if not url and not mock:
        print("DOFBOT_OLLAMA_URL 미설정")
        return 2
    rec = E.CommandRecognizer(client=FakeModel() if mock else E.Ollama(url, os.environ.get("DOFBOT_OLLAMA_MODEL", "qwen3:4b-instruct")), deadline=60, max_calls=3)
    bad, secs = 0, []
    for text, want, model in ([(t, None, None) for t in argv] or CASES):
        r = rec.analyze(text, D.D)
        acts = [(a["object_id"], a["destination_box"]) for a in r["actions"]]
        okk = (want is None or (acts == [] if want == NO else acts == want)) and (model is None or bool(r["llm_calls"]) == model)
        bad += not okk
        if r["llm_calls"]:
            secs.append(r["seconds"])
        t = r["trace"]
        print("{} {} | Ollama {}회 {:.1f}s {} | {} {}{}".format("OK" if okk else "XX", text, r["llm_calls"], r["seconds"], t.get("words") or "", r["status"], acts,
                                                               " " + t["model_error"] if t.get("model_error") else ""))
    print("문장 {}개, 어긋남 {}개, Ollama 사용 문장 {}개 (평균 {:.1f} s, 최대 {:.1f} s)".format(
        len(argv) or len(CASES), bad, len(secs), sum(secs) / max(1, len(secs)), max(secs or [0])))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
