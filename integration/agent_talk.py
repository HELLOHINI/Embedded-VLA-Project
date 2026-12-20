# -*- coding: utf-8 -*-
"""채팅에 보여 줄 한 문장 (2026-12-07 사용자 지시): 무엇을 어디로 옮겼는지, 안 됐으면 왜 안 됐는지.
표시만 만든다. 판정·기록 (agent_logs, 실행 로그) 의 원래 사유는 그대로 남는다. 모르는 사유는 지어내지 않고 원래 문구를 붙인다."""
import re

from l345 import engine as LE
from l345 import rules as LR

KIND_KO = {"wood_cube": "나무큐브", "pingpong": "탁구공", "eraser": "지우개", "battery": "건전지", "paper_cup": "종이컵", "vita500": "비타500"}
CAUSE_ADJ = {"cap_missing": "뚜껑 없는 ", "label_missing_or_damaged": "라벨 없는 "}


def josa(word, pair):
    """받침에 맞는 조사. 숫자는 읽는 소리 (500 = 오백)."""
    ch = word[-1:]
    if ch.isdigit():
        last = word.endswith("00") or ch in "013678"
    else:
        last = "가" <= ch <= "힣" and (ord(ch) - 0xAC00) % 28 > 0
    return word + (pair[0] if last else pair[1])


def plain(name):
    """'불량 비타500(뚜껑 없음)(vita500-2)' -> '뚜껑 없는 비타500', '불량 나무큐브(얼룩)(wood_cube-2)' -> '불량 나무큐브'."""
    base = name.split("(")[0].strip()
    for k, adj in (("뚜껑 없음", "뚜껑 없는 "), ("라벨 없음", "라벨 없는 ")):
        if k in name:
            return base.replace("불량 ", adj)
    return base


def listing(names):
    """같은 이름은 개수로 묶음."""
    out = []
    for n in names:
        if n not in out:
            out.append(n)
    return ", ".join(n if names.count(n) == 1 else "{} {}개".format(n, names.count(n)) for n in out)


# 실행이 안 된 사유 (작업 단계·문구) -> '…해서' 절. 위에서부터 먼저 맞는 것
FAIL = (
    (r"제한시간", "제한시간을 넘어"),
    (r"정지 버튼", "정지 버튼을 눌러"),
    (r"토크 해제", "토크를 해제해서"),
    (r"같은 종류의 새 물체", "같은 종류가 여러 개 새로 놓여 어느 것인지 알 수 없어"),
    (r"재시도 \d+회 후에도", "여러 번 시도했지만 잡지 못해"),
    (r"물체가 같은 자리", "집게로 잡지 못해"),
    (r"^불량품 판별: .*애매", "불량품 종류를 확실히 구분하지 못해"),
    (r"^불량품 판별", "불량품 종류를 판별하지 못해"),
    (r"^LOOK 확인|LOOK 자세가 아님", "로봇이 LOOK 자세가 아니어서"),
    (r"미검출|보이지 않음|다시 찾지 못함", "작업대에서 보이지 않아"),
    (r"^구역 판정", "구역 경계에 걸쳐 있어"),
    (r"화면 밖|화면 아래 끝", "카메라 화면 끝에 걸려 있어"),
    (r"^(기준점|위치 계산)", "위치를 계산하지 못해"),
    (r"^집기 계획", "로봇이 잡을 수 없는 위치에 있어"),
    (r"^놓기 (재)?계획", "박스까지 옮길 경로를 찾지 못해"),
    (r"전송 실패|읽기 실패", "로봇과 통신이 안 되어"),
    (r"카메라 화면을 받지 못함|검출 (실패|응답 없음)", "카메라 화면을 받지 못해"),
)


def because(why):
    why = str(why or "")
    for pat, txt in FAIL:
        if re.search(pat, why):
            return txt
    return "문제가 생겨 ({})".format(why.split(" — ")[0][:60]) if why else "문제가 생겨"


def result_sentence(results, skipped, box_ko, ended=None):
    """실행 결과 한 문장. results: _do_one 결과 목록, skipped: 시작하지 못한 대상 이름, box_ko: 박스 표시 이름."""
    moved = []                                              # [(박스, [이름])] 말한 순서
    for r in results:
        if r.get("status") == "완료":
            if moved and moved[-1][0] == r["box"]:
                moved[-1][1].append(plain(r["name"]))
            else:
                moved.append((r["box"], [plain(r["name"])]))
    parts = []
    if moved:
        parts.append(", ".join("{} {}로".format(josa(listing(n), ("을", "를")), box_ko[b]) for b, n in moved) + " 옮겼")
    unsure = [plain(r["name"]) for r in results if r.get("look_uncertain")]
    if unsure:
        parts.append("{} 옮기는 동작은 끝났지만 카메라 자세가 어긋나 결과를 확인하지 못했".format(josa(listing(unsure), ("을", "를"))))
    fails = []                                              # [(사유, [이름])]
    for r in results:
        if r.get("status") != "완료" and not r.get("look_uncertain"):
            b = because(r.get("why"))
            hit = next((f for f in fails if f[0] == b), None)
            if hit:
                hit[1].append(plain(r["name"]))
            else:
                fails.append((b, [plain(r["name"])]))
    for b, n in fails:
        parts.append("{} {} 옮기지 못했".format(josa(listing(n), ("은", "는")), b))
    if skipped:
        pre = "" if results else because(ended) + " "
        parts.append("{}{} 시작하지 않았".format(pre, josa(listing([plain(n) for n in skipped]), ("은", "는"))))
    pre = "(복구) " if any(r.get("recovered") for r in results) else ""      # 처음 화면과 달라진 물체를 찾아 옮긴 명령
    return pre + "고, ".join(parts) + "습니다." if parts else "아무것도 옮기지 않았습니다."


def _selector_name(s):
    if s["kind"] == "ANY":
        return {"DEFECT": "불량품", "NORMAL": "정상품"}.get(s["quality"], "물체")
    ko = KIND_KO.get(s["kind"], s["kind"])
    return CAUSE_ADJ.get(s["cause"], {"DEFECT": "불량 ", "NORMAL": "정상 "}.get(s["quality"], "")) + ko


def _missing(plan, rows):
    """계획에서 지금 보이지 않는 첫 대상 이름."""
    if not plan:
        return None
    try:
        br = "then_steps" if plan["guard"] is None or LE.matching(plan["guard"], rows) else "else_steps"
        for m in plan[br]:
            for t in m["targets"]:
                if not LE.matching(t, rows):
                    return _selector_name(t)
    except Exception:   # noqa: BLE001
        pass
    return None


ASK = {"같은 종류의 물체가 여러 개입니다. 어느 물체인지 알려 주세요.": "같은 종류가 여러 개 있는데 어느 것을 옮길까요?",
       "두 조건의 물체가 서로 다릅니다. 한 명령에서는 같은 물체의 있음/없음만 조건으로 쓸 수 있습니다.": "한 명령에서는 같은 물체의 있음과 없음만 조건으로 쓸 수 있습니다.",
       "중복 이동 또는 상충 목적지": "같은 물체를 두 번 옮기게 되니 대상을 나눠서 다시 말해 주세요.",
       "복합 명령은 전체를 다시 입력해 주세요.": "명령 전체를 처음부터 다시 말해 주세요.",
       "요청 수량이 부족합니다.": "말한 개수만큼 작업대에 없습니다.",
       "명시된 전체 수량과 관측 수량이 다릅니다.": "말한 개수와 작업대에 보이는 개수가 다릅니다."}


def plan_sentence(text, r, rows):
    """되묻기·거부는 앞에 머리말 (2026-12-07 사용자 지시)."""
    return {"CLARIFY": "(되묻기) ", "REFUSE": "(거부) ", "BLOCKED": "(거부) "}.get(r["status"], "") + _plan_sentence(text, r, rows)


def _plan_sentence(text, r, rows):
    """실행하지 않은 명령 (되묻기·거부·대상 없음) 한 문장."""
    why = str(r.get("reason") or "")
    plan = (r.get("trace") or {}).get("plan")
    if r["status"] == "CLARIFY":
        if why.startswith("종류를 판별하지 못한 불량품"):
            return "불량품 종류를 확실히 구분하지 못했으니 위치를 바꾼 뒤 다시 말해 주세요."
        return ASK.get(why, why or "무엇을 어느 박스로 옮길까요?")
    if r["status"] in ("REFUSE", "BLOCKED"):
        if why.startswith("요청한 대상이 현재 관측에 없습니다"):
            return "{} 작업대에 보이지 않아 옮길 수 없습니다.".format(josa(_missing(plan, rows) or "말한 물체", ("이", "가")))
        if why.startswith("지원하지 않는 표현"):
            return "‘{}’ 부분을 이해하지 못해 실행하지 않았습니다.".format(why.split(": ", 1)[-1].strip().split(" ")[0])
        if why.startswith("맞지 않는 생김새"):
            return "{} 없어 실행하지 않았습니다.".format(josa(why.split(": ", 1)[1], ("은", "는")))
        if why.startswith("지원하지 않는 동작"):
            if re.search(LR.BAD_ACTION, text):
                return "집어서 박스에 넣는 동작만 할 수 있어 실행하지 않았습니다."
            if re.search(LR.BAD_BOX, text):
                return "왼쪽 박스와 오른쪽 박스에만 넣을 수 있어 실행하지 않았습니다."
            return "하지 말라는 명령으로 이해해 움직이지 않았습니다."
        if "검증 실패" in why or "원문 의미 불일치" in why:
            return "명령을 정확히 이해했는지 확인되지 않아 실행하지 않았습니다."
        if "관측 실패" in why:
            return observe_sentence(why)
        if "시간 초과" in why:
            return "명령을 해석하는 데 시간이 너무 오래 걸려 실행하지 않았습니다."
        return "{} 때문에 실행하지 않았습니다.".format("‘" + why.rstrip(".") + "’")
    if why.startswith("조건: "):
        return why[4:]
    g = plan and plan.get("guard")                          # 대상 없음
    if g and not plan[r.get("branch") or "then_steps"]:
        there = r.get("branch") == "then_steps"
        return "{} {} 아무것도 옮기지 않았습니다.".format(josa(_selector_name(g), ("이", "가")), "있어서" if there else "없어서")
    return "옮길 {} 작업대에 없습니다.".format(josa(_missing(plan, rows) or "물체", ("이", "가")))


def observe_sentence(why):
    if "LOOK" in str(why):
        return "로봇이 LOOK 자세가 아니니 LOOK 복귀를 누른 뒤 다시 말해 주세요."
    return "{} 실행하지 않았습니다.".format(because(why))
