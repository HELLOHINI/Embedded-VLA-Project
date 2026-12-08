"""Check the source meaning of a compound request before resolving scene objects."""
import re

import scene_language as language


# Split only movement boundaries, using the same clause-by-clause check as the
# teammate's planner. Targets and boxes come from the MuJoCo vocabulary.
_CLAUSE_BREAK = re.compile(
    r"[,，;]|(?:넣고|옮기고|놓고|모으고|버리고|치우고|정리하고|담고|보내고)"
    r"(?=\s|[,，;]|$)|(?:그리고|그\s*다음(?:에)?|이어서|마지막에)(?=\s)"
)
_CONDITION = re.compile(r"있으면|있다면|없으면|없다면")
_TARGET_BREAK = re.compile(r"\s*(?:이랑|하고|와|과|랑)(?=\s)\s*|\s+(?:및)\s+")
_DESTINATION = re.compile(language._DESTINATION)
_SORT_END = re.compile(rf"{language._SORT_END}$")
_LEAVE = re.compile(r"나머지(?:는|를)?\s*그대로(?:\s*(?:둬|두어|두세요|놔)(?:\s*(?:요|줘|주세요))?|요)?")
_WHOLE_MOVE = (
    r"(?:(?:\d+|한|두|세|네)\s*(?:개|종)\s*)?(?:전부|모두|다)\s*"
    rf"{language._DESTINATION}\s*(?:{language._SORT_END})?"
)
_WHOLE_ONLY = re.compile(_WHOLE_MOVE)
_WHOLE_PRIORITY_LAST = re.compile(
    rf"{_WHOLE_MOVE}\s*(?:넣고|옮기고|놓고|담고)?\s*[,，]?\s*(?:대신\s*)?(?P<target>.+?)(?:\s*부터)?\s*(?:먼저|우선)"
)
_WHOLE_PRIORITY_FIRST = re.compile(
    rf"(?:먼저|우선)\s*(?P<target>.+?)\s*(?:옮기고|넣고|놓고)\s*[,，]?\s*{_WHOLE_MOVE}"
)


def _clean(text):
    return text.strip(" \t\r\n.!?。")


def whole_field_request(text):
    """Identify the existing one-box whole-field request, including priority."""
    text = _clean(text)
    if _WHOLE_ONLY.fullmatch(text):
        return True
    for pattern in (_WHOLE_PRIORITY_LAST, _WHOLE_PRIORITY_FIRST):
        match = pattern.fullmatch(text)
        if match and language.resolve_alias(match["target"]) is not None:
            return True
    return False


def _target_and_count(phrase):
    phrase, count = language.split_sort_quantity(phrase)
    target = language.resolve_alias(phrase)
    if target is None:
        short = re.sub(r"[은는을를만]$", "", phrase)
        target = {
            "정상": "all_normal", "불량": "all_defects", "결함": "all_defects",
            "나머지": "all_objects", "그밖의것": "all_objects", "나머지물체": "all_objects",
            "전부": "all_objects", "모두": "all_objects", "다": "all_objects",
        }.get(re.sub(r"\s+", "", short))
    if target is None:
        raise language.Clarification("복합 명령에서 물체 이름을 확인하기 어려워요. 각 물체와 상자를 다시 말해 주세요.")
    return target, count


def _sort_clause(clause, implicit_target=None):
    clause = re.sub(r"^(?:먼저|우선)\s+", "", clause)
    clause = re.sub(r"\s*(?:먼저|우선)$", "", clause)
    if tail := _SORT_END.search(clause):
        clause = clause[:tail.start()].rstrip()
    destinations = list(_DESTINATION.finditer(clause))
    if len(destinations) != 1:
        raise language.Clarification("복합 명령에서 각 작업의 상자를 하나씩 지정해 주세요.")
    destination = destinations[0]
    box = language.BOX_WORDS[destination["box"]]
    phrase = (clause[:destination.start()] + " " + clause[destination.end():]).strip()
    phrase = re.sub(r"^(?:이|그)\s+(?=\S)(?!밖의)", "", phrase)
    targets = (
        [_target_and_count(item) for item in _TARGET_BREAK.split(phrase)]
        if phrase or implicit_target is None else [(implicit_target, None)]
    )
    return [(target, box, count) for target, count in targets]


def _clauses(text):
    return [part.strip() for part in _CLAUSE_BREAK.split(_clean(text)) if part.strip()]


def _expected_steps(text):
    conditions = list(_CONDITION.finditer(text))
    guard = None
    when = "required"
    unless = None
    if conditions:
        first = conditions[0]
        guard_phrase = text[:first.start()].strip()
        guard = language.resolve_alias(guard_phrase) or language.resolve_alias(re.sub(r"[이가]$", "", guard_phrase))
        if guard not in (*language.LABELS, *language.FAMILIES) or len(conditions) > 2:
            raise language.Clarification("있거나 없는지 확인할 물체를 하나만 지정해 주세요.")
        when = "required" if first[0].startswith("없") else "if_present"
        unless = guard if when == "required" else None
        text = text[first.end():]
        alternatives = list(_CONDITION.finditer(text))
        if alternatives:
            other = alternatives[0]
            previous = text[:other.start()].rstrip()
            if not previous.endswith((",", "，", ";")) or other[0].startswith("없") == first[0].startswith("없"):
                raise language.Clarification("있을 때와 없을 때의 명령을 쉼표로 나눠 주세요.")
            parts = [
                (previous, when, unless),
                (text[other.end():], "if_present" if unless else "required", None if unless else guard),
            ]
        else:
            parts = [(text, when, unless)]
    else:
        parts = [(text, when, unless)]

    expected = []
    for part, phase, absent_guard in parts:
        clauses = _clauses(part)
        if clauses and _LEAVE.fullmatch(clauses[-1]):
            clauses.pop()
        for index, clause in enumerate(clauses):
            if index and language._PRIORITY.search(clause):
                raise language.Clarification("먼저 옮길 물체를 문장의 첫 작업으로 말해 주세요.")
            for target, box, quantity in _sort_clause(clause, guard if phase == "if_present" else None):
                requires = guard if phase == "if_present" and target != guard else None
                when = "required" if requires else phase
                expected.append(("sort", target, box, when, quantity, absent_guard, requires))
    if not expected:
        raise language.Clarification("옮길 물체와 상자를 다시 지정해 주세요.")
    return expected


def explicit_scene_plan(text, available, held):
    """Resolve explicit priority, existence and remainder requests from the source."""
    if whole_field_request(text):
        return language.whole_field_plan(text, available, held)
    condition = _CONDITION.search(text)
    parts = _clauses(text)
    remainder = len(parts) > 1 and re.match(r"(?:그\s*밖의\s*것|나머지|남은\s*물체)", parts[-1])
    if not (condition or remainder):
        return None
    if not condition and len(parts) == 2 and _LEAVE.fullmatch(parts[1]) and not _DESTINATION.search(parts[0]):
        # The clause separator already identified the omitted sort verb
        # (e.g. "옮기고"). Reuse the single-sort dialogue for the missing box.
        move = parts[0]
        if not _SORT_END.search(move):
            move += " 옮겨줘"
        language.sort_dialogue(move, None, available)
    steps = []
    for operation, target, box, when, count, unless, requires in _expected_steps(text):
        step = dict(operation=operation, target=target, box=box, when=when)
        if count is not None:
            step["quantity"] = count
        if unless is not None:
            step["unless_present"] = unless
        if requires is not None:
            step["requires_present"] = requires
        steps.append(step)
    return dict(action="execute", steps=steps, question="")


def verify(text, plan, available, held, *, strict_single=False):
    """Reject omitted, added, reordered or contradicted compound moves."""
    steps = plan.get("steps") if isinstance(plan, dict) else None
    if not isinstance(steps, list) or plan.get("action") in ("clarify", "unsupported"):
        return
    if (strict_single and len(steps) == 1 and isinstance(steps[0], dict)
            and steps[0].get("operation") == "sort" and steps[0].get("target") != "held"
            and not (_CLAUSE_BREAK.search(text) or _CONDITION.search(text))):
        text = re.sub(r"(?<!\w)(?:멀쩡한|깨끗한)\s+", "정상 ", text)
        strict = True
    else:
        strict = False
    if not (strict or _CLAUSE_BREAK.search(text) or _CONDITION.search(text)
            or _TARGET_BREAK.search(text) or language._EXTRA_CLAUSE.search(text)
            or len(steps) > 1 or len(_DESTINATION.findall(text)) > 1
            or language._SORT_QUANTITY_MENTION.search(text)):
        return
    expected = _expected_steps(text)
    if plan.get("action") != "execute" or len(steps) != len(expected):
        raise ValueError("원문 검증 실패. 요청한 작업 수와 계획의 작업 수가 달라요.")
    fields = ("operation", "target", "box", "when", "quantity", "unless_present", "requires_present")
    labels = ("동작", "물체", "목적지", "조건", "수량", "조건", "조건")
    for index, (step, wanted) in enumerate(zip(steps, expected), 1):
        if not isinstance(step, dict):
            raise ValueError("원문 검증 실패. 작업 형식이 올바르지 않아요.")
        actual = tuple(step.get(field) for field in fields)
        if actual[1] != wanted[1] and wanted[1] in language.FAMILIES and wanted[3] == "required" and wanted[5] is None:
            # Ollama may name the only matching body instead of the family.
            if language._target_names(wanted[1], available, held) == (actual[1],):
                actual = (actual[0], wanted[1], *actual[2:])
        for got, need, label in zip(actual, wanted, labels):
            if got != need:
                raise ValueError(f"원문 검증 실패. {index}번째 작업의 {label}이(가) 요청과 달라요.")
