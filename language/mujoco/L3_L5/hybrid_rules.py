"""Resolve the teammate's Korean movement grammar against a MuJoCo scene."""

import re
from difflib import SequenceMatcher

import scene_language
from command_final import semantics, vocabulary
from command_final.engine import resolve, simulator_rows
from command_recognition.dialogue import BAD_ACTION, BAD_BOX, NEG


BOXES = {"left": "blue", "right": "red"}
UNSUPPORTED = re.compile(rf"{BAD_ACTION}|{BAD_BOX}|{NEG}")
UNLISTED = re.compile(
    rf"(?<!\w)(?P<name>{semantics.UNLISTED_OBJECTS})"
    r"(?=(?:만을|만|도|을|를|은|는|이|가|까지|부터)?(?:[^\w]|$))"
)


def reject_unlisted_object(text):
    if match := UNLISTED.search(text):
        raise scene_language.Rejection(f"{match['name']}은(는) 지원 분류 대상에 없어요.")


def plan_for_scene(text, names, held):
    """Return a scene-language plan, or None when our interpreter should try."""
    if UNSUPPORTED.search(text):
        raise ValueError("지원하지 않는 동작 또는 목적지입니다.")
    # Held-object commands use the existing simulator dialogue and its hold state.
    if held is not None:
        return None
    try:
        source = semantics.compile_source(text)
    except semantics.SourceError:
        return None

    try:
        semantics.canonical(source)
        result = resolve(source, simulator_rows(names))
    except semantics.SourceError as error:
        if error.status == "CLARIFY":
            raise scene_language.Clarification(str(error)) from error
        raise ValueError(str(error)) from error
    if not result["actions"]:
        return scene_language.ScenePlan((), ("현재 장면에서 옮길 대상이 없어요.",))
    return {
        "action": "execute",
        "question": "",
        "steps": [
            dict(operation="sort", target=action["object_id"],
                 box=BOXES[action["destination_box"]], when="required")
            for action in result["actions"]
        ],
    }



def reply_target(text, names):
    """Accept a V2 alias in a name-only reply if it identifies one scene object."""
    target = scene_language.resolve_alias(text)
    if target is not None:
        return target
    try:
        targets = semantics.targets(semantics.tokenize(text))
    except semantics.SourceError:
        return None
    if len(targets) != 1:
        return None
    selector = targets[0]
    if selector["kind"] == "ANY" or selector["count"]:
        return None
    try:
        plan = semantics.plan(then=[semantics.move([selector], "left")])
        actions = resolve(plan, simulator_rows(names))["actions"]
    except semantics.SourceError:
        return None
    if len(actions) == 1:
        return actions[0]["object_id"]
    return None



def clarify_new_alias(text, names):
    """Ask about a near match in the scene without accepting it as an object ID."""
    text = text.strip().rstrip(".!?。").rstrip()
    if not text or re.search(r"[,，;]|" + scene_language._EXTRA_CLAUSE.pattern, text):
        return
    if scene_language._PRIORITY.search(text):
        return
    verb = scene_language._SORT_REPLY_END.search(text)
    if verb:
        text = text[:verb.start()].rstrip()
    destinations = list(re.finditer(scene_language._DESTINATION, text))
    if len(destinations) > 1 or (not destinations and not verb):
        return
    box = None
    phrase = text
    if destinations:
        destination = destinations[0]
        box = scene_language.BOX_WORDS[destination["box"]]
        phrase = (text[:destination.start()] + " " + text[destination.end():]).strip()
    word = re.sub(r"[은는을를]$", "", phrase)
    if not re.fullmatch(r"[가-힣]{3,12}", word) or scene_language.resolve_alias(word):
        return

    scores = {}
    for kind, aliases in vocabulary.ALIASES.items():
        # Only compare names of plausible sorts. Exact aliases already have their own path.
        spellings = [alias.replace(" ", "") for alias in aliases]
        if word in spellings:
            return
        for spelling in spellings:
            if not re.fullmatch(r"[가-힣]{3,12}", spelling) or abs(len(word) - len(spelling)) > 1:
                continue
            matcher = SequenceMatcher(None, word, spelling, autojunk=False)
            matched = sum(block.size for block in matcher.get_matching_blocks())
            if len(word) + len(spelling) - 2 * matched <= 2:
                scores[kind] = max(matcher.ratio(), scores.get(kind, 0))

    suggested = None
    if scores:
        best = max(scores.values())
        kinds = [kind for kind, score in scores.items() if score == best]
        if len(kinds) == 1:
            matches = [name for name in names if scene_language.object_kind(name) == kinds[0]]
            if len(matches) == 1:
                suggested = matches[0]
    # Expressions with an exact object stem and qualifiers can use the existing verifier.
    if suggested is None and any(alias in word for alias in scene_language._OBJECT_ALIASES):
        return
    scene_language._ask_sort(scene_language.PendingSort(None, box, suggested_target=suggested), names)
