"""Read-only DoFBot command recognition. No camera, MuJoCo or motor dependency.
V28 single/dialogue + V34 complex planning; new facade, original core gates.
"""
import re
from . import dialogue, source_validation, parser
from .llm_client import OllamaClient, TransportError


class CommandRecognizer:
    def __init__(self, endpoint='http://127.0.0.1:11435',
                 model='qwen3-vl:8b-instruct', timeout=90, *, client=None):
        self.client = client if client is not None else OllamaClient(endpoint, model, [], timeout)

    def check_model(self):
        """Check the configured Ollama model's digest before a live run."""
        return self.client.digest()

    @staticmethod
    def route(command):
        """New conservative router. Explicit single/complex mode also supported."""
        chunks = [x for x in source_validation.SPLIT.split(command) if x.strip(' .,;!?')]
        if (re.search(dialogue.COMPLEX, command) or re.search(r'양품|물감|남은\s*(?:것|물체|물건)|그\s*밖의', command)
                or source_validation.COND.search(command) or source_validation.EXCLUDE.search(command)
                or source_validation.counts(command) or len(chunks) > 1
                or len(source_validation.kinds(command)) > 1 or len(source_validation.dirs(command)) > 1):
            return 'complex'
        return 'single'

    @staticmethod
    def _finish(result, mode, trace):
        result = dict(result)
        # The single gate originally uses preview_actions; expose a common read-only list.
        result['actions'] = list(result.get('actions', result.get('preview_actions', [])))
        result.update(mode=mode, trace=trace, motion_authorized=False,
                      hardware_motion_authorized=False, dispatch_count=0)
        return result

    def analyze(self, command, observed, *, mode='auto'):
        """Return validated preview actions; never dispatch any robot movement."""
        trace = {}
        if not isinstance(command, str) or not command.strip() or mode not in ('auto', 'single', 'complex'):
            return self._finish(source_validation.blocked('invalid command or mode'), 'invalid', trace)
        route = self.route(command) if mode == 'auto' else mode
        try:
            if route == 'single':
                raw = dialogue.generate(self.client, command)
                trace['raw_intent'] = raw
                result = dialogue.assess(command, raw, observed)
            else:
                trace['parse_attempts'] = []
                plan = parser.parse(self.client, command, trace['parse_attempts'], False)
                trace['plan'] = plan
                result = parser.select(plan, observed)
        except (TransportError, ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
            result = source_validation.blocked(f'{type(exc).__name__}: {exc}')
        return self._finish(result, route, trace)

    def reply(self, original, previous, answer, fresh_observed):
        """Fill missing slots for a single-object CLARIFY result using fresh observations."""
        trace = {}
        try:
            if (previous.get('mode') != 'single' or previous.get('status') != 'CLARIFY'
                    or previous.get('reason') != 'MISSING_INFORMATION'):
                return self._finish(source_validation.blocked('no pending single-command slot'), 'reply', trace)
            first = previous['trace']['raw_intent']
            second = dialogue.generate(self.client, answer)
            trace.update(raw_intent=first, reply_intent=second)
            result = dialogue.merge_reply(original, first, answer, second, fresh_observed)
        except (TransportError, ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
            result = source_validation.blocked(f'{type(exc).__name__}: {exc}')
        return self._finish(result, 'reply', trace)
