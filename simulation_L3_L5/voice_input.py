"""Record and transcribe a spoken command without blocking the MuJoCo window."""
from math import gcd
from queue import Queue
from threading import Event, Thread

import numpy as np
from scipy.signal import resample_poly


TARGET_RATE = 16000
CHUNK_SECONDS = .1
SILENCE_SECONDS = 1.5
WAIT_SECONDS = 6
MAX_SECONDS = 25
SPEECH_LEVEL = .008


class VoiceInput:
    def __init__(self):
        self.events = Queue()
        self._stop = Event()
        self._closed = Event()
        self._thread = None
        self._model = None

    def start(self):
        if self._closed.is_set() or (self._thread and self._thread.is_alive()):
            return False
        self._stop.clear()
        self._thread = Thread(target=self._run, name="voice-command", daemon=True)
        self._thread.start()
        return True

    def stop(self):
        self._stop.set()

    def close(self):
        self._closed.set()
        self.stop()

    def _capture(self, audio):
        rate = int(round(audio.query_devices(kind="input")["default_samplerate"]))
        chunk_size = round(rate * CHUNK_SECONDS)
        frames = []
        first_speech = last_speech = None
        with audio.InputStream(samplerate=rate, channels=1, dtype="float32") as stream:
            for chunk in range(round(MAX_SECONDS / CHUNK_SECONDS)):
                if self._stop.is_set():
                    break
                samples, _ = stream.read(chunk_size)
                samples = samples[:, 0]
                frames.append(samples.copy())
                if np.sqrt(np.mean(samples ** 2)) >= SPEECH_LEVEL:
                    first_speech = chunk if first_speech is None else first_speech
                    last_speech = chunk
                if last_speech is None:
                    if (chunk + 1) * CHUNK_SECONDS >= WAIT_SECONDS:
                        break
                elif (chunk - last_speech) * CHUNK_SECONDS >= SILENCE_SECONDS:
                    break

        if not frames or first_speech is None:
            return None
        # Keep a short lead-in so a quiet opening syllable is not lost.
        samples = np.concatenate(frames[max(0, first_speech - 4):])
        divisor = gcd(rate, TARGET_RATE)
        if rate != TARGET_RATE:
            samples = resample_poly(samples, TARGET_RATE // divisor, rate // divisor)
        return np.ascontiguousarray(samples, dtype=np.float32)

    def _run(self):
        try:
            import sounddevice
            from faster_whisper import WhisperModel
        except (ImportError, OSError):
            self.events.put(("error", "음성 입력 패키지가 필요합니다. sounddevice와 faster-whisper를 설치하세요."))
            return

        try:
            samples = self._capture(sounddevice)
        except (sounddevice.PortAudioError, OSError, ValueError) as error:
            self.events.put(("error", f"마이크를 열 수 없어요. 기본 입력 장치와 권한을 확인하세요: {error}"))
            return
        if self._closed.is_set():
            return
        if samples is None:
            self.events.put(("error", "음성이 감지되지 않았어요. 마이크를 눌러 다시 말해 주세요."))
            return

        self.events.put(("processing", "한국어 음성을 변환 중입니다. 첫 사용은 모델을 다운로드할 수 있어요."))
        try:
            if self._model is None:
                self._model = WhisperModel("small", device="cpu", compute_type="int8")
            segments, _ = self._model.transcribe(samples, language="ko", vad_filter=True,
                                                condition_on_previous_text=False)
            text = " ".join(" ".join(segment.text for segment in segments).split())
        except Exception as error:
            self.events.put(("error", f"음성 변환 실패: {error}"))
            return
        if not self._closed.is_set():
            event = ("text", text) if text else ("error", "변환된 문장이 없어요. 다시 말해 주세요.")
            self.events.put(event)
