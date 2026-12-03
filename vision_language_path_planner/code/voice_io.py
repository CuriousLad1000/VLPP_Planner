import collections
import functools
import re
import time

import numpy as np
import openwakeword
import sounddevice as sd
import torch
from faster_whisper import WhisperModel
from kokoro import KPipeline
from openwakeword.model import Model as WakeModel
from silero_vad import VADIterator, load_silero_vad

# ----------------------------------------------------------------------------- config
TRIGGER_MODE = "wake"         # "wake": say the wake word, then speak.  "enter": press Enter, then speak.
                              # "always": accept any speech (most error-prone)
WAKE_WORD = "hey_jarvis"      # built-in: alexa, hey_mycroft, hey_jarvis, timer, weather  -- or a path to your own .onnx
WAKE_THRESHOLD = 0.5          # 0..1, raise it if you get false triggers
VAD_THRESHOLD = 0.6           # higher = stricter, ignores more noise
END_SILENCE_MS = 2000          # this much silence ends the utterance
MIN_SPEECH_S = 0.4            # shorter sounds (clicks, coughs) are ignored
MAX_UTTERANCE_S = 20
WAIT_FOR_SPEECH_S = 8         # after a trigger, give up if nobody speaks within this time
PAUSE_S = 0.2                 # silence between sentences

STT_MODEL = "large-v3-turbo"
STT_DEVICE, STT_COMPUTE = "cuda", "float16"      # on CPU use "cpu", "int8"
STT_LANGUAGE = "en"
STT_HINT = ("Robot commands: capture frame, inspect the object, segment, plan, execute, "
            "go home, move to left pose, right pose, above table, red piston, raster pattern.")
NOISE_PHRASES = {"", "you", "thank you", "thanks", "thanks for watching", "bye", "okay", "uh", "um", "hmm"}

TTS_VOICE = "am_fenrir"  #"am_michael" #"bf_emma"        # first letter = language ("a" American, "b" British)
TTS_RATE = 24000
MIC_RATE, BLOCK = 16000, 512  # Silero VAD needs exactly 512 samples per block at 16 kHz


# ----------------------------------------------------------------------------- models (loaded once, on first use)
@functools.cache
def _vad_model():
    return load_silero_vad()

@functools.cache
def _stt():
    return WhisperModel(STT_MODEL, device=STT_DEVICE, compute_type=STT_COMPUTE)

@functools.cache
def _tts():
    return KPipeline(lang_code=TTS_VOICE[0], device=STT_DEVICE, repo_id="hexgrad/Kokoro-82M")

@functools.cache
def _wake_model():
    path = WAKE_WORD if WAKE_WORD.endswith(".onnx") else openwakeword.models[WAKE_WORD]["model_path"]
    return WakeModel(wakeword_model_paths=[path])

def init_voice():
    _vad_model(), _stt(), _tts()
    if TRIGGER_MODE == "wake":
        _wake_model()

# ----------------------------------------------------------------------------- listening
def _record(wait_s):
    vad = VADIterator(_vad_model(), threshold=VAD_THRESHOLD, sampling_rate=MIC_RATE,
                      min_silence_duration_ms=END_SILENCE_MS)
    pre_roll = collections.deque(maxlen=10)      # ~0.3 s before speech starts, so the first word is not cut
    chunks, t0 = [], time.time()

    with sd.InputStream(samplerate=MIC_RATE, channels=1, dtype="float32", blocksize=BLOCK) as mic:
        while True:
            block = mic.read(BLOCK)[0][:, 0]
            event = vad(torch.from_numpy(block)) or {}      # {} / {"start": ..} / {"end": ..}
            if not chunks:                                  # still waiting for speech
                pre_roll.append(block)
                if "start" in event:
                    chunks = list(pre_roll)
                elif wait_s and time.time() - t0 > wait_s:
                    return None
            else:
                chunks.append(block)
                if "end" in event or len(chunks) * BLOCK > MAX_UTTERANCE_S * MIC_RATE:
                    break

    audio = np.concatenate(chunks)
    return audio if len(audio) > MIN_SPEECH_S * MIC_RATE else None


def _transcribe(audio):
    segments, _ = _stt().transcribe(audio, language=STT_LANGUAGE, beam_size=1, temperature=0.0,
                                    condition_on_previous_text=False, initial_prompt=STT_HINT)
    text = " ".join(s.text.strip() for s in segments).strip()
    return None if text.lower().strip(" .!?,") in NOISE_PHRASES else text


def _wait_for_wake_word():
    wake = _wake_model()
    wake.reset()                                                # forget audio from before
    print(f"[voice] say '{WAKE_WORD.replace('_', ' ')}' ...")
    with sd.InputStream(samplerate=MIC_RATE, channels=1, dtype="int16", blocksize=1280) as mic:   # 80 ms frames
        while max(wake.predict(mic.read(1280)[0][:, 0]).values()) < WAKE_THRESHOLD:
            pass

def _beep():
    t = np.linspace(0, 0.12, int(0.12 * TTS_RATE), endpoint=False)
    sd.play((0.2 * np.sin(2 * np.pi * 880 * t)).astype(np.float32), TTS_RATE)
    sd.wait()
    time.sleep(0.15)                                            


def listen():
    if TRIGGER_MODE == "wake":
        _wait_for_wake_word()
    elif TRIGGER_MODE == "enter":
        input("\n[voice] press Enter, then speak ... ")
    if TRIGGER_MODE != "always":
        _beep()                                                 # short beep = "listening now"
    audio = _record(None if TRIGGER_MODE == "always" else WAIT_FOR_SPEECH_S)
    return _transcribe(audio) if audio is not None else None

# # ----------------------------------------------------------------------------- speaking  (Old way...)
# def speak(text):
#     text = re.sub(r"[*_#`>|~]|^\s*-\s+", " ", text or "", flags=re.M)      # remove markdown
#     text = re.sub(r"\s+", " ", text).strip()
#     if not text:
#         return
#     print(f"[voice] speaking: {text}")
#     for _, _, audio in _tts()(text, speed=1, split_pattern=r'\n+', voice=TTS_VOICE):
#         sd.play(torch.as_tensor(audio).cpu().numpy(), TTS_RATE)
#         sd.wait()
#     time.sleep(0.3)                                                 # to kill room echo


    
# # ----------------------------------------------------------------------------- speaking
def _to_speakable(text):
    """Turning markdown-style text into plain sentences, one per line so that it sounds more natural..."""
    text = (text or "").replace("%", " percent")
    text = re.sub(r"[*_#`>|~]", " ", text)                       # markdown symbols
    text = re.sub(r"(?m)^[ \t]*[-•][ \t]+", "", text)            # bullet markers
    text = re.sub(r"[ \t]*\(([^)]*)\)", r", \1,", text)          # "(aside)" -> ", aside,"
    text = re.sub(r":[ \t]+", ", ", text)                        # "Object: disc" -> "Object, disc"
    text = re.sub(r",\s*([.!?])", r"\1", text.replace("=", " equals "))   # no ",." leftovers
    lines = []
    for line in text.splitlines():
        line = re.sub(r"\s+", " ", line).strip(" ,:;")
        if line:
            lines.append(line if line[-1] in ".!?" else line + ".")   # every line is a sentence
    return "\n".join(lines)
 
 
def speak(text):
    text = _to_speakable(text)
    if not text:
        return
    print(f"[voice] speaking: {text}")
    pause = np.zeros(int(PAUSE_S * TTS_RATE), dtype=np.float32)
    parts = []
    # Kokoro synthesizes each sentence/line separately; we add the pauses ourselves, then play once.
    for _, _, audio in _tts()(text, voice=TTS_VOICE, split_pattern=r"(?<=[.!?])\s+|\n+"):
        parts += [torch.as_tensor(audio).cpu().numpy(), pause]
    sd.play(np.concatenate(parts), TTS_RATE)
    sd.wait()
    time.sleep(0.3)                                              # let the room echo die down
