"""Azure Speech-to-Text: single-utterance and continuous recognition."""
import logging
import threading
from queue import Queue

import azure.cognitiveservices.speech as speechsdk

from config import SPEECH_KEY, SPEECH_REGION, AZURE_SAMPLE_RATE, AZURE_BITS, AZURE_CHANNELS
from speech.audio import audio_level_db
from floor import extract_confidence

logger = logging.getLogger(__name__)


def transcribe_stream(audio_bytes: bytes) -> str:
    """Transcribe audio using Azure STT (recognize_once). For batch/test use."""
    if not audio_bytes or len(audio_bytes) < 100:
        return ""

    level_db = audio_level_db(audio_bytes)
    logger.info(f"[STT DEBUG] Audio: {len(audio_bytes)} bytes, level ~{level_db:.1f} dB")

    speech_config = speechsdk.SpeechConfig(
        subscription=SPEECH_KEY, region=SPEECH_REGION
    )
    speech_config.speech_recognition_language = "en-US"
    speech_config.set_property(
        speechsdk.PropertyId.SpeechServiceConnection_InitialSilenceTimeoutMs, "5000"
    )
    speech_config.set_property(
        speechsdk.PropertyId.SpeechServiceConnection_EndSilenceTimeoutMs, "2000"
    )

    stream_format = speechsdk.audio.AudioStreamFormat(
        samples_per_second=AZURE_SAMPLE_RATE,
        bits_per_sample=AZURE_BITS,
        channels=AZURE_CHANNELS,
    )
    push_stream = speechsdk.audio.PushAudioInputStream(stream_format)
    audio_config = speechsdk.audio.AudioConfig(stream=push_stream)

    recognizer = speechsdk.SpeechRecognizer(
        speech_config=speech_config, audio_config=audio_config
    )

    push_stream.write(audio_bytes)
    push_stream.close()

    result = recognizer.recognize_once_async().get()

    if result.reason == speechsdk.ResultReason.RecognizedSpeech:
        text = (result.text or "").strip()
        if text:
            return text
    elif result.reason == speechsdk.ResultReason.NoMatch:
        logger.info(f"[STT DEBUG] NoMatch: {result.no_match_details}")
    elif result.reason == speechsdk.ResultReason.Canceled:
        cancellation = result.cancellation_details
        logger.warning(f"[STT DEBUG] Canceled: {cancellation.reason} - {cancellation.error_details}")

    return ""


def run_continuous_recognition(push_stream, result_queue: Queue, stop_event: threading.Event) -> None:
    """Run Azure continuous STT. Puts (evt_type, text, confidence) into result_queue."""
    speech_config = speechsdk.SpeechConfig(
        subscription=SPEECH_KEY, region=SPEECH_REGION
    )
    speech_config.speech_recognition_language = "en-US"
    speech_config.set_property(
        speechsdk.PropertyId.SpeechServiceConnection_InitialSilenceTimeoutMs, "5000"
    )
    speech_config.set_property(
        speechsdk.PropertyId.SpeechServiceConnection_EndSilenceTimeoutMs, "2000"
    )
    audio_config = speechsdk.audio.AudioConfig(stream=push_stream)
    recognizer = speechsdk.SpeechRecognizer(speech_config=speech_config, audio_config=audio_config)

    def on_recognizing(evt):
        if evt.result.reason == speechsdk.ResultReason.RecognizingSpeech and evt.result.text:
            text = (evt.result.text or "").strip()
            conf = extract_confidence("recognizing", evt.result)
            result_queue.put(("recognizing", text, conf))

    def on_recognized(evt):
        if evt.result.reason == speechsdk.ResultReason.RecognizedSpeech and evt.result.text:
            text = (evt.result.text or "").strip()
            conf = extract_confidence("recognized", evt.result)
            result_queue.put(("recognized", text, conf))

    recognizer.recognizing.connect(on_recognizing)
    recognizer.recognized.connect(on_recognized)

    recognizer.start_continuous_recognition()
    stop_event.wait()
    recognizer.stop_continuous_recognition()
