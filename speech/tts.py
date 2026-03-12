"""Azure Text-to-Speech."""
import html
import re
import azure.cognitiveservices.speech as speechsdk

from config import SPEECH_KEY, SPEECH_REGION, SPEECH_VOICE


def _wrap_with_prosody(text: str, is_question: bool) -> str:
    """Wrap text with prosody: higher pitch rise for questions (intonation)."""
    escaped = html.escape(text.strip())
    if is_question:
        # Questions: rising intonation at end — pitch up slightly
        return f'<prosody rate="-3%" contour="(0%,+0Hz) (50%,+6Hz) (100%,+14Hz)">{escaped}</prosody>'
    # Statements: gentle fall at end
    return f'<prosody rate="-3%" contour="(0%,+0Hz) (35%,+12Hz) (70%,+6Hz) (100%,-8Hz)">{escaped}</prosody>'


def _text_to_ssml(text: str) -> str:
    """Build SSML with friendly style, intonation by sentence type.
    Used for ALL TTS (filler, mid-wait, final) — same voice and pitch throughout.
    """
    text = text.strip()
    if not text:
        return ""
    # Split on sentence boundaries; apply intonation per sentence
    parts = re.split(r'(?<=[.!?])\s+', text)
    prosody_parts = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        is_question = part.rstrip().endswith("?")
        prosody_parts.append(_wrap_with_prosody(part, is_question))
    if not prosody_parts:
        prosody_parts.append(_wrap_with_prosody(text, text.rstrip().endswith("?")))
    inner = "\n      ".join(prosody_parts)
    return f"""<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xmlns:mstts="https://www.w3.org/2001/mstts" xml:lang="en-US">
  <voice name="{SPEECH_VOICE}">
    <mstts:express-as style="friendly" styledegree="1.15">
      {inner}
    </mstts:express-as>
  </voice>
</speak>"""


def get_tts_audio(text: str) -> bytes:
    """Synthesize speech via Azure TTS. Returns PCM bytes (16 kHz mono).
    Uses SSML with Nancy (friendly style) and natural prosody for pitch variation.
    """
    if not text or not text.strip():
        return b""
    speech_config = speechsdk.SpeechConfig(
        subscription=SPEECH_KEY, region=SPEECH_REGION
    )
    speech_config.speech_synthesis_voice_name = SPEECH_VOICE
    speech_config.set_speech_synthesis_output_format(
        speechsdk.SpeechSynthesisOutputFormat.Raw16Khz16BitMonoPcm
    )
    synthesizer = speechsdk.SpeechSynthesizer(
        speech_config=speech_config, audio_config=None
    )
    ssml = _text_to_ssml(text)
    result = synthesizer.speak_ssml_async(ssml).get()
    if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
        return bytes(result.audio_data)
    return b""
