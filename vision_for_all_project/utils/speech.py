import tempfile
import pyttsx3


def speak_text(text: str, rate: int = 150, volume: float = 1.0) -> None:
    """Convert text to speech using pyttsx3 — works fully offline."""
    engine = pyttsx3.init()
    engine.setProperty("rate", rate)
    engine.setProperty("volume", volume)
    engine.say(text)
    engine.runAndWait()


def text_to_audio_file(text: str, output_path: str = None) -> str:
    """
    Save speech to an audio file using gTTS (requires internet).
    Returns the path to the saved audio file.
    """
    from gtts import gTTS
    tts = gTTS(text=text, lang="en")
    if output_path is None:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        output_path = tmp.name
    tts.save(output_path)
    return output_path
