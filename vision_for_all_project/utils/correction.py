import os
import google.generativeai as genai


def correct_text_with_gemini(raw_text: str) -> str:
    """
    Use Gemini API to fix OCR/recognition errors in Braille output.
    Example: 'HXLLO WROLD' → 'HELLO WORLD'
    Falls back to raw text if API key is missing.
    """
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        return raw_text

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-pro")
    prompt = (
        "The following text was extracted from a Braille recognition system "
        "and may contain errors. Correct it to the most likely intended English. "
        "Return ONLY the corrected text, nothing else.\n\n"
        f"Raw text: {raw_text}"
    )
    response = model.generate_content(prompt)
    return response.text.strip()


def translate_text(text: str, dest_lang: str = "hi") -> str:
    """Translate English text to another language (default: Hindi)."""
    try:
        from googletrans import Translator
        translator = Translator()
        result = translator.translate(text, dest=dest_lang)
        return result.text
    except Exception as e:
        return f"[Translation error: {e}]"
