import requests, re, config
from ocr_engine import OCREngine

_engine: OCREngine | None = None


def init_ocr(settings: dict):
    global _engine
    _engine = OCREngine(settings)


def run_ocr(img_rgb_array) -> str:
    if _engine is None:
        raise RuntimeError("OCR engine не инициализирован — вызовите init_ocr()")
    return _engine.run_ocr(img_rgb_array)


def translate_text(text: str) -> str:
    payload = {
        "messages": [
            {"role": "system", "content": config.SYSTEM_PROMPT},
            {"role": "user",   "content": text},
        ],
        "temperature": config.TEMPERATURE,
        "max_tokens":  config.MAX_TOKENS,
    }
    try:
        r = requests.post(config.KOBOLD_URL, json=payload, timeout=60)
        r.raise_for_status()
        ans = r.json()["choices"][0]["message"]["content"].strip()
        return re.sub(r"<think>.*?</think>", "", ans, flags=re.DOTALL).strip()
    except Exception as e:
        return f"Ошибка AI: {e}"