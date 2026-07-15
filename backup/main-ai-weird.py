import re
import threading
from functools import lru_cache

import cv2
import numpy as np
import MeCab
import jaconv  # type: ignore
from jamdict import Jamdict  # type: ignore
from rapidocr import RapidOCR, LangRec

from screen_capture import ScreenCapture

save_debug = False
sharpening = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]])

POS_MAP = {
    '名詞': ['noun (common) (futsuumeishi)'],
    '動詞': [
        "Godan verb with 'bu' ending", "Godan verb with 'gu' ending", "Godan verb with 'ku' ending",
        "Godan verb with 'mu' ending", "Godan verb with 'nu' ending", "Godan verb with 'ru' ending",
        "Godan verb with 'su' ending", "Godan verb with 'tsu' ending", "Godan verb with 'u' ending",
        'Ichidan verb', 'Kuru verb - special class',
        'intransitive verb', 'transitive verb',
    ],
    '形容詞': ['adjective (keiyoushi)'],
    '助詞': ['particle'],
    '代名詞': ['pronoun'],
    '副詞': ['adverb (fukushi)', "adverb taking the 'to' particle"],
    '連体詞': ['pre-noun adjectival (rentaishi)'],
    '接頭辞': ['prefix'],
    '接尾辞': ['suffix', 'noun, used as a suffix'],
}

JAPANESE_RE = re.compile(r"[ぁ-ゟァ-ヿ一-鿿々ー]")

_local = threading.local()


def get_jam():
    if not hasattr(_local, "jam"):
        _local.jam = Jamdict()
    return _local.jam


def prepare_frame(image_cv):
    image_cv = cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY)
    image_cv = cv2.filter2D(image_cv, -1, sharpening)
    image_cv = cv2.convertScaleAbs(image_cv, alpha=1.5, beta=0)
    return cv2.cvtColor(image_cv, cv2.COLOR_GRAY2BGR)


def extract_text(ocr, image_cv):
    result = ocr(image_cv)
    if save_debug and result.txts:
        result.vis("output")
    texts = {}
    for i, item in enumerate(result.txts or (), start=1):
        if JAPANESE_RE.search(item):
            texts[i] = item
    return texts


def tokenize_text(mecab, extracted_text):
    tokenized_lines = {}
    for i, item in extracted_text.items():
        node = mecab.parseToNode(item)
        current_lines = []
        while node:
            if node.surface:
                if not JAPANESE_RE.search(node.surface):
                    node = node.next
                    continue
                features = node.feature.split(",")
                raw_reading = features[6] if len(features) > 6 else "*"
                furigana = jaconv.kata2hira(raw_reading) if raw_reading != "*" else node.surface
                current_lines.append({
                    "surface": node.surface,
                    "base": features[7] if len(features) > 7 else node.surface,
                    "position": features[0],
                    "translation": None,
                    "furigana": furigana,
                })
            if node.next is None:
                break
            node = node.next
        tokenized_lines[i] = current_lines
    return tokenized_lines


@lru_cache(maxsize=4096)
def _lookup(base, surface, pos):
    try:
        result = get_jam().lookup(base, pos=list(pos) if pos else None)
        if not result.entries:
            result = get_jam().lookup(surface)
        return result.entries[0].senses[0].gloss[0].text if result.entries else None
    except Exception as e:
        print(f"lookup failed for '{base}': {e!r}")
        return None


def translate_tokens(tokenized_lines):
    for words in tokenized_lines.values():
        for word in words:
            base = word["base"].strip()
            if not base:
                continue
            pos = POS_MAP.get(word["position"])
            word["translation"] = _lookup(base, word["surface"], tuple(pos) if pos else None)
    return tokenized_lines


def process_frame(frame, *, ocr, mecab):
    image_cv = prepare_frame(frame)
    extracted_text = extract_text(ocr, image_cv)
    if not extracted_text:
        return
    tokenized_lines = tokenize_text(mecab, extracted_text)
    translate_tokens(tokenized_lines)

    for words in tokenized_lines.values():
        for word in words:
            print(f"{word['surface']} [{word[', furigana']}] -> {word['translation'] or '(no translation)'}")


def main():
    ocr = RapidOCR(params={"Rec.lang_type": LangRec.JAPAN})
    mecab = MeCab.Tagger()

    def on_frame(frame):
        process_frame(frame, ocr=ocr, mecab=mecab)

    capture = ScreenCapture(
        on_frame=on_frame,
        fps=5,
        region=None,  # (x, y, w, h) of the dialogue box once known
    )
    capture.run()


if __name__ == "__main__":
    main()