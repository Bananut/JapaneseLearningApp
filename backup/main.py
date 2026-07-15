from paddleocr import PaddleOCR
import numpy as np
import cv2
import MeCab
from jamdict import Jamdict # type: ignore
import jaconv # type: ignore

use_gpu = False
save_debug = True
sharpening = np.array([[0, -1, 0], 
                       [-1, 5,-1], 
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

def prepare_image(image_path):
    image_cv = cv2.imread(image_path)
    image_cv = cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY)
    image_cv = cv2.filter2D(image_cv, -1, sharpening)
    image_cv = cv2.convertScaleAbs(image_cv, alpha=1.5, beta=0)
    return cv2.cvtColor(image_cv, cv2.COLOR_GRAY2BGR)

def extract_text(ocr, image_cv):
    result = ocr.predict(image_cv)
    if save_debug:
        for res in result:
            res.save_to_img("output")
    texts = {}
    for i, item in enumerate(result[0]['rec_texts'], start=1):
        if item.strip():
            texts[i] = item
    print("Extracted Text:" + str(texts))
    return texts

def tokenize_text(mecab, extracted_text):
    tokenized_lines = {}
    for i, item in extracted_text.items():
        node = mecab.parseToNode(item)
        current_lines = []
        while node:
            if node.surface:
                if node.surface in ["？", "?", "！", "。", "、", "…"]:
                    node = node.next
                    continue
                features = node.feature.split(",")
                raw_reading = features[6] if len(features) > 6 else "*"
                if raw_reading != "*":
                    furigana_value = jaconv.kata2hira(raw_reading)
                else:
                    furigana_value = node.surface
                current_lines.append({
                    "surface": node.surface,
                    "base": node.feature.split(",")[7] if len(node.feature.split(",")) > 7 else node.surface,
                    "position": node.feature.split(",")[0],
                    "translation": None,
                    "furigana": furigana_value
                })
            if node.next is None:
                break
            node = node.next
        tokenized_lines[i] = current_lines
    return tokenized_lines

def translate_tokens(jam, tokenized_lines):
    for line_id, words in tokenized_lines.items():
        for word in words:
            clean_base = word["base"].strip()
            if not clean_base:
                word["translation"] = None
            else:
                jamdict_pos = POS_MAP.get(word["position"], None)
                try:
                    lookup_result = jam.lookup(clean_base, pos=jamdict_pos)
                    if not lookup_result.entries:
                        lookup_result = jam.lookup(word["surface"])
                    word["translation"] = lookup_result.entries[0].senses[0].gloss[0].text if lookup_result.entries else None
                except Exception:
                    word["translation"] = None
    for line_id, words in tokenized_lines.items():
        for word in words:
            if word["translation"] is None:
                print(f"No translation found for '{word['base']}' (POS: {word['position']}) furigana: {word['furigana']}")
            else:
                print(f"Translation for '{word['base']}' (POS: {word['position']}): {word['translation']} furigana: {word['furigana']}")

def main():
    ocr = PaddleOCR(
        device="gpu" if use_gpu else "cpu",
        lang="japan",
        text_detection_model_name="PP-OCRv5_mobile_det",
        text_recognition_model_name="PP-OCRv5_mobile_rec",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )
    mecab = MeCab.Tagger()
    jam = Jamdict()

    image_path = input("Enter the path to the image file: ")
    image_cv = prepare_image(image_path)
    extracted_text = extract_text(ocr, image_cv)
    tokenized_lines = tokenize_text(mecab, extracted_text)
    translate_tokens(jam, tokenized_lines)

if __name__ == "__main__":
    main()
