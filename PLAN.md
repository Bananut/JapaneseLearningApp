# Japanese Live Translator - App Plan

## Core Concept
A live translation overlay for Japanese media (games, anime, etc.) that only shows translations for words you haven't learned yet, connected to Anki.

## Workflow
1. User selects a subtitle text area on screen (not full screenshot)
2. Python script captures that region
3. PaddleOCR extracts Japanese text
4. MeCab tokenizes into words
5. Words are stored in a JSON table with: surface form, base form, part of speech, translation, furigana
6. AnkiConnect queries the user's selected deck(s) to check which words are already learned
7. Overlay displays translations + furigana only above unlearned words

## Key Features
- **Anki integration**: User selects one or more decks; words present in any deck are considered "learned"
- **Selective display**: Only shows translation/furigana for unlearned words
- **JSON token table**: Stores per-word data (surface, base, POS, translation, furigana)
- **Subtitle region selection**: User draws a bounding box for where subtitles appear, so only that area is captured

## Settings
- Show/hide grammar translations (particles, auxiliary verbs)
- Furigana mode: all words / unlearned only / off
- Toggle translation overlay on/off
- Select Anki deck(s) to use
- Subtitle region selection/remapping

## Tech Stack
- **OCR**: PaddleOCR (PP-OCRv5)
- **Tokenization**: MeCab
- **Dictionary**: Jamdict (dictionary lookups, free, instant)
- **Anki**: AnkiConnect (local API)
- **Screenshot**: Python (region capture based on user-selected area)
- **Display**: Overlay on top of application window

## Translation Approach
- Jamdict for dictionary lookups (fast, free, offline)
- AI/LLM translation could be added later as an optional enhancement for better contextual meaning, but Jamdict is the primary backend for speed
- Grammar items (particles, auxiliary verbs) get Jamdict definitions instead of generic "Grammar" labels

## JSON Table Structure (per word)
```json
{
  "surface": "描く",
  "base": "描く",
  "position": "動詞",
  "translation": "to draw",
  "furigana": "かく"
}
```

## Future Work
- Furigana generation for all words
- AI-powered contextual translation fallback
- User word tracking beyond Anki (custom learned word list)
- Hotkey to toggle overlay visibility
