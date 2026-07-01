import spacy
from collections import defaultdict

ACTION_MARKERS = {
    "mv": ["move", 'mv', "relocate", "transfer", "shift"],
    "cp": ["copy", 'cp' "duplicate", "clone"],
    "rm": ["remove", 'rm', "delete", "erase", "discard"],
    "cd": ["go to", 'cd' "enter", "access", "open"]
}
SLOT_MARKERS = {
    "mv": [" to ", " into ", " toward ", " under "],
    "cp": [" to ", " into ", " inside ", " toward "],
}
TEMPLATES = {
    "mv": ["source", "destination"],
    "cp": ["source", "destination"],
    "rm": ["target"],
    "cd": ["target_dir"]
}
STOP_WORDS = {"the", "a", "an", "my", "your", "this", "that", "those", "these"}

def clean_phrase(phrase):
    return " ".join([w for w in phrase.strip().split() if w.lower() not in STOP_WORDS])

def extract_intent(text, command, nlp):
    text = text.strip().lower()
    for verb in ACTION_MARKERS.get(command, []):
        if text.startswith(verb + " "):
            text = text[len(verb):].strip()
            break

    doc = nlp(text)
    slots = {slot: "" for slot in TEMPLATES.get(command, [])}

    if command in ("mv", "cp"):
        for marker in SLOT_MARKERS.get(command, []):
            if marker in text:
                src, dst = text.split(marker, 1)
                slots["source"] = clean_phrase(src)
                slots["destination"] = clean_phrase(dst)
                return slots
        chunks = [c.text for c in doc.noun_chunks]
        if len(chunks) >= 2:
            slots["source"] = clean_phrase(chunks[0])
            slots["destination"] = clean_phrase(chunks[-1])
        return slots

    for verb in ACTION_MARKERS.get(command, []):
        if verb in text:
            remainder = text.split(verb, 1)[-1]
            key = TEMPLATES[command][0]
            slots[key] = clean_phrase(remainder)
            return slots
    chunks = [c.text for c in doc.noun_chunks]
    if chunks:
        key = TEMPLATES[command][0]
        slots[key] = clean_phrase(chunks[0])

    return slots
