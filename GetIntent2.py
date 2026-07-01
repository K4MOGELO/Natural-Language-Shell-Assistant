import os
from spacy.matcher import PhraseMatcher
from GetPath import get_clean_filesystem_tree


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


class SlotExtractor:
    def __init__(self, nlp):
        self.nlp = nlp

        tree = get_clean_filesystem_tree()
        names = set(os.path.basename(p) for p in tree['files'] + tree['folders'])
        matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
        patterns = [nlp.make_doc(name) for name in names]
        matcher.add("FS_NAME", patterns)
        self.matcher = matcher

    def extract(self, text, command_type):
        doc = self.nlp(text)
        matches = self.matcher(doc)
        spans = sorted((doc[start:end] for _, start, end in matches),
                       key=lambda s: s.start)

        slot_names = TEMPLATES[command_type]
        slots = {slot: "" for slot in slot_names}
        for i, slot in enumerate(slot_names):
            if i < len(spans):
                slots[slot] = spans[i].text
        return slots
