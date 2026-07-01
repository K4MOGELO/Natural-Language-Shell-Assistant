import os
import glob
from QLearner import GLOBAL_LEARNER as learner

TECHNICAL_DIRS = {
    'vscode', 'vscode-server', 'cache', 'config', 'node_modules', '__pycache__',
    'snap', 'npm', 'local', 'android', 'ssh', 'temp', 'tmp'
}

STOPWORDS = {'the', 'a', 'an', 'in', 'to', 'into', 'from', 'of'}

_fs_cache = None

def get_clean_filesystem_tree():
    global _fs_cache
    if _fs_cache is not None:
        return _fs_cache

    home = os.path.expanduser('~')
    fs = {'files': [], 'folders': []}

    for root, dirs, files in os.walk(home):
        dirs[:] = [d for d in dirs
                   if not d.startswith('.')
                   and not any(tech in d.lower() for tech in TECHNICAL_DIRS)]

        for d in dirs:
            fs['folders'].append(os.path.join(root, d))
        for f in files:
            fs['files'].append(os.path.join(root, f))

    _fs_cache = fs
    return fs


def match_slots_to_paths(slots, slot_types, command_type, cleaned_text, epsilon=0.1):
    resolved = {}
    q_trace = {}
    cwd = os.getcwd()

    fs = get_clean_filesystem_tree()

    for slot, raw in slots.items():
        if not raw:
            continue

        phrase = ' '.join(w for w in raw.lower().split() if w not in STOPWORDS)

        state_key = learner.create_state_key(
            command_type=command_type,
            slot_name=slot,
            slot_phrase=phrase,
            cwd=cwd,
            cleaned_text=cleaned_text
        )
        state_id = learner.register_state(state_key)

        expected = slot_types.get(slot, 'any')
        candidates = []
        if expected in ('any', 'file'):
            candidates += fs['files']
        if expected in ('any', 'folder'):
            candidates += fs['folders']

        matches = [p for p in candidates
                   if phrase in os.path.basename(p).lower()]

        if not matches:
            action_id = learner.register_action(state_id, raw)
            q_trace[slot] = (state_id, action_id)
            resolved[slot] = raw
            continue

        matches.sort(key=lambda p: len(p))
        top = matches[:20]

        for path in top:
            learner.register_action(state_id, path)

        choice = learner.get_action(state_id, epsilon=epsilon) or top[0]
        resolved[slot] = choice

        act_idx = learner.action2idx.get((state_id, choice))
        q_trace[slot] = (state_id, act_idx)

    return resolved, q_trace
