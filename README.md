# ai - Natural Language Shell Assistant

Type a plain-English file command like `"move report.docx to documents"` and this turns it into a real shell command, resolving the fuzzy words into actual paths on your filesystem. It combines a hand-rolled NLP classifier with a small reinforcement-learning agent that gets better at picking the right path the more you use it.

```
Enter command: move test.mp4 to Music

Processing: move test.mp4 to Music
Detected command: mv (confidence: 0.69)
Extracted slots: {'source': 'test.mp4', 'destination': 'Music'}
Resolved paths: {'source': '/home/you/test.mp4', 'destination': '/home/you/Music'}

Command to execute:
mv /home/you/test.mp4 /home/you/Music

Was this correct? [y/n/x]:
```

## How it works

1. **Intent classification** - softmax regression over spaCy sentence vectors detects the command type (mv, cp, rm, cd)
2. **Slot extraction** - spaCy PhraseMatcher matches words in your input against real file and folder names on disk
3. **Path resolution** - walks $HOME for candidates, Q-learning agent picks the most likely real path when a word matches multiple files or folders
4. **Validation** - checks resolved paths exist and are the right type (file vs folder)
5. **Feedback loop** - y runs the command and saves the example for retraining, n applies a negative reward so the agent picks better next time, x skips

The Q-learning state is keyed on command type, slot name, phrase, cwd, and full input text. The same ambiguous word ("music", "notes", "src") can resolve differently depending on where you typed the command from, and feedback nudges future resolutions in the right direction.

## Project structure

| File | Role |
|---|---|
| `main.py` | CLI entry point, REPL loop, pipeline orchestration, feedback handling |
| `CommandClassifier.py` | Multiclass softmax regression over spaCy `en_core_web_lg` vectors; classifies intent (mv/cp/rm/cd) |
| `GetIntent2.py` | Current slot extractor, matches input text against real filenames/folders on disk via spaCy PhraseMatcher |
| `GetIntent.py` | Earlier rule-based slot extractor (preposition splitting + noun-chunk fallback), kept for reference |
| `GetPath.py` | Walks `$HOME` for candidate files/folders and routes ambiguous matches through the Q-learner |
| `QLearner.py` | Tabular Q-learning agent (epsilon-greedy, persisted to `models/Q_Table.pkl`) used for path disambiguation |
| `train.py` | Retrains the classifier from `Data/classifier_data.csv` and saves `models/classifier_model.npz` |
| `Data/classifier_data.csv` | Labeled training examples for the intent classifier |

## Setup

Requires **Python 3.9-3.13** (spaCy's C extensions lag behind the newest CPython releases).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_lg
```

## Usage

Interactive REPL:

```bash
python main.py
```

One-shot:

```bash
python main.py move report.docx to documents
```

Retrain the classifier after collecting new examples:

```bash
python train.py
```

## Recommended: install as a system command

The best way to use this is as an `ai` command available anywhere in your terminal.

**1. Create a wrapper script**

```bash
mkdir -p ~/.local/bin
cat > ~/.local/bin/ai << 'EOF'
#!/bin/bash
exec /path/to/ai/.venv/bin/python /path/to/ai/main.py "$@"
EOF
chmod +x ~/.local/bin/ai
```

Replace `/path/to/ai` with the actual path to this repo. Make sure `~/.local/bin` is on your PATH.

**2. Enable `cd` to actually change your directory**

A subprocess cannot change the parent shell's working directory, so cd commands need a shell-level wrapper. Add a shell function that runs the `ai` binary and then handles the cd itself.

bash/zsh - add to `~/.bashrc` or `~/.zshrc`:

```bash
function ai() {
    rm -f /tmp/ai_cd_target
    command ai "$@"
    if [ -f /tmp/ai_cd_target ]; then
        cd "$(cat /tmp/ai_cd_target)"
        rm -f /tmp/ai_cd_target
    fi
}
```

fish - add to `~/.config/fish/functions/ai.fish`:

```fish
function ai
    rm -f /tmp/ai_cd_target
    command ai $argv
    if test -f /tmp/ai_cd_target
        cd (cat /tmp/ai_cd_target)
        rm -f /tmp/ai_cd_target
    end
end
```

**3. Use it from anywhere**

```bash
ai move report.pdf to documents
ai copy notes.txt to backup
ai goto downloads
ai remove old_file.txt
```

Confirm with `y` to execute, `n` to teach it a better path, `x` to skip.

## Supported commands

mv, cp, rm, cd - see `COMMAND_TEMPLATES` in `main.py` for the slot definitions and safety flags.

## Known limitations

- **No generalization** - the Q-table is keyed on exact phrase + cwd + full input text, so feedback on one phrasing does not transfer to a slightly different one.
- **Small training set** - the classifier is trained on around 290 labeled examples across 4 intents; it generalizes reasonably within that scope but is not tuned for open-ended commands.

## License

MIT - see [LICENSE](LICENSE).
