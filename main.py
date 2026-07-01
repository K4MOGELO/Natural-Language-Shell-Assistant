import csv
import subprocess

import os
import sys
import spacy
from prompt_toolkit import prompt
from prompt_toolkit.completion import Completer, Completion
from QLearner import GLOBAL_LEARNER as learner
from GetIntent import extract_intent
from GetPath import match_slots_to_paths
from CommandClassifier import CommandClassifier
from GetIntent2 import SlotExtractor

import pandas as pd


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "Data")

classifier = CommandClassifier.load(os.path.join(MODEL_DIR))
nlp = spacy.load("en_core_web_lg")



def train_model():
    training_data_file = os.path.join(DATA_DIR, "classifier_data.csv")
    if not os.path.exists(training_data_file):
        raise FileNotFoundError(f"Training data not found: {training_data_file}")

    classifier = CommandClassifier()
    classifier.train(training_data_file)
    classifier.save(os.path.join(MODEL_DIR))

    print("Classifier trained and saved to", os.path.join(MODEL_DIR, "classifier_model"))
    sys.exit(0)


COMMAND_TEMPLATES = {
    "mv": {
        "template": "mv {source} {destination}",
        "slots": ["source", "destination"],
        "slot_types": {"source": "any", "destination": "folder"},
        "safe": True
    },
    "cp": {
        "template": "cp {source} {destination}",
        "slots": ["source", "destination"],
        "slot_types": {"source": "any", "destination": "folder"},
        "safe": True
    },
    "rm": {
        "template": "rm {target}",
        "slots": ["target"],
        "slot_types": {"target": "any"},
        "safe": False
    },
    "cd": {
        "template": "cd {target_dir}",
        "slots": ["target_dir"],
        "slot_types": {"target_dir": "folder"},
        "safe": True
    }
}

class FileCompleter(Completer):
    def get_completions(self, document, complete_event):
        words = document.text_before_cursor.split()
        if not words:
            return
        last_word = words[-1]
        for name in os.listdir("."):
            if name.startswith(last_word):
                yield Completion(name, start_position=-len(last_word))

def validate_paths(resolved_paths: dict, slot_types: dict) -> bool:
    for slot, path in resolved_paths.items():
        if not os.path.exists(path):
            print(f"Path does not exist: {path}")
            return False

        expected_type = slot_types.get(slot, "any")
        is_file = os.path.isfile(path)

        if expected_type == "file" and not is_file:
            print(f"Expected file but got folder: {path}")
            return False
        if expected_type == "folder" and is_file:
            print(f"Expected folder but got file: {path}")
            return False
    return True

def build_command(command_type: str, resolved: dict, template_info: dict) -> str:
    try:
        return template_info["template"].format(**resolved)
    except KeyError as e:
        print(f"Missing slot for command: {e}")
    except Exception as err:
        print(f"Error building command: {err}")
    return None


def append_to_training_data(text, label):
    path = os.path.join(DATA_DIR, "classifier_data.csv")
    existing = set()
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            headers = next(reader, None)
            for row in reader:
                if len(row) >= 2:
                    existing.add((row[0].strip(), row[1].strip()))
    key = (label.strip(), text.strip())
    if key in existing:
        print("⚠️  Example already exists; skipping.")
        return

    with open(path, "r+", encoding="utf-8") as f:
        f.seek(0, os.SEEK_END)
        if f.tell() > 0:
            f.seek(f.tell() - 1)
            if f.read(1) not in ("\n", "\r"):
                f.write("\n")

        writer = csv.writer(f, lineterminator="\n")
        writer.writerow([label, text])

    print(f"📝 Added new example: ({label!r}, {text!r})")



def run_pipeline(user_input: str):
    print("\nProcessing:", user_input)

    try:
        label, confidence = classifier.predict(user_input)
        print(f"🔮 Detected command: {label} (confidence: {confidence:.2f})")

        template_info = COMMAND_TEMPLATES.get(label)
        if not template_info:
            print(f"I dont support that type of command yet: {label}")
            return
    except Exception as e:
        print(f"❌ Command classification failed: {e}")
        return


    try:
        slot_ex = SlotExtractor(nlp)
        intent_slots = slot_ex.extract(user_input, label)
        print("🧩 Extracted slots:", intent_slots)

        resolved_paths, q_trace = match_slots_to_paths(
            slots=intent_slots,
            slot_types=template_info['slot_types'],
            command_type=label,
            cleaned_text=user_input
        )

        print(f"🔍 Resolved paths: {resolved_paths}")

    except Exception as e:
        print(f"Slot resolution failed: {e}")
        return


    if not validate_paths(resolved_paths, template_info['slot_types']):
        print("Invalid paths - applying negative feedback")
        for slot, trace in q_trace.items():
            if trace:
                learner.update_q(*trace, reward=-1)
        learner.save()
        return

    command = build_command(label, resolved_paths, template_info)
    if not command:
        return

    print(f"\nCommand to execute:\n{command}")

    if not template_info.get("safe", False):
        print("WARNING: Potentially dangerous operation!")

    try:
        feedback = input("\nWas this correct? [y/n/x]: ").strip().lower()
        reward   = {'y':  1, 'n': -1}.get(feedback, None)

        if reward is None:
            print("⏭️  Skipping learning feedback.")
        elif reward == 1:
            append_to_training_data(user_input, label)
            if command.startswith("cd "):
                target = command[3:].strip()
                with open("/tmp/ai_cd_target", "w") as f:
                    f.write(target)
                print(f"📂 {target}")
            else:
                result = subprocess.run(command, shell=True)
                if result.returncode != 0:
                    print(f"❌ Command failed (exit {result.returncode})")

        else:
            for slot, trace in q_trace.items():
                if trace:
                    learner.update_q(*trace, reward=reward)
            learner.save()
            print("✅ Learning updated")

    except Exception as e:
        print(f"Execution failed: {e}")
        for slot, trace in q_trace.items():
            if trace:
                learner.update_q(*trace, reward=-1)
        learner.save()



def main():
    try:
        if len(sys.argv) >=2 and sys.argv[1].lower() == "train":
            train_model()
        elif len(sys.argv) > 1:
            user_input = " ".join(sys.argv[1:])
            run_pipeline(user_input)
        else:
            while True:
                try:
                    user_input = prompt("Enter command: ", completer=FileCompleter())
                    if user_input.lower() in ("exit", "quit"):
                        break
                    run_pipeline(user_input)
                except KeyboardInterrupt:
                    print("\nNew prompt (or type 'exit' to quit)")
                    continue

    except Exception as e:
        print(f"Fatal error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
