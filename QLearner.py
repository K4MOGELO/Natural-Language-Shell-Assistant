import os
import pickle
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "Q_Table.pkl")

class QLearner:
    def __init__(self, max_states=10000, max_actions=200, alpha=0.5, gamma=0.9):
        self.max_states = max_states
        self.max_actions = max_actions
        self.alpha = alpha
        self.gamma = gamma

        self.Q = np.full((max_states, max_actions), 0.1)
        self.state2idx = {}
        self.action2idx = {}
        self.idx2action = {}
        self.state_counter = 0
        self.action_counters = {}
        self._epsilon_decay_counter = 0

    def create_state_key(self, command_type, slot_name, slot_phrase, cwd, cleaned_text):
        normalized_cwd = os.path.normpath(cwd)
        normalized_phrase = " ".join(slot_phrase.lower().split())
        return f"{command_type}|{slot_name}|{normalized_phrase}|{normalized_cwd}|{cleaned_text}"

    def register_state(self, state_key):
        if state_key not in self.state2idx:
            if self.state_counter >= self.max_states:
                raise RuntimeError("Exceeded max state count")
            self.state2idx[state_key] = self.state_counter
            self.state_counter += 1
        return self.state2idx[state_key]

    def register_action(self, state_id, action, initial_value=0.1):
        normalized_action = os.path.normpath(str(action))
        key = (state_id, normalized_action)
        if key not in self.action2idx:
            if state_id not in self.action_counters:
                self.action_counters[state_id] = 0
            action_id = self.action_counters[state_id]
            if action_id >= self.max_actions:
                raise RuntimeError("Exceeded max actions for this state")
            self.action2idx[key] = action_id
            self.idx2action[(state_id, action_id)] = normalized_action
            self.Q[state_id, action_id] = initial_value
            self.action_counters[state_id] += 1
        return self.action2idx[key]

    def get_best_action(self, state_id):
        if state_id not in self.action_counters:
            return None
        count = self.action_counters[state_id]
        action_id = np.argmax(self.Q[state_id, :count])
        return self.idx2action.get((state_id, action_id))

    def get_action(self, state_id, epsilon=0.1, decay_factor=0.999, min_epsilon=0.01):
        if state_id not in self.action_counters:
            return None
        effective_epsilon = max(min_epsilon, epsilon * (decay_factor ** self._epsilon_decay_counter))
        self._epsilon_decay_counter += 1
        if np.random.random() < effective_epsilon:
            return self._get_random_action(state_id)
        return self.get_best_action(state_id)

    def _get_random_action(self, state_id):
        count = self.action_counters[state_id]
        if count == 0:
            return None
        action_id = np.random.randint(0, count)
        return self.idx2action.get((state_id, action_id))

    def update_q(self, state_id, action_id, reward, next_state_id=None):
        old_value = self.Q[state_id, action_id]
        if next_state_id is not None and next_state_id in self.action_counters:
            next_count = self.action_counters[next_state_id]
            max_future = np.max(self.Q[next_state_id, :next_count])
            target = reward + self.gamma * max_future
        else:
            target = reward
        self.Q[state_id, action_id] += self.alpha * (target - old_value)

    def save(self, path=MODEL_PATH):
        print(f" Saved Q-table with {len(self.state2idx)} states and {sum(self.action_counters.values())} actions")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "Q": self.Q,
                "state2idx": self.state2idx,
                "action2idx": self.action2idx,
                "idx2action": self.idx2action,
                "state_counter": self.state_counter,
                "action_counters": self.action_counters,
                "epsilon_decay_counter": self._epsilon_decay_counter
            }, f)

    def load(self, path=MODEL_PATH):
        if not os.path.exists(path):
            return
        with open(path, "rb") as f:
            data = pickle.load(f)
            self.Q = data["Q"]
            self.state2idx = data["state2idx"]
            self.action2idx = data["action2idx"]
            self.idx2action = data["idx2action"]
            self.state_counter = data["state_counter"]
            self.action_counters = data["action_counters"]
            self._epsilon_decay_counter = data.get("epsilon_decay_counter", 0)

GLOBAL_LEARNER = QLearner()
GLOBAL_LEARNER.load()
