import random
import datetime

class RLAgent:
    def __init__(self):
        # States: 3 times * 10 energies = 30 states
        # 0-2: Morning, 3-12: Afternoon, 13-22: Evening, energy 0-9 (1-10)
        self.num_states = 30
        self.num_actions = 3  # 0: Study Heavy, 1: Study Light, 2: Take Break
        self.q_table = [[0.0 for _ in range(self.num_actions)] for _ in range(self.num_states)]
        
        self.alpha = 0.1  # Learning rate
        self.gamma = 0.9  # Discount factor
        self.epsilon = 0.1  # Exploration rate

    def get_state(self, time_of_day, energy_level):
        # time_of_day: 0=Morning, 1=Afternoon, 2=Evening
        # energy_level: 0-9 (representing 1-10)
        return time_of_day * 10 + energy_level

    def get_current_time_of_day(self):
        now = datetime.datetime.now()
        hour = now.hour
        if 6 <= hour < 12:
            return 0  # Morning
        elif 12 <= hour < 18:
            return 1  # Afternoon
        else:
            return 2  # Evening

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, self.num_actions - 1)  # Explore
        else:
            # Exploit: choose action with max Q
            q_values = self.q_table[state]
            max_q = max(q_values)
            candidates = [i for i, q in enumerate(q_values) if q == max_q]
            return random.choice(candidates)

    def update_q(self, state, action, reward, next_state):
        old_q = self.q_table[state][action]
        max_next_q = max(self.q_table[next_state])
        new_q = old_q + self.alpha * (reward + self.gamma * max_next_q - old_q)
        self.q_table[state][action] = new_q

    def get_action_name(self, action):
        if action == 0:
            return "Study Heavy (e.g., Math, Thesis)"
        elif action == 1:
            return "Study Light (e.g., Emails, Reading)"
        elif action == 2:
            return "Take Break (Rest)"

    def print_q_table(self):
        times = ["Morning", "Afternoon", "Evening"]
        print("Q-Table:")
        for t in range(3):
            for e in range(10):
                state = self.get_state(t, e)
                print(f"{times[t]} Energy {e+1}: ", end="")
                for a in range(3):
                    print(f"{['Heavy', 'Light', 'Break'][a]}: {self.q_table[state][a]:.2f} ", end="")
                print()