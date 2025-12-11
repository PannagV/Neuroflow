import customtkinter as ctk
import tkinter as tk
from datetime import datetime
import numpy as np
import threading
import time

# --- PART 1: The Reinforcement Learning Agent ---
class RLAgent:
    def __init__(self):
        # 3 Time Slots x 10 Energy Levels = 30 States
        # Actions: 0=Heavy Study, 1=Light Study, 2=Break
        self.q_table = np.zeros((30, 3)) 
        self.lr = 0.1
        self.gamma = 0.9
        self.epsilon = 0.2  # Exploration rate

        # Mappings for UI
        self.actions = ["Heavy Study (Math/Code)", "Light Study (Read/Email)", "Take a Break"]
        self.times = ["Morning", "Afternoon", "Evening"]

    def get_state_index(self, time_idx, energy_level):
        # Flatten state: time (0-2) * 10 + energy (0-9)
        # Energy input is 1-10, so we map to 0-9
        return time_idx * 10 + (energy_level - 1)

    def choose_action(self, time_idx, energy_level):
        state = self.get_state_index(time_idx, energy_level)
        
        # Epsilon-Greedy Logic
        if np.random.rand() < self.epsilon:
            return np.random.randint(3)
        return np.argmax(self.q_table[state])

    def update_q(self, time_idx, energy_level, action, reward):
        state = self.get_state_index(time_idx, energy_level)
        
        # Simplified Next State logic (assuming next state is same time block for demo)
        next_max = np.max(self.q_table[state])
        
        # Bellman Equation
        old_value = self.q_table[state, action]
        new_value = old_value + self.lr * (reward + self.gamma * next_max - old_value)
        self.q_table[state, action] = new_value
        return new_value

    def get_current_time_idx(self):
        h = datetime.now().hour
        if 5 <= h < 12: return 0   # Morning
        elif 12 <= h < 18: return 1 # Afternoon
        else: return 2             # Evening

# --- PART 2: The Modern UI ---
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("dark-blue")

class ModernSchedulerApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Window Setup
        self.title("Adaptive Flow | Smart Scheduler")
        self.geometry("1100x700")
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.agent = RLAgent()
        self.current_suggestion = None
        self.current_inputs = None

        # --- LEFT SIDEBAR (Controls) ---
        self.sidebar = ctk.CTkFrame(self, width=280, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_rowconfigure(4, weight=1)

        # App Logo/Title
        self.logo_label = ctk.CTkLabel(self.sidebar, text="Adaptive Flow", 
                                     font=ctk.CTkFont(size=24, weight="bold"))
        self.logo_label.grid(row=0, column=0, padx=20, pady=(30, 10))
        
        self.subtitle = ctk.CTkLabel(self.sidebar, text="RL-Powered Productivity",
                                   text_color="gray70")
        self.subtitle.grid(row=1, column=0, padx=20, pady=(0, 30))

        # Time Display
        self.time_frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        self.time_frame.grid(row=2, column=0, padx=20, sticky="ew")
        
        self.lbl_time_icon = ctk.CTkLabel(self.time_frame, text="🕒", font=("Arial", 20))
        self.lbl_time_icon.pack(side="left", padx=(0,10))
        
        self.lbl_time_text = ctk.CTkLabel(self.time_frame, text="Detecting...", 
                                        font=ctk.CTkFont(size=16))
        self.lbl_time_text.pack(side="left")

        # Energy Slider Section
        self.energy_label = ctk.CTkLabel(self.sidebar, text="Energy Level: 5", 
                                       font=ctk.CTkFont(size=14, weight="bold"), anchor="w")
        self.energy_label.grid(row=3, column=0, padx=25, pady=(40, 0), sticky="w")

        self.energy_slider = ctk.CTkSlider(self.sidebar, from_=1, to=10, number_of_steps=9,
                                         command=self.update_energy_label)
        self.energy_slider.set(5)
        self.energy_slider.grid(row=4, column=0, padx=20, pady=(10, 0), sticky="ew", ipady=5)
        
        # Get Suggestion Button (The "Trigger")
        self.btn_suggest = ctk.CTkButton(self.sidebar, text="Get AI Suggestion", height=50,
                                       font=ctk.CTkFont(size=15, weight="bold"),
                                       fg_color="#3b82f6", hover_color="#1d4ed8",
                                       command=self.generate_suggestion)
        self.btn_suggest.grid(row=5, column=0, padx=20, pady=30, sticky="ew")

        # --- RIGHT MAIN AREA (Dashboard) ---
        self.main_area = ctk.CTkScrollableFrame(self, fg_color="transparent")
        self.main_area.grid(row=0, column=1, sticky="nsew", padx=30, pady=30)

        # 1. The Recommendation Card (Hero Section)
        self.card_rec = ctk.CTkFrame(self.main_area, fg_color="#1e293b", corner_radius=15)
        self.card_rec.pack(fill="x", pady=(0, 20), ipady=20)

        self.lbl_rec_title = ctk.CTkLabel(self.card_rec, text="Waiting for input...", 
                                        font=ctk.CTkFont(size=14), text_color="gray")
        self.lbl_rec_title.pack(pady=(20, 5))

        self.lbl_rec_main = ctk.CTkLabel(self.card_rec, text="Ready to Start", 
                                       font=ctk.CTkFont(size=32, weight="bold"))
        self.lbl_rec_main.pack(pady=10)

        # 2. Feedback Section (Hidden initially)
        self.frame_feedback = ctk.CTkFrame(self.main_area, fg_color="transparent")
        # Don't pack yet
        
        self.lbl_feedback_q = ctk.CTkLabel(self.frame_feedback, text="How did it go? (This trains the AI)",
                                         font=ctk.CTkFont(size=16, weight="bold"))
        self.lbl_feedback_q.pack(pady=(0, 15))

        self.btn_grid = ctk.CTkFrame(self.frame_feedback, fg_color="transparent")
        self.btn_grid.pack()

        # Feedback Buttons with distinct colors
        self.btn_success = ctk.CTkButton(self.btn_grid, text="✅ Productive (+10)", 
                                       fg_color="#22c55e", hover_color="#15803d", width=140,
                                       command=lambda: self.submit_feedback(10))
        self.btn_success.grid(row=0, column=0, padx=10)

        self.btn_okay = ctk.CTkButton(self.btn_grid, text="👌 Okay (+5)", 
                                    fg_color="#64748b", hover_color="#334155", width=140,
                                    command=lambda: self.submit_feedback(5))
        self.btn_okay.grid(row=0, column=1, padx=10)

        self.btn_fail = ctk.CTkButton(self.btn_grid, text="🔥 Burnout (-10)", 
                                    fg_color="#ef4444", hover_color="#991b1b", width=140,
                                    command=lambda: self.submit_feedback(-10))
        self.btn_fail.grid(row=0, column=2, padx=10)

        # 3. Data Visualization (Q-Table Heatmap-ish)
        self.lbl_stats = ctk.CTkLabel(self.main_area, text="🧠 Brain State (Q-Values)", 
                                    font=ctk.CTkFont(size=18, weight="bold"), anchor="w")
        self.lbl_stats.pack(fill="x", pady=(40, 10))

        self.stats_box = ctk.CTkTextbox(self.main_area, height=300, corner_radius=10, 
                                      font=("Consolas", 12), fg_color="#0f172a", text_color="#22d3ee")
        self.stats_box.pack(fill="x")
        
        # Start Clock
        self.update_clock()
        self.refresh_stats()

    def update_clock(self):
        t_idx = self.agent.get_current_time_idx()
        t_str = self.agent.times[t_idx]
        current_time_str = datetime.now().strftime("%I:%M %p")
        
        self.lbl_time_text.configure(text=f"{t_str}\n{current_time_str}")
        self.after(60000, self.update_clock)

    def update_energy_label(self, value):
        self.energy_label.configure(text=f"Energy Level: {int(value)}")

    def generate_suggestion(self):
        # 1. Get Inputs
        energy = int(self.energy_slider.get())
        t_idx = self.agent.get_current_time_idx()
        
        # 2. Ask Agent
        action_idx = self.agent.choose_action(t_idx, energy)
        action_name = self.agent.actions[action_idx]
        
        # 3. Store context for feedback
        self.current_inputs = (t_idx, energy, action_idx)
        
        # 4. Update UI
        self.lbl_rec_title.configure(text=f"Based on {self.agent.times[t_idx]} & Level {energy} Energy:")
        self.lbl_rec_main.configure(text=action_name)
        
        # Show feedback buttons
        self.frame_feedback.pack(fill="x", pady=20, after=self.card_rec)

    def submit_feedback(self, reward):
        if not self.current_inputs: return
        
        t, e, a = self.current_inputs
        
        # 1. Update Agent
        new_q = self.agent.update_q(t, e, a, reward)
        
        # 2. UI Feedback
        self.lbl_rec_main.configure(text="Feedback Learned!")
        self.lbl_rec_title.configure(text="The model has updated its strategy.")
        
        # Hide feedback buttons
        self.frame_feedback.pack_forget()
        self.current_inputs = None
        
        # Refresh Stats
        self.refresh_stats()

    def refresh_stats(self):
        self.stats_box.configure(state="normal")
        self.stats_box.delete("1.0", "end")
        
        text = "   State (Time | Energy)      |  Heavy   |  Light   |  Break   |\n"
        text += "-" * 75 + "\n"
        
        times = ["Mrng", "Aftn", "Evng"]
        
        # We only show a subset to keep it clean (e.g., Energy 1, 5, 10)
        for t_idx in range(3):
            for e_disp in [1, 5, 10]: 
                s_idx = self.agent.get_state_index(t_idx, e_disp)
                vals = self.agent.q_table[s_idx]
                
                # Highlight best action
                best = np.argmax(vals)
                v_str = []
                for i, v in enumerate(vals):
                    s = f"{v:.1f}"
                    if i == best and np.sum(vals) != 0: s = f"[{s}]" # Brackets for best
                    v_str.append(f"{s:>7}")
                
                line = f"   {times[t_idx]} | Energy {e_disp:<2}        | {v_str[0]}  | {v_str[1]}  | {v_str[2]}  |\n"
                text += line
            text += "\n"
            
        self.stats_box.insert("0.0", text)
        self.stats_box.configure(state="disabled")

if __name__ == "__main__":
    app = ModernSchedulerApp()
    app.mainloop()