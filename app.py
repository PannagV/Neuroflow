import customtkinter as ctk
import tkinter as tk
from tkinter import messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import math
from datetime import datetime, timedelta
import random

# --- THEME CONFIGURATION ---
THEME = {
    "bg_main":     "#0f172a",  # Slate 900
    "bg_card":     "#1e293b",  # Slate 800
    "bg_sidebar":  "#020617",  # Slate 950
    "accent":      "#6366f1",  # Indigo 500
    "accent_hover":"#4f46e5",  # Indigo 600
    "success":     "#10b981",  # Emerald 500
    "warning":     "#f59e0b",  # Amber 500
    "danger":      "#ef4444",  # Red 500
    "text_main":   "#f8fafc",  # Slate 50
    "text_dim":    "#94a3b8",  # Slate 400
}

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("dark-blue")

# --- PART 1: LOGIC CORE ---
class AdvancedRLAgent:
    def __init__(self):
        self.filename_q = "brain_qtable.npy"
        self.filename_log = "brain_history.csv"
        self.state_shape = (2, 3, 5, 2)
        self.actions = ["Deep Focus 🧠", "Light Admin 📧", "Creative Flow 🎨", "Recharge 🔋"]
        self.num_actions = len(self.actions)
        
        self.lr = 0.1
        self.gamma = 0.9
        self.epsilon = 0.2
        self.epsilon_decay = 0.995
        
        self.load_data()

    def get_state_idx(self, day_type, time_idx, energy_raw, urgency):
        e_idx = min(4, max(0, (energy_raw - 1) // 2))
        return (day_type, time_idx, e_idx, urgency)

    def load_data(self):
        # 1. Load Q-Table
        if os.path.exists(self.filename_q):
            self.q_table = np.load(self.filename_q)
        else:
            self.q_table = np.random.uniform(low=0.0, high=0.1, size=self.state_shape + (self.num_actions,))
            
        # 2. Load History (or Generate Sample Data if empty)
        if os.path.exists(self.filename_log):
            self.history = pd.read_csv(self.filename_log)
        else:
            print("generating sample data...")
            self.history = pd.DataFrame(columns=["timestamp", "task", "day", "time", "energy", "urgency", "action", "reward", "focus_score", "duration"])
            self.generate_sample_data()

    def generate_sample_data(self):
        """Generates 50 fake sessions so the user has graphs to look at immediately."""
        tasks = ["Math Homework", "Report Writing", "Email Triage", "Python Coding", "Reading"]
        data = []
        
        for _ in range(50):
            # Randomize context
            d = random.randint(0, 1) # Day type
            t = random.randint(0, 2) # Time
            e = random.randint(0, 4) # Energy (0-4 scale)
            u = random.randint(0, 1) # Urgency
            
            # Pick a random action
            a = random.randint(0, 3)
            
            # Simulate a "Smart" Reward (Fake Correlation)
            # High Energy (3-4) + Focus (0) = High Reward
            # Low Energy (0-1) + Focus (0) = Low Reward
            base_score = random.uniform(5, 10)
            if e < 2 and a == 0: base_score -= 5 # Punishment for focus when tired
            if e > 3 and a == 0: base_score += 5 # Reward for focus when energetic
            
            focus_score = max(1, min(5, int(base_score / 3)))
            duration = random.randint(15, 60)
            
            # Construct row
            row = {
                "timestamp": (datetime.now() - timedelta(days=random.randint(0, 30))).strftime("%Y-%m-%d %H:%M"),
                "task": random.choice(tasks),
                "day": d, "time": t, "energy": e, "urgency": u,
                "action": self.actions[a],
                "reward": round(base_score, 2),
                "focus_score": focus_score,
                "duration": duration
            }
            data.append(row)
            
        self.history = pd.DataFrame(data)
        self.save_data()

    def save_data(self):
        np.save(self.filename_q, self.q_table)
        self.history.to_csv(self.filename_log, index=False)

    def choose_action(self, state_tuple):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.num_actions)
        return np.argmax(self.q_table[state_tuple])

    def get_queue_plan(self, current_time_idx, current_day_type, energy_raw, urgency):
        plan = []
        t, d, e = current_time_idx, current_day_type, energy_raw
        for _ in range(3):
            state = self.get_state_idx(d, t, e, urgency)
            best_action = np.argmax(self.q_table[state])
            time_str = ["Morning", "Afternoon", "Evening"][t]
            action_str = self.actions[best_action]
            plan.append((time_str, action_str))
            t += 1
            if t > 2:
                t = 0; d = 0 
        return plan

    def update_with_shaping(self, state_tuple, action, base_reward, duration_min, focus_score, next_state_tuple):
        duration_factor = 1.0
        if action == 0: duration_factor = min(2.0, duration_min / 45.0)
        quality_factor = focus_score / 3.0
        shaped_reward = base_reward * duration_factor * quality_factor
        
        old_q = self.q_table[state_tuple][action]
        next_max = np.max(self.q_table[next_state_tuple])
        new_q = old_q + self.lr * (shaped_reward + self.gamma * next_max - old_q)
        self.q_table[state_tuple][action] = new_q
        self.epsilon = max(0.05, self.epsilon * self.epsilon_decay)
        return shaped_reward

    def log_session(self, task_name, state_data, action, reward, focus, duration):
        new_row = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "task": task_name,
            "day": state_data[0], "time": state_data[1], "energy": state_data[2], "urgency": state_data[3],
            "action": self.actions[action],
            "reward": round(reward, 2),
            "focus_score": focus,
            "duration": round(duration, 1)
        }
        self.history = pd.concat([self.history, pd.DataFrame([new_row])], ignore_index=True)
        self.save_data()

# --- PART 2: CUSTOM UI WIDGETS ---

class AnalogClock(tk.Canvas):
    """A custom drawn analog clock using Tkinter Canvas"""
    def __init__(self, master, size=200, bg=THEME['bg_card']):
        super().__init__(master, width=size, height=size, bg=bg, highlightthickness=0)
        self.size = size
        self.center = size // 2
        self.radius = size // 2 - 10
        self.seconds = 0
        self.running = False
        self.draw_face()

    def draw_face(self):
        # Outer rim
        self.create_oval(10, 10, self.size-10, self.size-10, outline=THEME['text_dim'], width=2)
        # Ticks
        for i in range(12):
            angle = math.radians(i * 30 - 90)
            x1 = self.center + (self.radius - 15) * math.cos(angle)
            y1 = self.center + (self.radius - 15) * math.sin(angle)
            x2 = self.center + self.radius * math.cos(angle)
            y2 = self.center + self.radius * math.sin(angle)
            self.create_line(x1, y1, x2, y2, fill=THEME['text_dim'], width=2)

    def start(self):
        self.running = True
        self.seconds = 0
        self.animate()

    def stop(self):
        self.running = False

    def animate(self):
        if not self.running: return
        self.delete("hands") # Clear previous hands
        
        # Second Hand Math
        # A full circle is 60 seconds. 
        # angle = (seconds % 60) * 6 degrees
        sec_angle = math.radians((self.seconds % 60) * 6 - 90)
        sx = self.center + (self.radius - 20) * math.cos(sec_angle)
        sy = self.center + (self.radius - 20) * math.sin(sec_angle)
        
        # Minute Hand Math (approximated for demo smoothness)
        min_angle = math.radians((self.seconds // 60) * 6 - 90)
        mx = self.center + (self.radius - 40) * math.cos(min_angle)
        my = self.center + (self.radius - 40) * math.sin(min_angle)

        # Draw Hands
        self.create_line(self.center, self.center, mx, my, fill=THEME['text_main'], width=3, tags="hands")
        self.create_line(self.center, self.center, sx, sy, fill=THEME['accent'], width=2, tags="hands")
        self.create_oval(self.center-4, self.center-4, self.center+4, self.center+4, fill=THEME['accent'], tags="hands")
        
        # Digital Overlay
        mins, secs = divmod(self.seconds, 60)
        hours, mins = divmod(mins, 60)
        time_str = f"{hours:02}:{mins:02}:{secs:02}"
        self.create_text(self.center, self.center + 40, text=time_str, fill="white", font=("Consolas", 12, "bold"), tags="hands")

        self.seconds += 1
        self.after(1000, self.animate)

class TodoItem(ctk.CTkFrame):
    def __init__(self, master, text, delete_callback):
        super().__init__(master, fg_color="transparent")
        self.text = text
        self.delete_callback = delete_callback
        self.var = ctk.IntVar()
        
        self.cb = ctk.CTkCheckBox(self, text=text, variable=self.var, command=self.on_click,
                                font=("Segoe UI", 11), border_color=THEME['text_dim'])
        self.cb.pack(side="left", anchor="w")
        
        self.btn_del = ctk.CTkButton(self, text="×", width=20, height=20, fg_color="transparent", 
                                   text_color=THEME['danger'], hover_color=THEME['bg_card'],
                                   font=("Arial", 14, "bold"), command=lambda: delete_callback(self))
        self.btn_del.pack(side="right")

    def on_click(self):
        if self.var.get() == 1:
            self.cb.configure(font=("Segoe UI", 11, "overstrike"), text_color="gray")
        else:
            self.cb.configure(font=("Segoe UI", 11, "normal"), text_color=THEME['text_main'])

class MetricCard(ctk.CTkFrame):
    def __init__(self, master, title, value, icon, color=THEME['accent']):
        super().__init__(master, fg_color=THEME['bg_card'], corner_radius=12)
        ctk.CTkLabel(self, text=icon, font=("Segoe UI", 24)).pack(side="left", padx=(15, 10))
        f = ctk.CTkFrame(self, fg_color="transparent")
        f.pack(side="left", pady=10)
        ctk.CTkLabel(f, text=title.upper(), font=("Segoe UI", 10, "bold"), text_color=THEME['text_dim']).pack(anchor="w")
        self.value_lbl = ctk.CTkLabel(f, text=value, font=("Segoe UI", 18, "bold"), text_color=color)
        self.value_lbl.pack(anchor="w")

class ToastNotification(ctk.CTkFrame):
    def __init__(self, master, message, color=THEME['success']):
        super().__init__(master, fg_color=color, corner_radius=20)
        ctk.CTkLabel(self, text=message, font=("Segoe UI", 13, "bold"), text_color="white").pack(padx=20, pady=8)
    def show(self):
        self.place(relx=0.5, rely=0.9, anchor="s")
        self.after(3000, self.destroy)

# --- PART 3: MAIN APPLICATION ---

class NeuroFlowApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("NeuroFlow Ultimate")
        self.geometry("1300x850")
        self.configure(fg_color=THEME['bg_main'])
        
        self.agent = AdvancedRLAgent()
        
        self.current_state_tuple = None
        self.suggested_action_idx = None
        self.current_task_name = ""
        
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        
        self.setup_sidebar()
        self.setup_main_area()
        self.update_streak_display()

    def setup_sidebar(self):
        self.sidebar = ctk.CTkFrame(self, width=280, corner_radius=0, fg_color=THEME['bg_sidebar'])
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)
        
        # Logo
        logo = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        logo.pack(pady=(30, 10))
        ctk.CTkLabel(logo, text="⚡", font=("Segoe UI", 32)).pack()
        ctk.CTkLabel(logo, text="NEUROFLOW", font=("Segoe UI", 16, "bold"), text_color="white").pack()
        
        # --- NEW: TO-DO LIST SECTION ---
        ctk.CTkLabel(self.sidebar, text="QUICK TASKS", font=("Segoe UI", 10, "bold"), text_color=THEME['text_dim']).pack(anchor="w", padx=20, pady=(30, 5))
        
        # Entry Area
        entry_row = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        entry_row.pack(fill="x", padx=15)
        self.todo_entry = ctk.CTkEntry(entry_row, placeholder_text="Add item...", height=30, font=("Segoe UI", 11))
        self.todo_entry.pack(side="left", fill="x", expand=True)
        self.todo_entry.bind("<Return>", self.add_todo_item)
        ctk.CTkButton(entry_row, text="+", width=30, height=30, fg_color=THEME['accent'], command=self.add_todo_item).pack(side="left", padx=(5,0))
        
        # Scrollable List
        self.todo_list_frame = ctk.CTkScrollableFrame(self.sidebar, fg_color="transparent", height=200)
        self.todo_list_frame.pack(fill="x", padx=10, pady=10)
        
        # --- Queue ---
        ctk.CTkLabel(self.sidebar, text="PREDICTED FLOW", font=("Segoe UI", 10, "bold"), text_color=THEME['text_dim']).pack(anchor="w", padx=20, pady=(20, 5))
        self.lbl_queue = ctk.CTkLabel(self.sidebar, text="-- No Plan --", font=("Consolas", 11), text_color=THEME['text_dim'], justify="left")
        self.lbl_queue.pack(padx=20, anchor="w")

    def add_todo_item(self, event=None):
        text = self.todo_entry.get().strip()
        if text:
            item = TodoItem(self.todo_list_frame, text, self.delete_todo_item)
            item.pack(fill="x", pady=2)
            self.todo_entry.delete(0, "end")

    def delete_todo_item(self, item_widget):
        item_widget.destroy()

    def setup_main_area(self):
        self.tabview = ctk.CTkTabview(self, fg_color="transparent", 
                                      segmented_button_fg_color=THEME['bg_card'],
                                      segmented_button_selected_color=THEME['accent'],
                                      segmented_button_unselected_color=THEME['bg_sidebar'],
                                      text_color=THEME['text_dim'])
        self.tabview.grid(row=0, column=1, sticky="nsew", padx=30, pady=20)
        self.tab_focus = self.tabview.add("   TRACKER   ")
        self.tab_analytics = self.tabview.add("   ANALYTICS   ")
        
        self.build_focus_view()
        self.build_analytics_view()

    def build_focus_view(self):
        # Stats
        stats = ctk.CTkFrame(self.tab_focus, fg_color="transparent")
        stats.pack(fill="x", pady=(10, 20))
        self.card_streak = MetricCard(stats, "Streak", "0 Days", "🔥", THEME['warning'])
        self.card_streak.pack(side="left", fill="x", expand=True, padx=(0, 10))
        self.card_xp = MetricCard(stats, "Sessions", "0", "💠", THEME['accent'])
        self.card_xp.pack(side="left", fill="x", expand=True, padx=(10, 0))

        # Content Card
        self.main_card = ctk.CTkFrame(self.tab_focus, fg_color=THEME['bg_card'], corner_radius=15)
        self.main_card.pack(fill="both", expand=True, pady=(0, 20))
        
        # --- PHASE 1: INPUT ---
        self.input_frame = ctk.CTkFrame(self.main_card, fg_color="transparent")
        self.input_frame.pack(fill="both", expand=True, padx=40, pady=30)
        
        ctk.CTkLabel(self.input_frame, text="Active Task", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        self.entry_task = ctk.CTkEntry(self.input_frame, placeholder_text="What are you doing?", height=40)
        self.entry_task.pack(fill="x", pady=(5, 20))
        
        # --- NEW: Energy Caption Logic ---
        header_row = ctk.CTkFrame(self.input_frame, fg_color="transparent")
        header_row.pack(fill="x")
        ctk.CTkLabel(header_row, text="Energy Level", font=("Segoe UI", 12, "bold")).pack(side="left")
        self.lbl_energy_caption = ctk.CTkLabel(header_row, text="5 - Neutral", font=("Segoe UI", 12), text_color=THEME['accent'])
        self.lbl_energy_caption.pack(side="right")
        
        self.slider_energy = ctk.CTkSlider(self.input_frame, from_=1, to=10, number_of_steps=9, command=self.update_energy_caption)
        self.slider_energy.set(5)
        self.slider_energy.pack(fill="x", pady=(10, 25))
        
        self.switch_urgency = ctk.CTkSwitch(self.input_frame, text="High Urgency Mode", progress_color=THEME['danger'])
        self.switch_urgency.pack(anchor="w")
        
        ctk.CTkButton(self.input_frame, text="OPTIMIZE & START", height=50, fg_color=THEME['accent'], 
                      font=("Segoe UI", 14, "bold"), command=self.start_timer_phase).pack(fill="x", pady=(30, 0))

        # --- PHASE 2: CLOCK TIMER ---
        self.timer_frame = ctk.CTkFrame(self.main_card, fg_color="transparent")
        self.lbl_timer_action = ctk.CTkLabel(self.timer_frame, text="...", font=("Segoe UI", 22, "bold"), text_color="white")
        self.lbl_timer_action.pack(pady=(30, 5))
        self.lbl_timer_task = ctk.CTkLabel(self.timer_frame, text="...", font=("Segoe UI", 14), text_color=THEME['text_dim'])
        self.lbl_timer_task.pack(pady=(0, 20))
        
        # New Analog Clock Widget
        self.clock_widget = AnalogClock(self.timer_frame, size=220, bg=THEME['bg_card'])
        self.clock_widget.pack(pady=10)
        
        ctl_row = ctk.CTkFrame(self.timer_frame, fg_color="transparent")
        ctl_row.pack(pady=30)
        self.btn_finish = ctk.CTkButton(ctl_row, text="FINISH SESSION", width=180, height=40, fg_color=THEME['danger'], command=self.end_timer_phase)
        self.btn_finish.pack()

        # --- PHASE 3: FEEDBACK ---
        self.feedback_frame = ctk.CTkFrame(self.main_card, fg_color="transparent")
        ctk.CTkLabel(self.feedback_frame, text="SESSION COMPLETE", font=("Segoe UI", 16, "bold"), text_color=THEME['success']).pack(pady=(40, 20))
        
        ctk.CTkLabel(self.feedback_frame, text="Focus Quality (1-5)", font=("Segoe UI", 12)).pack()
        self.slider_focus = ctk.CTkSlider(self.feedback_frame, from_=1, to=5, number_of_steps=4)
        self.slider_focus.set(3)
        self.slider_focus.pack(pady=10)
        
        fb_row = ctk.CTkFrame(self.feedback_frame, fg_color="transparent")
        fb_row.pack(pady=30)
        ctk.CTkButton(fb_row, text="Productive (+)", fg_color=THEME['success'], width=100, command=lambda: self.submit_feedback(10)).pack(side="left", padx=5)
        ctk.CTkButton(fb_row, text="Neutral", fg_color=THEME['bg_sidebar'], width=100, command=lambda: self.submit_feedback(5)).pack(side="left", padx=5)
        ctk.CTkButton(fb_row, text="Distracted (-)", fg_color=THEME['danger'], width=100, command=lambda: self.submit_feedback(-10)).pack(side="left", padx=5)

    def update_energy_caption(self, value):
        val = int(value)
        captions = {
            1: "Exhausted 😴", 2: "Very Low 🔋", 3: "Low ☁️", 4: "Groggy ☕", 
            5: "Neutral 😐", 6: "Okay 🙂", 7: "Good 🌤️", 8: "High ⚡", 
            9: "Very High 🚀", 10: "Unstoppable 🔥"
        }
        self.lbl_energy_caption.configure(text=f"{val} - {captions.get(val, '')}")

    def build_analytics_view(self):
        self.plot_container = ctk.CTkFrame(self.tab_analytics, fg_color="transparent")
        self.plot_container.pack(fill="both", expand=True)
        self.plot_analytics()

    # --- FLOW LOGIC ---
    def start_timer_phase(self):
        task = self.entry_task.get().strip() or "Untitled Task"
        self.current_task_name = task
        
        # RL Decision
        now = datetime.now()
        day_type = 1 if now.weekday() >= 5 else 0
        h = now.hour
        time_idx = 0 if h < 12 else (1 if h < 18 else 2)
        energy = int(self.slider_energy.get())
        urgency = 1 if self.switch_urgency.get() == 1 else 0
        
        self.current_state_tuple = self.agent.get_state_idx(day_type, time_idx, energy, urgency)
        action_idx = self.agent.choose_action(self.current_state_tuple)
        self.suggested_action_idx = action_idx
        
        # Switch View
        self.input_frame.pack_forget()
        self.timer_frame.pack(fill="both", expand=True)
        
        self.lbl_timer_action.configure(text=self.agent.actions[action_idx])
        self.lbl_timer_task.configure(text=task)
        self.update_sidebar_queue(time_idx, day_type, energy, urgency)
        
        # Start Clock
        self.clock_widget.start()

    def end_timer_phase(self):
        self.clock_widget.stop()
        self.timer_frame.pack_forget()
        self.feedback_frame.pack(fill="both", expand=True)

    def submit_feedback(self, base_reward):
        duration_mins = self.clock_widget.seconds / 60.0
        focus = self.slider_focus.get()
        
        d, t, e, u = self.current_state_tuple
        next_t = (t + 1) % 3
        
        final_reward = self.agent.update_with_shaping(self.current_state_tuple, self.suggested_action_idx, base_reward, duration_mins, focus, (d, next_t, e, u))
        self.agent.log_session(self.current_task_name, [d, t, e, u], self.suggested_action_idx, final_reward, focus, duration_mins)
        
        # Reset
        self.feedback_frame.pack_forget()
        self.entry_task.delete(0, 'end')
        self.input_frame.pack(fill="both", expand=True, padx=40, pady=30)
        
        ToastNotification(self, f"Logged! Reward: {final_reward:.1f}").show()
        self.update_streak_display()
        self.plot_analytics()

    def update_sidebar_queue(self, t, d, e, u):
        plan = self.agent.get_queue_plan(t, d, e, u)
        txt = ""
        for i, (slot, act) in enumerate(plan):
            txt += f"{i+1}. {slot}\n   {act}\n\n"
        self.lbl_queue.configure(text=txt)

    def update_streak_display(self):
        if self.agent.history.empty:
            self.card_streak.value_lbl.configure(text="0 Days")
            self.card_xp.value_lbl.configure(text="0")
            return
        count = len(self.agent.history)
        self.card_xp.value_lbl.configure(text=str(count))
        df = self.agent.history.copy()
        df['date'] = pd.to_datetime(df['timestamp']).dt.date
        unique_days = len(df['date'].unique())
        self.card_streak.value_lbl.configure(text=f"{unique_days} Days")

    def plot_analytics(self):
        for w in self.plot_container.winfo_children(): w.destroy()
        if self.agent.history.empty: return

        plt.style.use('dark_background')
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), facecolor=THEME['bg_main'])
        
        # Pie
        counts = self.agent.history['action'].value_counts()
        ax1.pie(counts, autopct='%1.1f%%', colors=[THEME['accent'], THEME['success'], THEME['warning'], THEME['danger']], wedgeprops={'edgecolor':THEME['bg_main']})
        ax1.set_title("Habit Breakdown", color="white", fontsize=10)
        
        # Bar
        avg = self.agent.history.groupby('time')['focus_score'].mean()
        lbls = [["Mrng","Aftn","Eve"][i] for i in avg.index]
        ax2.bar(lbls, avg.values, color=THEME['accent_hover'])
        ax2.set_title("Avg Focus Score", color="white", fontsize=10)
        ax2.set_ylim(0, 5)
        
        for ax in [ax1, ax2]:
            ax.set_facecolor(THEME['bg_main'])
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['bottom'].set_color(THEME['bg_card'])
            ax.spines['left'].set_color(THEME['bg_card'])

        canvas = FigureCanvasTkAgg(fig, master=self.plot_container)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

if __name__ == "__main__":
    app = NeuroFlowApp()
    app.mainloop()