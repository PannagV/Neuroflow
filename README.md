# 🧠 Adaptive Study Scheduler - Smart Calendar

An intelligent application that uses reinforcement learning to adaptively schedule study tasks based on your chronotype and energy levels, featuring a beautiful and professional GUI.

## ✨ Features

- **AI-Powered Scheduling**: Reinforcement learning agent learns your optimal study patterns
- **Professional GUI**: Modern tabbed interface with light background and dark accent theme
- **Real-time Learning**: Agent adapts based on your feedback after each session
- **Q-Table Visualization**: View the AI's learning progress in real-time
- **Automatic Time Detection**: App automatically detects current time of day
- **Energy Scale**: Rate your energy on a 1-10 scale for precise feedback
- **User-Friendly Feedback**: Easy-to-use buttons for providing session outcomes

## 🎯 How to Use

1. **Launch the App**: Run `python app.py`
2. **Check Time**: The app automatically detects your current time of day (or refresh if needed)
3. **Rate Energy**: Use the slider to rate your current energy level (1-10)
4. **Get AI Suggestion**: Click "🎯 Get AI Suggestion" for personalized recommendations
5. **Take Action**: Follow the recommended study action or break
6. **Provide Feedback**: Rate your session outcome to help the AI learn
7. **Monitor Progress**: Switch to the Q-Table tab to see how the AI is learning

## 🧮 RL Implementation

- **States**: 30 combinations (3 times × 10 energy levels)
- **Actions**: Study Heavy, Study Light, Take Break
- **Rewards**: +10 (heavy success), +5 (light success), -10 (burnout)
- **Algorithm**: Q-learning from scratch (no external libraries)

## 🎨 Design

- **Theme**: Light background (#ffffff) with dark accent (#2c3e50)
- **Typography**: Segoe UI font family
- **Layout**: Responsive tabbed interface
- **Visual Elements**: Emojis and color-coded feedback

## 📁 Files

- `rl_agent.py`: Core reinforcement learning implementation
- `app.py`: Professional GUI application with Tkinter/ttk
- `README.md`: This documentation

## 🚀 Getting Started

```bash
# Ensure Python environment is set up
python app.py
```

The AI starts with no knowledge and learns from your interactions to become increasingly accurate at suggesting productive study times!