# 🎨 Draw & Guess AI

An interactive AI-powered drawing game where you draw in the air using your **webcam + index finger**, and Claude AI guesses what you drew!

## ✨ Features

- 🖐 **Real-time hand tracking** with MediaPipe (no touch required!)
- 🤖 **AI-powered guessing** using Claude Vision (claude-sonnet-4)
- 🎮 **Challenge Mode** — race the clock with random words
- ⚡ **Real-time predictions** every 5 seconds while drawing
- 🏆 **Score system** for correct guesses
- 🎨 **Brush size & color controls**
- 🩷 **Beautiful pink/blue UI** with animations

---

## 🚀 Quick Start

### 1. Prerequisites
- Python 3.9+
- Webcam connected
- Internet connection (for Claude API)

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set your Anthropic API key

The app calls the Anthropic API directly from the browser. When you open the app, the API requests are made using the key embedded in the Claude.ai session (when running inside Claude artifacts), OR you can pass it via header.

**For local standalone use**, open `templates/index.html` and add your API key to the fetch call:

```javascript
headers: {
  'Content-Type': 'application/json',
  'x-api-key': 'YOUR_ANTHROPIC_API_KEY',  // add this
  'anthropic-version': '2023-06-01'        // add this
}
```

### 4. Run the app

```bash
python app.py
```

### 5. Open in browser

```
http://localhost:5000
```

---

## 🖐 How to Draw

| Action | Gesture |
|--------|---------|
| **Start drawing** | Raise index finger up |
| **Stop/lift pen** | Pinch index + thumb together |
| **Move cursor** | Move hand around |
| **Erase** | Click 🗑️ Clear button |

---

## 🎮 Game Modes

### Free Draw
- Draw anything you like
- Hit **🔍 Guess!** to see what AI thinks
- Top 3 predictions with confidence bars

### Real-time Mode  
- Toggle **⚡ Real-time** button
- AI guesses automatically every 5 seconds as you draw

### Challenge Mode
- Hit **▶ Start** to get a random word
- Draw it in **30 seconds**
- AI scores your drawing — +15 points if correct!
- Hit **🔀 New Word** for a different challenge

---

## 🛠 Tech Stack

| Component | Technology |
|-----------|-----------|
| Backend | Flask (Python) |
| Hand Tracking | MediaPipe Hands |
| Video Processing | OpenCV |
| AI Inference | Claude Vision (claude-sonnet-4) |
| Frontend | HTML5 / CSS3 / Vanilla JS |
| Fonts | Fredoka One + Nunito (Google Fonts) |

---

## 📁 Project Structure

```
draw_guess_ai/
├── app.py              # Flask backend + MediaPipe processing
├── requirements.txt    # Python dependencies
├── README.md
└── templates/
    └── index.html      # Full frontend (UI + Claude API calls)
```

---

## 🎨 Drawing Tips

- Use good lighting so MediaPipe can see your hand clearly
- Keep your hand 30-60cm from the camera
- Draw slowly and deliberately for best results
- Use the pinch gesture to lift your pen between strokes
- Try simple shapes first: circles, squares, stick figures

---

## 🐛 Troubleshooting

**Camera not showing?**
- Make sure no other app is using your webcam
- Try refreshing the page
- Check browser permissions for camera access

**AI not guessing?**
- Ensure you have internet access
- Check browser console for API errors
- Make sure you've drawn something visible

**Hand not detected?**
- Improve lighting
- Keep hand fully visible in frame
- Try slower, more deliberate movements
