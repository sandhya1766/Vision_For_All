# 👁️ Vision For All — AI-Powered Braille Recognition System

> An intelligent accessibility assistant that reads physical Braille using computer vision,
> converts it to English text, and speaks it aloud — helping visually impaired users and
> non-Braille readers alike.

---

## 🎯 Problem Statement
Physical Braille can only be read by those trained in it. This project bridges that gap using
AI, making Braille universally accessible.

## ✨ Features
- 📷 **Real-Time Camera Input** — Webcam or uploaded image
- 🤖 **YOLOv8 Braille Detection** — Trained to detect Braille cells
- 🔤 **Dot Pattern Recognition** — 6-bit binary mapping to letters
- ✅ **AI Error Correction** — Gemini API fixes recognition errors
- 🌐 **Multi-Language Translation** — English → Hindi (and more)
- 🔊 **Text-to-Speech** — Speaks the output aloud
- 📚 **Braille Learning Mode** — Interactive Braille alphabet chart
- 🌙 **Offline Ready** — Core detection works without internet

## 🏗️ Architecture
```
Camera / Image
      ↓
OpenCV Preprocessing
      ↓
YOLOv8 Cell Detection
      ↓
6-bit Dot Pattern Recognition
      ↓
Braille → English Mapping
      ↓
Gemini AI Error Correction
      ↓
Translation + Speech Output
```

## 🛠️ Tech Stack
| Component  | Technology              |
|------------|-------------------------|
| UI         | Streamlit               |
| CV         | OpenCV                  |
| Detection  | YOLOv8 (Ultralytics)    |
| AI         | Gemini API              |
| Speech     | gTTS / pyttsx3          |
| Translation| googletrans             |
| Language   | Python 3.10+            |

## 🚀 Setup & Run

### 1. Clone the repo
```bash
git clone https://github.com/yourusername/vision_for_all_project.git
cd vision_for_all_project
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add your Gemini API key
```bash
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

### 4. Train the model (or use pretrained weights)
```bash
python training/train.py
cp results/braille_yolo_v1/weights/best.pt models/best.pt
```

### 5. Run the app
```bash
streamlit run app/streamlit_app.py
```

## 📂 Dataset
- Source: [Roboflow Braille Universe](https://universe.roboflow.com/)
- Classes: `braille_cell`
- Annotations: YOLO format
- Place images in `dataset/images/train/` and `dataset/images/val/`
- Place labels in `dataset/labels/train/` and `dataset/labels/val/`

## 📊 Training Results
See `results/` folder for:
- Confusion matrix
- Accuracy/loss graphs
- Training metrics

## 🎬 Demo
See `demo/demo_video_link.txt`

## 👥 Impact
This project serves:
- **Blind/visually impaired users** — read Braille content via speech
- **Teachers & parents** — understand student Braille work
- **Schools** — make Braille education more accessible

## 📄 License
MIT License
