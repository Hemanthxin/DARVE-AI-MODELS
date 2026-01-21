# 🕉️ DARVE AI – Daily Authentic Ritual Verification Engine

DARVE (Daily Authentic Ritual Verification Engine) is an end-to-end AI system that verifies whether a temple’s daily pooja (ritual) has been genuinely performed using **computer vision, deep learning, and multi-signal verification logic**.

This project combines **YOLO object detection**, **Vision Transformer (ViT)** classification, and **Siamese neural networks**, exposed through a **FastAPI backend** and deployed on **Hugging Face Spaces**.

---

## 🔥 Problem Statement

Temple rituals often require **daily verification**, but current systems are:
- Manual
- Trust-based
- Easily manipulated (reused photos, staged images)

DARVE AI solves this by automatically verifying:
- Presence of ritual objects
- Whether the ritual is *actively happening*
- Whether images are fresh (not reused)

---

## 🧠 AI Models Used

DARVE uses **three independent AI models** whose outputs are merged into a final decision.

---

## 1️⃣ YOLOv8 – Ritual Object Detection

### Purpose
Detects physical pooja objects such as:
- Lamp / Diya
- Incense
- Flowers

### Model Details
- Architecture: **YOLOv8**
- Framework: **PyTorch + Ultralytics**
- Task: Object Detection

### Training
- Dataset: Custom temple pooja images
- Labels: `lamp`, `lamp_lit`, `incense`, `flowers`
- Training Platform: **Google Colab (GPU)**
- Output File: `best.pt`

### Runtime Output
- Object score
- Active pooja score
- Reasons if objects are missing

---

## 2️⃣ Vision Transformer (ViT) – Ritual State Classification

### Purpose
Classifies whether the ritual is **actively happening** (lamp ON vs OFF).

### Model Details
- Architecture: **Vision Transformer (ViT)**
- Framework: **Hugging Face Transformers**
- Task: Image Classification

### Training
- Fine-tuned from pretrained ViT
- Dataset:
  - Lamp ON images
  - Lamp OFF images
- Labels:
  - `0` → Ritual inactive
  - `1` → Ritual active
- Training Platform: **Google Colab**

### Output
- Probability score between `0.0 – 1.0`

---

## 3️⃣ Siamese CNN – Scene Consistency Verification

### Purpose
Detects **image reuse or fraud** by comparing:
- Today’s image
- Yesterday’s image

### Model Details
- Architecture: **Siamese Neural Network**
- Framework: **PyTorch**
- Loss Function: Contrastive Loss

### Training
- Positive pairs: Same-day ritual images
- Negative pairs: Different days / reused images

### Output
- Scene similarity score
- High similarity → suspicious reuse

---

## 🧮 DARVE Decision Engine

All model outputs are combined using a **weighted confidence system**.

### Inputs
- Object detection score
- Active pooja score
- ViT ritual confidence
- Scene similarity score

### Output Example
```json
{
  "status": "VERIFIED",
  "confidence": 0.92,
  "reasons": []
}
