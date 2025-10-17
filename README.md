# 🔥 FlameGuard - AI Fire Prediction App

AI-powered fire risk prediction system with modern UI/UX design.

## ✨ Features

- **5 Simple Inputs**: Location, Temperature, Humidity, Wind Speed, Rain
- **AI Prediction**: RandomForest model with 200 trees
- **Modern UI**: Next-level design with animations
- **GPS Integration**: Auto-location detection
- **Real-time FWI**: Canadian Fire Weather Index calculations

## 🚀 Quick Start

```bash
pip install -r requirements.txt
python flameguard_flask_app_fixed.py
```

Visit: `http://127.0.0.1:5000`

## 📁 Files

- `flameguard_flask_app_fixed.py` - Main Flask app
- `fwi_calculator.py` - Fire Weather Index calculations
- `flameguard_model.pkl` - Trained RandomForest model
- `requirements.txt` - Dependencies

## 🎯 Model

- **Type**: RandomForestClassifier
- **Features**: 12 (auto-calculated from 5 inputs)
- **Estimators**: 200 trees
- **Accuracy**: 80-95% (typical range)

## 🌐 API

```bash
POST /api/predict
{
  "features": [X, Y, month, day, FFMC, DMC, DC, ISI, temp, RH, wind, rain]
}
```

## 🔧 Tech Stack

- Flask
- scikit-learn
- pandas
- Modern CSS/JS