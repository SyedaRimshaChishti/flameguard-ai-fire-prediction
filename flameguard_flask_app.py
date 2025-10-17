from flask import Flask, request, render_template_string, jsonify
import joblib
import pandas as pd
import os
from datetime import datetime
from fwi_calculator import calculate_ffmc, calculate_dmc, calculate_dc, calculate_isi

app = Flask(__name__)

MODEL_PATH = 'flameguard_model.pkl'
FEATURE_ORDER = ['X','Y','month','day','FFMC','DMC','DC','ISI','temp','RH','wind','rain']

# Load model if available
model = None
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    print("Model loaded")
else:
    print("Model file not found! Place flameguard_model.pkl here.")

INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>FlameGuard - AI Fire Prediction</title>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
        
        * { margin:0; padding:0; box-sizing:border-box; }
        
        body {
            font-family:'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            min-height:100vh; background:#0a0a0f; color:#ffffff;
            display:flex; flex-direction:column; align-items:center;
            padding:1rem; position:relative; overflow-x:hidden;
            background-image: 
                radial-gradient(circle at 25% 25%, rgba(255, 107, 107, 0.1) 0%, transparent 50%),
                radial-gradient(circle at 75% 75%, rgba(124, 63, 169, 0.1) 0%, transparent 50%),
                radial-gradient(circle at 50% 50%, rgba(54, 80, 191, 0.05) 0%, transparent 50%);
        }
        
        .floating-particles {
            position:fixed; top:0; left:0; width:100%; height:100%; z-index:-1;
            pointer-events:none;
        }
        
        .particle {
            position:absolute; width:2px; height:2px; background:#fff;
            border-radius:50%; opacity:0.3;
            animation:float 20s infinite linear;
        }
        
        @keyframes float {
            0% { transform:translateY(100vh) rotate(0deg); opacity:0; }
            10% { opacity:0.3; }
            90% { opacity:0.3; }
            100% { transform:translateY(-100px) rotate(360deg); opacity:0; }
        }
        
        .container {
            max-width:480px; width:100%; 
            background:rgba(15,15,25,0.8);
            backdrop-filter:blur(20px); border-radius:24px; padding:2rem;
            box-shadow:0 20px 40px rgba(0,0,0,0.3), 0 0 0 1px rgba(255,255,255,0.1);
            margin-top:2rem; position:relative;
            animation:slideUp 0.8s ease-out;
        }
        
        @keyframes slideUp {
            from { opacity:0; transform:translateY(30px); }
            to { opacity:1; transform:translateY(0); }
        }
        
        .header {
            text-align:center; margin-bottom:2rem;
        }
        
        .logo {
            font-size:4rem; margin-bottom:0.5rem;
            background:linear-gradient(135deg, #ff6b6b, #ffa36c, #ff6b6b);
            background-size:200% 200%; animation:gradientShift 3s ease-in-out infinite;
            -webkit-background-clip:text; color:transparent;
            filter:drop-shadow(0 0 20px rgba(255,107,107,0.5));
        }
        
        @keyframes gradientShift {
            0%, 100% { background-position:0% 50%; }
            50% { background-position:100% 50%; }
        }
        
        h1 {
            font-size:1.8rem; font-weight:700; margin-bottom:0.5rem;
            background:linear-gradient(135deg, #ffffff, #e0e0ff);
            -webkit-background-clip:text; color:transparent;
            letter-spacing:-0.02em;
        }
        
        .subtitle {
            color:#a0a0e0; font-size:0.95rem; font-weight:400;
            margin-bottom:1rem; opacity:0.8;
        }
        
        .form-group {
            margin-bottom:1.5rem; position:relative;
        }
        
        .input-container {
            position:relative; display:flex; align-items:stretch; gap:0.75rem;
        }
        
        label {
            display:block; margin-bottom:0.75rem; font-weight:500;
            color:#e0e0ff; font-size:0.9rem; letter-spacing:0.01em;
        }
        
        input[type="text"], input[type="number"] {
            flex:1; padding:1rem 1.25rem; border:1.5px solid rgba(255,255,255,0.1);
            border-radius:16px; background:rgba(255,255,255,0.05);
            color:#ffffff; font-size:1rem; font-weight:400;
            transition:all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            backdrop-filter:blur(10px);
        }
        
        input[type="text"]:focus, input[type="number"]:focus {
            outline:none; border-color:rgba(255,107,107,0.6);
            background:rgba(255,255,255,0.08);
            box-shadow:0 0 0 3px rgba(255,107,107,0.1), 0 8px 25px rgba(255,107,107,0.15);
            transform:translateY(-1px);
        }
        
        input::placeholder {
            color:rgba(255,255,255,0.4); font-weight:400;
        }
        
        .geo-btn {
            padding:1rem; background:rgba(124,63,169,0.2);
            border:1.5px solid rgba(124,63,169,0.3); border-radius:16px;
            color:#e0e0ff; cursor:pointer; font-size:0.9rem; font-weight:500;
            transition:all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            backdrop-filter:blur(10px); white-space:nowrap;
            display:flex; align-items:center; gap:0.5rem;
        }
        
        .geo-btn:hover {
            background:rgba(124,63,169,0.3); border-color:rgba(124,63,169,0.5);
            transform:translateY(-2px); box-shadow:0 8px 25px rgba(124,63,169,0.2);
        }
        
        .predict-btn {
            width:100%; padding:1.25rem; margin-top:1rem;
            background:linear-gradient(135deg, #ff6b6b, #ff8e4f);
            border:none; border-radius:16px; color:#ffffff;
            font-size:1.1rem; font-weight:600; cursor:pointer;
            transition:all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            box-shadow:0 8px 25px rgba(255,107,107,0.3);
            position:relative; overflow:hidden;
        }
        
        .predict-btn::before {
            content:''; position:absolute; top:0; left:-100%; width:100%; height:100%;
            background:linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
            transition:left 0.5s;
        }
        
        .predict-btn:hover {
            transform:translateY(-3px); box-shadow:0 12px 35px rgba(255,107,107,0.4);
        }
        
        .predict-btn:hover::before {
            left:100%;
        }
        
        .floating-orb {
            position:absolute; width:300px; height:300px; border-radius:50%;
            background:radial-gradient(circle at 30% 30%, rgba(124,63,169,0.3), rgba(54,80,191,0.1));
            filter:blur(40px); right:-150px; bottom:-150px; z-index:-1;
            animation:pulse 4s ease-in-out infinite;
        }
        
        @keyframes pulse {
            0%, 100% { transform:scale(1) rotate(0deg); opacity:0.3; }
            50% { transform:scale(1.1) rotate(180deg); opacity:0.5; }
        }
        
        .footer {
            margin-top:2rem; text-align:center; color:rgba(255,255,255,0.5);
            font-size:0.85rem; font-weight:400;
        }
        
        @media(max-width:640px){
            .container { padding:1.5rem; margin:1rem; }
            h1 { font-size:1.6rem; }
            .logo { font-size:3rem; }
            .input-container { flex-direction:column; align-items:stretch; }
            .geo-btn { justify-content:center; }
        }
        
        .loading {
            display:none; position:absolute; top:50%; left:50%;
            transform:translate(-50%, -50%); color:#ff6b6b;
        }
        
        .spinner {
            width:20px; height:20px; border:2px solid rgba(255,107,107,0.3);
            border-top:2px solid #ff6b6b; border-radius:50%;
            animation:spin 1s linear infinite;
        }
        
        @keyframes spin {
            0% { transform:rotate(0deg); }
            100% { transform:rotate(360deg); }
        }
    </style>
</head>
<body>
    <div class="floating-particles" id="particles"></div>
    
    <div class="container">
        <div class="header">
            <div class="logo">🔥</div>
            <h1>FlameGuard</h1>
            <p class="subtitle">AI-Powered Fire Risk Prediction</p>
        </div>

        <form action="/predict" method="post" id="predictionForm">
            <div class="form-group">
                <label for="location">📍 Location</label>
                <div class="input-container">
                    <input type="text" id="location" name="location" 
                           placeholder="Enter coordinates or use GPS" required>
                    <button type="button" class="geo-btn" onclick="getLocation()">
                        🛰️ GPS
                    </button>
                </div>
            </div>
            
            <div class="form-group">
                <label for="temp">🌡️ Temperature (°C)</label>
                <input type="number" step="any" id="temp" name="temp" 
                       placeholder="e.g., 25.5" required>
            </div>
            
            <div class="form-group">
                <label for="rh">💧 Relative Humidity (%)</label>
                <input type="number" step="any" id="rh" name="rh" 
                       min="0" max="100" placeholder="e.g., 45" required>
            </div>
            
            <div class="form-group">
                <label for="wind">🌬️ Wind Speed (km/h)</label>
                <input type="number" step="any" id="wind" name="wind" 
                       min="0" placeholder="e.g., 15" required>
            </div>
            
            <div class="form-group">
                <label for="rain">☔ Rainfall (mm)</label>
                <input type="number" step="any" id="rain" name="rain" 
                       min="0" value="0" placeholder="e.g., 0" required>
            </div>
            
            <button type="submit" class="predict-btn">
                <span class="btn-text">🔮 Predict Fire Risk</span>
                <div class="loading">
                    <div class="spinner"></div>
                </div>
            </button>
        </form>
    </div>
    
    <div class="floating-orb"></div>
    
    <div class="footer">
        <p>Powered by Advanced AI • Protecting Our Planet 🌍</p>
    </div>

    <script>
        // Enhanced particle system
        function createParticles() {
            const container = document.getElementById('particles');
            for(let i = 0; i < 50; i++) {
                const particle = document.createElement('div');
                particle.classList.add('particle');
                particle.style.left = Math.random() * 100 + '%';
                particle.style.animationDelay = Math.random() * 20 + 's';
                particle.style.animationDuration = (15 + Math.random() * 10) + 's';
                container.appendChild(particle);
            }
        }
        
        // Enhanced geolocation with loading state
        function getLocation() {
            const btn = event.target;
            const originalText = btn.innerHTML;
            btn.innerHTML = '🔄 Getting...';
            btn.disabled = true;
            
            if (navigator.geolocation) {
                navigator.geolocation.getCurrentPosition(
                    function(position) {
                        const lat = position.coords.latitude.toFixed(4);
                        const lon = position.coords.longitude.toFixed(4);
                        document.getElementById('location').value = lat + ',' + lon;
                        btn.innerHTML = '✅ Got it!';
                        setTimeout(() => {
                            btn.innerHTML = originalText;
                            btn.disabled = false;
                        }, 2000);
                    },
                    function(error) {
                        btn.innerHTML = '❌ Failed';
                        setTimeout(() => {
                            btn.innerHTML = originalText;
                            btn.disabled = false;
                        }, 2000);
                    }
                );
            } else {
                btn.innerHTML = '❌ Not supported';
                setTimeout(() => {
                    btn.innerHTML = originalText;
                    btn.disabled = false;
                }, 2000);
            }
        }
        
        // Form submission with loading state
        document.getElementById('predictionForm').addEventListener('submit', function() {
            const btn = document.querySelector('.predict-btn');
            const btnText = btn.querySelector('.btn-text');
            const loading = btn.querySelector('.loading');
            
            btnText.style.opacity = '0';
            loading.style.display = 'block';
            btn.disabled = true;
        });
        
        // Input animations
        document.querySelectorAll('input').forEach(input => {
            input.addEventListener('focus', function() {
                this.parentElement.style.transform = 'translateY(-2px)';
            });
            
            input.addEventListener('blur', function() {
                this.parentElement.style.transform = 'translateY(0)';
            });
        });
        
        // Initialize
        createParticles();
    </script>
</body>
</html>
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>FlameGuard - AI Fire Prediction</title>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
        
        * { margin:0; padding:0; box-sizing:border-box; }
        
        body {
            font-family:'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            min-height:100vh; background:#0a0a0f; color:#ffffff;
            display:flex; flex-direction:column; align-items:center;
            padding:1rem; position:relative; overflow-x:hidden;
            background-image: 
                radial-gradient(circle at 25% 25%, rgba(255, 107, 107, 0.1) 0%, transparent 50%),
                radial-gradient(circle at 75% 75%, rgba(124, 63, 169, 0.1) 0%, transparent 50%),
                radial-gradient(circle at 50% 50%, rgba(54, 80, 191, 0.05) 0%, transparent 50%);
        }
        
        .floating-particles {
            position:fixed; top:0; left:0; width:100%; height:100%; z-index:-1;
            pointer-events:none;
        }
        
        .particle {
            position:absolute; width:2px; height:2px; background:#fff;
            border-radius:50%; opacity:0.3;
            animation:float 20s infinite linear;
        }
        
        @keyframes float {
            0% { transform:translateY(100vh) rotate(0deg); opacity:0; }
            10% { opacity:0.3; }
            90% { opacity:0.3; }
            100% { transform:translateY(-100px) rotate(360deg); opacity:0; }
        }
        
        .container {
            max-width:480px; width:100%; 
            background:rgba(15,15,25,0.8);
            backdrop-filter:blur(20px); border-radius:24px; padding:2rem;
            box-shadow:0 20px 40px rgba(0,0,0,0.3), 0 0 0 1px rgba(255,255,255,0.1);
            margin-top:2rem; position:relative;
            animation:slideUp 0.8s ease-out;
        }
        
        @keyframes slideUp {
            from { opacity:0; transform:translateY(30px); }
            to { opacity:1; transform:translateY(0); }
        }
        
        .header {
            text-align:center; margin-bottom:2rem;
        }
        
        .logo {
            font-size:4rem; margin-bottom:0.5rem;
            background:linear-gradient(135deg, #ff6b6b, #ffa36c, #ff6b6b);
            background-size:200% 200%; animation:gradientShift 3s ease-in-out infinite;
            -webkit-background-clip:text; color:transparent;
            filter:drop-shadow(0 0 20px rgba(255,107,107,0.5));
        }
        
        @keyframes gradientShift {
            0%, 100% { background-position:0% 50%; }
            50% { background-position:100% 50%; }
        }
        
        h1 {
            font-size:1.8rem; font-weight:700; margin-bottom:0.5rem;
            background:linear-gradient(135deg, #ffffff, #e0e0ff);
            -webkit-background-clip:text; color:transparent;
            letter-spacing:-0.02em;
        }
        
        .subtitle {
            color:#a0a0e0; font-size:0.95rem; font-weight:400;
            margin-bottom:1rem; opacity:0.8;
        }
        
        .form-group {
            margin-bottom:1.5rem; position:relative;
        }
        
        .input-container {
            position:relative; display:flex; align-items:stretch; gap:0.75rem;
        }
        
        label {
            display:block; margin-bottom:0.75rem; font-weight:500;
            color:#e0e0ff; font-size:0.9rem; letter-spacing:0.01em;
        }
        
        input[type="text"], input[type="number"] {
            flex:1; padding:1rem 1.25rem; border:1.5px solid rgba(255,255,255,0.1);
            border-radius:16px; background:rgba(255,255,255,0.05);
            color:#ffffff; font-size:1rem; font-weight:400;
            transition:all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            backdrop-filter:blur(10px);
        }
        
        input[type="text"]:focus, input[type="number"]:focus {
            outline:none; border-color:rgba(255,107,107,0.6);
            background:rgba(255,255,255,0.08);
            box-shadow:0 0 0 3px rgba(255,107,107,0.1), 0 8px 25px rgba(255,107,107,0.15);
            transform:translateY(-1px);
        }
        
        input::placeholder {
            color:rgba(255,255,255,0.4); font-weight:400;
        }
        
        .geo-btn {
            padding:1rem; background:rgba(124,63,169,0.2);
            border:1.5px solid rgba(124,63,169,0.3); border-radius:16px;
            color:#e0e0ff; cursor:pointer; font-size:0.9rem; font-weight:500;
            transition:all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            backdrop-filter:blur(10px); white-space:nowrap;
            display:flex; align-items:center; gap:0.5rem;
        }
        
        .geo-btn:hover {
            background:rgba(124,63,169,0.3); border-color:rgba(124,63,169,0.5);
            transform:translateY(-2px); box-shadow:0 8px 25px rgba(124,63,169,0.2);
        }
        
        .predict-btn {
            width:100%; padding:1.25rem; margin-top:1rem;
            background:linear-gradient(135deg, #ff6b6b, #ff8e4f);
            border:none; border-radius:16px; color:#ffffff;
            font-size:1.1rem; font-weight:600; cursor:pointer;
            transition:all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            box-shadow:0 8px 25px rgba(255,107,107,0.3);
            position:relative; overflow:hidden;
        }
        
        .predict-btn::before {
            content:''; position:absolute; top:0; left:-100%; width:100%; height:100%;
            background:linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
            transition:left 0.5s;
        }
        
        .predict-btn:hover {
            transform:translateY(-3px); box-shadow:0 12px 35px rgba(255,107,107,0.4);
        }
        
        .predict-btn:hover::before {
            left:100%;
        }
        
        .floating-orb {
            position:absolute; width:300px; height:300px; border-radius:50%;
            background:radial-gradient(circle at 30% 30%, rgba(124,63,169,0.3), rgba(54,80,191,0.1));
            filter:blur(40px); right:-150px; bottom:-150px; z-index:-1;
            animation:pulse 4s ease-in-out infinite;
        }
        
        @keyframes pulse {
            0%, 100% { transform:scale(1) rotate(0deg); opacity:0.3; }
            50% { transform:scale(1.1) rotate(180deg); opacity:0.5; }
        }
        
        .footer {
            margin-top:2rem; text-align:center; color:rgba(255,255,255,0.5);
            font-size:0.85rem; font-weight:400;
        }
        
        @media(max-width:640px){
            .container { padding:1.5rem; margin:1rem; }
            h1 { font-size:1.6rem; }
            .logo { font-size:3rem; }
            .input-container { flex-direction:column; align-items:stretch; }
            .geo-btn { justify-content:center; }
        }
        
        .loading {
            display:none; position:absolute; top:50%; left:50%;
            transform:translate(-50%, -50%); color:#ff6b6b;
        }
        
        .spinner {
            width:20px; height:20px; border:2px solid rgba(255,107,107,0.3);
            border-top:2px solid #ff6b6b; border-radius:50%;
            animation:spin 1s linear infinite;
        }
        
        @keyframes spin {
            0% { transform:rotate(0deg); }
            100% { transform:rotate(360deg); }
        }
    </style>
</head>
<body>
    <div class="floating-particles" id="particles"></div>
    
    <div class="container">
        <div class="header">
            <div class="logo">🔥</div>
            <h1>FlameGuard</h1>
            <p class="subtitle">AI-Powered Fire Risk Prediction</p>
        </div>

        <form action="/predict" method="post" id="predictionForm">
            <div class="form-group">
                <label for="location">📍 Location</label>
                <div class="input-container">
                    <input type="text" id="location" name="location" 
                           placeholder="Enter coordinates or use GPS" required>
                    <button type="button" class="geo-btn" onclick="getLocation()">
                        🛰️ GPS
                    </button>
                </div>
            </div>
            
            <div class="form-group">
                <label for="temp">🌡️ Temperature (°C)</label>
                <input type="number" step="any" id="temp" name="temp" 
                       placeholder="e.g., 25.5" required>
            </div>
            
            <div class="form-group">
                <label for="rh">💧 Relative Humidity (%)</label>
                <input type="number" step="any" id="rh" name="rh" 
                       min="0" max="100" placeholder="e.g., 45" required>
            </div>
            
            <div class="form-group">
                <label for="wind">🌬️ Wind Speed (km/h)</label>
                <input type="number" step="any" id="wind" name="wind" 
                       min="0" placeholder="e.g., 15" required>
            </div>
            
            <div class="form-group">
                <label for="rain">☔ Rainfall (mm)</label>
                <input type="number" step="any" id="rain" name="rain" 
                       min="0" value="0" placeholder="e.g., 0" required>
            </div>
            
            <button type="submit" class="predict-btn">
                <span class="btn-text">🔮 Predict Fire Risk</span>
                <div class="loading">
                    <div class="spinner"></div>
                </div>
            </button>
        </form>
    </div>
    
    <div class="floating-orb"></div>
    
    <div class="footer">
        <p>Powered by Advanced AI • Protecting Our Planet 🌍</p>
    </div>

    <script>
        // Enhanced particle system
        function createParticles() {
            const container = document.getElementById('particles');
            for(let i = 0; i < 50; i++) {
                const particle = document.createElement('div');
                particle.classList.add('particle');
                particle.style.left = Math.random() * 100 + '%';
                particle.style.animationDelay = Math.random() * 20 + 's';
                particle.style.animationDuration = (15 + Math.random() * 10) + 's';
                container.appendChild(particle);
            }
        }
        
        // Enhanced geolocation with loading state
        function getLocation() {
            const btn = event.target;
            const originalText = btn.innerHTML;
            btn.innerHTML = '🔄 Getting...';
            btn.disabled = true;
            
            if (navigator.geolocation) {
                navigator.geolocation.getCurrentPosition(
                    function(position) {
                        const lat = position.coords.latitude.toFixed(4);
                        const lon = position.coords.longitude.toFixed(4);
                        document.getElementById('location').value = lat + ',' + lon;
                        btn.innerHTML = '✅ Got it!';
                        setTimeout(() => {
                            btn.innerHTML = originalText;
                            btn.disabled = false;
                        }, 2000);
                    },
                    function(error) {
                        btn.innerHTML = '❌ Failed';
                        setTimeout(() => {
                            btn.innerHTML = originalText;
                            btn.disabled = false;
                        }, 2000);
                    }
                );
            } else {
                btn.innerHTML = '❌ Not supported';
                setTimeout(() => {
                    btn.innerHTML = originalText;
                    btn.disabled = false;
                }, 2000);
            }
        }
        
        // Form submission with loading state
        document.getElementById('predictionForm').addEventListener('submit', function() {
            const btn = document.querySelector('.predict-btn');
            const btnText = btn.querySelector('.btn-text');
            const loading = btn.querySelector('.loading');
            
            btnText.style.opacity = '0';
            loading.style.display = 'block';
            btn.disabled = true;
        });
        
        // Input animations
        document.querySelectorAll('input').forEach(input => {
            input.addEventListener('focus', function() {
                this.parentElement.style.transform = 'translateY(-2px)';
            });
            
            input.addEventListener('blur', function() {
                this.parentElement.style.transform = 'translateY(0)';
            });
        });
        
        // Initialize
        createParticles();
    </script>
</body>
</html>
"""
RESULT_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>FlameGuard Result</title>
  <style>
    body {
      margin:0; padding:0;
      font-family:'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
      background: linear-gradient(125deg,#0a0a2a,#1a1a40,#0a0a2a);
      color:white; display:flex; align-items:center; justify-content:center;
      min-height:100vh; text-align:center; overflow:hidden;
    }
    body::before {
      content:''; position:fixed; top:0; left:0; width:100%; height:100%;
      background: radial-gradient(circle at 20% 30%, rgba(92,32,168,0.4) 0%, transparent 40%),
                  radial-gradient(circle at 80% 20%, rgba(54,80,191,0.4) 0%, transparent 40%),
                  radial-gradient(circle at 40% 70%, rgba(191,54,134,0.4) 0%, transparent 40%);
      z-index:-1;
    }
    .card {
      background: rgba(10,10,42,0.7);
      backdrop-filter: blur(12px);
      border-radius:20px;
      padding:40px;
      box-shadow:0 0 30px rgba(92,32,168,0.5);
      border:1px solid rgba(92,32,168,0.3);
      max-width:500px; width:90%;
      animation: fadeIn 1s ease-out;
    }
    h1 {
      font-size:2.2rem;
      margin-bottom:1rem;
      background: linear-gradient(90deg,#ff6b6b,#ffa36c);
      -webkit-background-clip:text; color:transparent;
    }
    p { font-size:1.2rem; color:#a0a0e0; }
    .result {
      margin-top:20px; padding:20px;
      border-radius:12px; font-size:1.4rem; font-weight:bold;
    }
    .fire { background:rgba(255,0,0,0.15); border:2px solid rgba(255,0,0,0.4); color:#ff6b6b; }
    .safe { background:rgba(0,200,100,0.15); border:2px solid rgba(0,200,100,0.4); color:#3cff9a; }
    a.btn {
      display:inline-block; margin-top:25px; padding:12px 20px;
      border-radius:10px; text-decoration:none; font-weight:600;
      background:linear-gradient(90deg,#7b61ff,#00d4ff);
      color:white; transition:0.2s;
    }
    a.btn:hover { opacity:0.9; transform:translateY(-2px); }
    @keyframes fadeIn { from{opacity:0; transform:translateY(20px);} to{opacity:1; transform:translateY(0);} }
  </style>
</head>
<body>
  <div class="card">
    <h1>🔥 FlameGuard Result</h1>
    <p>Your fire risk prediction:</p>
    <div class="result {{css_class}}">
      {{message}}
    </div>
    <a class="btn" href="/">🔙 Back to Form</a>
  </div>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(INDEX_HTML)

@app.route('/predict', methods=['POST'])
def predict_form():
    if model is None:
        return "Model not loaded!", 500
    
    # Get 5 user inputs
    location = request.form['location']
    temp = float(request.form['temp'])
    rh = float(request.form['rh'])
    wind = float(request.form['wind'])
    rain = float(request.form['rain'])
    
    # Extract X,Y from location (assume lat,lon format)
    try:
        if ',' in location:
            lat, lon = map(float, location.split(','))
        else:
            lat, lon = 0.0, 0.0  # Default if location parsing fails
    except:
        lat, lon = 0.0, 0.0
    
    # Auto-extract month/day from current date
    now = datetime.now()
    month = now.month
    day = now.day
    
    # Calculate FWI components
    ffmc = calculate_ffmc(temp, rh, wind, rain)
    dmc = calculate_dmc(temp, rh, rain, month)
    dc = calculate_dc(temp, rain, month)
    isi = calculate_isi(wind, ffmc)
    
    # Combine all 12 features in correct order
    vals = [lat, lon, month, day, ffmc, dmc, dc, isi, temp, rh, wind, rain]
    df = pd.DataFrame([vals], columns=FEATURE_ORDER)
    pred = model.predict(df)[0]

    if pred == 1:
        msg = "🔥 Fire Risk Detected! Stay Alert."
        css_class = "fire"
    else:
        msg = "✅ No Fire Risk. Safe conditions."
        css_class = "safe"

    return render_template_string(RESULT_HTML, message=msg, css_class=css_class)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    data = request.get_json(force=True)
    features = data.get('features')
    if not features or len(features) != len(FEATURE_ORDER):
        return jsonify({'error': f'Need {len(FEATURE_ORDER)} features'}), 400
    df = pd.DataFrame([features], columns=FEATURE_ORDER)
    pred = model.predict(df)[0]
    return jsonify({'prediction': int(pred), 'label': 'Fire' if pred==1 else 'No Fire'})

if __name__ == '__main__':
    app.run(debug=True)
