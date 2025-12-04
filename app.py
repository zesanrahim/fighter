import time
from flask import Flask, render_template, request, jsonify
from collections import deque
import pandas as pd
import numpy as np
import main as backend  # Import your existing logic

app = Flask(__name__)


sessions = {}
active_sessions = set()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/start_session', methods=['POST'])
def start_session():
    data = request.json
    session_id = data.get('session_id')
    if session_id:
        active_sessions.add(session_id)
        sessions[session_id] = deque(maxlen=backend.WINDOW_SIZE)
        return jsonify({"status": "started", "session_id": session_id})
    return jsonify({"error": "Missing session_id"}), 400

@app.route('/end_session', methods=['POST'])
def end_session():
    data = request.json
    session_id = data.get('session_id')
    if session_id:
        if session_id in active_sessions:
            active_sessions.remove(session_id)
        if session_id in sessions:
            del sessions[session_id]
        return jsonify({"status": "ended", "session_id": session_id})
    return jsonify({"error": "Missing session_id"}), 400

@app.route('/process_pose', methods=['POST'])
def process_pose():
    data = request.json
    session_id = data.get('session_id')
    landmarks = data.get('landmarks')

    if not session_id or not landmarks:
        return jsonify({"error": "Missing data"}), 400

    if session_id not in active_sessions:
        return jsonify({"action": "IDLE", "feedback": []})

    if session_id not in sessions:
        sessions[session_id] = deque(maxlen=backend.WINDOW_SIZE)

    class Landmark:
        def __init__(self, x, y, z, visibility):
            self.x = x
            self.y = y
            self.z = z
            self.visibility = visibility

    frame_landmarks = [Landmark(lm['x'], lm['y'], lm['z'], lm.get('visibility', 0)) for lm in landmarks]
    
    sessions[session_id].append(frame_landmarks)

    response = {
        "action": "BUFFERING",
        "feedback": []
    }

    if len(sessions[session_id]) == backend.WINDOW_SIZE:
        window_lms = list(sessions[session_id])
        feats_df = backend.build_features_from_window(window_lms, backend.feature_cols)
        
        if feats_df is not None:
            pred = backend.rf_model.predict(feats_df)[0]
            response["action"] = pred
            
            feedback_lines = backend.generate_feedback(pred, feats_df)
            response["feedback"] = feedback_lines

    return jsonify(response)

if __name__ == '__main__':

    app.run(debug=True, port=5001)
