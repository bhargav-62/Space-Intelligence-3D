"""Local website + Python chatbot API. Run: python server.py"""
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
import re

ROOT = Path(__file__).resolve().parent
app = Flask(__name__, static_folder=str(ROOT), static_url_path='')

@app.get('/')
def index():
    return send_from_directory(ROOT, 'index.html')

@app.get('/api/health')
def health():
    try:
        from space_intelligence_bot import load_project
        project = load_project()
        return jsonify(ok=True, model_ready=True, records=len(project['encounters']))
    except Exception as exc:
        return jsonify(ok=True, model_ready=False, detail=type(exc).__name__)

@app.post('/api/chat')
def chat():
    data = request.get_json(silent=True) or {}
    question = str(data.get('message', ''))[:1200].strip()
    if not question:
        return jsonify(answer='Enter a question.', source='system'), 400
    try:
        from space_intelligence_bot import space_intelligence_chat, load_project
        project = load_project()
        # Explicitly answer collision-intent questions before generic encounter routing.
        m = re.search(r'ENC_\d{4}', question, re.I)
        if m and re.search(r'collid|collision|crash|hit each other|impact', question, re.I):
            from space_intelligence_bot import get_encounter_row, predict_encounter_from_dataset
            row = get_encounter_row(m.group().upper(), project)
            if row is not None:
                a = row.get('Object1_Name', 'Object 1'); b = row.get('Object2_Name', 'Object 2')
                tca = row.get('TCA_UTC', 'unknown'); distance = row.get('Min_Range_km', None)
                try: dist_text = f'{float(distance)*1000:,.1f} m'
                except (TypeError, ValueError): dist_text = 'not available'
                answer = (f'Collision assessment — {m.group().upper()}\nObjects: {a} and {b}\nRecorded closest approach (UTC): {tca}\nRecorded miss distance: {dist_text}\n'
                          'This historical conjunction record does not confirm that the objects collided. The time is the recorded closest approach, not a confirmed impact time. '
                          'A dataset risk class is not an actual collision probability.')
                return jsonify(answer=answer, source='historical_collision_assessment')
        result = space_intelligence_chat(question, project=project)
        return jsonify(answer=str(result.get('answer', 'No answer available.')), source=str(result.get('source', 'chatbot')))
    except Exception as exc:
        return jsonify(answer=f'Chatbot could not process the request ({type(exc).__name__}). Check your terminal for details.', source='server_error')

if __name__ == '__main__':
    print('Open http://localhost:8000')
    app.run(host='127.0.0.1', port=8000, debug=False, threaded=True)
