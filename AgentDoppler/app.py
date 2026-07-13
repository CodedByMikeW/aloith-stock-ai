from flask import Flask
from flask_sqlalchemy import SQLAlchemy
from flask_bcrypt import Bcrypt

from flask import render_template
from flask import request
from flask import jsonify

import os
from dotenv import load_dotenv
load_dotenv()
from stock_predictor import analyze_stock

app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY')
app.config['SQLALCHEMY_DATABASE_URI'] = os.getenv('DATABASE_URL')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
bcrypt = Bcrypt(app)

class User(db.Model):
    __tablename__ = 'users'
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)


with app.app_context():
    db.create_all()

print("Starting Flask...")

@app.route("/")
def home():
    return render_template("index.html")
 
 
@app.route("/signup", methods=["POST"])
def signup():
    data = request.get_json()
 
    name = data.get("name", "").strip()
    email = data.get("email", "").strip().lower()
    password = data.get("password", "")
 
    # Basic validation
    if not name or not email or not password:
        return jsonify({"error": "All fields are required"}), 400
 
    if len(password) < 8:
        return jsonify({"error": "Password must be at least 8 characters"}), 400
 
    # Check if email already exists
    existing = User.query.filter_by(email=email).first()
    if existing:
        return jsonify({"error": "Email already registered"}), 409
 
    # Hash password and save to aloithStock_db users table
    hashed = bcrypt.generate_password_hash(password).decode("utf-8")
    new_user = User(name=name, email=email, password_hash=hashed)
    db.session.add(new_user)
    db.session.commit()
 
    return jsonify({"message": "Account created", "name": name})
 
 
@app.route("/login", methods=["POST"])
def login():
    data = request.get_json()
 
    email = data.get("email", "").strip().lower()
    password = data.get("password", "")
 
    if not email or not password:
        return jsonify({"error": "Email and password required"}), 400
 
    user = User.query.filter_by(email=email).first()
 
    if not user or not bcrypt.check_password_hash(user.password_hash, password):
        return jsonify({"error": "Invalid email or password"}), 401
 
    return jsonify({"message": "Login successful", "name": user.name})
 
 
import queue
import threading
import sys

log_queues = {}

import sys
import io

import threading

# Stores logs and result per ticker while analysis runs
analysis_jobs = {}

@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json()
    ticker = data.get("ticker", "").strip().upper()
    epochs = int(data.get("epochs", 10))
    episodes = int(data.get("episodes", 5))

    if not ticker:
        return jsonify({"error": "Ticker is required"}), 400

    analysis_jobs[ticker] = {
        "logs": [], "done": False, "result": None, "error": None
    }

    class LiveWriter:
        def write(self, msg):
            if msg and msg.strip():
                analysis_jobs[ticker]["logs"].append(msg.strip())
        def flush(self): pass
        def fileno(self): raise OSError("no fileno")
        def isatty(self): return False

    def run():
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = LiveWriter()
        sys.stderr = LiveWriter()
        try:
            import stock_predictor as sp
            sp.EPOCHS = epochs
            sp.EPISODES = episodes
            result = analyze_stock(ticker)
            analysis_jobs[ticker]["result"] = result
        except Exception as e:
            analysis_jobs[ticker]["error"] = str(e)
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
            analysis_jobs[ticker]["done"] = True

    thread = threading.Thread(target=run)
    thread.daemon = True
    thread.start()
    return jsonify({"status": "started", "ticker": ticker})


@app.route("/analyze-status/<ticker>", methods=["GET"])
def analyze_status(ticker):
    job = analysis_jobs.get(ticker)
    if not job:
        return jsonify({"error": "No job found"}), 404
    return jsonify({
        "logs": job["logs"],
        "done": job["done"],
        "result": job["result"],
        "error": job["error"]
    })


@app.route("/analyze-stream", methods=["POST"])
def analyze_stream():
    data = request.get_json()
    ticker = data.get("ticker", "").strip().upper()

    if not ticker:
        return jsonify({"error": "Ticker is required"}), 400

    q = queue.Queue()

    class QueueWriter:
        def write(self, msg):
            if msg and msg.strip():
                try:
                    q.put(msg.strip())
                except Exception:
                    pass
        def flush(self):
            pass
        def fileno(self):
            raise OSError("QueueWriter has no fileno")
        def isatty(self):
            return False

    def run():
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = QueueWriter()
        sys.stderr = QueueWriter()
        try:
            result = analyze_stock(ticker)
            q.put("__DONE__:" + __import__('json').dumps(result))
        except Exception as e:
            import traceback
            q.put("__ERROR__:" + traceback.format_exc())
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr

    thread = threading.Thread(target=run)
    thread.start()

    def stream():
        while True:
            try:
                msg = q.get(timeout=300)
            except queue.Empty:
                yield f"data: \"__ERROR__:Analysis timed out after 5 minutes\"\n\n"
                break
            if msg.startswith("__DONE__:"):
                yield f"data: {msg}\n\n"
                break
            elif msg.startswith("__ERROR__:"):
                yield f"data: {__import__('json').dumps(msg)}\n\n"
                break
            else:
                yield f"data: {__import__('json').dumps(msg)}\n\n"

    return app.response_class(stream(), mimetype="text/event-stream")


if __name__ == "__main__":
    app.run(debug=True)