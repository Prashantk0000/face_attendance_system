"""
Face Recognition Attendance System
Complete solution with Admin Panel, Employee Registration, Live Face Detection,
Attendance tracking with Login/Logout time, and Working hours calculation.
"""

from flask import Flask, render_template, request, redirect, url_for, session, jsonify, flash, Response
import sqlite3
import os
import cv2
import numpy as np
from datetime import datetime, date
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import base64
import io
from PIL import Image
import pickle
import json

app = Flask(__name__)
app.secret_key = 'face_attendance_secret_key_2026'
# Dynamic directory management for Vercel/Serverless read-only filesystem support
IS_SERVERLESS = bool(os.environ.get('VERCEL') or os.environ.get('AWS_LAMBDA_FUNCTION_NAME'))
BASE_DIR = '/tmp' if IS_SERVERLESS else os.path.abspath('.')

FACES_DIR = os.path.join(BASE_DIR, 'static', 'faces')
UPLOADS_DIR = os.path.join(BASE_DIR, 'static', 'uploads')
DB_DIR = os.path.join(BASE_DIR, 'database')

try:
    os.makedirs(FACES_DIR, exist_ok=True)
    os.makedirs(UPLOADS_DIR, exist_ok=True)
    os.makedirs(DB_DIR, exist_ok=True)
except Exception as e:
    print(f"Warning creating directories: {e}")

app.config['UPLOAD_FOLDER'] = FACES_DIR
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload

DATABASE = os.path.join(DB_DIR, 'attendance.db')
LABEL_MAP_PATH = os.path.join(DB_DIR, 'label_map.json')

# Load OpenCV Haar Cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# LBPH Face Recognizer
try:
    face_recognizer = cv2.face.LBPHFaceRecognizer_create()
except AttributeError:
    face_recognizer = None
    print("Warning: opencv-contrib-python required for LBPH face recognition")


# -------------------- DATABASE SETUP --------------------
def init_db():
    """Initialize database tables"""
    conn = sqlite3.connect(DATABASE)
    c = conn.cursor()

    # Admin table
    c.execute('''CREATE TABLE IF NOT EXISTS admin (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL,
        email TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )''')

    # Employees table
    c.execute('''CREATE TABLE IF NOT EXISTS employees (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        emp_id TEXT UNIQUE NOT NULL,
        name TEXT NOT NULL,
        email TEXT,
        phone TEXT,
        department TEXT,
        designation TEXT,
        face_image TEXT,
        face_encoding BLOB,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        active INTEGER DEFAULT 1
    )''')

    # Attendance table
    c.execute('''CREATE TABLE IF NOT EXISTS attendance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        emp_id TEXT NOT NULL,
        name TEXT NOT NULL,
        date TEXT NOT NULL,
        login_time TEXT,
        logout_time TEXT,
        working_hours REAL DEFAULT 0,
        status TEXT DEFAULT 'Present',
        FOREIGN KEY (emp_id) REFERENCES employees(emp_id)
    )''')

    # Create default admin if not exists
    c.execute("SELECT * FROM admin WHERE username='admin'")
    if not c.fetchone():
        default_password = generate_password_hash('admin123')
        c.execute("INSERT INTO admin (username, password, email) VALUES (?, ?, ?)",
                  ('admin', default_password, 'admin@company.com'))

    conn.commit()
    conn.close()


def get_db():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn


# -------------------- FACE RECOGNITION HELPERS --------------------
def detect_face(image):
    """Detect face from image and return face region"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    if len(faces) == 0:
        return None, None
    # Take largest face
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    face_img = gray[y:y+h, x:x+w]
    face_img = cv2.resize(face_img, (200, 200))
    return face_img, (x, y, w, h)


def base64_to_image(data_url):
    """Convert base64 data URL to OpenCV image"""
    try:
        header, encoded = data_url.split(",", 1) if "," in data_url else ("", data_url)
        img_bytes = base64.b64decode(encoded)
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        return cv_img
    except Exception as e:
        print("base64 decode error:", e)
        return None


def train_recognizer():
    """Train the face recognizer on all stored employees"""
    if face_recognizer is None:
        return False, {}

    conn = get_db()
    employees = conn.execute("SELECT * FROM employees WHERE active=1").fetchall()
    conn.close()

    faces = []
    labels = []
    label_map = {}

    for idx, emp in enumerate(employees):
        if emp['face_encoding']:
            try:
                face_arr = pickle.loads(emp['face_encoding'])
                faces.append(face_arr)
                labels.append(idx)
                label_map[idx] = emp['emp_id']
            except Exception as e:
                print(f"Error loading face for {emp['emp_id']}: {e}")

    if len(faces) == 0:
        return False, {}

    face_recognizer.train(faces, np.array(labels))
    # Save label map
    with open(LABEL_MAP_PATH, 'w') as f:
        json.dump(label_map, f)
    return True, label_map


def recognize_face(image):
    """Recognize face and return emp_id and confidence"""
    if face_recognizer is None:
        return None, None, "Face recognizer not available"

    face_img, coords = detect_face(image)
    if face_img is None:
        return None, None, "No face detected"

    # Load label map
    if not os.path.exists(LABEL_MAP_PATH):
        success, label_map = train_recognizer()
        if not success:
            return None, None, "No trained faces available"
    else:
        with open(LABEL_MAP_PATH) as f:
            label_map = json.load(f)
        # retrain to make sure recognizer object is populated in this process
        train_recognizer()

    try:
        label, confidence = face_recognizer.predict(face_img)
        # Lower confidence = better match in LBPH
        if confidence < 70:
            emp_id = label_map.get(str(label)) or label_map.get(label)
            return emp_id, confidence, "Matched"
        else:
            return None, confidence, "Face not recognized (low confidence)"
    except Exception as e:
        return None, None, f"Recognition error: {e}"


# -------------------- AUTH DECORATOR --------------------
def admin_required(f):
    from functools import wraps
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'admin_id' not in session:
            flash('Please login as admin first', 'warning')
            return redirect(url_for('admin_login'))
        return f(*args, **kwargs)
    return decorated


# -------------------- ROUTES --------------------
@app.route('/')
def index():
    return render_template('index.html')


# --------- ADMIN LOGIN / LOGOUT ---------
@app.route('/admin/login', methods=['GET', 'POST'])
def admin_login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        conn = get_db()
        admin = conn.execute("SELECT * FROM admin WHERE username=?", (username,)).fetchone()
        conn.close()

        if admin and check_password_hash(admin['password'], password):
            session['admin_id'] = admin['id']
            session['admin_username'] = admin['username']
            flash('Login successful!', 'success')
            return redirect(url_for('admin_dashboard'))
        else:
            flash('Invalid credentials', 'danger')

    return render_template('admin_login.html')


@app.route('/admin/logout')
def admin_logout():
    session.clear()
    flash('Logged out successfully', 'info')
    return redirect(url_for('admin_login'))


# --------- ADMIN DASHBOARD ---------
@app.route('/admin/dashboard')
@admin_required
def admin_dashboard():
    conn = get_db()
    total_employees = conn.execute("SELECT COUNT(*) as c FROM employees WHERE active=1").fetchone()['c']
    today = date.today().isoformat()
    present_today = conn.execute("SELECT COUNT(DISTINCT emp_id) as c FROM attendance WHERE date=?",
                                  (today,)).fetchone()['c']
    total_attendance = conn.execute("SELECT COUNT(*) as c FROM attendance").fetchone()['c']

    # Today's attendance
    today_records = conn.execute("""
        SELECT a.*, e.department, e.designation, e.face_image
        FROM attendance a
        LEFT JOIN employees e ON a.emp_id = e.emp_id
        WHERE a.date=?
        ORDER BY a.login_time DESC
    """, (today,)).fetchall()

    # All employees with today's status
    employees = conn.execute("SELECT * FROM employees WHERE active=1 ORDER BY name").fetchall()
    emp_status = []
    for emp in employees:
        att = conn.execute("SELECT * FROM attendance WHERE emp_id=? AND date=?",
                           (emp['emp_id'], today)).fetchone()
        emp_status.append({
            'emp': dict(emp),
            'today': dict(att) if att else None
        })

    conn.close()

    return render_template('admin_dashboard.html',
                           total_employees=total_employees,
                           present_today=present_today,
                           absent_today=total_employees - present_today,
                           total_attendance=total_attendance,
                           today_records=today_records,
                           emp_status=emp_status,
                           today=today)


# --------- EMPLOYEE REGISTRATION ---------
@app.route('/admin/register', methods=['GET', 'POST'])
@admin_required
def register_employee():
    if request.method == 'POST':
        emp_id = request.form.get('emp_id')
        name = request.form.get('name')
        email = request.form.get('email')
        phone = request.form.get('phone')
        department = request.form.get('department')
        designation = request.form.get('designation')
        face_data = request.form.get('face_data')  # base64 from webcam
        uploaded_file = request.files.get('face_image')

        conn = get_db()
        existing = conn.execute("SELECT * FROM employees WHERE emp_id=?", (emp_id,)).fetchone()
        if existing:
            conn.close()
            flash('Employee ID already exists!', 'danger')
            return redirect(url_for('register_employee'))

        image = None
        img_filename = None

        # Prefer webcam capture
        if face_data and face_data.startswith('data:image'):
            image = base64_to_image(face_data)
            if image is not None:
                img_filename = f"{emp_id}_{datetime.now().strftime('%Y%m%d%H%M%S')}.jpg"
                img_path = os.path.join(app.config['UPLOAD_FOLDER'], img_filename)
                cv2.imwrite(img_path, image)
        elif uploaded_file and uploaded_file.filename:
            filename = secure_filename(uploaded_file.filename)
            ext = filename.rsplit('.', 1)[-1].lower()
            img_filename = f"{emp_id}_{datetime.now().strftime('%Y%m%d%H%M%S')}.{ext}"
            img_path = os.path.join(app.config['UPLOAD_FOLDER'], img_filename)
            uploaded_file.save(img_path)
            image = cv2.imread(img_path)

        if image is None:
            conn.close()
            flash('Please provide a valid face image', 'danger')
            return redirect(url_for('register_employee'))

        face_img, _ = detect_face(image)
        if face_img is None:
            conn.close()
            flash('No face detected in the image. Please try again with a clear face photo.', 'danger')
            return redirect(url_for('register_employee'))

        face_encoding = pickle.dumps(face_img)

        conn.execute("""INSERT INTO employees
            (emp_id, name, email, phone, department, designation, face_image, face_encoding)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (emp_id, name, email, phone, department, designation, img_filename, face_encoding))
        conn.commit()
        conn.close()

        # Retrain recognizer
        train_recognizer()

        flash(f'Employee {name} registered successfully!', 'success')
        return redirect(url_for('view_employees'))

    return render_template('register_employee.html')


# --------- VIEW / MANAGE EMPLOYEES ---------
@app.route('/admin/employees')
@admin_required
def view_employees():
    conn = get_db()
    employees = conn.execute("SELECT * FROM employees WHERE active=1 ORDER BY created_at DESC").fetchall()
    conn.close()
    return render_template('employees.html', employees=employees)


@app.route('/admin/employee/delete/<emp_id>')
@admin_required
def delete_employee(emp_id):
    conn = get_db()
    conn.execute("UPDATE employees SET active=0 WHERE emp_id=?", (emp_id,))
    conn.commit()
    conn.close()
    train_recognizer()
    flash('Employee removed successfully', 'success')
    return redirect(url_for('view_employees'))


@app.route('/admin/employee/<emp_id>')
@admin_required
def employee_detail(emp_id):
    conn = get_db()
    emp = conn.execute("SELECT * FROM employees WHERE emp_id=?", (emp_id,)).fetchone()
    attendance = conn.execute("SELECT * FROM attendance WHERE emp_id=? ORDER BY date DESC",
                              (emp_id,)).fetchall()

    total_days = len(attendance)
    total_hours = sum([a['working_hours'] or 0 for a in attendance])

    conn.close()
    return render_template('employee_detail.html', employee=emp,
                           attendance=attendance,
                           total_days=total_days,
                           total_hours=round(total_hours, 2))


# --------- ATTENDANCE PAGE (LIVE FACE SCAN) ---------
@app.route('/attendance')
def attendance_page():
    return render_template('attendance.html')


@app.route('/api/mark_attendance', methods=['POST'])
def mark_attendance():
    data = request.get_json()
    face_data = data.get('face_data')
    action = data.get('action', 'login')  # 'login' or 'logout'

    if not face_data:
        return jsonify({'success': False, 'message': 'No image provided'})

    image = base64_to_image(face_data)
    if image is None:
        return jsonify({'success': False, 'message': 'Invalid image'})

    emp_id, confidence, msg = recognize_face(image)
    if not emp_id:
        return jsonify({'success': False, 'message': msg, 'confidence': confidence})

    conn = get_db()
    emp = conn.execute("SELECT * FROM employees WHERE emp_id=?", (emp_id,)).fetchone()
    if not emp:
        conn.close()
        return jsonify({'success': False, 'message': 'Employee not found'})

    today = date.today().isoformat()
    now = datetime.now().strftime('%H:%M:%S')

    existing = conn.execute("SELECT * FROM attendance WHERE emp_id=? AND date=?",
                            (emp_id, today)).fetchone()

    if action == 'login':
        if existing:
            conn.close()
            return jsonify({
                'success': True,
                'message': f'Already logged in at {existing["login_time"]}',
                'employee': {'emp_id': emp['emp_id'], 'name': emp['name'],
                             'department': emp['department'], 'photo': emp['face_image']},
                'action': 'already_in',
                'time': existing['login_time'],
                'confidence': round(confidence, 2)
            })
        conn.execute("""INSERT INTO attendance (emp_id, name, date, login_time, status)
                        VALUES (?, ?, ?, ?, 'Present')""",
                     (emp_id, emp['name'], today, now))
        conn.commit()
        conn.close()
        return jsonify({
            'success': True,
            'message': f'Welcome {emp["name"]}! Login recorded at {now}',
            'employee': {'emp_id': emp['emp_id'], 'name': emp['name'],
                         'department': emp['department'], 'photo': emp['face_image']},
            'action': 'login',
            'time': now,
            'confidence': round(confidence, 2)
        })

    else:  # logout
        if not existing:
            conn.close()
            return jsonify({'success': False, 'message': 'No login record found for today'})
        if existing['logout_time']:
            conn.close()
            return jsonify({
                'success': True,
                'message': f'Already logged out at {existing["logout_time"]}',
                'employee': {'emp_id': emp['emp_id'], 'name': emp['name'],
                             'department': emp['department'], 'photo': emp['face_image']},
                'action': 'already_out',
                'time': existing['logout_time'],
                'confidence': round(confidence, 2)
            })

        # Compute working hours
        login_dt = datetime.strptime(f"{today} {existing['login_time']}", '%Y-%m-%d %H:%M:%S')
        logout_dt = datetime.strptime(f"{today} {now}", '%Y-%m-%d %H:%M:%S')
        hours = round((logout_dt - login_dt).total_seconds() / 3600, 2)

        conn.execute("""UPDATE attendance SET logout_time=?, working_hours=?
                        WHERE emp_id=? AND date=?""",
                     (now, hours, emp_id, today))
        conn.commit()
        conn.close()
        return jsonify({
            'success': True,
            'message': f'Goodbye {emp["name"]}! Logout recorded at {now}. Worked {hours} hours',
            'employee': {'emp_id': emp['emp_id'], 'name': emp['name'],
                         'department': emp['department'], 'photo': emp['face_image']},
            'action': 'logout',
            'time': now,
            'working_hours': hours,
            'confidence': round(confidence, 2)
        })


# --------- ATTENDANCE REPORTS ---------
@app.route('/admin/attendance')
@admin_required
def attendance_report():
    date_filter = request.args.get('date', date.today().isoformat())
    emp_filter = request.args.get('emp_id', '')

    conn = get_db()
    query = """SELECT a.*, e.department, e.designation, e.face_image
               FROM attendance a
               LEFT JOIN employees e ON a.emp_id = e.emp_id
               WHERE 1=1"""
    params = []
    if date_filter:
        query += " AND a.date=?"
        params.append(date_filter)
    if emp_filter:
        query += " AND a.emp_id=?"
        params.append(emp_filter)
    query += " ORDER BY a.date DESC, a.login_time DESC"

    records = conn.execute(query, params).fetchall()
    employees = conn.execute("SELECT * FROM employees WHERE active=1").fetchall()
    conn.close()

    return render_template('attendance_report.html',
                           records=records, employees=employees,
                           date_filter=date_filter, emp_filter=emp_filter)


# --------- ADMIN SETTINGS ---------
@app.route('/admin/settings', methods=['GET', 'POST'])
@admin_required
def admin_settings():
    if request.method == 'POST':
        current_password = request.form.get('current_password')
        new_password = request.form.get('new_password')
        conn = get_db()
        admin = conn.execute("SELECT * FROM admin WHERE id=?", (session['admin_id'],)).fetchone()
        if check_password_hash(admin['password'], current_password):
            hashed = generate_password_hash(new_password)
            conn.execute("UPDATE admin SET password=? WHERE id=?", (hashed, session['admin_id']))
            conn.commit()
            flash('Password updated successfully', 'success')
        else:
            flash('Current password incorrect', 'danger')
        conn.close()
    return render_template('settings.html')


# --------- API: LIST EMPLOYEES ---------
@app.route('/api/employees')
@admin_required
def api_employees():
    conn = get_db()
    employees = conn.execute("SELECT emp_id, name, department FROM employees WHERE active=1").fetchall()
    conn.close()
    return jsonify([dict(e) for e in employees])


if __name__ == '__main__':
    init_db()
    train_recognizer()
    print("=" * 60)
    print("Face Recognition Attendance System")
    print("=" * 60)
    print("Admin Login URL: http://localhost:5000/admin/login")
    print("Attendance URL:  http://localhost:5000/attendance")
    print("Default Admin -> username: admin | password: admin123")
    print("=" * 60)
    app.run(host='0.0.0.0', port=5000, debug=True)
