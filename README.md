# Face Recognition Attendance System

Complete Face Recognition Attendance System with Admin Panel, Live Face Detection,
Employee Registration and Auto Login/Logout time tracking.

## Features

### For Admin
- **Full Authority Admin Panel** – add, view, and remove employees
- **New Employee Registration** – register with webcam capture OR photo upload
- **Live Dashboard** – see who is Present / Absent today at a glance
- **Attendance Reports** – filter by date and employee, view working hours
- **Employee Details** – individual attendance history & total working hours

### For Employees
- **Live Face Recognition** – camera detects and matches face in real-time
- **Auto Login/Logout** – click Login or Logout, face is scanned and matched
- **Working Hours Calculated Automatically** on logout
- **Confidence Score** shown for each recognition

### Data Stored
- Employee: ID, name, email, phone, department, designation, face photo, face encoding
- Attendance: date, login time, logout time, working hours, status
- Admin: username, password (hashed)

## Installation

```bash
# 1. Extract the zip
unzip face_attendance_system.zip
cd face_attendance_system

# 2. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate       # on Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# IMPORTANT: LBPH face recognizer requires opencv-contrib-python
pip install opencv-contrib-python

# 4. Run the app
python app.py
```

The server starts at **http://localhost:5000**

## Default Login

- **URL:** http://localhost:5000/admin/login
- **Username:** `admin`
- **Password:** `admin123`

Change it from Settings after first login.

## How to Use

1. Open http://localhost:5000/admin/login and log in as admin.
2. Go to **Register** → fill employee details → capture face via webcam (or upload photo) → Register.
3. Employee opens **Live Scan** → Start Camera → click **Login** in the morning, **Logout** in the evening.
4. Admin **Dashboard** shows who is Present/Absent today, with login/logout time and working hours.
5. **Reports** page → filter by date and employee for historical data.

## Project Structure

```
face_attendance_system/
├── app.py                       # Main Flask app + face recognition
├── requirements.txt
├── database/attendance.db       # SQLite database (auto-created)
├── static/
│   ├── css/style.css
│   └── faces/                   # Stored employee face photos
└── templates/
    ├── base.html
    ├── index.html
    ├── admin_login.html
    ├── admin_dashboard.html
    ├── register_employee.html
    ├── employees.html
    ├── employee_detail.html
    ├── attendance.html          # Live face scan
    ├── attendance_report.html
    └── settings.html
```

## Tech Stack

- **Backend:** Python 3, Flask
- **Face Recognition:** OpenCV (Haar Cascade + LBPH recognizer)
- **Database:** SQLite
- **Frontend:** Bootstrap 5, Font Awesome, vanilla JS + WebRTC (getUserMedia)

## Notes

- LBPH recognizer requires `opencv-contrib-python` (not just `opencv-python`).
- Camera requires HTTPS in production. For local dev, `http://localhost` works in Chrome/Edge.
- Confidence threshold in `app.py` -> `recognize_face()` is set to `< 70` (lower = stricter). Tune as needed.
