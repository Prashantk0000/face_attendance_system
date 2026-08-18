import sys
import os

# Add root project directory to sys.path so app modules can be imported
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app, init_db

# Initialize database on startup
try:
    init_db()
except Exception as e:
    print(f"Error initializing DB in serverless entry point: {e}")

# Expose WSGI handler for Vercel
app = app
