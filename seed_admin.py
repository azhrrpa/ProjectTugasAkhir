# seed_admin.py
import os
from app import app, db, User

ADMIN_EMAIL = os.environ.get("ADMIN_EMAIL", "admin@local")
ADMIN_PASS  = os.environ.get("ADMIN_PASSWORD", "Admin123!")


with app.app_context():
    if not User.query.filter_by(email="admin@local").first():
        u = User(name="Admin", email="admin@local", role="admin")
        u.set_password("Admin123!")
        db.session.add(u); db.session.commit()
        print("Admin created.")
