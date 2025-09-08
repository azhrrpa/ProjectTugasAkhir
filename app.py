import os, json, uuid, io
from datetime import datetime, timedelta
from threading import Lock
import warnings
warnings.filterwarnings("ignore", message=r".*If you are loading a serialized model.*xgboost.*", category=UserWarning)
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from flask import (
    Flask, render_template, request, redirect, url_for,
    send_file, flash, Response, abort, jsonify
)
from flask_sqlalchemy import SQLAlchemy
from flask_migrate import Migrate, upgrade as alembic_upgrade
from flask_login import (
    LoginManager, login_user, logout_user, login_required,
    current_user, UserMixin
)
from werkzeug.security import generate_password_hash, check_password_hash
from sqlalchemy import func, case, or_, text
from flask import redirect
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import cm
from functools import wraps

# Optional: XGBoost 
try:
    import xgboost as xgb
    xgb.set_config(verbosity=0)
except Exception:
    pass

APP_TITLE = "NusaLogix — Analitik Risiko Keterlambatan Logistik"

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "devkey")

# Pastikan instance folder ada (untuk SQLite di instance/)
OUT_DIR = os.path.join(app.root_path, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(app.instance_path, exist_ok=True)

# DB config
app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{os.path.join(app.instance_path, 'app.db')}"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

app.config["TEMPLATES_AUTO_RELOAD"] = True
app.jinja_env.cache = {}

db = SQLAlchemy(app)
migrate = Migrate(app, db)

app.config.update(
    MAX_CONTENT_LENGTH = 25 * 1024 * 1024,   # batas upload 25 MB
    SESSION_COOKIE_HTTPONLY = True,
    SESSION_COOKIE_SAMESITE = "Lax",
    # SESSION_COOKIE_SECURE = True,          # aktifkan kalau sudah HTTPS
)

def _bootstrap_db_and_seed():
    with app.app_context():
        # Cek apakah tabel users sudah ada
        has_users = False
        try:
            db.session.execute(text("SELECT 1 FROM users LIMIT 1"))
            has_users = True
        except Exception:
            has_users = False
        
        _seed_payment_methods()
        _seed_container_types()

        # Kalau belum, coba terapkan migrasi; kalau gagal, fallback create_all()
        if not has_users:
            try:
                alembic_upgrade()
                app.logger.info("Alembic upgrade OK (schema dibuat).")
            except Exception as e:
                app.logger.warning(f"Alembic upgrade gagal ({e}); fallback db.create_all()")
                db.create_all()

        # Seed admin jika belum ada
        if not User.query.filter_by(email="admin@example.com").first():
            admin = User(name="Admin", email="admin@example.com", role="admin", is_active=True)
            admin.set_password("admin123")  # ganti setelah login pertama
            db.session.add(admin)
            db.session.commit()
            app.logger.info("Seed admin@example.com / admin123 (role=admin)")

# --- run-once guard untuk Flask 3.x (pengganti before_first_request)
_bootstrap_lock = Lock()
_app_bootstrapped = False

@app.before_request
def _ensure_db_ready():
    global _app_bootstrapped
    if not _app_bootstrapped:
        with _bootstrap_lock:
            if not _app_bootstrapped:
                try:
                    _bootstrap_db_and_seed()
                except Exception as e:
                    app.logger.exception(f"Gagal bootstrap DB: {e}")
                _app_bootstrapped = True

# Login manager
login_manager = LoginManager(app)
login_manager.login_view = "login"

# Wajib login untuk semua endpoint kecuali halaman auth & static
@login_manager.unauthorized_handler
def _unauth():
    # handler default kalau belum login
    return redirect(url_for("login", next=request.full_path))

@app.before_request
def _auth_gate():
    # izinkan endpoint ini tanpa login
    public_endpoints = {"login", "register", "static"}
    if request.endpoint in public_endpoints:
        return
    # kalau belum login, redirect ke login (dibantu _unauth di atas)
    if not current_user.is_authenticated:
        return _unauth()

# Helpers (cleaning & FE)
def to_snake_case(s: str) -> str:
    import re
    s = (s or "").strip().lower()
    s = re.sub(r"[^\w\s]", "", s)
    s = re.sub(r"\s+", "_", s)
    return s

def prepare_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Minimal cleaning + feature engineering to match training pipeline."""
    df = df_raw.copy()

    # snake_case columns
    df.columns = [to_snake_case(c) if isinstance(c, str) else c for c in df.columns]

    # normalize empties
    df.replace(r"^\s*$", np.nan, regex=True, inplace=True)
    df.replace(["N/A", "n/a", "NULL", "null", "-", "--"], np.nan, inplace=True)

    # parse dates if present (multiple possible names)
    date_map = {
        "order_date": ["order_date", "tglso"],
        "plan_date":  ["plan_date", "tglrencana"],
        "start_date": ["start_date", "tglmulai"],
    }
    for std, candidates in date_map.items():
        for c in candidates:
            if c in df.columns:
                try:
                    df[std] = pd.to_datetime(df[c], errors="coerce")
                    break
                except Exception:
                    df[std] = pd.NaT

    # feature engineering
    if ("plan_date" in df.columns) and ("order_date" in df.columns):
        df["lead_time_days"]  = (df["plan_date"] - df["order_date"]).dt.days
    if ("start_date" in df.columns) and ("plan_date" in df.columns):
        df["delay_days"]      = (df["start_date"] - df["plan_date"]).dt.days
    if "order_date" in df.columns:
        df["order_year"]      = df["order_date"].dt.year
        df["order_month"]     = df["order_date"].dt.month
        df["order_dayofweek"] = df["order_date"].dt.dayofweek
        df["order_ym"] = df["order_date"].dt.to_period("M").astype(str)

    # label bantu
    if "delay_days" in df.columns:
        def categorize_delay(x):
            if pd.isna(x): return np.nan
            if x < 0: return "early"
            if x == 0: return "on_time"
            if x <= 7: return "slightly_delayed"
            return "heavily_delayed"
        df["delay_category"] = df["delay_days"].apply(categorize_delay)

    return df

def to_str_global(X):
    import numpy as np, pandas as pd
    try:
        return X.astype(str)
    except Exception:
        return np.asarray(X).astype(str)

# register to __main__ for pickle
import sys as _sys
_sys.modules['__main__'].__dict__['to_str_global'] = to_str_global

try:
    import sklearn.compose._column_transformer as _ct
    getattr(_ct, "_RemainderColsList")
except Exception:
    class _RemainderColsList(list):
        pass
    try:
        import sklearn.compose._column_transformer as _ct2
        _ct2._RemainderColsList = _RemainderColsList
    except Exception:
        pass

def ensure_columns(df: pd.DataFrame, required_cols: list) -> pd.DataFrame:
    df2 = df.copy()
    missing = [c for c in required_cols if c not in df2.columns]
    for c in missing:
        df2[c] = np.nan
    return df2[required_cols]

def read_any(file_storage) -> pd.DataFrame:
    name = (file_storage.filename or "").lower()
    data = file_storage.read()

    if name.endswith(".csv"):
        # coba UTF-8 → CP1252 → Latin-1
        for enc in ("utf-8", "cp1252", "latin-1"):
            try:
                return pd.read_csv(io.BytesIO(data), encoding=enc, low_memory=False)
            except UnicodeDecodeError:
                continue
        # kalau tetap gagal, lempar error asli
        return pd.read_csv(io.BytesIO(data), low_memory=False)

    elif name.endswith((".xlsx", ".xls")):
        try:
            return pd.read_excel(io.BytesIO(data), engine="openpyxl")
        except Exception:
            # fallback umum
            return pd.read_excel(io.BytesIO(data))
    else:
        raise ValueError("Format tidak didukung. Upload CSV/XLSX.")

def load_artifacts():
    def _maybe(path, loader):
        return loader(path) if os.path.exists(path) else None

    delay_model = _maybe("delay_classifier.joblib", joblib.load)
    delay_meta  = _maybe("delay_classifier_meta.json", lambda p: json.load(open(p)))
    delay_feats = _maybe("delay_required_features.json", lambda p: json.load(open(p)))

    # 🔽 NEW: artefak REGRESI hari keterlambatan
    dday_model = _maybe("delay_days_regressor.joblib", joblib.load)
    dday_meta  = _maybe("delay_days_regressor_meta.json", lambda p: json.load(open(p)))
    dday_feats = _maybe("delay_days_required_features.json", lambda p: json.load(open(p)))

    return {
        "delay_model": delay_model,
        "delay_meta": delay_meta,
        "delay_feats": delay_feats,
        "dday_model": dday_model,         # NEW
        "dday_meta": dday_meta,           # NEW
        "dday_feats": dday_feats,         # NEW
    }


ART = load_artifacts()

def _load_json_if_exists(path, fallback=None):
    try:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return fallback

THRESHOLDS = _load_json_if_exists("thresholds.json", {"global": 0.55})  # {"global":0.55,"SURABAYA":0.60,...}

# ---- Seasonal mapping (helper global) ----
seasonal_map = {
    12: "Peak Season (Natal & Tahun Baru)",
    1:  "Backlog awal tahun",
    2:  "Imlek (Asia Timur)",
    3:  "Backlog pasca Imlek",
    5:  "Ramadan (permintaan naik)",
    6:  "Idul Fitri (slowdown distribusi)",
    8:  "Pra-Q4 high season",
    9:  "Pra-Q4 high season",
    11: "Persiapan liburan global"
}

def seasonal_context(order_date):
    """Kembalikan narasi musiman berdasar bulan order_date."""
    if order_date is None:
        return "Unknown"
    # normalisasi ke pandas Timestamp (aman untuk str/date/Timestamp)
    try:
        ts = pd.to_datetime(order_date, errors="coerce")
    except Exception:
        ts = pd.NaT
    if pd.isna(ts):
        return "Unknown"
    return seasonal_map.get(int(ts.month), "Normal season")

# === Heuristic Estimated Delay Days (tanpa model regresi) ===
def _seasonal_bump(season: str | None) -> int:
    if not season:
        return 0
    s = season.lower()
    # silakan sesuaikan rules di sini
    if ("peak" in s) or ("natal" in s) or ("tahun baru" in s):
        return 3
    if ("ramadan" in s) or ("idul fitri" in s):
        return 2
    return 0

def _heuristic_est_days(p: float | None, thr: float) -> float | None:
    # jika p < thr -> 0 hari
    if p is None or not np.isfinite(p):
        return None
    if p < thr:
        return 0.0
    # linear 5..~30 hari tergantung jarak dari threshold
    over = max(0.0, p - thr)          # 0..1
    return float(round(5 + over * 50))  # kira-kira 5..30

def _heuristic_est_days_context(
    p: float | None,
    thr: float,
    lead_time_days: float | None,
    season: str | None
) -> float | None:
    base = _heuristic_est_days(p, thr)
    if base is None:
        return None
    bump = 0
    if lead_time_days is not None and np.isfinite(lead_time_days) and lead_time_days < 3:
        bump += 2
    bump += _seasonal_bump(season)
    return float(max(0, round(base + bump)))


def _threshold_for(branch: str | None) -> float:
    try:
        if branch and branch in THRESHOLDS:
            return float(THRESHOLDS[branch])
        return float(THRESHOLDS.get("global", 0.55))
    except Exception:
        return 0.55

# === NEW: SHAP lightweight (untuk tree-based) ===
ART["shap_explainer"] = None
ART["feat_names_cls"] = None

def _prepare_shap_for_classifier():
    try:
        pipe = ART.get("delay_model")
        if pipe is None:
            return
        # pipeline di notebook: ("prep", ColumnTransformer) + ("model", XGBClassifier/Tree-based)
        prep = getattr(pipe, "named_steps", {}).get("prep")
        model = getattr(pipe, "named_steps", {}).get("model")
        if prep is None or model is None:
            return
        # Bangun nama fitur hasil transform
        feat_names = []
        if "num" in prep.named_transformers_:
            # NOTE: num_cols tidak disimpan; gunakan panjang output numeric dari transformer
            # kalau kamu menyimpan daftar num_cols saat training, prefer itu.
            pass
        if "cat" in prep.named_transformers_:
            try:
                ohe = prep.named_transformers_["cat"].named_steps["onehot"]
                # cat_cols tidak disimpan di artefak; kalau ada, gunakan
                cat_cols = getattr(ohe, "feature_names_in_", None)
                feat_names = list(ohe.get_feature_names_out(cat_cols)) if cat_cols is not None else list(ohe.get_feature_names_out())
            except Exception:
                feat_names = None

        # Siapkan explainer tree
        import shap
        ART["shap_explainer"] = shap.TreeExplainer(model)
        ART["feat_names_cls"] = feat_names
    except Exception:
        ART["shap_explainer"] = None
        ART["feat_names_cls"] = None

_prepare_shap_for_classifier()

def _is_admin():
    return current_user.is_authenticated and current_user.role == "admin"

# policy
ALLOW_ADMIN_EDIT_ORDERS = False   # << default: admin tidak boleh edit

def can_edit_order(o):
    return (current_user.is_authenticated and (
        (o.user_id == current_user.id) or
        (ALLOW_ADMIN_EDIT_ORDERS and _is_admin())
    ))

def can_delete_order(o):
    # kalau mau admin boleh hapus, biarkan _is_admin() di sini
    return current_user.is_authenticated and (_is_admin() or o.user_id == current_user.id)

def can_view_order(o):
    return current_user.is_authenticated and (_is_admin() or o.user_id == current_user.id)


# --- AUTH HELPERS
def admin_required(f):
    @wraps(f)
    @login_required
    def _wrap(*args, **kwargs):
        if not current_user.is_authenticated or current_user.role != "admin":
            abort(403)
        return f(*args, **kwargs)
    return _wrap


@app.route("/runs")
@login_required
def runs_list():
    q = PredictionRun.query.order_by(PredictionRun.created_at.desc())
    if not _is_admin():
        q = q.filter(PredictionRun.user_id == current_user.id)
    rows = q.limit(300).all()

    items = []
    for r in rows:
        csv_token = _token_from_path(r.csv_path, "predictions_", ".csv") if r.csv_path else None
        pdf_token = _token_from_path(r.pdf_path, "report_", ".pdf") if r.pdf_path else None
        items.append({
            "r": r,
            "csv_url": (url_for("download_csv", token=csv_token) if csv_token else None),
            "pdf_url": (url_for("download_pdf", token=pdf_token) if pdf_token else None),
            "dash_url": (url_for("dashboard", token=csv_token) if csv_token else None),  # NEW
        })
    return render_template("runs_list.html", title="Riwayat Prediksi", items=items, is_admin=_is_admin())

@app.route("/runs/<int:rid>")
@login_required
def runs_detail(rid):
    r = PredictionRun.query.get_or_404(rid)
    if (not _is_admin()) and (r.user_id != current_user.id):
        flash("Tidak boleh melihat run milik orang lain.", "warning")
        return redirect(url_for("runs_list"))

    csv_token = _token_from_path(r.csv_path, "predictions_", ".csv") if r.csv_path else None
    pdf_token = _token_from_path(r.pdf_path, "report_", ".pdf") if r.pdf_path else None

    csv_url = url_for("download_csv", token=csv_token) if csv_token else None
    pdf_url = url_for("download_pdf", token=pdf_token) if pdf_token else None

    return render_template("run_detail.html", title=f"Run #{r.id}", r=r, csv_url=csv_url, pdf_url=pdf_url)

@app.route("/runs/<int:run_id>/note", methods=["POST"])
@login_required
def runs_note(run_id):
    r = PredictionRun.query.get_or_404(run_id)
    if (not _is_admin()) and (r.user_id != current_user.id):
        abort(403)
    r.notes = (request.form.get("notes") or "").strip()
    db.session.commit()
    flash("Catatan disimpan.", "success")
    return redirect(url_for("runs_detail", rid=run_id))  

@app.route("/runs/<int:run_id>/delete", methods=["POST"])
@login_required
def runs_delete(run_id):
    r = PredictionRun.query.get_or_404(run_id)
    if (not _is_admin()) and (r.user_id != current_user.id):
        abort(403)
    # hapus file
    for p in [r.csv_path, r.pdf_path]:
        try:
            if p and os.path.exists(p): os.remove(p)
        except Exception:
            pass
    db.session.delete(r); db.session.commit()
    flash(f"Run #{run_id} dihapus.", "info")
    return redirect(url_for("runs_list"))

# ==== DASHBOARD ====
@app.route("/dashboard/<token>")
@login_required
def dashboard(token):
    thr = 0.5
    try:
        if ART and ART.get("delay_meta") and "best_threshold" in ART["delay_meta"]:
            thr = float(ART["delay_meta"]["best_threshold"])
    except Exception:
        thr = 0.5

    pre_rows = _rows_for_token(token)
    if not pre_rows:
        app.logger.warning("Dashboard: no rows to render for token=%s", token)

    return render_template(
        "dashboard.html",
        title=f"Interactive Dashboard — {token}",
        token=token,
        thr=thr,
        rows_json=json.dumps(pre_rows)
    )

def _rows_for_token(token: str) -> list[dict]:
    path = os.path.join(OUT_DIR, f"predictions_{token}.csv")
    app.logger.info("DASHBOARD: read %s (exists=%s)", path, os.path.exists(path))
   
    if not os.path.exists(path):
        app.logger.warning("rows_for_token: NOT FOUND %s", path)
        return []

    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception as e:
        app.logger.exception("rows_for_token: failed to read %s: %s", path, e)
        return []

    # Lengkapi year/month bila perlu
    if ("order_year" not in df.columns) or ("order_month" not in df.columns):
        if "order_date" in df.columns:
            od = pd.to_datetime(df["order_date"], errors="coerce")
            df["order_year"] = od.dt.year
            df["order_month"] = od.dt.month

    # Pastikan numeric -> python types
    for c in ["is_delayed_pred","delay_proba","order_year","order_month","estimated_delay_days"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Pastikan teks bersih
    for c in ["branch","shipping_line","origin","pol","pod","container_type","order_category","seasonal_context"]:
        if c in df.columns:
            df[c] = df[c].astype("string").where(df[c].notna(), None)

    keep_cols = [c for c in [
        "branch","shipping_line","origin","pol","pod",
        "container_type","order_category",
        "is_delayed_pred","delay_proba","estimated_delay_days",
        "order_year","order_month","seasonal_context"
    ] if c in df.columns]

    if not keep_cols:
        # fallback: kirim semua kolom biar ALL.length != 0, meskipun JS mungkin tak pakai semuanya
        keep_cols = list(df.columns)

    rows = []
    for _, sr in df[keep_cols].iterrows():
        rec = {}
        for k, v in sr.items():
            if pd.isna(v):             rec[k] = None
            elif isinstance(v, np.integer):  rec[k] = int(v)
            elif isinstance(v, np.floating): rec[k] = float(v)
            else:                        rec[k] = str(v)
        rows.append(rec)

    app.logger.info("rows_for_token: %d rows, cols=%s, token=%s", len(rows), keep_cols, token)
    return rows

# Models
class User(db.Model, UserMixin):
    __tablename__ = "users"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(255), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), default="user")  # "admin" or "user"
    is_active = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def set_password(self, pw: str):
        self.password_hash = generate_password_hash(pw)

    def check_password(self, pw: str) -> bool:
        return check_password_hash(self.password_hash, pw)

class Order(db.Model):
    __tablename__ = "orders"

    id = db.Column(db.Integer, primary_key=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # pemilik data
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)
    user = db.relationship("User", backref="orders")

    # --- FK ke master (tanpa Branch) ---
    payment_method_id = db.Column(db.Integer, db.ForeignKey("payment_methods.id"), nullable=True)
    order_category_id = db.Column(db.Integer, db.ForeignKey("order_categories.id"), nullable=True)
    container_type_id = db.Column(db.Integer, db.ForeignKey("container_types.id"), nullable=True)
    
    # relationships
    payment_method_ref = db.relationship("PaymentMethod")
    order_category_ref = db.relationship("OrderCategory")
    container_type_ref = db.relationship("ContainerType")

    # kolom string lama (kompat)
    branch          = db.Column(db.String(120))   # <- tetap string biasa
    shipping_line   = db.Column(db.String(120))
    sales_code      = db.Column(db.String(120))
    origin          = db.Column(db.String(120))
    pol             = db.Column(db.String(120))
    pod             = db.Column(db.String(120))
    container_type  = db.Column(db.String(120))
    payment_method  = db.Column(db.String(120))
    order_category  = db.Column(db.String(120))

    # tanggal & turunan
    order_date      = db.Column(db.Date)
    plan_date       = db.Column(db.Date)
    lead_time_days  = db.Column(db.Integer)
    order_year      = db.Column(db.Integer)
    order_month     = db.Column(db.Integer)
    order_dayofweek = db.Column(db.Integer)

    # hasil prediksi
    is_delayed_pred = db.Column(db.Integer)  # 0/1
    delay_proba     = db.Column(db.Float)

    # NEW: estimasi jumlah hari keterlambatan (hasil regresi)
    delay_days_est  = db.Column(db.Float)

    # helper label
    @property
    def branch_label(self):
        return self.branch

    @property
    def payment_method_label(self):
        return self.payment_method_ref.name if self.payment_method_ref else self.payment_method

    @property
    def order_category_label(self):
        return self.order_category_ref.name if self.order_category_ref else self.order_category

    @property
    def container_type_label(self):
        return self.container_type_ref.name if self.container_type_ref else self.container_type

    def __repr__(self):
        return f"<Order #{self.id} {self.branch_label or ''} {self.shipping_line or ''}>"

class PredictionRun(db.Model):
    __tablename__ = "prediction_runs"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=True)
    user = db.relationship("User", backref="runs")

    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    source_filename = db.Column(db.String(255))
    n_rows = db.Column(db.Integer)

    did_delay = db.Column(db.Boolean, default=False)
    threshold_used = db.Column(db.Float)

    delayed_n = db.Column(db.Integer)       # jumlah prediksi telat
    delayed_pct = db.Column(db.Float)       # persentase telat (0-100)    # rata-rata prediksi revenue

    csv_path = db.Column(db.String(400))
    pdf_path = db.Column(db.String(400))
    notes = db.Column(db.Text)

    def __repr__(self):
        return f"<Run #{self.id} {self.source_filename or ''}>"

# --- Master tables ---
class PaymentMethod(db.Model):
    __tablename__ = "payment_methods"
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), unique=True, nullable=False)
    is_active = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class OrderCategory(db.Model):
    __tablename__ = "order_categories"
    id = db.Column(db.Integer, primary_key=True)
    code = db.Column(db.String(64), unique=True, nullable=False)
    name = db.Column(db.String(120), nullable=False)
    is_active = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class ContainerType(db.Model):
    __tablename__ = "container_types"
    id = db.Column(db.Integer, primary_key=True)
    code = db.Column(db.String(64), unique=True, nullable=False)
    name = db.Column(db.String(120), nullable=False)
    is_active = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

def _seed_payment_methods():
    names = ("TUNAI", "KREDIT")
    changed = False
    for name in names:
        pm = PaymentMethod.query.filter(db.func.lower(PaymentMethod.name) == name.lower()).first()
        if not pm:
            db.session.add(PaymentMethod(name=name, is_active=True))
            changed = True
        elif pm.is_active is False:
            pm.is_active = True
            changed = True
    if changed:
        db.session.commit()

def _seed_container_types():
    wanted = [("20", "20"), ("40", "40")]
    changed = False
    for code, name in wanted:
        ct = ContainerType.query.filter(db.func.lower(ContainerType.code) == code.lower()).first()
        if not ct:
            db.session.add(ContainerType(code=code, name=name, is_active=True))
            changed = True
        else:
            if (ct.name != name) or (ct.is_active is False):
                ct.name = name
                ct.is_active = True
                changed = True
    # opsional: nonaktifkan yang lain
    others = ContainerType.query.filter(~ContainerType.code.in_(["20","40"])).all()
    for o in others:
        if o.is_active:
            o.is_active = False
            changed = True
    if changed:
        db.session.commit()


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))

def _master_lists():
    payments   = PaymentMethod.query.filter_by(is_active=True).order_by(PaymentMethod.name.asc()).all()
    categories = OrderCategory.query.filter_by(is_active=True).order_by(OrderCategory.name.asc()).all()
    containers = ContainerType.query.filter_by(is_active=True).order_by(ContainerType.name.asc()).all()
    return payments, categories, containers

def _v(req, name):
    val = (req.form.get(name) or "").strip()
    return val if val != "" else None


def make_single_row_from_form(req):
    row = {}
    row["branch"]          = _v(req, "branch")
    row["shipping_line"]   = _v(req, "shipping_line")
    row["sales_code"]      = _v(req, "sales_code")
    row["origin"]          = _v(req, "origin")
    row["pol"]             = _v(req, "pol")
    row["pod"]             = _v(req, "pod")
    row["container_type"]  = _v(req, "container_type")
    row["payment_method"]  = _v(req, "payment_method")
    row["order_category"]  = _v(req, "order_category")

    from pandas import to_datetime
    order_date = to_datetime(_v(req, "order_date"), errors="coerce")
    plan_date  = to_datetime(_v(req, "plan_date"),  errors="coerce")
    row["order_date"] = order_date
    row["plan_date"]  = plan_date

    if pd.notna(order_date):
        row["order_year"]      = order_date.year
        row["order_month"]     = order_date.month
        row["order_dayofweek"] = order_date.dayofweek
    if pd.notna(order_date) and pd.notna(plan_date):
        row["lead_time_days"]  = (plan_date - order_date).days

    row["delay_days"]     = np.nan
    row["delay_category"] = np.nan

    return pd.DataFrame([row])


def _html_table(df, n=10):
    if df is None or len(df) == 0:
        return None
    return df.head(n).to_html(
        classes="table table-sm table-striped",
        index=False,
        float_format=lambda x: f"{x:,.2f}"
    )

# Auth Routes
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        return render_template("login.html", title="Login")
    email = (request.form.get("email") or "").strip().lower()
    pw    = (request.form.get("password") or "")
    user = User.query.filter_by(email=email).first()
    if not user or not user.check_password(pw):
        flash("Email atau password salah.", "danger")
        return redirect(url_for("login"))
    if not user.is_active:
        flash("Akun nonaktif. Hubungi admin.", "warning")
        return redirect(url_for("login"))
    login_user(user)
    flash(f"Halo, {user.name}!", "success")
    return redirect(url_for("home"))

def _owner_or_admin(order):
    return current_user.is_authenticated and (_is_admin() or order.user_id == current_user.id)

ALLOW_SIGNUP = os.environ.get("ALLOW_SIGNUP", "1") == "1"

@app.route("/register", methods=["GET","POST"])
def register():
    if request.method == "GET":
        return render_template("register.html", title="Register")
    name = (request.form.get("name") or "").strip()
    email = (request.form.get("email") or "").strip().lower()
    pw = (request.form.get("password") or "")
    if not name or not email or not pw:
        flash("Nama, email, dan password wajib diisi.", "warning")
        return redirect(url_for("register"))
    if User.query.filter_by(email=email).first():
        flash("Email sudah terdaftar.", "warning")
        return redirect(url_for("register"))
    u = User(name=name, email=email, role="user", is_active=True)
    u.set_password(pw)
    db.session.add(u); db.session.commit()
    flash("Registrasi berhasil. Silakan login.", "success")
    return redirect(url_for("login"))

# ========== USER AREA ==========
@app.route("/me")
@login_required
def me():
    runs = (PredictionRun.query
            .filter(PredictionRun.user_id == current_user.id)
            .order_by(PredictionRun.created_at.desc())
            .limit(200).all())
    return render_template("me.html", title="Workspace", runs=runs)

@app.route("/generate/<token>")
@login_required
def prediction_generate(token):
    rows = _rows_for_token(token)
    return render_template("prediction_generate.html",
                           title=f"Prediction — {token}",
                           token=token,
                           rows_json=json.dumps(rows))

# ===== Profile (view + update) =====
@app.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    if request.method == "GET":
        return render_template("profile.html", title="Profil Saya", user=current_user)

    name  = (request.form.get("name")  or "").strip()
    email = (request.form.get("email") or "").strip().lower()

    cur_pw = request.form.get("current_password") or ""
    new_pw = request.form.get("new_password") or ""
    conf   = request.form.get("confirm_password") or ""

    # update identitas dasar
    if name:
        current_user.name = name
    if email and email != current_user.email:
        # pastikan unik
        exists = User.query.filter(db.func.lower(User.email) == email, User.id != current_user.id).first()
        if exists:
            flash("Email sudah digunakan akun lain.", "warning")
            return redirect(url_for("profile"))
        current_user.email = email

    # ganti password (opsional)
    if new_pw:
        if not current_user.check_password(cur_pw):
            flash("Password saat ini salah.", "danger")
            return redirect(url_for("profile"))
        if len(new_pw) < 6:
            flash("Password baru minimal 6 karakter.", "warning")
            return redirect(url_for("profile"))
        if new_pw != conf:
            flash("Konfirmasi password tidak cocok.", "warning")
            return redirect(url_for("profile"))
        current_user.set_password(new_pw)

    try:
        db.session.commit()
        flash("Profil berhasil diperbarui.", "success")
    except Exception as e:
        db.session.rollback()
        flash(f"Gagal menyimpan profil: {e}", "danger")

    return redirect(url_for("profile"))

# ========== ADMIN AREA ==========
@app.route("/admin")
@admin_required
def admin_home():
    now = datetime.utcnow()
    since = now - timedelta(days=7)

    users_total = db.session.query(func.count(User.id)).scalar()
    orders_total = db.session.query(func.count(Order.id)).scalar()
    runs_total   = db.session.query(func.count(PredictionRun.id)).scalar()

    # total run 7 hari terakhir
    runs_7d = (
        db.session.query(func.count(PredictionRun.id))
        .filter(PredictionRun.created_at >= since)
        .scalar()
    )

    # run yang “sukses” (ada prediksi delay)
    runs_ok_7d = (
        db.session.query(func.count(PredictionRun.id))
        .filter(
            PredictionRun.created_at >= since,
            PredictionRun.did_delay.is_(True)
        )
        .scalar()
    )

    success_rate = (runs_ok_7d / runs_7d * 100.0) if runs_7d else 0.0

    high_risk_rate = (
        db.session.query(func.avg(case((Order.is_delayed_pred == 1, 1), else_=0)))
        .filter(Order.created_at >= since)
        .scalar() or 0.0
    ) * 100.0

    runs_series = (
        db.session.query(func.date(PredictionRun.created_at), func.count())
        .filter(PredictionRun.created_at >= since)
        .group_by(func.date(PredictionRun.created_at))
        .order_by(func.date(PredictionRun.created_at))
        .all()
    )

    since_30 = datetime.utcnow() - timedelta(days=30)
    pct = func.avg(case((Order.is_delayed_pred == 1, 1), else_=0)).label('pct')
    n   = func.count(Order.id).label('n')

    top_branches = (
        db.session.query(Order.branch.label('branch'), n, pct)
        .filter(Order.created_at >= since_30)
        .group_by(Order.branch)
        .order_by(pct.desc(), n.desc())
        .limit(5)
        .all()
    )

    return render_template(
        "admin_home.html",
        totals={"users": users_total, "runs": runs_total, "orders": orders_total},
        success_rate=round(success_rate, 1),
        high_risk_rate=round(high_risk_rate, 1),
        runs_series=runs_series,
        top_branches=top_branches,
        users=User.query.order_by(User.created_at.desc()).limit(5).all(),
        runs=PredictionRun.query.order_by(PredictionRun.created_at.desc()).limit(5).all(),
    )

@app.route("/admin/import-orders", methods=["GET","POST"])
@admin_required
def import_orders():
    if request.method == "GET":
        return render_template("import_orders.html", title="Import Orders")
    f = request.files.get("file")
    if not f:
        flash("Pilih file Excel/CSV.", "warning")
        return redirect(url_for("import_orders"))
    df = read_any(f)
    df = prepare_features(df)
    rows = []
    for _, r in df.iterrows():
        o = Order(
            branch=r.get("branch"), shipping_line=r.get("shipping_line"),
            sales_code=r.get("sales_code"), origin=r.get("origin"),
            pol=r.get("pol"), pod=r.get("pod"),
            container_type=r.get("container_type"),
            payment_method=r.get("payment_method"),
            order_category=r.get("order_category"),
            order_date=(pd.to_datetime(r.get("order_date"), errors="coerce").date()
                        if pd.notna(r.get("order_date")) else None),
            plan_date=(pd.to_datetime(r.get("plan_date"), errors="coerce").date()
                        if pd.notna(r.get("plan_date")) else None)
        )
        _compute_derived_fields(o)
        rows.append(o)
    if rows:
        db.session.add_all(rows); db.session.commit()
        flash(f"Import selesai: {len(rows)} orders.", "success")
    else:
        flash("Tidak ada baris valid untuk diimport.", "warning")
    return redirect(url_for("orders_list"))

@app.route("/admin/users")
@admin_required
def users_admin():
    users = User.query.order_by(User.created_at.desc()).all()
    return render_template("users_admin.html", title="Manage Users", users=users)

@app.route("/admin/users/create", methods=["POST"])
@admin_required
def users_create():
    name = (request.form.get("name") or "").strip()
    email = (request.form.get("email") or "").strip().lower()
    pw = (request.form.get("password") or "")
    role = (request.form.get("role") or "user").strip().lower()
    if not (name and email and pw):
        flash("Nama, email, dan password wajib.", "warning")
        return redirect(url_for("users_admin"))
    if User.query.filter_by(email=email).first():
        flash("Email sudah ada.", "danger")
        return redirect(url_for("users_admin"))
    u = User(name=name, email=email, role=role)
    u.set_password(pw)
    db.session.add(u); db.session.commit()
    flash("User created.", "success")
    return redirect(url_for("users_admin"))

# CRUD Orders
def _seasonal_context_from_date(d):
    """
    Kembalikan label musim khusus untuk sebuah tanggal.
    Output contoh: 'Q4; Natal/Tahun Baru' atau 'Ramadan' atau 'Normal'
    """
    if d is None:
        return "Normal"

    # terima tipe string / datetime / date
    if isinstance(d, str):
        try:
            d = datetime.fromisoformat(d).date()
        except Exception:
            try:
                d = datetime.strptime(d, "%Y-%m-%d").date()
            except Exception:
                return "Normal"
    elif hasattr(d, "date"):  # pandas.Timestamp / datetime
        d = d.date()

    m = d.month
    labels = []

    # Q4 (Okt–Des)
    if m in (10, 11, 12):
        labels.append("Q4")

    # Natal/Tahun Baru (Des–Jan)
    if m in (12, 1):
        labels.append("Natal/Tahun Baru")

    # Ramadan (perkiraan Mar–Apr, sesuaikan jika kamu punya kalender akurat)
    if m in (3, 4):
        labels.append("Ramadan")

    return "; ".join(labels) if labels else "Normal"


@app.route("/api/predict", methods=["POST"])
@login_required
def api_predict():
    if not request.is_json:
        return jsonify({"error": "Expect application/json"}), 400
    payload = request.get_json(silent=True) or {}
    try:
        df_in = pd.DataFrame([payload])
        df_in = prepare_features(df_in)

        # Klasifikasi
        proba = None; label = None; thr_used = None
        if ART.get("delay_model") is None or ART.get("delay_feats") is None:
            return jsonify({"error": "Delay classifier artifact not found."}), 503

        Xd = ensure_columns(df_in, ART["delay_feats"])
        proba = float(ART["delay_model"].predict_proba(Xd)[:, 1][0])

        branch = str(df_in.get("branch", [None])[0]) if "branch" in df_in.columns else None
        thr_used = _threshold_for(branch)
        label = "Delayed" if proba >= thr_used else "On-time"

        # Regresi (conditional)
        est_days = 0.0
        if label == "Delayed" and ART.get("dday_model") is not None and ART.get("dday_feats") is not None:
            Xr = ensure_columns(df_in, ART["dday_feats"])
            try:
                est_days = float(ART["dday_model"].predict(Xr)[0])
                est_days = max(0.0, est_days)
            except Exception:
                est_days = None

        # SHAP top-3
        top_factors = []
        try:
            pipe = ART.get("delay_model")
            prep = pipe.named_steps["prep"]
            Xt = prep.transform(Xd)
            if hasattr(Xt, "toarray"):
                Xt = Xt.toarray()
            if ART.get("shap_explainer") is not None:
                import numpy as np
                sv = ART["shap_explainer"].shap_values(Xt)
                vals = sv[0] if isinstance(sv, list) else sv
                abs_vals = np.abs(vals[0])
                idx = abs_vals.argsort()[::-1][:3]
                names = ART.get("feat_names_cls")
                for j in idx:
                    name = names[j] if (names and j < len(names)) else f"f{j}"
                    sign = "+" if vals[0][j] > 0 else "-"
                    top_factors.append(f"{name} ({sign}{abs(vals[0][j]):.3f})")
        except Exception:
            top_factors = []

        # Seasonal context
        od = None
        if "order_date" in df_in.columns and pd.notna(df_in.loc[0, "order_date"]):
            od = pd.to_datetime(df_in.loc[0, "order_date"], errors="coerce")
        season = _seasonal_context_from_date(od)

        resp = {
            "probability_delay": proba,
            "threshold_used": thr_used,
            "predicted_status": label,
            "estimated_delay_days": (est_days if label == "Delayed" else 0.0),
            "top_factors": top_factors,
            "seasonal_context": season,
            "model_version": {
                "cls": (ART.get("delay_meta", {}) or {}).get("model", "unknown"),
                "reg": (ART.get("dday_meta",  {}) or {}).get("model", "unknown"),
            },
            "generated_at": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "warnings": []
        }
        return jsonify(resp), 200

    except Exception as e:
        app.logger.exception("/api/predict failed")
        return jsonify({"error": str(e)}), 500


@app.route("/orders/new", methods=["GET", "POST"])
@login_required
def orders_new():
    if request.method == "GET":
        payments, categories, containers = _master_lists()
        return render_template(
            "orders_form.html",
            title="New Order",
            row=None,
            action_url=url_for("orders_new"),
            payments=payments, categories=categories, containers=containers,
        )

    # --- POST ---
    def _g(name): return (request.form.get(name) or "").strip() or None
    from pandas import to_datetime
    od = to_datetime(_g("order_date"), errors="coerce")
    pd_ = to_datetime(_g("plan_date"),  errors="coerce")

    o = Order(
        shipping_line=_g("shipping_line"),
        sales_code=_g("sales_code"),
        origin=_g("origin"), pol=_g("pol"), pod=_g("pod"),
        order_date=(od.date() if pd.notna(od) else None),
        plan_date=(pd_.date() if pd.notna(pd_) else None)
    )

    o.branch = _g("branch")

    pid  = request.form.get("payment_method_id", type=int)
    cid  = request.form.get("order_category_id", type=int)
    ctid = request.form.get("container_type_id", type=int)

    o.payment_method_id  = pid  or None
    o.order_category_id  = cid  or None
    o.container_type_id  = ctid or None

    # sinkronkan label string (penting untuk fitur model sebelum commit)
    if pid:
        p = PaymentMethod.query.get(pid); o.payment_method = p.name if p else o.payment_method
    else:
        o.payment_method = _g("payment_method") or o.payment_method

    if cid:
        c = OrderCategory.query.get(cid); o.order_category = c.name if c else o.order_category
    else:
        o.order_category = _g("order_category") or o.order_category

    if ctid:
        ct = ContainerType.query.get(ctid); o.container_type = ct.name if ct else o.container_type
    else:
        o.container_type = _g("container_type") or o.container_type

    _compute_derived_fields(o)
    o.user_id = current_user.id

    # NEW — idempoten sederhana untuk cegah duplikat
    fp = (o.branch, o.shipping_line, o.origin, o.pol, o.pod, o.order_date, o.plan_date, o.user_id)
    dupe = db.session.query(Order.id).filter(
        Order.branch==fp[0], Order.shipping_line==fp[1],
        Order.origin==fp[2], Order.pol==fp[3], Order.pod==fp[4],
        Order.order_date==fp[5], Order.plan_date==fp[6],
        Order.user_id==fp[7]
    ).order_by(Order.created_at.desc()).first()
    if dupe:
        flash("Sepertinya data yang sama baru tersimpan. Duplikat dibatalkan.", "warning")
        return redirect(url_for("orders_list"))

    # Prediksi on-demand dari tombol
    if request.form.get("action") == "predict":
        _predict_for_order(o)  # ini juga akan mengisi delay_days_est kalau artefak ada

    try:
        db.session.add(o); db.session.commit()
        flash("Order created.", "success")
        return redirect(url_for("order_insight", oid=o.id))
    except Exception as e:
        db.session.rollback()
        app.logger.exception("Gagal simpan order")
        flash(f"Gagal menyimpan order: {e}", "danger")
        return redirect(url_for("orders_new"))

def safe_lead_time(order_date, plan_date):
    if not order_date or not plan_date:
        return None
    # jadikan date
    od = pd.to_datetime(order_date).date() if hasattr(order_date, "strftime") is False else order_date
    pd_ = pd.to_datetime(plan_date).date() if hasattr(plan_date, "strftime") is False else plan_date
    lt = (pd_ - od).days
    if lt < 0:
        # tandai tidak valid & set 0 agar tidak menyesatkan aturan
        return 0
    return lt


@app.route("/orders/<int:oid>/edit", methods=["GET", "POST"])
@login_required
def orders_edit(oid):
    o = Order.query.get_or_404(oid)
    if not can_edit_order(o): abort(403)
    if request.method == "GET":
            payments, categories, containers = _master_lists()
            return render_template(
            "orders_form.html",
            title=f"Edit Order #{oid}",
            row=o,
            action_url=url_for("orders_edit", oid=oid),
            payments=payments, categories=categories, containers=containers,
        )

    def _g(name): return (request.form.get(name) or "").strip() or None
    from pandas import to_datetime
    od = to_datetime(_g("order_date"), errors="coerce")
    pd_ = to_datetime(_g("plan_date"),  errors="coerce")

    o.shipping_line = _g("shipping_line")
    o.sales_code    = _g("sales_code")
    o.origin, o.pol, o.pod = _g("origin"), _g("pol"), _g("pod")
    o.order_date = (od.date() if pd.notna(od) else None)
    o.plan_date  = (pd_.date() if pd.notna(pd_) else None)

    # set branch dari input teks
    o.branch = _g("branch")

    pid  = request.form.get("payment_method_id", type=int)
    cid  = request.form.get("order_category_id", type=int)
    ctid = request.form.get("container_type_id", type=int)

    o.payment_method_id = pid or None
    o.order_category_id = cid or None
    o.container_type_id = ctid or None

    if pid:
        p = PaymentMethod.query.get(pid); 
        if p: o.payment_method = p.name
    else:
        o.payment_method = _g("payment_method") or o.payment_method

    if cid:
        c = OrderCategory.query.get(cid); 
        if c: o.order_category = c.name
    else:
        o.order_category = _g("order_category") or o.order_category

    if ctid:
        ct = ContainerType.query.get(ctid); 
        if ct: o.container_type = ct.name
    else:
        o.container_type = _g("container_type") or o.container_type

    _compute_derived_fields(o)

    if request.form.get("action") == "predict":
        _predict_for_order(o)

    try:
        db.session.commit()
        flash("Order updated.", "success")
    except Exception as e:
        db.session.rollback()
        flash(f"Gagal mengubah order: {e}", "danger")

    return redirect(url_for("orders_list"))

@app.route("/orders/<int:oid>/delete", methods=["POST"])
@login_required
def orders_delete(oid):
    o = Order.query.get_or_404(oid)
    if not can_delete_order(o): abort(403)
    db.session.delete(o); db.session.commit()
    flash("Order deleted.", "info")
    return redirect(url_for("orders_list"))

# ===== Order Insight (detail + rekomendasi ringan) =====
@app.route("/orders/<int:oid>/insight")
@login_required
def order_insight(oid):
    o = Order.query.get_or_404(oid)
    if not can_view_order(o):
        abort(403)

    # --- pastikan field turunan & prediksi terisi ---
    need_commit = False
    if o.is_delayed_pred is None or o.delay_proba is None or getattr(o, "delay_days_est", None) is None:
        _compute_derived_fields(o)
        try:
            _predict_for_order(o)   # isi is_delayed_pred, delay_proba, delay_days_est, dst.
            need_commit = True
        except Exception:
            pass
    if need_commit:
        try:
            db.session.commit()
        except Exception:
            db.session.rollback()

    # --- seasonal label (fallback aman) ---
    try:
        season_label = _seasonal_context_from_date(o.order_date) if o.order_date else "Unknown"
    except Exception:
        month = getattr(o.order_date, "month", None)
        seasonal_map = {
            12: "Natal/Tahun Baru (peak)",
            1:  "Awal tahun (backlog)",
            2:  "Imlek (beberapa lintas Asia)",
            3:  "Pasca Imlek (backlog)",
            5:  "Ramadan",
            6:  "Idul Fitri (slowdown)",
            8:  "Pra-Q4",
            9:  "Pra-Q4",
            11: "Pra-liburan global",
        }
        season_label = seasonal_map.get(month, "Normal") if month else "Unknown"

    # --- gunakan helper baru: reasons/recs/summary/label ---
    reasons     = _delay_reasons_for_order(o)
    recs        = _mitigation_recommendations_for_order(o)
    summary_msg = _prediction_summary_message(o)                 # untuk box info di UI
    risk_label  = risk_label_from_prob(o.delay_proba)            # "Low"/"Medium"/"High"/"Unknown"

    return render_template(
        "order_insight.html",
        title=f"Order #{o.id} — Insight",
        o=o,
        reasons=reasons,
        recs=recs,
        season_label=season_label,
        summary_msg=summary_msg,
        risk_label=risk_label,
    )


@app.route("/healthz")
def healthz():
    ok = bool(ART.get("delay_model")) and bool(ART.get("delay_feats"))
    return jsonify({
        "ok": ok,
        "has_regressor": bool(ART.get("dday_model")) and bool(ART.get("dday_feats")),
        "model_meta": ART.get("delay_meta", {}),
        "reg_meta": ART.get("dday_meta", {}),
        "time": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    }), (200 if ok else 503)


@app.route("/orders/<int:oid>/predict", methods=["POST"])
@login_required
def orders_predict(oid):
    o = Order.query.get_or_404(oid)   
    if not can_edit_order(o): abort(403)
    _compute_derived_fields(o)
    _predict_for_order(o)
    db.session.commit()
    flash("Prediction updated for the order.", "success")
    return redirect(url_for("orders_list"))

def _compute_derived_fields(order: "Order"):
    # hitung FE ringan dari tanggal
    if order.order_date and order.plan_date:
        order.lead_time_days = (order.plan_date - order.order_date).days
    if order.order_date:
        order.order_year = order.order_date.year
        order.order_month = order.order_date.month
        order.order_dayofweek = order.order_date.weekday()

def _predict_for_order(order: "Order"):
    # siapkan satu baris fitur mentah
    row = {
        "branch": order.branch_label,
        "shipping_line": order.shipping_line,
        "sales_code": order.sales_code,
        "origin": order.origin, "pol": order.pol, "pod": order.pod,
        "container_type": order.container_type_label,
        "payment_method": order.payment_method_label,
        "order_category": order.order_category_label,
        "order_date": order.order_date, "plan_date": order.plan_date,
    }
    df1 = pd.DataFrame([row])
    df1 = prepare_features(df1)

    # ===== 1) KLASIFIKASI =====
    order.is_delayed_pred = None
    order.delay_proba = None
    used_thr = None

    if ART.get("delay_model") is not None and ART.get("delay_feats") is not None:
        Xd = ensure_columns(df1, ART["delay_feats"])
        try:
            proba = float(ART["delay_model"].predict_proba(Xd)[:, 1][0])
            used_thr = _threshold_for(order.branch_label)
            order.delay_proba = proba
            order.is_delayed_pred = int(proba >= used_thr)
        except Exception:
            pass

    # ===== 2) REGRESI (conditional) =====
    order.delay_days_est = None
    if order.is_delayed_pred == 1 and ART.get("dday_model") is not None and ART.get("dday_feats") is not None:
        Xr = ensure_columns(df1, ART["dday_feats"])
        try:
            est = float(ART["dday_model"].predict(Xr)[0])
            order.delay_days_est = max(0.0, est)  # clamp negatif -> 0
        except Exception:
            order.delay_days_est = None

    # ===== 3) SHAP top-3 per order (jika memungkinkan) =====
    top_factors = []
    try:
        pipe = ART.get("delay_model")
        if pipe is not None and ART.get("shap_explainer") is not None:
            prep = pipe.named_steps["prep"]
            Xt = prep.transform(Xd)
            if hasattr(Xt, "toarray"):
                Xt = Xt.toarray()
            sv = ART["shap_explainer"].shap_values(Xt)
            vals = sv[0] if isinstance(sv, list) else sv  # kompabilitas multiclass
            abs_vals = np.abs(vals[0])
            idx = abs_vals.argsort()[::-1][:3]
            names = ART.get("feat_names_cls")
            for j in idx:
                name = names[j] if (names and j < len(names)) else f"f{j}"
                sign = "+" if vals[0][j] > 0 else "-"
                top_factors.append(f"{name} ({sign}{abs(vals[0][j]):.3f})")
    except Exception:
        top_factors = []

    # ===== 4) seasonal context =====
    season = _seasonal_context_from_date(order.order_date)

    return {"threshold_used": used_thr, "top_factors": top_factors, "seasonal_context": season}

@app.route("/logout")
@login_required
def logout():
    logout_user()
    flash("Anda sudah logout.", "info")
    return redirect(url_for("login"))

# Main (Batch CSV)
@app.route("/", methods=["GET", "POST"], endpoint="home")
@login_required
def home():
    global ART
    if request.method == "GET":
        return render_template("index.html", title=APP_TITLE, art=ART)

    try:
        import numpy as np, pandas as pd
        ART = load_artifacts()  # refresh artefak kalau ada file baru

        file = request.files.get("file")
        do_delay    = "do_delay" in request.form
        drop_nulls_features = "drop_nulls_features" in request.form
        drop_nulls_all      = "drop_nulls_all" in request.form
        keep_only_features  = "keep_only_features" in request.form

        # threshold override (opsional)
        thr_override = None
        raw_thr = (request.form.get("thr_override") or "").strip()
        if raw_thr:
            try:
                thr_override = float(raw_thr)
                if not (0.0 <= thr_override <= 1.0):
                    raise ValueError
            except Exception:
                flash("Nilai threshold tidak valid (0–1). Dikosongkan.", "warning")
                thr_override = None

        if not file or file.filename == "":
            flash("Pilih file CSV/XLSX terlebih dahulu.", "warning")
            return redirect(url_for("home"))

        # baca file (robust encoding/xlsx)
        try:
            df_raw = read_any(file)
        except Exception as e:
            flash(f"Gagal membaca file: {e}", "danger")
            return redirect(url_for("home"))

        # prep
        df_prep = prepare_features(df_raw)
        results = df_prep.copy()
        used_feature_cols = []

        # ... di dalam def home(), setelah df_prep dibuat:
        try:
            if "order_date" in df_prep.columns:
                df_prep["seasonal_context"] = df_prep["order_date"].apply(seasonal_context)
                # ikutkan ke results juga (agar ikut tersimpan & tampil)
                if "seasonal_context" not in results.columns:
                    results["seasonal_context"] = None
                results.loc[df_prep.index, "seasonal_context"] = df_prep["seasonal_context"]
        except Exception:
            # aman-aman saja kalau gagal, kolom tidak wajib
            pass


        if drop_nulls_all:
            before = len(df_prep)
            df_tmp = df_prep.dropna(how="any")
            if len(df_tmp) == 0:
                flash(f"Drop-NULL all: {before} → 0 baris. Dilewati (pakai imputasi penuh).", "warning")
            else:
                df_prep = df_tmp
                results = results.loc[df_prep.index].copy()
                flash(f"Drop-NULL all: {before} → {len(df_prep)} baris.", "info")

        # ===== DELAY =====
        delay_summary = None
        if do_delay:
            if ART.get("delay_model") is None or ART.get("delay_feats") is None:
                flash("Model/fitur delay tidak ditemukan.", "danger")
            else:
                Xd_full = ensure_columns(df_prep, ART["delay_feats"])
                if drop_nulls_features:
                    mask = Xd_full.notna().all(axis=1).values
                    Xd = Xd_full if mask.sum()==0 else Xd_full.loc[mask]
                    if mask.sum()==0:
                        flash("Delay: semua baris NULL di fitur → fallback imputasi penuh.", "warning")
                else:
                    Xd = Xd_full

                res_idx = Xd.index
                proba = ART["delay_model"].predict_proba(Xd)[:, 1]
                thr = thr_override if (thr_override is not None) else float(ART.get("delay_meta", {}).get("best_threshold", 0.5))
                pred = (proba >= thr).astype(int)

                for c in ["delay_proba", "is_delayed_pred"]:
                    if c not in results.columns:
                        results[c] = np.nan
                results.loc[res_idx, "delay_proba"] = proba
                results.loc[res_idx, "is_delayed_pred"] = pred

                delay_summary = {
                    "pred_delayed": int((pred == 1).sum()),
                    "total": int(len(pred)),
                    "pct": round(float((pred == 1).mean() * 100), 1),
                    "thr": float(thr)
                }
                used_feature_cols += ART["delay_feats"]

                    # ===== DELAY-DAYS (REGRESSION) — optional, jalan jika artefak ada =====
        if ART.get("dday_model") is not None and ART.get("dday_feats") is not None:
            Xr_full = ensure_columns(df_prep, ART["dday_feats"])
            if drop_nulls_features:
                mask = Xr_full.notna().all(axis=1).values
                Xr = Xr_full if mask.sum() == 0 else Xr_full.loc[mask]
                res_idx = Xr.index
            else:
                Xr = Xr_full
                res_idx = Xr.index
            try:
                est = ART["dday_model"].predict(Xr)
                if "estimated_delay_days" not in results.columns:
                    results["estimated_delay_days"] = np.nan
                # hanya isi nilai untuk baris yg diprediksi DELAY (kalau kolom ada)
                if "is_delayed_pred" in results.columns:
                    idx_delayed = results.loc[res_idx].index[results.loc[res_idx, "is_delayed_pred"].astype(float) == 1.0]
                    results.loc[idx_delayed, "estimated_delay_days"] = np.maximum(est, 0.0)
                else:
                    results.loc[res_idx, "estimated_delay_days"] = np.maximum(est, 0.0)
            except Exception:
                if "estimated_delay_days" not in results.columns:
                    results["estimated_delay_days"] = np.nan
 
        # label bantu aktual dari delay_days (kalau ada)
        if "delay_days" in results.columns:
            results["is_delayed"] = (pd.to_numeric(results["delay_days"], errors="coerce") > 0).astype("Int64")

        # urutan kolom (prediksi di depan)
        pred_cols = [c for c in ["is_delayed_pred", "delay_proba"] if c in results.columns]
        results = results[pred_cols + [c for c in results.columns if c not in pred_cols]]

        # opsi keep_only_features (agresif)
        if keep_only_features:
            feat_union = []
            if ART.get("delay_feats"):   feat_union += ART["delay_feats"]
            if used_feature_cols:
                feat_union += used_feature_cols
            feat_union = sorted(set(feat_union))

            results = ensure_columns(results, feat_union + pred_cols)
            results = results[pred_cols + feat_union]

        # drop kolom noise, kolom all-null & konstanta
        noise_cols = {
            "remarks","unit","vol","volume","teus","container_number","owned_container",
            "sales","sales_name","container_no","no_kontainer","no_seal","shipper",
            "consignee","notify","commodity","keterangan","container_type_raw"
        }
        drop_now = [c for c in results.columns if c in noise_cols and c not in pred_cols]
        if drop_now:
            results.drop(columns=drop_now, inplace=True, errors="ignore")

        null_all = [c for c in results.columns if results[c].isna().all()]
        consts   = [c for c in results.columns if results[c].nunique(dropna=True) <= 1 and c not in pred_cols]
        to_drop  = sorted(set(null_all + consts))
        if to_drop:
            results.drop(columns=to_drop, inplace=True, errors="ignore")

        # agregasi ringan untuk tabel pratinjau
        agg_delay_branch_html = agg_delay_line_html = None
        agg_rev_branch_html = agg_rev_month_html = None

        if "order_year" not in results.columns or "order_month" not in results.columns:
            if "order_date" in results.columns:
                _od = pd.to_datetime(results["order_date"], errors="coerce")
                results["order_year"]  = _od.dt.year
                results["order_month"] = _od.dt.month

        if {"is_delayed_pred","branch"}.issubset(results.columns):
            tmp = results.dropna(subset=["is_delayed_pred"])
            if len(tmp):
                g = tmp.groupby("branch").agg(orders=("is_delayed_pred","size"),
                                              high_risk=("is_delayed_pred","sum")).reset_index()
                g["high_risk_pct"] = (g["high_risk"]/g["orders"]*100).round(1)
                g = g.sort_values(["high_risk_pct","orders"], ascending=[False,False]) \
                     .rename(columns={"branch":"Branch","orders":"Orders",
                                      "high_risk":"High-risk (n)","high_risk_pct":"High-risk (%)"})
                agg_delay_branch_html = _html_table(g, n=10)

        if {"is_delayed_pred","shipping_line"}.issubset(results.columns):
            tmp = results.dropna(subset=["is_delayed_pred"])
            if len(tmp):
                g = tmp.groupby("shipping_line").agg(orders=("is_delayed_pred","size"),
                                                     high_risk=("is_delayed_pred","sum")).reset_index()
                g["high_risk_pct"] = (g["high_risk"]/g["orders"]*100).round(1)
                g = g.sort_values(["high_risk_pct","orders"], ascending=[False,False]) \
                     .rename(columns={"shipping_line":"Shipping Line","orders":"Orders",
                                      "high_risk":"High-risk (n)","high_risk_pct":"High-risk (%)"})
                agg_delay_line_html = _html_table(g, n=10)

        # --- Fallback Heuristic (Opsi C) untuk estimated_delay_days ---
        # Tujuan: jika model regresor tidak tersedia ATAU kolom masih kosong,
        # isi estimasi untuk baris yang diprediksi delayed (is_delayed_pred==1).
        if "estimated_delay_days" not in results.columns:
            results["estimated_delay_days"] = np.nan

        try:
            thr_used = thr_override if (thr_override is not None) else float(ART.get("delay_meta", {}).get("best_threshold", 0.5))
        except Exception:
            thr_used = 0.5

        if {"is_delayed_pred", "delay_proba"}.issubset(results.columns):
            m_delayed = results["is_delayed_pred"].astype(float) == 1.0

            proba  = pd.to_numeric(results["delay_proba"], errors="coerce")
            ltd    = pd.to_numeric(results.get("lead_time_days", np.nan), errors="coerce")
            season = results.get("seasonal_context", None)

            # isi hanya yang delayed & masih NaN
            idx = results.index[m_delayed & results["estimated_delay_days"].isna()]
            if len(idx):
                est_vals = []
                for i in idx:
                    p  = float(proba.loc[i]) if np.isfinite(proba.loc[i]) else None
                    lt = float(ltd.loc[i]) if (i in ltd.index and np.isfinite(ltd.loc[i])) else None
                    sc = str(season.loc[i]) if (season is not None and i in season.index and pd.notna(season.loc[i])) else None
                    est_vals.append(_heuristic_est_days_context(p, thr_used, lt, sc))
                results.loc[idx, "estimated_delay_days"] = est_vals

        # ======= SAVE FILES + CATAT DB =======
        # Folder output yang konsisten (absolut)

        token = uuid.uuid4().hex[:10]

        # pastikan numerik betul
        for c in ["is_delayed_pred","delay_proba","order_year","order_month"]:
            if c in results.columns:
                results[c] = pd.to_numeric(results[c], errors="coerce")

        # 1) Simpan CSV
        csv_path = os.path.join(OUT_DIR, f"predictions_{token}.csv")
        results.to_csv(csv_path, index=False, na_rep="")

        # 2) Tentukan threshold yang dipakai (untuk PDF/DB)
        thr_used = None
        try:
            if delay_summary:
                thr_used = float(delay_summary.get("thr"))
            elif ART and ART.get("delay_meta"):
                thr_used = float(ART["delay_meta"].get("best_threshold", 0.5))
        except Exception:
            thr_used = None

        # 3) Meta untuk PDF
        meta = {
            "user": (current_user.name if current_user.is_authenticated else "anonymous"),
            "source": (file.filename if file and getattr(file, "filename", None) else "-"),
            "generated_at": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
            "models": { "delay": bool(ART.get("delay_model")) },
            "threshold_used": (float(thr_used) if thr_used is not None else None),
        }

        # 4) Bangun PDF (aman kalau gagal)
        pdf_path = None
        try:
            pdf_bytes = _build_pdf_report(results, meta_threshold=thr_used, meta_info=meta)
            pdf_path = os.path.join(OUT_DIR, f"report_{token}.pdf")
            with open(pdf_path, "wb") as _f:
                _f.write(pdf_bytes)
        except Exception as e:
            app.logger.exception("Gagal membangun PDF")
            flash(f"Gagal membangun PDF (CSV tetap dibuat): {e}", "warning")

        # 5) Catat ke DB (boleh pdf_path=None)
        try:
            run = PredictionRun(
                user_id=current_user.id if current_user.is_authenticated else None,
                created_at=datetime.utcnow(),
                source_filename=(file.filename or None),
                n_rows=int(len(results)),
                did_delay=bool(do_delay),
                threshold_used=(float(thr_used) if thr_used is not None else None),
                delayed_n=(int(results["is_delayed_pred"].fillna(0).astype(int).sum()) if "is_delayed_pred" in results.columns else None),
                delayed_pct=(float(results["is_delayed_pred"].fillna(0).astype(int).mean()*100) if "is_delayed_pred" in results.columns else None),
                csv_path=csv_path,
                pdf_path=pdf_path,   # ⬅️ aman walau None
                notes=None
            )
            db.session.add(run); db.session.commit()
        except Exception as e:
            db.session.rollback()
            app.logger.exception("Gagal menyimpan riwayat ke DB")
            flash(f"Gagal menyimpan riwayat ke DB (file tetap dibuat): {e}", "warning")

        # 6) URL untuk template
        download_url  = url_for('download_csv', token=token)
        report_url    = url_for('download_pdf', token=token)  # ini akan 404 kalau pdf_path None, tapi link tetap bisa ditampilkan kondisional di template
        runs_url      = url_for('runs_list')
        dashboard_url = url_for('dashboard', token=token)

        preview = results.head(20).to_html(classes="table table-sm table-striped", index=False)

        return render_template(
            "result.html",
            title=APP_TITLE,
            token=token,
            download_url=download_url,
            report_url=report_url,
            runs_url=runs_url,
            dashboard_url=dashboard_url,
            preview_table=preview,
            delay_summary=delay_summary,
            agg_delay_branch=agg_delay_branch_html,
            agg_delay_line=agg_delay_line_html,
            agg_rev_branch=agg_rev_branch_html,
            agg_rev_month=agg_rev_month_html
        )


    except Exception as e:
        app.logger.exception("Error tak terduga di home()")
        flash(f"Terjadi error tak terduga: {e}", "danger")
        return redirect(url_for("home"))

# Single-record form
@app.route("/form", methods=["GET", "POST"])
@login_required
def form_alias():
    if request.method == "GET":
        payments, categories, containers = _master_lists()
        return render_template(
            "orders_form.html",
            title="New Order (Form)",
            row=None,
            action_url=url_for("form_alias"),            payments=payments, categories=categories, containers=containers,
       )

    # --- POST ---
    action = (request.form.get("action") or "").strip().lower()
    app.logger.info("[/form] POST data=%s", request.form.to_dict())

    def _g(name): return (request.form.get(name) or "").strip() or None
    from pandas import to_datetime
    od = to_datetime(_g("order_date"), errors="coerce")
    pd_ = to_datetime(_g("plan_date"),  errors="coerce")

    o = Order(
        branch=_g("branch"), shipping_line=_g("shipping_line"), sales_code=_g("sales_code"),
        origin=_g("origin"), pol=_g("pol"), pod=_g("pod"),
        container_type=_g("container_type"), payment_method=_g("payment_method"),
        order_category=_g("order_category"),
        order_date=(od.date() if pd.notna(od) else None),
        plan_date=(pd_.date() if pd.notna(pd_) else None)
    )
    _compute_derived_fields(o)

    # baca pilihan select (master)
    pid = request.form.get("payment_method_id", type=int)
    cid = request.form.get("order_category_id", type=int)
    o.payment_method_id = pid or None
    o.order_category_id = cid or None
    o.branch = _g("branch") 

    # --- Container Type (baru) ---
    ctid = request.form.get("container_type_id", type=int)
    o.container_type_id = ctid or None

    # sinkronkan string label (kompat model & export)
    if pid:
        p = PaymentMethod.query.get(pid)
        if p: o.payment_method = p.name
    if cid:
        c = OrderCategory.query.get(cid)
        if c: o.order_category = c.name
    if ctid:
        ct = ContainerType.query.get(ctid)
        if ct: o.container_type = ct.name

    # fallback kalau masih ada input teks lama (aman walau template sudah select)
    o.branch = o.branch or _g("branch")
    o.payment_method = o.payment_method or _g("payment_method")
    o.order_category = o.order_category or _g("order_category")
    o.container_type = o.container_type or _g("container_type")


    o.user_id = current_user.id 

    if action in {"predict", "save_predict", "predict_save"}:
        _predict_for_order(o)

    try:
        db.session.add(o)
        db.session.commit()
        flash("Order saved.", "success")
        return redirect(url_for("orders_list"))
    except Exception as e:
        db.session.rollback()
        app.logger.exception("Gagal menyimpan order dari /form")
        flash(f"Gagal menyimpan order: {e}", "danger")
        return redirect(url_for("orders_new"))

# PDF helper & plots
def _token_from_path(path: str, prefix: str, suffix: str) -> str | None:
    if not path:
        return None
    base = os.path.basename(path)
    if base.startswith(prefix) and base.endswith(suffix):
        return base[len(prefix):-len(suffix)]
    return None

def _prep_for_report(df: pd.DataFrame, meta_threshold: float | None = None):
    out = {}
    work = df.copy()

    # pastikan numerik aman
    for c in ["is_delayed_pred", "delay_proba", "order_year", "order_month"]:
        if c in work.columns:
            work[c] = pd.to_numeric(work[c], errors="coerce")

    total_rows   = len(work)
    delayed_rows = int(work["is_delayed_pred"].fillna(0).astype(int).sum()) if "is_delayed_pred" in work.columns else 0
    delayed_pct  = round(100 * delayed_rows / max(1, total_rows), 1)

    out["summary"] = {
        "total_rows": total_rows,
        "delayed_rows": delayed_rows,
        "delayed_pct": delayed_pct,
    }

    # --- Delay by X
    def _agg_delay_by(col):
        if "is_delayed_pred" in work.columns and col in work.columns:
            tmp = work.dropna(subset=[col]).copy()
            if tmp.empty:
                return pd.DataFrame(columns=[col, "orders", "high_risk", "high_risk_pct"])
            g = tmp.groupby(col)["is_delayed_pred"].agg(["size", "sum"]).reset_index()
            g.columns = [col, "orders", "high_risk"]
            g["high_risk_pct"] = (100 * g["high_risk"] / g["orders"]).round(1)
            g = g.sort_values(["high_risk_pct","orders"], ascending=[False, False]).head(10)
            return g
        return pd.DataFrame(columns=[col, "orders", "high_risk", "high_risk_pct"])

    out["delay_by_branch"] = _agg_delay_by("branch")
    out["delay_by_line"]   = _agg_delay_by("shipping_line")

    # --- Risk by month (%)
    if {"is_delayed_pred","order_year","order_month"}.issubset(work.columns):
        tmp = work.dropna(subset=["is_delayed_pred","order_year","order_month"]).copy()
        if len(tmp):
            tmp["YM"] = (tmp["order_year"].astype("Int64").astype(str) + "-" +
                         tmp["order_month"].astype("Int64").astype(str).str.zfill(2))
            g = (tmp.groupby("YM")["is_delayed_pred"].agg(["mean","size"])
                    .reset_index().sort_values("YM"))
            g.rename(columns={"mean":"risk_pct","size":"orders"}, inplace=True)
            g["risk_pct"] = (g["risk_pct"] * 100).round(1)
            out["risk_by_month"] = g.tail(12)
        else:
            out["risk_by_month"] = pd.DataFrame(columns=["YM","risk_pct","orders"])
    else:
        out["risk_by_month"] = pd.DataFrame(columns=["YM","risk_pct","orders"])

    # --- Top 20 paling berisiko (berdasar delay_proba)
    if "delay_proba" in work.columns and not work.empty:
        tmp = work.copy()
        tmp["_dp"] = pd.to_numeric(tmp["delay_proba"], errors="coerce")
        cols = [c for c in [
            "branch","shipping_line","pol","pod","container_type","order_category",
            "delay_proba","is_delayed_pred","estimated_delay_days"  # <- boleh tampilkan estimasi hari
        ] if c in tmp.columns]
        out["top_risky"] = (tmp.dropna(subset=["_dp"])
                            .sort_values("_dp", ascending=False)
                            .head(20)[cols])
    else:
        out["top_risky"] = pd.DataFrame()


    return out

def _plot_delay_by_line(df_top):
    if df_top is None or df_top.empty: return None
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(df_top.iloc[::-1, :][df_top.columns[0]], df_top.iloc[::-1, :]["high_risk_pct"])
    ax.set_xlabel("High-risk (%)"); ax.set_title("High-risk Delay by Shipping Line (Top 10)")
    return _fig_to_buf(fig)

def _fig_to_buf(fig, close=True):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=160)
    if close:
        plt.close(fig)
    buf.seek(0)
    return buf

def _plot_delay_by_branch(df_top):
    if df_top is None or df_top.empty: return None
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(df_top.iloc[::-1, :][df_top.columns[0]], df_top.iloc[::-1, :]["high_risk_pct"])
    ax.set_xlabel("High-risk (%)"); ax.set_title("High-risk Delay by Branch (Top 10)")
    return _fig_to_buf(fig)

def _plot_risk_by_month(df_m):
    """Gariskan % high-risk (mean is_delayed_pred) per bulan."""
    if df_m is None or df_m.empty:
        return None
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(df_m["YM"], df_m["risk_pct"], marker="o")
    ax.set_title("High-risk Delay per Bulan (%)")
    ax.set_xlabel("Periode (YYYY-MM)")
    ax.set_ylabel("High-risk (%)")
    ax.tick_params(axis='x', rotation=45)
    return _fig_to_buf(fig)

def _header_footer(canv, doc):
    from reportlab.lib.units import cm
    canv.saveState()
    # footer
    page = canv.getPageNumber()
    txt = f"TA Logistics — Generated {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')} | Page {page}"
    canv.setFont("Helvetica", 8)
    canv.setFillGray(0.4)
    canv.drawRightString(doc.pagesize[0]-1.7*cm, 1.0*cm, txt)
    canv.restoreState()

# ---------- Formatting helpers (for PDF tables) ----------
def _is_nan(x):
    try:
        import math
        return x is None or (isinstance(x, float) and math.isnan(x))
    except Exception:
        return x is None

def _fmt_pct(x):
    try:
        return f"{float(x):.1f}%"
    except Exception:
        return "-"

def _fmt_money(x):
    try:
        return f"{float(x):,.0f}"
    except Exception:
        return "-"

# === Risk helpers (letakkan di bagian helper/util) ===
_LOW_MAX = 0.40
_MED_MAX = 0.60

def risk_label_from_prob(p: float | None) -> str:
    if p is None: return "Unknown"
    p = float(p)
    if p < _LOW_MAX: return "Low"
    if p < _MED_MAX: return "Medium"
    return "High"

def risk_band(p: float | None) -> str:
    return risk_label_from_prob(p).lower()

def _build_pdf_report(df: pd.DataFrame, meta_threshold: float | None = None, meta_info: dict | None = None) -> bytes:
    ag = _prep_for_report(df, meta_threshold=meta_threshold)

    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("TA Logistics — Laporan Prediksi Delay", styles["Title"]))
    story.append(Spacer(1, 0.3*cm))

    # Meta ringkas
    if meta_info:
        meta_lines = []
        if meta_info.get("user"):          meta_lines.append(f"Dibuat oleh: <b>{meta_info['user']}</b>")
        if meta_info.get("source"):        meta_lines.append(f"Sumber file: <b>{meta_info['source']}</b>")
        if meta_info.get("generated_at"):  meta_lines.append(f"Waktu generate: <b>{meta_info['generated_at']}</b>")
        if meta_info.get("threshold_used") is not None:
            meta_lines.append(f"Threshold delay terpakai: <b>{float(meta_info['threshold_used']):.2f}</b>")
        if meta_lines:
            story.append(Paragraph("Informasi Generate", styles["Heading3"]))
            for ln in meta_lines:
                story.append(Paragraph(ln, styles["Normal"]))
            story.append(Spacer(1, 0.25*cm))

    # KPI ringkas
    s = ag["summary"]
    kpi_html = [
        f"Total baris diproses: <b>{s['total_rows']:,}</b>",
        f"Prediksi TELAT: <b>{s['delayed_rows']:,}</b> ({_fmt_pct(s['delayed_pct'])})",
    ]
    for l in kpi_html:
        story.append(Paragraph(l, styles["Normal"]))
    story.append(Spacer(1, 0.35*cm))

    # grafik
    buf1  = _plot_delay_by_branch(ag["delay_by_branch"])
    buf1b = _plot_delay_by_line(ag["delay_by_line"])
    buf2  = _plot_risk_by_month(ag["risk_by_month"])

    for b in [buf1, buf1b, buf2]:
        if b:
            story.append(RLImage(b, width=16*cm, height=9*cm))
            story.append(Spacer(1, 0.3*cm))

    # Tabel ringkas
    if ag["delay_by_branch"] is not None and not ag["delay_by_branch"].empty:
        story.append(Paragraph("High-Risk by Branch (Top 10)", styles["Heading3"]))
        t = _mk_table(
            ag["delay_by_branch"].rename(columns={
                "branch":"Branch","orders":"Orders","high_risk":"High-risk (n)","high_risk_pct":"High-risk (%)"
            }),
            ["Branch","Orders","High-risk (n)","High-risk (%)"],
            right_from_col=2
        )
        if t: 
            story.append(t)
            story.append(Spacer(1, 0.3*cm))

    if ag["delay_by_line"] is not None and not ag["delay_by_line"].empty:
        story.append(Paragraph("High-Risk by Shipping Line (Top 10)", styles["Heading3"]))
        t = _mk_table(
            ag["delay_by_line"].rename(columns={
                "shipping_line":"Shipping Line","orders":"Orders","high_risk":"High-risk (n)","high_risk_pct":"High-risk (%)"
            }),
            ["Shipping Line","Orders","High-risk (n)","High-risk (%)"],
            right_from_col=2
        )
        if t:
            story.append(t)
            story.append(Spacer(1, 0.3*cm))

    if ag["risk_by_month"] is not None and not ag["risk_by_month"].empty:
        story.append(Paragraph("Risk per Bulan (12 terbaru)", styles["Heading3"]))
        t = _mk_table(
            ag["risk_by_month"].rename(columns={"YM":"Periode","risk_pct":"High-risk (%)","orders":"Orders"}),
            ["Periode","High-risk (%)","Orders"],
            right_from_col=1
        )
        if t:
            story.append(t)
            story.append(Spacer(1, 0.3*cm))

    if ag["top_risky"] is not None and not ag["top_risky"].empty:
        story.append(Paragraph("Top 20 Orders Paling Berisiko", styles["Heading3"]))
        # Format angka
        df_show = ag["top_risky"].copy()
        if "delay_proba" in df_show.columns:
            df_show["delay_proba"] = (pd.to_numeric(df_show["delay_proba"], errors="coerce") * 100).round(1)
            df_show.rename(columns={"delay_proba": "delay_proba (%)"}, inplace=True)

        headers = [h.replace("_"," ").title() for h in df_show.columns]
        t = _mk_table(df_show, headers, right_from_col=max(1, len(headers)-2))
        if t:
            story.append(t)

    pdf_buf = io.BytesIO()
    doc = SimpleDocTemplate(pdf_buf, pagesize=A4, leftMargin=1.7*cm, rightMargin=1.7*cm, topMargin=1.7*cm, bottomMargin=1.7*cm)
    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    pdf_buf.seek(0)
    return pdf_buf.read()

def _mk_table(df, headers, col_widths=None, right_from_col=2):
    data = [headers] + df.values.tolist()
    t = Table(data, colWidths=col_widths, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F2F4F7")),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (right_from_col, 1), (-1, -1), "RIGHT"),
    ]))
    return t

# Download & Template routes 
@app.route("/download/<token>", endpoint="download_csv")
@login_required
def download_csv(token):
    path = os.path.join(OUT_DIR, f"predictions_{token}.csv")
    if not os.path.exists(path):
        flash("File tidak ditemukan atau sudah kadaluarsa.", "warning")
        return redirect(url_for("home"))
    return send_file(
        path, as_attachment=True,
        download_name=f"prediction_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )

@app.route("/admin/purge-outputs", methods=["POST"])
@admin_required
def purge_outputs():
    base = OUT_DIR; os.makedirs(base, exist_ok=True)
    keep_days = int(request.form.get("keep_days", 14))
    cutoff = datetime.utcnow().timestamp() - keep_days * 86400
    n = 0
    for fn in os.listdir(base):
        p = os.path.join(base, fn)
        try:
            if os.path.isfile(p) and os.path.getmtime(p) < cutoff:
                os.remove(p); n += 1
        except Exception:
            pass
    flash(f"Purged {n} file(s) older than {keep_days} days.", "info")
    return redirect(url_for("admin_home"))

@app.cli.command("seed-admin")
def seed_admin():
    email = os.environ.get("ADMIN_EMAIL", "admin@example.com")
    pwd   = os.environ.get("ADMIN_PASSWORD", "admin123")
    name  = os.environ.get("ADMIN_NAME", "Administrator")
    u = User.query.filter_by(email=email).first()
    if u:
        print("Admin already exists:", email); return
    u = User(name=name, email=email, role="admin"); u.set_password(pwd)
    db.session.add(u); db.session.commit()
    print("Admin created:", email)


# @login_required
@app.route("/report/<token>", endpoint="download_pdf")
@login_required
def report(token):
    csv_path = os.path.join(OUT_DIR, f"predictions_{token}.csv")
    pdf_path = os.path.join(OUT_DIR, f"report_{token}.pdf")
    # Kalau PDF sudah ada, kirim langsung
    if os.path.exists(pdf_path):
        fname = f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        return send_file(pdf_path, as_attachment=True, download_name=fname, mimetype="application/pdf")

    # Kalau belum ada, rebuild dari CSV
    if not os.path.exists(csv_path):
        flash("File hasil tidak ditemukan. Silakan jalankan prediksi dulu.", "warning")
        return redirect(url_for("home"))

    try:
        df = pd.read_csv(csv_path, low_memory=False)
    except Exception as e:
        flash(f"Gagal membaca data untuk PDF: {e}", "danger")
        return redirect(url_for("home"))

    thr = None
    try:
        if ART and ART.get("delay_meta") and "best_threshold" in ART["delay_meta"]:
            thr = float(ART["delay_meta"]["best_threshold"])
    except Exception:
        thr = None

    try:
        pdf_bytes = _build_pdf_report(df, meta_threshold=thr)
        with open(pdf_path, "wb") as f:
            f.write(pdf_bytes)
        fname = f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        return send_file(pdf_path, as_attachment=True, download_name=fname, mimetype="application/pdf")
    except Exception as e:
        flash(f"Gagal membangun PDF: {e}", "danger")
        return redirect(url_for("home"))


@app.route("/api/run/<token>/rows")
@login_required
def api_run_rows(token):
    # Batasi akses ke run milik user (kecuali admin)
    like = f"%predictions_{token}.csv"
    run = PredictionRun.query.filter(PredictionRun.csv_path.like(like)).first()
    if not run:
        return jsonify({"rows": []})
    if (not _is_admin()) and (run.user_id != current_user.id):
        abort(403)

    data = _rows_for_token(token)
    return jsonify({"rows": data})

@app.route("/template/<kind>")
@login_required
def template_csv(kind):
    feats = []
    if kind == "delay" and ART.get("delay_feats"):
        feats = ART["delay_feats"]
    elif kind == "delay_days" and ART.get("dday_feats"):
        feats = ART["dday_feats"]
    else:
        return Response("Model/fitur tidak ditemukan.", status=404)

    df_tmpl = pd.DataFrame(columns=feats)
    csv_bytes = df_tmpl.to_csv(index=False).encode("utf-8")
    fname = f"template_{kind}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return Response(
        csv_bytes,
        headers={
            "Content-Disposition": f"attachment; filename={fname}",
            "Content-Type": "text/csv; charset=utf-8"
        }
    )

if "index" not in app.view_functions:
    app.add_url_rule(
        "/index",
        endpoint="index",
        view_func=home,
        methods=["GET", "POST"]
    )

# (opsional) kalau ada yang akses /index.html, arahkan ke home juga
if "index_html" not in app.view_functions:
    app.add_url_rule(
        "/index.html",
        endpoint="index_html",
        view_func=lambda: redirect(url_for("home")),
        methods=["GET"]
    )

def _percentile_rank(val, arr):
    arr = [a for a in arr if a is not None]
    if not arr: 
        return None
    arr = sorted(arr)
    # posisi persentil sederhana
    import bisect
    pos = bisect.bisect_left(arr, val)
    return 100.0 * pos / len(arr)

MIN_N = 15  # minimal sampel agar klaim historis dianggap valid

def _delay_reasons_for_order(o: "Order", lookback_days: int = 365) -> list[str]:
    p = float(getattr(o, "delay_proba", 0) or 0)
    reasons_pos: list[str] = []
    reasons_neg: list[str] = []

    # ---- aturan langsung ----
    lt = o.lead_time_days
    if lt is not None:
        if lt < 0:
            reasons_neg.append("Tanggal rencana < tanggal order (data tidak valid); lead time dinormalisasi ke 0 untuk analisis.")
            lt = 0
        if lt <= 2:
            reasons_neg.append("Lead time pendek (≤2 hari).")
        elif lt < 5:
            reasons_neg.append("Lead time relatif singkat (<5 hari).")
        elif lt >= 7:
            reasons_pos.append("Lead time panjang, memberi buffer waktu yang cukup.")

    cat = (o.order_category or "").strip().lower()
    if cat and cat not in {"local", "lokal"}:
        reasons_neg.append("Kategori internasional; dokumen lintas negara menambah risiko.")
    elif cat in {"local", "lokal"}:
        reasons_pos.append("Pengiriman domestik; risiko dokumen lintas negara rendah.")

    sl = (o.shipping_line or "").strip()
    if sl:
        reasons_neg.append(f"Perlu koordinasi awal dengan shipping line “{sl}”.")

    try:
        season = _seasonal_context_from_date(o.order_date)
    except NameError:
        season = None
    if season and season != "Normal":
        reasons_neg.append(f"Periode {season} cenderung meningkatkan risiko keterlambatan.")
    elif season == "Normal":
        reasons_pos.append("Di luar musim sibuk (normal season).")

    # ---- historis (1 tahun) ----
    since = datetime.utcnow() - timedelta(days=lookback_days)

    if sl:
        line_stats = (
            db.session.query(
                Order.shipping_line,
                func.avg(case((Order.is_delayed_pred == 1, 1), else_=0)).label("risk"),
                func.count(Order.id).label("n"),
            )
            .filter(Order.shipping_line.isnot(None))
            .filter(Order.created_at >= since)
            .group_by(Order.shipping_line)
            .all()
        )
        line_map = {k: (float(r or 0.0), int(n)) for k, r, n in line_stats}
        if sl in line_map and line_map[sl][1] >= MIN_N:
            my_risk = line_map[sl][0]
            ranks = [v[0] for v in line_map.values() if v[1] >= MIN_N]
            pr = _percentile_rank(my_risk, ranks)
            if pr is not None and pr >= 75:
                reasons_neg.append(f"Shipping line ini historis berisiko (≥ persentil {pr:.0f}% dalam {lookback_days} hari).")

    br = (o.branch or "").strip()
    if br:
        br_stats = (
            db.session.query(
                Order.branch,
                func.avg(case((Order.is_delayed_pred == 1, 1), else_=0)).label("risk"),
                func.count(Order.id).label("n"),
            )
            .filter(Order.branch.isnot(None))
            .filter(Order.created_at >= since)
            .group_by(Order.branch)
            .all()
        )
        br_map = {k: (float(r or 0.0), int(n)) for k, r, n in br_stats}
        if br in br_map and br_map[br][1] >= MIN_N:
            my_risk = br_map[br][0]
            ranks = [v[0] for v in br_map.values() if v[1] >= MIN_N]
            pr = _percentile_rank(my_risk, ranks)
            if pr is not None and pr >= 75:
                reasons_neg.append(f"Branch {br} historis memiliki risiko tinggi (≥ persentil {pr:.0f}%).")

    if getattr(o, "order_year", None) and getattr(o, "order_month", None):
        ym_risks = (
            db.session.query(
                Order.order_year,
                Order.order_month,
                func.avg(case((Order.is_delayed_pred == 1, 1), else_=0)).label("risk"),
                func.count(Order.id).label("n"),
            )
            .filter(Order.created_at >= since)
            .group_by(Order.order_year, Order.order_month)
            .all()
        )
        ym_sorted = sorted(
            [(int(y), int(m), float(r or 0.0), int(n)) for y, m, r, n in ym_risks],
            key=lambda t: (t[0], t[1]),
        )[-12:]
        ym_filtered = [t for t in ym_sorted if t[3] >= MIN_N]
        if len(ym_filtered) >= 6:
            top3 = sorted(ym_filtered, key=lambda t: t[2], reverse=True)[:3]
            if any((y == o.order_year and m == o.order_month) for (y, m, _, _) in top3):
                reasons_neg.append("Bulan ini termasuk yang berisiko dalam 12 bulan terakhir.")

    pol, pod = (o.pol or "").strip(), (o.pod or "").strip()
    if pol and pod:
        pair_stats = (
            db.session.query(
                Order.pol, Order.pod,
                func.avg(case((Order.is_delayed_pred == 1, 1), else_=0)).label("risk"),
                func.count(Order.id).label("n"),
            )
            .filter(Order.pol.isnot(None), Order.pod.isnot(None))
            .filter(Order.created_at >= since)
            .group_by(Order.pol, Order.pod)
            .all()
        )
        pair_map = {(p1 or "", p2 or ""): (float(r or 0.0), int(n)) for p1, p2, r, n in pair_stats}
        key = (pol, pod)
        if key in pair_map and pair_map[key][1] >= MIN_N:
            my_risk = pair_map[key][0]
            ranks = [v[0] for v in pair_map.values() if v[1] >= MIN_N]
            pr = _percentile_rank(my_risk, ranks)
            if pr is not None and pr >= 75:
                reasons_neg.append("Rute POL–POD ini historis berisiko.")

    # fallback jika p sangat tinggi
    if p >= 0.80 and not reasons_neg:
        reasons_neg.append("Probabilitas model sangat tinggi (≥ 0,80).")

    # ---- pilih output sesuai band risiko ----
    if p < _LOW_MAX:
        out = [f"Probabilitas keterlambatan rendah ({p*100:.1f}%)."] + reasons_pos
    else:
        out = reasons_neg

    # dedup + batasi 4
    seen, dedup = set(), []
    for r in out:
        if r and r not in seen:
            dedup.append(r); seen.add(r)
    if not dedup:
        dedup = ["Low risk: tidak ada indikasi signifikan keterlambatan."]
    return dedup[:4]

def _mitigation_recommendations_for_order(o: "Order") -> list[str]:
    p = float(getattr(o, "delay_proba", 0) or 0.0)
    band = risk_band(p)
    recs: list[str] = []

    lt = o.lead_time_days or 0
    cat = (o.order_category or "").strip().lower()
    is_international = cat and cat not in {"local", "lokal"}
    sl = (o.shipping_line or "").strip()

    if band == "low":
        recs.append("Low risk: monitoring normal.")
        if lt >= 7: recs.append("Pertahankan SLA: lead time sudah cukup panjang.")
        if not is_international: recs.append("Dokumen domestik: risiko lintas negara rendah.")
    elif band == "medium":
        recs.append("Medium risk: tambahkan buffer 1–2 hari pada rencana.")
        recs.append("Validasi dokumen sebelum cut-off (BL/COO/LC untuk internasional; SJ/Invoice domestik).")
        if sl: recs.append(f"Koordinasi awal dengan shipping line “{sl}” untuk slot/container.")
        if lt <= 2: recs.append("Perpanjang lead time operasional (target minimal 3–5 hari).")
    else:  # high
        recs.append("High risk: prioritaskan order ini di antrian operasi.")
        recs.append("Booking kapal/container lebih awal & siapkan opsi alternatif.")
        recs.append("Eskalasi ke supervisor untuk pemantauan harian sampai cut-off.")
        if is_international: recs.append("Audit kelengkapan BL/COO/LC & clearance lebih awal.")
        if lt <= 2: recs.append("Tambahkan buffer 3–5 hari dan negosiasi reschedule bila perlu.")
        if sl: recs.append(f"Lock slot dengan shipping line “{sl}” atau siapkan carrier alternatif.")

    try:
        season = _seasonal_context_from_date(o.order_date)
    except NameError:
        season = None
    if season and season != "Normal":
        tip = "Periode sibuk: rencanakan booking & trucking lebih awal."
        if tip not in recs: recs.append(tip)

    seen, out = set(), []
    for r in recs:
        if r and r not in seen:
            out.append(r); seen.add(r)
    return out[:5]

def _prediction_summary_message(o: "Order", threshold: float = 0.55) -> str:
    p = float(getattr(o, "delay_proba", 0) or 0.0)
    est_days = getattr(o, "delay_days_est", None)
    band = risk_band(p)

    if p < threshold:
        if est_days is None or est_days <= 0:
            return f"Diprediksi tepat waktu. Probabilitas rendah ({p*100:.1f}%)."
        return f"Diprediksi tepat waktu. Estimasi keterlambatan: {max(0, int(round(est_days)))} hari."
    else:
        if est_days is None:
            return f"Berisiko terlambat ({band}). Probabilitas {p*100:.1f}%."
        return f"Berisiko terlambat ({band}). Estimasi keterlambatan: {max(1, int(round(est_days)))} hari."

def _ensure_prediction_runs_schema():
    from sqlalchemy import text
    cols = {r[1] for r in db.session.execute(text("PRAGMA table_info(prediction_runs)")).fetchall()}

    def add(col, typ):
        if col not in cols:
            db.session.execute(text(f"ALTER TABLE prediction_runs ADD COLUMN {col} {typ}"))
            db.session.commit()

    add("user_id", "INTEGER")
    add("created_at", "DATETIME")
    add("source_filename", "VARCHAR(255)")
    add("n_rows", "INTEGER")
    add("did_delay", "BOOLEAN")
    add("threshold_used", "FLOAT")
    add("delayed_n", "INTEGER")
    add("delayed_pct", "FLOAT")
    add("csv_path", "VARCHAR(400)")
    add("pdf_path", "VARCHAR(400)")
    add("notes", "TEXT")

try:
    _ensure_prediction_runs_schema()
except Exception as e:
    app.logger.exception(f"Gagal memastikan skema prediction_runs: {e}")

def _find_csv_path_by_token(token: str) -> str | None:
    """
    Cari file predictions_<token>.csv secara robust:
    - Cek OUT_DIR langsung.
    - Cek DB (prediction_runs.csv_path).
    - Scan folder OUT_DIR kalau perlu.
    """
    # 1) OUT_DIR langsung
    p1 = os.path.join(OUT_DIR, f"predictions_{token}.csv")
    if os.path.exists(p1):
        return p1

    # 2) Cek DB (pastikan milik user yang benar kecuali admin)
    like = f"%predictions_{token}.csv"
    q = PredictionRun.query.filter(PredictionRun.csv_path.like(like))
    if not _is_admin():
        q = q.filter(PredictionRun.user_id == current_user.id)
    run = q.order_by(PredictionRun.created_at.desc()).first()
    if run and run.csv_path and os.path.exists(run.csv_path):
        return run.csv_path

    # 3) Scan outputs (fallback)
    try:
        for fn in os.listdir(OUT_DIR):
            if fn.lower() == f"predictions_{token}.csv":
                p = os.path.join(OUT_DIR, fn)
                if os.path.exists(p):
                    return p
    except Exception:
        pass

    return None

@app.route("/admin/users/<int:uid>/role", methods=["POST"])
@admin_required
def users_set_role(uid):
    u = User.query.get_or_404(uid)
    u.role = (request.form.get("role") or "user").strip().lower()
    db.session.commit()
    flash("Role updated.", "success")
    return redirect(url_for("users_admin"))

@app.route("/admin/users/<int:uid>/delete", methods=["POST"])
@admin_required
def users_delete(uid):
    u = User.query.get_or_404(uid)

    # Cegah hapus diri sendiri
    if u.id == current_user.id:
        flash("Tidak bisa menghapus akun yang sedang login.", "warning")
        return redirect(url_for("users_admin"))

    # Cegah hilangnya admin terakhir
    admin_count = db.session.query(db.func.count(User.id)).filter(User.role == "admin").scalar()
    if u.role == "admin" and admin_count <= 1:
        flash("Tidak bisa menghapus admin terakhir.", "danger")
        return redirect(url_for("users_admin"))

    # Putuskan relasi agar aman di SQLite (tanpa ON DELETE SET NULL)
    try:
        # Nullify FK di Orders & PredictionRun
        db.session.query(Order).filter(Order.user_id == u.id).update({Order.user_id: None})
        db.session.query(PredictionRun).filter(PredictionRun.user_id == u.id).update({PredictionRun.user_id: None})
        db.session.delete(u)
        db.session.commit()
        flash("User dihapus.", "info")
    except Exception as e:
        db.session.rollback()
        app.logger.exception("Gagal hapus user")
        flash(f"Gagal menghapus user: {e}", "danger")

    return redirect(url_for("users_admin"))

# CRUD Orders
@app.route("/orders")
@login_required
def orders_list():
    # query params
    q = (request.args.get("q") or "").strip()
    sort = (request.args.get("sort") or "created_desc").lower()
    page = request.args.get("page", 1, type=int)
    per_page = 12

    # base statement (pakai SQLAlchemy 2.0 style agar kompatibel)
    stmt = db.select(Order)
    if not _is_admin():
        stmt = stmt.where(Order.user_id == current_user.id)

    # filter sederhana di beberapa kolom teks
    if q:
        like = f"%{q}%"
        stmt = stmt.where(or_(
            Order.branch.ilike(like),
            Order.shipping_line.ilike(like),
            Order.sales_code.ilike(like),
            Order.origin.ilike(like),
            Order.pol.ilike(like),
            Order.pod.ilike(like),
        ))

    # mapping sort yang aman
    sort_map = {
        "created_asc": Order.created_at.asc(),
        "created_desc": Order.created_at.desc(),
        "risk_asc": Order.is_delayed_pred.asc().nullslast(),
        "risk_desc": Order.is_delayed_pred.desc().nullslast(),
        "date_asc": Order.order_date.asc().nullslast(),
        "date_desc": Order.order_date.desc().nullslast(),
    }
    stmt = stmt.order_by(sort_map.get(sort, Order.created_at.desc()))

    # pagination
    pagination = db.paginate(stmt, page=page, per_page=per_page)
    rows = pagination.items

    return render_template(
        "orders_list.html",
        title="Orders",
        rows=rows,
        pagination=pagination,
        q=q,
        sort=sort
    )

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False,          # <- matikan debug
        use_reloader=False    # <- WAJIB: cegah double import
    )


