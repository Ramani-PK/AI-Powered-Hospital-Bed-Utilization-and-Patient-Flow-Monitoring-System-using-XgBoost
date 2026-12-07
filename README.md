# AI-Powered Hospital Bed Utilization and Patient Flow Monitoring System using XGBoost

**SmartHospital (BedIQ Platform)** is a full-stack healthcare operations and predictive analytics web application designed to monitor real-time hospital bed occupancy, manage patient admissions/transfers/discharges, track ward capacity, and forecast future bed demand, patient Length of Stay (LOS), and 30-day readmission risk using **XGBoost** machine learning models.

---

## Key Features

- **Real-Time Bed & Ward Management**: Track bed availability (`Available`, `Occupied`, `Cleaning`, `Maintenance`, `Reserved`), equipment assignments, and ward utilization across ICU, Emergency, General Surgery, Cardiology, Pediatrics, Neurology, Orthopedics, and Maternity units.
- **Patient Flow Tracking**: End-to-end management of patient admissions, bed assignments, ward transfers, condition updates (`Critical`, `Guarded`, `Moderate`, `Recovering`, `Stable`), and discharges with automatic bed/ward state synchronization.
- **XGBoost Predictive Analytics (`/api/predictions`)**:
  - **Occupancy Forecast Regressor (`xgb_occupancy.pkl`)**: Predicts next-day and rolling 7-day hospital/ward bed occupancy rates.
  - **Length of Stay Regressor (`xgb_los.pkl`)**: Estimates expected inpatient stay duration (in days) from patient demographics, condition severity, and current ward load.
  - **Readmission Risk Classifier (`xgb_readmission.pkl`)**: Computes readmission probability scores and classifies patients into risk tiers (`Low Risk`, `Medium Risk`, `High Risk`), surfacing actionable clinical recommendations.
- **On-Demand Single-Patient Prediction (`/api/predictions/patient`)**: Run real-time LOS and readmission risk inference for individual patient profiles.
- **Smart Clinical Alerts**: Automated and manual alerting for capacity surges, triage delays, equipment maintenance, and housekeeping turnarounds with live notification bell integration.
- **Dual Backend Support**:
  - **Primary AI + MongoDB Backend (`app.py`)**: Python Flask server backed by MongoDB (`hospital_db`) and pre-trained XGBoost (`joblib`) models.
  - **Lightweight Node.js + SQLite Backend (`server.js`)**: Express.js server with SQLite (`hospital.db`) for core CRUD and KPI endpoints.

---

## Tech Stack

- **Frontend**: HTML5, CSS3 (`style.css`, `dashboard.css`), Vanilla JavaScript (`app.js`)
- **Primary Backend & ML Inference**: Python 3, Flask, Flask-CORS, PyMongo, NumPy, Joblib, XGBoost (`3.4.1`), Scikit-learn, Pandas
- **Database**: MongoDB (`hospital_db` via `db.py` & `seed.py`), SQLite (`hospital.db` via `db.js` & `seed.js`)
- **Alternative Node.js Backend**: Node.js, Express (`^4.19.2`), SQLite3 (`^5.1.7`), CORS (`^2.8.5`)

---

## Project Structure

```text
.
├── app.py                        # Flask API server + XGBoost prediction engine (MongoDB)
├── db.py                         # MongoDB connection & index initialization
├── seed.py                       # MongoDB initial data seeder (users, wards, patients, beds, alerts)
├── sync_beds.py                  # Synchronizes 1:1 patient-to-bed assignments in MongoDB
├── generate_training_data.py     # Synthetic historical hospital dataset generator (2,000 records)
├── train_model.py                # Trains and exports the 3 XGBoost models & metadata
├── hospital_training_data.csv    # Generated training dataset (2,000 records)
├── models/
│   ├── xgb_occupancy.pkl         # Trained XGBoost bed occupancy regressor
│   ├── xgb_occupancy_features.pkl
│   ├── xgb_los.pkl               # Trained XGBoost Length of Stay regressor
│   ├── xgb_los_features.pkl
│   ├── xgb_readmission.pkl       # Trained XGBoost readmission risk classifier
│   ├── xgb_readmission_features.pkl
│   └── model_metadata.json       # Training metrics and model metadata
├── server.js                     # Optional Express.js backend (SQLite)
├── db.js                         # SQLite schema initialization
├── seed.js                       # SQLite initial data seeder
├── hospital.db                   # Pre-initialized SQLite database
├── package.json                  # Node.js dependencies & scripts
├── app.js                        # Frontend client logic & API integration
├── style.css                     # Login page styling
├── dashboard.css                 # Dashboard and module pages styling
├── index.html                    # Login page
├── overview.html                 # Main hospital overview dashboard
├── dashboard.html                # Ward management view
├── beds.html                     # Bed management & housekeeping status
├── patients.html                 # Patient directory, admissions, transfers & discharges
├── flow.html                     # Patient flow monitoring
├── predictions.html              # XGBoost AI predictions & 7-day forecasts
├── alerts.html                   # Clinical & capacity alerts center
├── reports.html                  # Operational reports
└── settings.html                 # System settings
```

---

## XGBoost Models & Performance

Metrics recorded in `models/model_metadata.json` across `2,000` training records (`hospital_training_data.csv`, 80/20 train-test split):

| Model | File | Type | Target | Evaluation Metric |
| :--- | :--- | :--- | :--- | :--- |
| **Occupancy Forecast** | `models/xgb_occupancy.pkl` | `XGBRegressor` | `next_day_occupancy_rate` | MAE: `0.0396`, R²: `0.9165` |
| **Length of Stay (LOS)** | `models/xgb_los.pkl` | `XGBRegressor` | `length_of_stay_days` | MAE: `1.7728` days, R²: `0.4611` |
| **Readmission Risk** | `models/xgb_readmission.pkl` | `XGBClassifier` | `will_readmit_binary` | AUC-ROC: `0.7019` |

---

## Getting Started

### Prerequisites

- **Python 3.10+**
- **MongoDB** running locally on `mongodb://localhost:27017/` (or set the `MONGO_URI` environment variable)
- *(Optional)* **Node.js 18+** if running the SQLite Express server (`server.js`)

### 1. Clone the Repository

```bash
git clone https://github.com/Ramani-PK/AI-Powered-Hospital-Bed-Utilization-and-Patient-Flow-Monitoring-System-using-XgBoost.git
cd AI-Powered-Hospital-Bed-Utilization-and-Patient-Flow-Monitoring-System-using-XgBoost
```

### 2. Install Python Dependencies

```bash
pip install flask flask-cors pymongo numpy pandas scikit-learn xgboost joblib
```

### 3. (Optional) Regenerate Data & Retrain XGBoost Models

Pre-trained `.pkl` models are already included in `models/`. To regenerate the synthetic dataset and retrain from scratch:

```bash
python generate_training_data.py
python train_model.py
```

### 4. Seed MongoDB & Run the Flask Application

Make sure MongoDB is running, then launch the server (it automatically initializes indexes and seeds `hospital_db` on first run):

```bash
python app.py
```

To explicitly re-seed or synchronize 1:1 bed-patient mappings:

```bash
python seed.py
python sync_beds.py
```

Open your browser and visit:

```text
http://localhost:5000
```

**Demo Login Credentials** (pre-filled on `index.html`):
- **Email**: `admin@smarthospital.com`
- **Password**: `password123`

### Alternative: Run the Node.js + SQLite Server

*(Note: AI prediction endpoints `/api/predictions*` are served by the Flask backend `app.py`.)*

```bash
npm install
npm run seed
npm start
```

Server runs on `http://localhost:3000`.

---

## REST API Endpoints (`app.py`)

| Category | Method | Endpoint | Description |
| :--- | :--- | :--- | :--- |
| **Auth** | `POST` | `/api/auth/login` | Authenticate administrator user |
| **KPIs** | `GET` | `/api/kpis` | Fetch live bed, patient, and alert KPIs |
| **Wards** | `GET`, `POST` | `/api/wards` | List wards or add a new ward |
| **Patients** | `GET`, `POST` | `/api/patients` | List admitted/discharged patients or admit a patient |
| **Patients** | `PUT`, `DELETE` | `/api/patients/<id>` | Update or remove a patient record (also `/by-mrn/<mrn>`) |
| **Patient Flow** | `POST` | `/api/patients/<id>/discharge` | Discharge patient and transition bed to `Cleaning` |
| **Patient Flow** | `POST` | `/api/patients/<id>/transfer` | Transfer patient to another ward/bed |
| **Beds** | `GET` | `/api/beds`, `/api/beds/available` | List all beds or filter available beds |
| **Beds** | `POST`/`PUT` | `/api/beds/<id>/cleaning-completed` | Mark a bed as `Available` after cleaning |
| **Beds** | `PUT` | `/api/beds/<id>/status` | Update bed status |
| **Alerts** | `GET`, `POST` | `/api/alerts` | List active alerts or create a new alert |
| **Alerts** | `PUT` | `/api/alerts/<id>/resolve` | Resolve an alert |
| **AI Predictions** | `GET` | `/api/predictions` | Run XGBoost occupancy, 7-day forecast, LOS, and readmission predictions |
| **AI Predictions** | `POST` | `/api/predictions/patient` | Predict LOS and readmission risk for a single patient |
