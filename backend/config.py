import os
from pathlib import Path

# Base directory
BASE_DIR = Path(__file__).parent.parent

# Data directories
BIOMETRIC_DATA_DIR = BASE_DIR / "api_data_aadhar_biometric" / "api_data_aadhar_biometric"
DEMOGRAPHIC_DATA_DIR = BASE_DIR / "api_data_aadhar_demographic" / "api_data_aadhar_demographic"
ENROLMENT_DATA_DIR = BASE_DIR / "api_data_aadhar_enrolment" / "api_data_aadhar_enrolment"

# Server configuration
HOST = "0.0.0.0"
PORT = int(os.getenv("PORT", 8001))

# CORS - include common dev and prod origins
ALLOWED_ORIGINS = [
    "http://localhost:8002",
    "http://localhost:3000",
    "http://localhost:5173",
    "http://127.0.0.1:8002",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5173",
]
