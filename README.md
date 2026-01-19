# Aadhaar Data Analysis Dashboard

A full-stack web application for analyzing Aadhaar enrolment, demographic, and biometric data to detect inclusion, mobility, and identity stress patterns using spatio-temporal machine learning.

## Features

- **Inclusion Pattern Analysis**: Identifies areas with low inclusion rates using Isolation Forest
- **Mobility Pattern Analysis**: Detects high mobility areas using DBSCAN clustering
- **Identity Stress Analysis**: Identifies areas with high identity stress using Isolation Forest
- **Spatial Visualization**: Interactive charts showing distribution across states/districts
- **Temporal Visualization**: Time-series analysis of enrolment trends

## Project Structure

```
uidai/
├── backend/              # FastAPI backend
│   ├── main.py          # Main application entry point
│   ├── api_endpoints.py # API routes
│   ├── data_processor.py # Data loading and processing
│   ├── ml_analyzer.py   # ML models and analysis
│   ├── config.py        # Configuration
│   └── requirements.txt # Python dependencies
├── frontend/            # React frontend
│   ├── src/
│   │   ├── components/  # React components
│   │   ├── App.jsx      # Main app component
│   │   └── config.js    # API configuration
│   └── package.json     # Node dependencies
└── api_data_*          # CSV data directories
```

## Setup Instructions

### Backend Setup

1. Navigate to the backend directory:
   ```bash
   cd backend
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   ```

3. Activate the virtual environment:
   - Windows: `venv\Scripts\activate`
   - Linux/Mac: `source venv/bin/activate`

4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

5. Start the server:
   ```bash
   python main.py
   ```
   
   Or use the batch file (Windows):
   ```bash
   start.bat
   ```

The backend will run on `http://localhost:8001`

### Frontend Setup

1. Navigate to the frontend directory:
   ```bash
   cd frontend
   ```

2. Install dependencies:
   ```bash
   npm install
   ```

3. Start the development server:
   ```bash
   npm run dev
   ```

The frontend will run on `http://localhost:8002`

## Usage

1. Start the backend server first
2. Start the frontend development server
3. Open `http://localhost:8002` in your browser
4. Select a state from the dropdown to view analysis
5. Optionally select a district for more specific analysis

## API Endpoints

- `GET /health` - Health check
- `GET /api/data/summary` - Get data summary
- `GET /api/data/states` - Get list of states
- `GET /api/data/districts?state={state}` - Get districts for a state
- `GET /api/analysis/inclusion?state={state}&district={district}` - Inclusion analysis
- `GET /api/analysis/mobility?state={state}&district={district}` - Mobility analysis
- `GET /api/analysis/identity-stress?state={state}&district={district}` - Identity stress analysis
- `GET /api/analysis/spatial?state={state}` - Spatial analysis data
- `GET /api/analysis/temporal?state={state}&district={district}` - Temporal analysis data

## Technologies

- **Backend**: FastAPI, Python, Pandas, Scikit-learn
- **Frontend**: React, Vite, Recharts, Axios
- **ML Models**: Isolation Forest, DBSCAN

## License

This project is for educational and research purposes.
