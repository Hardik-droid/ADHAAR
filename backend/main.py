import os
import sys
import logging
from contextlib import asynccontextmanager
from datetime import datetime
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse

from config import HOST, PORT, ALLOWED_ORIGINS
from data_processor import DataProcessor
from ml_analyzer import MLAnalyzer
from api_endpoints import router
from middleware import ProductionMiddleware

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('backend.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = logging.getLogger(__name__)

# Initialize global instances
data_processor = DataProcessor()
ml_analyzer = MLAnalyzer()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup - sync load so /api/data/states works as soon as server accepts connections
    try:
        logger.info("Starting application startup...")
        
        app.state.data_processor = data_processor
        app.state.ml_analyzer = ml_analyzer
        app.state.data_loaded = False
        app.state.states_cache = None
        app.state.districts_cache = {}
        
        logger.info("Loading Aadhaar data...")
        data_processor.load_all_data()
        logger.info("Data loaded successfully!")
        
        combined_data = data_processor.get_combined_data()
        if combined_data is not None and len(combined_data) > 0:
            logger.info("Training ML models...")
            ml_analyzer.train_models(combined_data)
            logger.info("Models trained successfully!")
            app.state.data_loaded = True
        else:
            logger.warning("No data available for model training")
        
        logger.info("Application startup complete!")
        
    except Exception as e:
        logger.error(f"Error during startup: {str(e)}", exc_info=True)
        app.state.data_processor = data_processor
        app.state.ml_analyzer = ml_analyzer
        app.state.data_loaded = False
        app.state.states_cache = None
        app.state.districts_cache = {}
    
    yield
    
    # Shutdown
    logger.info("Application shutting down...")

app = FastAPI(
    title="Aadhaar Data Analysis API",
    version="1.0.0",
    description="Spatio-Temporal ML Analysis for Inclusion, Mobility & Identity Stress Patterns",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Production middleware (must be first) - handles timeouts, queuing, and errors
app.add_middleware(ProductionMiddleware, timeout=45.0)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    max_age=3600,  # Cache preflight requests
)

# Trusted host middleware for production
if os.getenv("ENVIRONMENT") == "production":
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["*"]  # Configure with your domain in production
    )

# Include router
app.include_router(router)

@app.get("/")
async def root():
    return {
        "message": "Aadhaar Data Analysis API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "health": "/health",
            "docs": "/docs",
            "data_summary": "/api/data/summary",
            "inclusion_patterns": "/api/analysis/inclusion",
            "mobility_patterns": "/api/analysis/mobility",
            "identity_stress": "/api/analysis/identity-stress",
            "age_group_anomalies": "/api/analysis/age-group-anomalies",
            "temporal_anomalies": "/api/analysis/temporal-anomalies",
            "urban_growth": "/api/analysis/urban-growth",
            "population_shift": "/api/analysis/population-shift",
            "ghost_child_indicator": "/api/analysis/ghost-child-indicator",
            "integrity_shield": "/api/analysis/integrity-shield",
            "financial_inclusion": "/api/analysis/financial-inclusion",
            "spatial_analysis": "/api/analysis/spatial",
            "temporal_analysis": "/api/analysis/temporal"
        }
    }

@app.get("/health")
async def health_check(request: Request):
    """Health check endpoint - responds immediately, no blocking operations"""
    try:
        data_loaded = getattr(request.app.state, 'data_loaded', False)
        return {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "server": "running",
            "data_loaded": data_loaded,
            "message": "Server is running"
        }
    except Exception as e:
        return {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "server": "running",
            "data_loaded": False,
            "message": "Server is running"
        }

if __name__ == "__main__":
    import uvicorn
    
    # Check if port is available
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind((HOST, PORT))
        sock.close()
    except OSError:
        logger.error(f"Port {PORT} is already in use!")
        logger.error(f"Please stop the existing server on port {PORT}")
        logger.error(f"Run: stop_server.bat or restart_server.bat")
        sys.exit(1)
    
    logger.info(f"Starting server on {HOST}:{PORT}")
    logger.info(f"Environment: {os.getenv('ENVIRONMENT', 'development')}, Workers: 1, Reload: False")
    
    if os.getenv("ENVIRONMENT") == "development":
        logger.info("Running in DEVELOPMENT mode")
    
    uvicorn.run(
        "main:app",
        host=HOST,
        port=PORT,
        reload=False,
        log_level="info",
        timeout_keep_alive=120,  # Keep connections alive longer
        timeout_graceful_shutdown=60,  # Graceful shutdown timeout
        limit_concurrency=50,  # Reduced for stability
        limit_max_requests=500,  # Restart more frequently to prevent memory leaks
        backlog=1024,  # Connection backlog
        access_log=True,  # Enable access logging
        server_header=False,  # Security: don't expose server version
    )
