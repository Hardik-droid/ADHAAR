from fastapi import APIRouter, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from starlette.requests import Request
from typing import Optional, Dict, List
from pydantic import BaseModel
from datetime import datetime
import pandas as pd
import traceback
import logging
import asyncio
from functools import wraps
import time

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["analysis"])

def get_data_processor(request: Request):
    return request.app.state.data_processor

def get_ml_analyzer(request: Request):
    return request.app.state.ml_analyzer

# Decorator for timeout protection
def timeout_protection(timeout_seconds=30):
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            try:
                return await asyncio.wait_for(func(*args, **kwargs), timeout=timeout_seconds)
            except asyncio.TimeoutError:
                logger.error(f"Function {func.__name__} timed out after {timeout_seconds} seconds")
                return JSONResponse(
                    status_code=504,
                    content={"error": "Request timeout", "message": "The operation took too long"}
                )
            except Exception as e:
                logger.error(f"Error in {func.__name__}: {str(e)}")
                raise
        return wrapper
    return decorator

@router.get("/data/summary")
@timeout_protection(timeout_seconds=10)
async def get_data_summary(request: Request):
    """Get summary of all loaded data - optimized with caching"""
    try:
        # Check if data is loaded
        if not getattr(request.app.state, 'data_loaded', False):
            return JSONResponse(content={
                "biometric": {"rows": 0, "columns": 0, "date_range": None},
                "demographic": {"rows": 0, "columns": 0, "date_range": None},
                "enrolment": {"rows": 0, "columns": 0, "date_range": None},
                "combined": {"rows": 0, "columns": 0},
                "loading": True
            })
        
        data_processor = get_data_processor(request)
        summary = data_processor.get_data_summary()
        return JSONResponse(content=summary)
    except Exception as e:
        error_detail = f"Error getting data summary: {str(e)}"
        logger.error(f"{error_detail}\n{traceback.format_exc()}")
        # Return minimal summary instead of error
        return JSONResponse(content={
            "biometric": {"rows": 0, "columns": 0, "date_range": None},
            "demographic": {"rows": 0, "columns": 0, "date_range": None},
            "enrolment": {"rows": 0, "columns": 0, "date_range": None},
            "combined": {"rows": 0, "columns": 0},
            "error": str(e)
        })

@router.get("/analysis/inclusion")
@timeout_protection(timeout_seconds=60)  # Increased timeout
async def analyze_inclusion(
    state: Optional[str] = None,
    district: Optional[str] = None,
    request: Request = None
):
    """Analyze inclusion patterns - optimized"""
    try:
        # Quick check if data is loaded
        if not getattr(request.app.state, 'data_loaded', False):
            return JSONResponse(
                status_code=200,
                content={
                    "error": "Data not loaded",
                    "total_locations": 0,
                    "low_inclusion_locations": 0,
                    "low_inclusion_percentage": 0,
                    "top_low_inclusion": []
                }
            )
        
        data_processor = get_data_processor(request)
        ml_analyzer = get_ml_analyzer(request)
        df = data_processor.get_combined_data()
        if df is None or len(df) == 0:
            return JSONResponse(
                status_code=200,
                content={
                    "error": "Data not loaded",
                    "total_locations": 0,
                    "low_inclusion_locations": 0,
                    "low_inclusion_percentage": 0,
                    "top_low_inclusion": []
                }
            )
        
        # Filter by state/district if provided - optimized
        if state:
            df = df[df['state'] == state].copy()
        if district:
            df = df[df['district'] == district].copy()
        
        # Check if dataframe is empty after filtering
        if len(df) == 0:
            return JSONResponse(content={
                "error": "No data found for the specified filters",
                "total_locations": 0,
                "low_inclusion_locations": 0,
                "low_inclusion_percentage": 0,
                "top_low_inclusion": []
            })
        
        # Limit data size for performance - very aggressive sampling for speed
        if len(df) > 5000:  # Further reduced to 5k for faster processing
            df = df.sample(n=5000, random_state=42).copy()

        # Check if models are trained
        if ml_analyzer.inclusion_model is None or ml_analyzer.scaler is None:
            return JSONResponse(
                status_code=200,
                content={
                    "error": "ML models not trained yet. Please wait for model training to complete.",
                    "total_locations": 0,
                    "low_inclusion_locations": 0,
                    "low_inclusion_percentage": 0,
                    "top_low_inclusion": []
                }
            )
        
        # Run in executor to prevent blocking - detect_inclusion_patterns runs prepare_features internally
        try:
            loop = asyncio.get_event_loop()
            results = await loop.run_in_executor(
                None,
                ml_analyzer.detect_inclusion_patterns,
                df
            )
            # Check if results contain an error
            if isinstance(results, dict) and results.get("error"):
                return JSONResponse(
                    status_code=200,
                    content=results
                )
            return JSONResponse(content=results)
        except Exception as exec_error:
            logger.error(f"Error in executor for inclusion: {str(exec_error)}")
            # Return error response instead of raising
            return JSONResponse(
                status_code=200,
                content={
                    "error": f"Analysis error: {str(exec_error)}",
                    "total_locations": 0,
                    "low_inclusion_locations": 0,
                    "low_inclusion_percentage": 0,
                    "top_low_inclusion": []
                }
            )
    except Exception as e:
        error_detail = f"Error in inclusion analysis: {str(e)}"
        logger.error(f"{error_detail}\n{traceback.format_exc()}")
        # Return error response instead of raising to prevent crashes
        return JSONResponse(
            status_code=200,  # Use 200 to prevent connection errors
            content={
                "error": error_detail,
                "total_locations": 0,
                "low_inclusion_locations": 0,
                "low_inclusion_percentage": 0,
                "top_low_inclusion": []
            }
        )

@router.get("/analysis/mobility")
@timeout_protection(timeout_seconds=60)  # Increased timeout
async def analyze_mobility(
    state: Optional[str] = None,
    district: Optional[str] = None,
    request: Request = None
):
    """Analyze mobility patterns"""
    try:
        data_processor = get_data_processor(request)
        ml_analyzer = get_ml_analyzer(request)
        df = data_processor.get_combined_data()
        if df is None:
            return JSONResponse(
                status_code=200,
                content={
                    "error": "Data not loaded",
                    "total_locations": 0,
                    "high_mobility_locations": 0,
                    "top_mobility_patterns": []
                }
            )
        
        # Filter by state/district if provided
        if state:
            df = df[df['state'] == state]
        if district:
            df = df[df['district'] == district]
        
        # Check if dataframe is empty after filtering
        if len(df) == 0:
            return JSONResponse(content={
                "error": "No data found for the specified filters",
                "total_locations": 0,
                "high_mobility_locations": 0,
                "top_mobility_patterns": []
            })
        
        # Limit data size for performance - very aggressive sampling for speed
        if len(df) > 5000:  # Further reduced to 5k for faster processing
            df = df.sample(n=5000, random_state=42).copy()
        
        # Run in executor to prevent blocking - detect_mobility_patterns runs prepare_features internally
        try:
            loop = asyncio.get_event_loop()
            results = await loop.run_in_executor(
                None,
                ml_analyzer.detect_mobility_patterns,
                df
            )
            # Check if results contain an error
            if isinstance(results, dict) and results.get("error"):
                return JSONResponse(
                    status_code=200,
                    content=results
                )
            return JSONResponse(content=results)
        except Exception as exec_error:
            logger.error(f"Error in executor for mobility: {str(exec_error)}")
            return JSONResponse(
                status_code=200,
                content={
                    "error": f"Analysis error: {str(exec_error)}",
                    "total_locations": 0,
                    "high_mobility_locations": 0,
                    "top_mobility_patterns": []
                }
            )
    except Exception as e:
        error_detail = f"Error in mobility analysis: {str(e)}"
        logger.error(f"{error_detail}\n{traceback.format_exc()}")
        # Return error response instead of raising to prevent crashes
        return JSONResponse(
            status_code=200,  # Use 200 to prevent connection errors
            content={
                "error": error_detail,
                "total_locations": 0,
                "high_mobility_locations": 0,
                "top_mobility_patterns": []
            }
        )

@router.get("/analysis/identity-stress")
@timeout_protection(timeout_seconds=60)  # Increased timeout
async def analyze_identity_stress(
    state: Optional[str] = None,
    district: Optional[str] = None,
    request: Request = None
):
    """Analyze identity stress patterns"""
    try:
        data_processor = get_data_processor(request)
        ml_analyzer = get_ml_analyzer(request)
        df = data_processor.get_combined_data()
        if df is None:
            return JSONResponse(
                status_code=200,
                content={
                    "error": "Data not loaded",
                    "total_locations": 0,
                    "high_stress_locations": 0,
                    "high_stress_percentage": 0,
                    "top_stress_locations": []
                }
            )
        
        # Filter by state/district if provided
        if state:
            df = df[df['state'] == state]
        if district:
            df = df[df['district'] == district]
        
        # Check if dataframe is empty after filtering
        if len(df) == 0:
            return JSONResponse(content={
                "error": "No data found for the specified filters",
                "total_locations": 0,
                "high_stress_locations": 0,
                "high_stress_percentage": 0,
                "top_stress_locations": []
            })
        
        # Limit data size for performance - very aggressive sampling for speed
        if len(df) > 5000:  # Further reduced to 5k for faster processing
            df = df.sample(n=5000, random_state=42).copy()
        
        # Run in executor to prevent blocking - detect_identity_stress runs prepare_features internally
        try:
            loop = asyncio.get_event_loop()
            results = await loop.run_in_executor(
                None,
                ml_analyzer.detect_identity_stress,
                df
            )
            # Check if results contain an error
            if isinstance(results, dict) and results.get("error"):
                return JSONResponse(
                    status_code=200,
                    content=results
                )
            return JSONResponse(content=results)
        except Exception as exec_error:
            logger.error(f"Error in executor for identity stress: {str(exec_error)}")
            return JSONResponse(
                status_code=200,
                content={
                    "error": f"Analysis error: {str(exec_error)}",
                    "total_locations": 0,
                    "high_stress_locations": 0,
                    "high_stress_percentage": 0.0,
                    "top_high_stress": []
                }
            )
    except Exception as e:
        error_detail = f"Error in identity stress analysis: {str(e)}"
        logger.error(f"{error_detail}\n{traceback.format_exc()}")
        # Return error response instead of raising to prevent crashes
        return JSONResponse(
            status_code=200,  # Use 200 to prevent connection errors
            content={
                "error": error_detail,
                "total_locations": 0,
                "high_stress_locations": 0,
                "high_stress_percentage": 0,
                "top_stress_locations": []
            }
        )

@router.get("/analysis/spatial")
@timeout_protection(timeout_seconds=15)
async def analyze_spatial(
    state: Optional[str] = None,
    date: Optional[str] = None,
    request: Request = None
):
    """Get spatial analysis data for visualization - optimized"""
    try:
        if not getattr(request.app.state, 'data_loaded', False):
            return JSONResponse(status_code=200, content=[])
        
        data_processor = get_data_processor(request)
        df = data_processor.get_combined_data()
        if df is None or len(df) == 0:
            return JSONResponse(status_code=200, content=[])
        
        # Filter by state if provided - optimized
        if state:
            df = df[df['state'] == state].copy()
        
        # Filter by date if provided
        if date:
            try:
                date_val = pd.to_datetime(date)
                df = df[df['date'] == date_val].copy()
            except:
                return JSONResponse(status_code=200, content=[])
        
        # Optimized: Sample if too large
        if len(df) > 100000:
            df = df.sample(n=100000, random_state=42)
        
        # Aggregate by state - optimized
        agg_dict = {}
        for col in ['total_enrolments', 'age_0_5', 'age_5_17', 'age_18_greater', 
                   'bio_age_5_17', 'bio_age_17_', 'demo_age_5_17', 'demo_age_17_']:
            if col in df.columns:
                agg_dict[col] = 'sum'
        
        if len(agg_dict) == 0:
            return JSONResponse(content=[])
        
        spatial_data = df.groupby('state', as_index=False).agg(agg_dict)
        
        return JSONResponse(content=spatial_data.to_dict('records'))
    except Exception as e:
        logger.error(f"Error in spatial analysis: {str(e)}\n{traceback.format_exc()}")
        return JSONResponse(status_code=200, content=[])  # Use 200 to prevent connection errors

@router.get("/analysis/temporal")
@timeout_protection(timeout_seconds=15)
async def analyze_temporal(
    state: Optional[str] = None,
    district: Optional[str] = None,
    request: Request = None
):
    """Get temporal analysis data for visualization - optimized"""
    try:
        if not getattr(request.app.state, 'data_loaded', False):
            return JSONResponse(status_code=200, content=[])
        
        data_processor = get_data_processor(request)
        df = data_processor.get_combined_data()
        if df is None or len(df) == 0:
            return JSONResponse(status_code=200, content=[])
        
        # Filter by state/district if provided - optimized
        if state:
            df = df[df['state'] == state].copy()
        if district:
            df = df[df['district'] == district].copy()
        
        # Optimized: Sample if too large
        if len(df) > 100000:
            df = df.sample(n=100000, random_state=42)
        
        # Aggregate by date - optimized
        agg_dict = {}
        for col in ['total_enrolments', 'age_0_5', 'age_5_17', 'age_18_greater']:
            if col in df.columns:
                agg_dict[col] = 'sum'
        
        if len(agg_dict) == 0:
            return JSONResponse(content=[])
        
        temporal_data = df.groupby('date', as_index=False).agg(agg_dict)
        
        temporal_data['date'] = temporal_data['date'].dt.strftime('%Y-%m-%d')
        
        return JSONResponse(content=temporal_data.to_dict('records'))
    except Exception as e:
        logger.error(f"Error in temporal analysis: {str(e)}\n{traceback.format_exc()}")
        return JSONResponse(status_code=200, content=[])  # Use 200 to prevent connection errors

@router.get("/data/states")
@timeout_protection(timeout_seconds=10)
async def get_states(request: Request):
    """Get list of all states - optimized with caching"""
    try:
        # Return from cache when already computed (list, possibly empty)
        sc = getattr(request.app.state, 'states_cache', None)
        if isinstance(sc, list):
            return JSONResponse(content={"states": sc})
        
        dp = get_data_processor(request)
        df = dp.get_combined_data()
        if df is None or len(df) == 0:
            return JSONResponse(content={"states": [], "loading": not getattr(request.app.state, 'data_loaded', False)})
        
        state_col = 'state' if 'state' in df.columns else ('State' if 'State' in df.columns else None)
        if not state_col:
            return JSONResponse(content={"states": []})
        
        sample_df = df.sample(n=min(200000, len(df)), random_state=42) if len(df) > 200000 else df
        states = sample_df[state_col].dropna().astype(str).str.strip()
        states = sorted([s for s in states.unique().tolist() if s and s != 'nan'])
        
        request.app.state.states_cache = states
        
        logger.info(f"Returning {len(states)} states")
        return JSONResponse(content={"states": states})
    except Exception as e:
        logger.error(f"Error getting states: {str(e)}\n{traceback.format_exc()}")
        return JSONResponse(content={"states": []})

@router.get("/data/districts")
@timeout_protection(timeout_seconds=10)
async def get_districts(
    state: Optional[str] = None,
    request: Request = None
):
    """Get list of districts, optionally filtered by state - optimized"""
    try:
        if not state:
            return JSONResponse(content={"districts": []})
        
        dc = getattr(request.app.state, 'districts_cache', None) or {}
        cache_key = f"districts_{state}"
        if isinstance(dc, dict) and cache_key in dc and isinstance(dc[cache_key], list):
            return JSONResponse(content={"districts": dc[cache_key]})
        
        dp = get_data_processor(request)
        df = dp.get_combined_data()
        if df is None or len(df) == 0:
            return JSONResponse(content={"districts": []})
        
        state_col = 'state' if 'state' in df.columns else ('State' if 'State' in df.columns else None)
        district_col = 'district' if 'district' in df.columns else ('District' if 'District' in df.columns else None)
        if not state_col or not district_col:
            return JSONResponse(content={"districts": []})
        
        df = df[df[state_col].astype(str).str.strip() == str(state).strip()].copy()
        if len(df) == 0:
            return JSONResponse(content={"districts": []})
        
        sample_df = df.sample(n=min(50000, len(df)), random_state=42) if len(df) > 50000 else df
        districts = sample_df[district_col].dropna().astype(str).str.strip()
        districts = sorted([d for d in districts.unique().tolist() if d and d != 'nan'])
        
        if not hasattr(request.app.state, 'districts_cache') or request.app.state.districts_cache is None:
            request.app.state.districts_cache = {}
        request.app.state.districts_cache[cache_key] = districts
        
        logger.info(f"Returning {len(districts)} districts for state: {state}")
        return JSONResponse(content={"districts": districts})
    except Exception as e:
        logger.error(f"Error getting districts: {str(e)}\n{traceback.format_exc()}")
        return JSONResponse(content={"districts": []})

@router.get("/analysis/temporal-anomalies")
@timeout_protection(timeout_seconds=60)  # Increased timeout
async def analyze_temporal_anomalies(
    state: Optional[str] = None,
    district: Optional[str] = None,
    request: Request = None
):
    """Detect temporal anomalies (sudden spikes, drops, unusual patterns) in time series"""
    try:
        if not getattr(request.app.state, 'data_loaded', False):
            return JSONResponse(
                status_code=200,
                content={
                    "error": "Data not loaded",
                    "total_time_points": 0,
                    "anomaly_count": 0,
                    "anomaly_percentage": 0.0,
                    "anomalies": []
                }
            )
        
        data_processor = get_data_processor(request)
        ml_analyzer = get_ml_analyzer(request)
        df = data_processor.get_combined_data()
        
        if df is None or len(df) == 0:
            return JSONResponse(
                status_code=200,
                content={
                    "error": "Data not loaded",
                    "total_time_points": 0,
                    "anomaly_count": 0,
                    "anomaly_percentage": 0.0,
                    "anomalies": []
                }
            )
        
        # Filter by state/district if provided
        if state:
            df = df[df['state'] == state].copy()
        if district:
            df = df[df['district'] == district].copy()
        
        if len(df) == 0:
            return JSONResponse(content={
                "error": "No data found for the specified filters",
                "total_time_points": 0,
                "anomaly_count": 0,
                "anomaly_percentage": 0.0,
                "anomalies": []
            })
        
        # Limit data size for performance
        if len(df) > 10000:  # Reduced to 10k for faster processing
            df = df.sample(n=10000, random_state=42).copy()
        
        # Check if model is trained
        if ml_analyzer.temporal_anomaly_model is None or ml_analyzer.temporal_scaler is None:
            return JSONResponse(
                status_code=200,
                content={
                    "error": "Temporal anomaly model not trained yet. Please wait for model training to complete.",
                    "total_time_points": 0,
                    "anomaly_count": 0,
                    "anomaly_percentage": 0.0,
                    "anomalies": []
                }
            )
        
        # Run in executor
        try:
            loop = asyncio.get_event_loop()
            results = await loop.run_in_executor(
                None,
                ml_analyzer.detect_temporal_anomalies,
                df
            )
            return JSONResponse(content=results)
        except Exception as exec_error:
            logger.error(f"Error in executor for temporal anomalies: {str(exec_error)}")
            return JSONResponse(
                status_code=200,
                content={
                    "error": f"Analysis error: {str(exec_error)}",
                    "total_time_points": 0,
                    "anomaly_count": 0,
                    "anomaly_percentage": 0.0,
                    "anomalies": []
                }
            )
    except Exception as e:
        error_detail = f"Error in temporal anomaly analysis: {str(e)}"
        logger.error(f"{error_detail}\n{traceback.format_exc()}")
        return JSONResponse(
            status_code=200,
            content={
                "error": error_detail,
                "total_time_points": 0,
                "anomaly_count": 0,
                "anomaly_percentage": 0.0,
                "anomalies": []
            }
        )

@router.get("/analysis/urban-growth")
@timeout_protection(timeout_seconds=60)  # Increased timeout
async def analyze_urban_growth(
    state: Optional[str] = None,
    district: Optional[str] = None,
    request: Request = None
):
    """Detect urban growth signals - rapid population increases"""
    try:
        if not getattr(request.app.state, 'data_loaded', False):
            return JSONResponse(
                status_code=200,
                content={
                    "error": "Data not loaded",
                    "total_locations": 0,
                    "growth_signals": 0,
                    "growth_percentage": 0.0,
                    "signals": []
                }
            )
        
        data_processor = get_data_processor(request)
        ml_analyzer = get_ml_analyzer(request)
        df = data_processor.get_combined_data()
        
        if df is None or len(df) == 0:
            return JSONResponse(
                status_code=200,
                content={
                    "error": "Data not loaded",
                    "total_locations": 0,
                    "growth_signals": 0,
                    "growth_percentage": 0.0,
                    "signals": []
                }
            )
        
        # Filter by state/district if provided
        if state:
            df = df[df['state'] == state].copy()
        if district:
            df = df[df['district'] == district].copy()
        
        if len(df) == 0:
            return JSONResponse(content={
                "error": "No data found for the specified filters",
                "total_locations": 0,
                "growth_signals": 0,
                "growth_percentage": 0.0,
                "signals": []
            })
        
        # Limit data size
        if len(df) > 10000:  # Reduced to 10k for faster processing
            df = df.sample(n=10000, random_state=42).copy()
        
        # Check if model is trained
        if ml_analyzer.urban_growth_model is None:
            return JSONResponse(
                status_code=200,
                content={
                    "error": "Urban growth model not trained yet. Please wait for model training to complete.",
                    "total_locations": 0,
                    "growth_signals": 0,
                    "growth_percentage": 0.0,
                    "signals": []
                }
            )
        
        try:
            loop = asyncio.get_event_loop()
            results = await loop.run_in_executor(
                None,
                ml_analyzer.detect_urban_growth,
                df
            )
            return JSONResponse(content=results)
        except Exception as exec_error:
            logger.error(f"Error in executor for urban growth: {str(exec_error)}")
            return JSONResponse(
                status_code=200,
                content={
                    "error": f"Analysis error: {str(exec_error)}",
                    "total_locations": 0,
                    "growth_signals": 0,
                    "growth_percentage": 0.0,
                    "signals": []
                }
            )
    except Exception as e:
        error_detail = f"Error in urban growth analysis: {str(e)}"
        logger.error(f"{error_detail}\n{traceback.format_exc()}")
        return JSONResponse(
            status_code=200,
            content={
                "error": error_detail,
                "total_locations": 0,
                "growth_signals": 0,
                "growth_percentage": 0.0,
                "signals": []
            }
        )

@router.get("/analysis/population-shift")
@timeout_protection(timeout_seconds=60)  # Increased timeout
async def analyze_population_shift(
    state: Optional[str] = None,
    district: Optional[str] = None,
    request: Request = None
):
    """Detect population shift trends - demographic changes"""
    try:
        if not getattr(request.app.state, 'data_loaded', False):
            return JSONResponse(
                status_code=200,
                content={
                    "error": "Data not loaded",
                    "total_locations": 0,
                    "shift_signals": 0,
                    "shift_percentage": 0.0,
                    "trends": []
                }
            )
        
        data_processor = get_data_processor(request)
        ml_analyzer = get_ml_analyzer(request)
        df = data_processor.get_combined_data()
        
        if df is None or len(df) == 0:
            return JSONResponse(
                status_code=200,
                content={
                    "error": "Data not loaded",
                    "total_locations": 0,
                    "shift_signals": 0,
                    "shift_percentage": 0.0,
                    "trends": []
                }
            )
        
        # Filter by state/district if provided
        if state:
            df = df[df['state'] == state].copy()
        if district:
            df = df[df['district'] == district].copy()
        
        if len(df) == 0:
            return JSONResponse(content={
                "error": "No data found for the specified filters",
                "total_locations": 0,
                "shift_signals": 0,
                "shift_percentage": 0.0,
                "trends": []
            })
        
        # Limit data size
        if len(df) > 10000:  # Reduced to 10k for faster processing
            df = df.sample(n=10000, random_state=42).copy()
        
        # Check if model is trained
        if ml_analyzer.population_shift_model is None:
            return JSONResponse(
                status_code=200,
                content={
                    "error": "Population shift model not trained yet. Please wait for model training to complete.",
                    "total_locations": 0,
                    "shift_signals": 0,
                    "shift_percentage": 0.0,
                    "trends": []
                }
            )
        
        try:
            loop = asyncio.get_event_loop()
            results = await loop.run_in_executor(
                None,
                ml_analyzer.detect_population_shift,
                df
            )
            return JSONResponse(content=results)
        except Exception as exec_error:
            logger.error(f"Error in executor for population shift: {str(exec_error)}")
            return JSONResponse(
                status_code=200,
                content={
                    "error": f"Analysis error: {str(exec_error)}",
                    "total_locations": 0,
                    "shift_signals": 0,
                    "shift_percentage": 0.0,
                    "trends": []
                }
            )
    except Exception as e:
        error_detail = f"Error in population shift analysis: {str(e)}"
        logger.error(f"{error_detail}\n{traceback.format_exc()}")
        return JSONResponse(
            status_code=200,
            content={
                "error": error_detail,
                "total_locations": 0,
                "shift_signals": 0,
                "shift_percentage": 0.0,
                "trends": []
            }
        )

@router.get("/analysis/ghost-child-indicator")
@timeout_protection(timeout_seconds=60)  # Increased timeout
async def analyze_ghost_child_indicator(
    state: Optional[str] = None,
    district: Optional[str] = None,
    request: Request = None
):
    """Detect Ghost Children - gap between expected births and 0-1 year enrollments"""
    try:
        if not getattr(request.app.state, 'data_loaded', False):
            return JSONResponse(
                status_code=200,
                content={
                    "error": "Data not loaded",
                    "total_locations": 0,
                    "ghost_children_count": 0,
                    "gap_percentage": 0.0,
                    "indicators": []
                }
            )
        
        data_processor = get_data_processor(request)
        ml_analyzer = get_ml_analyzer(request)
        df = data_processor.get_combined_data()
        
        if df is None or len(df) == 0:
            return JSONResponse(
                status_code=200,
                content={
                    "error": "Data not loaded",
                    "total_locations": 0,
                    "ghost_children_count": 0,
                    "gap_percentage": 0.0,
                    "indicators": []
                }
            )
        
        if state:
            df = df[df['state'] == state].copy()
        if district:
            df = df[df['district'] == district].copy()
        
        if len(df) == 0:
            return JSONResponse(content={
                "error": "No data found for the specified filters",
                "total_locations": 0,
                "ghost_children_count": 0,
                "gap_percentage": 0.0,
                "indicators": []
            })
        
        if len(df) > 10000:  # Reduced to 10k for faster processing
            df = df.sample(n=10000, random_state=42).copy()
        
        if ml_analyzer.ghost_child_model is None:
            return JSONResponse(
                status_code=200,
                content={
                    "error": "Ghost child model not trained yet. Please wait for model training to complete.",
                    "total_locations": 0,
                    "ghost_children_count": 0,
                    "gap_percentage": 0.0,
                    "indicators": []
                }
            )
        
        try:
            loop = asyncio.get_event_loop()
            results = await loop.run_in_executor(
                None,
                ml_analyzer.detect_ghost_children,
                df
            )
            return JSONResponse(content=results)
        except Exception as exec_error:
            logger.error(f"Error in executor for ghost child: {str(exec_error)}")
            return JSONResponse(
                status_code=200,
                content={
                    "error": f"Analysis error: {str(exec_error)}",
                    "total_locations": 0,
                    "ghost_children_count": 0,
                    "gap_percentage": 0.0,
                    "indicators": []
                }
            )
    except Exception as e:
        error_detail = f"Error in ghost child analysis: {str(e)}"
        logger.error(f"{error_detail}\n{traceback.format_exc()}")
        return JSONResponse(
            status_code=200,
            content={
                "error": error_detail,
                "total_locations": 0,
                "ghost_children_count": 0,
                "gap_percentage": 0.0,
                "indicators": []
            }
        )

@router.get("/analysis/integrity-shield")
@timeout_protection(timeout_seconds=60)  # Increased timeout
async def analyze_integrity_shield(
    state: Optional[str] = None,
    district: Optional[str] = None,
    request: Request = None
):
    """Detect System Integrity anomalies - unusual repeating patterns"""
    try:
        if not getattr(request.app.state, 'data_loaded', False):
            return JSONResponse(
                status_code=200,
                content={
                    "error": "Data not loaded",
                    "total_locations": 0,
                    "anomalies_detected": 0,
                    "anomaly_percentage": 0.0,
                    "anomalies": []
                }
            )
        
        data_processor = get_data_processor(request)
        ml_analyzer = get_ml_analyzer(request)
        df = data_processor.get_combined_data()
        
        if df is None or len(df) == 0:
            return JSONResponse(
                status_code=200,
                content={
                    "error": "Data not loaded",
                    "total_locations": 0,
                    "anomalies_detected": 0,
                    "anomaly_percentage": 0.0,
                    "anomalies": []
                }
            )
        
        if state:
            df = df[df['state'] == state].copy()
        if district:
            df = df[df['district'] == district].copy()
        
        if len(df) == 0:
            return JSONResponse(content={
                "error": "No data found for the specified filters",
                "total_locations": 0,
                "anomalies_detected": 0,
                "anomaly_percentage": 0.0,
                "anomalies": []
            })
        
        if len(df) > 10000:  # Reduced to 10k for faster processing
            df = df.sample(n=10000, random_state=42).copy()
        
        if ml_analyzer.integrity_shield_model is None:
            return JSONResponse(
                status_code=200,
                content={
                    "error": "Integrity shield model not trained yet. Please wait for model training to complete.",
                    "total_locations": 0,
                    "anomalies_detected": 0,
                    "anomaly_percentage": 0.0,
                    "anomalies": []
                }
            )
        
        try:
            loop = asyncio.get_event_loop()
            results = await loop.run_in_executor(
                None,
                ml_analyzer.detect_integrity_anomalies,
                df
            )
            return JSONResponse(content=results)
        except Exception as exec_error:
            logger.error(f"Error in executor for integrity shield: {str(exec_error)}")
            return JSONResponse(
                status_code=200,
                content={
                    "error": f"Analysis error: {str(exec_error)}",
                    "total_locations": 0,
                    "anomalies_detected": 0,
                    "anomaly_percentage": 0.0,
                    "anomalies": []
                }
            )
    except Exception as e:
        error_detail = f"Error in integrity shield analysis: {str(e)}"
        logger.error(f"{error_detail}\n{traceback.format_exc()}")
        return JSONResponse(
            status_code=200,
            content={
                "error": error_detail,
                "total_locations": 0,
                "anomalies_detected": 0,
                "anomaly_percentage": 0.0,
                "anomalies": []
            }
        )

@router.get("/analysis/financial-inclusion")
@timeout_protection(timeout_seconds=60)  # Increased timeout
async def analyze_financial_inclusion(
    state: Optional[str] = None,
    district: Optional[str] = None,
    request: Request = None
):
    """Detect Financial Inclusion regions - areas ready for digital adoption"""
    try:
        if not getattr(request.app.state, 'data_loaded', False):
            return JSONResponse(
                status_code=200,
                content={
                    "error": "Data not loaded",
                    "total_regions": 0,
                    "ready_regions": 0,
                    "readiness_percentage": 0.0,
                    "regions": []
                }
            )
        
        data_processor = get_data_processor(request)
        ml_analyzer = get_ml_analyzer(request)
        df = data_processor.get_combined_data()
        
        if df is None or len(df) == 0:
            return JSONResponse(
                status_code=200,
                content={
                    "error": "Data not loaded",
                    "total_regions": 0,
                    "ready_regions": 0,
                    "readiness_percentage": 0.0,
                    "regions": []
                }
            )
        
        if state:
            df = df[df['state'] == state].copy()
        if district:
            df = df[df['district'] == district].copy()
        
        if len(df) == 0:
            return JSONResponse(content={
                "error": "No data found for the specified filters",
                "total_regions": 0,
                "ready_regions": 0,
                "readiness_percentage": 0.0,
                "regions": []
            })
        
        if len(df) > 10000:  # Reduced to 10k for faster processing
            df = df.sample(n=10000, random_state=42).copy()
        
        if ml_analyzer.financial_inclusion_model is None:
            return JSONResponse(
                status_code=200,
                content={
                    "error": "Financial inclusion model not trained yet. Please wait for model training to complete.",
                    "total_regions": 0,
                    "ready_regions": 0,
                    "readiness_percentage": 0.0,
                    "regions": []
                }
            )
        
        try:
            loop = asyncio.get_event_loop()
            results = await loop.run_in_executor(
                None,
                ml_analyzer.detect_financial_inclusion_regions,
                df
            )
            return JSONResponse(content=results)
        except Exception as exec_error:
            logger.error(f"Error in executor for financial inclusion: {str(exec_error)}")
            return JSONResponse(
                status_code=200,
                content={
                    "error": f"Analysis error: {str(exec_error)}",
                    "total_regions": 0,
                    "ready_regions": 0,
                    "readiness_percentage": 0.0,
                    "regions": []
                }
            )
    except Exception as e:
        error_detail = f"Error in financial inclusion analysis: {str(e)}"
        logger.error(f"{error_detail}\n{traceback.format_exc()}")
        return JSONResponse(
            status_code=200,
            content={
                "error": error_detail,
                "total_regions": 0,
                "ready_regions": 0,
                "readiness_percentage": 0.0,
                "regions": []
            }
        )

@router.get("/analysis/age-group-anomalies")
@timeout_protection(timeout_seconds=60)  # Increased timeout
async def analyze_age_group_anomalies(
    state: Optional[str] = None,
    district: Optional[str] = None,
    request: Request = None
):
    """Detect anomalies where age groups are not updated (stale data)"""
    try:
        data_processor = get_data_processor(request)
        ml_analyzer = get_ml_analyzer(request)
        df = data_processor.get_combined_data()
        if df is None:
            return JSONResponse(
                status_code=200,
                content={
                    "error": "Data not loaded",
                    "errorMessage": "Data not loaded. Please wait for data to finish loading.",
                    "total_locations_analyzed": 0,
                    "total_anomalies": 0,
                    "anomaly_breakdown": {},
                    "top_anomalies": [],
                    "summary": {
                        "stale_data_count": 0,
                        "missing_data_count": 0,
                        "sudden_spike_count": 0,
                        "sudden_drop_count": 0,
                        "unusual_distribution_count": 0
                    }
                }
            )
        
        # Filter by state/district if provided
        if state:
            df = df[df['state'] == state]
        if district:
            df = df[df['district'] == district]
        
        # Check if dataframe is empty after filtering
        if len(df) == 0:
            return JSONResponse(content={
                "error": "No data found for the specified filters",
                "errorMessage": "No data found for the selected state/district. Please try a different filter.",
                "total_locations_analyzed": 0,
                "total_anomalies": 0,
                "anomaly_breakdown": {},
                "top_anomalies": [],
                "summary": {
                    "stale_data_count": 0,
                    "missing_data_count": 0,
                    "sudden_spike_count": 0,
                    "unusual_distribution_count": 0
                }
            })
        
        # Limit data size for performance - very aggressive sampling for speed
        if len(df) > 5000:  # Further reduced to 5k for faster processing
            df = df.sample(n=5000, random_state=42).copy()
        
        # Ensure columns are normalized before analysis
        try:
            df_prepared = ml_analyzer.prepare_features(df)
        except Exception as prep_err:
            logger.error(f"Error preparing features for age anomalies: {str(prep_err)}")
            df_prepared = df # Fallback
        
        try:
            # Run in executor to prevent blocking
            loop = asyncio.get_event_loop()
            results = await loop.run_in_executor(None, ml_analyzer.detect_age_group_anomalies, df_prepared)
            # Check if results contain an error
            if isinstance(results, dict) and results.get("error"):
                return JSONResponse(
                    status_code=200,
                    content={
                        "error": results.get("error", "Unknown error"),
                        "errorMessage": results.get("error", "Unknown error"),
                        "total_locations_analyzed": results.get("total_locations_analyzed", 0),
                        "total_anomalies": results.get("total_anomalies", 0),
                        "anomaly_breakdown": results.get("anomaly_breakdown", {}),
                        "top_anomalies": results.get("top_anomalies", []),
                        "summary": results.get("summary", {
                            "stale_data_count": 0,
                            "missing_data_count": 0,
                            "sudden_spike_count": 0,
                            "sudden_drop_count": 0,
                            "unusual_distribution_count": 0
                        })
                    }
                )
            return JSONResponse(content=results)
        except Exception as exec_error:
            logger.error(f"Error in executor for age group anomalies: {str(exec_error)}")
            return JSONResponse(
                status_code=200,
                content={
                    "error": f"Analysis error: {str(exec_error)}",
                    "errorMessage": f"Analysis error: {str(exec_error)}",
                    "total_locations_analyzed": 0,
                    "total_anomalies": 0,
                    "anomaly_breakdown": {},
                    "top_anomalies": [],
                    "summary": {
                        "stale_data_count": 0,
                        "missing_data_count": 0,
                        "sudden_spike_count": 0,
                        "sudden_drop_count": 0,
                        "unusual_distribution_count": 0
                    }
                }
            )
        except Exception as ml_error:
            logger.error(f"Error in ML analyzer for age group anomalies: {str(ml_error)}\n{traceback.format_exc()}")
            return JSONResponse(
                status_code=200,
                content={
                    "error": f"ML analysis error: {str(ml_error)}",
                    "errorMessage": f"Error during analysis: {str(ml_error)}",
                    "total_locations_analyzed": 0,
                    "total_anomalies": 0,
                    "anomaly_breakdown": {},
                    "top_anomalies": [],
                    "summary": {
                        "stale_data_count": 0,
                        "missing_data_count": 0,
                        "sudden_spike_count": 0,
                        "sudden_drop_count": 0,
                        "unusual_distribution_count": 0
                    }
                }
            )
    except Exception as e:
        error_detail = f"Error in age group anomaly analysis: {str(e)}"
        logger.error(f"{error_detail}\n{traceback.format_exc()}")
        # Return error response instead of raising to prevent crashes and connection errors
        return JSONResponse(
            status_code=200,
            content={
                "error": error_detail,
                "errorMessage": error_detail,
                "total_locations_analyzed": 0,
                "total_anomalies": 0,
                "anomaly_breakdown": {},
                "top_anomalies": [],
                "summary": {
                    "stale_data_count": 0,
                    "missing_data_count": 0,
                    "sudden_spike_count": 0,
                    "unusual_distribution_count": 0
                }
            }
        )
