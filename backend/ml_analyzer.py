import pandas as pd
import numpy as np
from typing import Optional, Dict
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
import logging
import warnings
# Suppress sklearn feature name warnings - these are harmless when using numpy arrays
# The warnings occur when scaler is fitted on DataFrame but transform uses numpy array
warnings.filterwarnings('ignore', message='.*does not have valid feature names.*')
warnings.filterwarnings('ignore', message='.*X does not have valid feature names.*')
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
# Suppress numpy division warnings
warnings.filterwarnings('ignore', category=RuntimeWarning, message='.*invalid value encountered in divide.*')
warnings.filterwarnings('ignore', category=RuntimeWarning, message='.*divide by zero.*')

logger = logging.getLogger(__name__)

class MLAnalyzer:
    def __init__(self):
        self.inclusion_model: Optional[IsolationForest] = None
        self.mobility_model: Optional[DBSCAN] = None
        self.identity_stress_model: Optional[IsolationForest] = None
        self.temporal_anomaly_model: Optional[IsolationForest] = None
        self.urban_growth_model: Optional[IsolationForest] = None
        self.population_shift_model: Optional[IsolationForest] = None
        self.ghost_child_model: Optional[IsolationForest] = None
        self.integrity_shield_model: Optional[IsolationForest] = None
        self.financial_inclusion_model: Optional[IsolationForest] = None
        self.temporal_scaler: Optional[StandardScaler] = None
        self.scaler: Optional[StandardScaler] = None
        self.features_df: Optional[pd.DataFrame] = None
    
    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare features for ML models - optimized"""
        if 'date' not in df.columns:
            # Try to find a date column if normalized 'date' is missing
            date_variations = ['date', 'dates', 'reg_date', 'enrol_date', 'Date']
            for col in df.columns:
                if col.lower() in date_variations:
                    df = df.rename(columns={col: 'date'})
                    break
            if 'date' not in df.columns:
                raise ValueError("Date column is required")

        if not pd.api.types.is_datetime64_any_dtype(df['date']):
            df = df.copy()
            df['date'] = pd.to_datetime(df['date'], errors='coerce')
        
        # Ensure pincode exists (handles various names)
        if 'pincode' not in df.columns:
            df = df.copy()
            pin_variations = ['pincode', 'pin', 'zip', 'zipcode', 'postcode', 'Pincode']
            found = False
            for col in df.columns:
                if col.lower() in pin_variations:
                    df = df.rename(columns={col: 'pincode'})
                    found = True
                    break
            if not found:
                df['pincode'] = 'UNK'
        
        # Ensure state and district exist
        if 'state' not in df.columns:
            for col in df.columns:
                if col.lower() in ['state', 'states', 'st_name', 'State']:
                    df = df.rename(columns={col: 'state'})
                    break
        if 'district' not in df.columns:
            for col in df.columns:
                if col.lower() in ['district', 'districts', 'dist_name', 'District']:
                    df = df.rename(columns={col: 'district'})
                    break

        # Fill NAs in location cols to avoid grouping issues and clean up strings
        for col in ['state', 'district', 'pincode']:
            if col in df.columns:
                # Handle potential float pincodes (e.g. 123456.0)
                if col == 'pincode' and pd.api.types.is_numeric_dtype(df[col]):
                    df[col] = df[col].apply(lambda x: str(int(x)) if pd.notnull(x) else 'UNK')
                else:
                    df[col] = df[col].fillna('UNK').astype(str)
                
                # Further cleaning: strip whitespace and handle 'nan' strings
                df[col] = df[col].replace(['nan', 'NaN', 'None', 'null', ''], 'UNK')
                df[col] = df[col].str.strip()

        # Clean string pincodes that were read as floats (e.g. "123456.0")
        if 'pincode' in df.columns and not pd.api.types.is_numeric_dtype(df['pincode']):
            df['pincode'] = df['pincode'].str.replace(r'\.0$', '', regex=True)

        # If any pincodes are missing, try to infer using mode from available rows (demographic-driven)
        if 'pincode' in df.columns:
            missing_mask = df['pincode'].eq('UNK')
            if missing_mask.any() and all(col in df.columns for col in ['state', 'district']):
                known = df.loc[~missing_mask, ['state', 'district', 'pincode']]
                if len(known) > 0:
                    pin_map = known.groupby(['state', 'district'])['pincode'].agg(lambda s: s.value_counts().index[0])
                    keys = list(zip(df.loc[missing_mask, 'state'], df.loc[missing_mask, 'district']))
                    filled = pd.Series(keys, index=df.loc[missing_mask].index).map(pin_map)
                    df.loc[missing_mask, 'pincode'] = filled.fillna('UNK')

        location_cols = ['state', 'district', 'pincode', 'date']

        # Prefer rows with valid pincodes when available to avoid "N/A" outputs
        if 'pincode' in df.columns:
            valid_mask = df['pincode'].ne('UNK')
            if valid_mask.any():
                df = df[valid_mask].copy()

        numeric_cols = [col for col in df.columns if col not in location_cols and pd.api.types.is_numeric_dtype(df[col])]
        
        if len(numeric_cols) == 0:
            raise ValueError("No numeric columns found for feature preparation")
        
        # Optimized: Group by location and date, aggregate numeric columns
        # Limit numeric columns for performance, but ALWAYS keep key columns used by multiple models.
        # This prevents accidentally dropping important fields (like age groups) due to column order.
        priority_cols = [
            'total_enrolments',
            'age_0_5', 'age_5_17', 'age_18_greater',
            'bio_age_5_17', 'bio_age_17_', 'demo_age_5_17', 'demo_age_17_'
        ]
        selected = [c for c in priority_cols if c in numeric_cols]
        for c in numeric_cols:
            if c not in selected:
                selected.append(c)
            if len(selected) >= 20:  # hard cap for speed
                break
        numeric_cols = selected
        agg_dict = {col: 'sum' for col in numeric_cols}
        df_agg = df.groupby(location_cols, as_index=False, sort=False).agg(agg_dict)
        
        # Add temporal features to aggregated data (more efficient)
        df_agg['year'] = df_agg['date'].dt.year
        df_agg['month'] = df_agg['date'].dt.month
        df_agg['day'] = df_agg['date'].dt.day
        df_agg['day_of_week'] = df_agg['date'].dt.dayofweek
        
        self.features_df = df_agg
        return df_agg
    
    def train_models(self, df: pd.DataFrame):
        """Train all ML models - optimized"""
        logger.info("Preparing features...")
        
        # Optimized: Sample if dataset is too large for training
        if len(df) > 500000:
            logger.info(f"Sampling {len(df)} rows to 500000 for faster training...")
            df = df.sample(n=500000, random_state=42)
        
        df_prepared = self.prepare_features(df)
        
        # Select feature columns (exclude location and date columns)
        feature_cols = [col for col in df_prepared.columns 
                       if col not in ['state', 'district', 'pincode', 'date']]
        
        X = df_prepared[feature_cols].fillna(0).values  # Convert to numpy array to avoid feature name warnings
        
        logger.info(f"Training with {len(feature_cols)} features on {len(X)} samples")
        
        # Scale features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # Train Inclusion Model (Isolation Forest) - optimized with fewer estimators for speed
        logger.info("Training inclusion model...")
        self.inclusion_model = IsolationForest(
            contamination=0.1,
            random_state=42,
            n_estimators=50,  # Reduced from 100 for faster training
            n_jobs=-1  # Use all CPU cores
        )
        self.inclusion_model.fit(X_scaled)
        
        # Train Mobility Model (DBSCAN) - optimized
        logger.info("Training mobility model...")
        self.mobility_model = DBSCAN(eps=0.5, min_samples=5, n_jobs=-1)
        self.mobility_model.fit(X_scaled)
        
        # Train Identity Stress Model (Isolation Forest) - optimized
        logger.info("Training identity stress model...")
        self.identity_stress_model = IsolationForest(
            contamination=0.15,
            random_state=42,
            n_estimators=50,  # Reduced from 100 for faster training
            n_jobs=-1  # Use all CPU cores
        )
        self.identity_stress_model.fit(X_scaled)
        
        # Train Temporal Anomaly Model - for detecting spikes/peaks in time series
        logger.info("Training temporal anomaly model...")
        self._train_temporal_anomaly_model(df_prepared)
        
        # Train Urban Growth Model - for detecting rapid population growth in locations
        logger.info("Training urban growth model...")
        self._train_urban_growth_model(df_prepared)
        
        # Train Population Shift Model - for detecting demographic shifts
        logger.info("Training population shift model...")
        self._train_population_shift_model(df_prepared)
        
        # Train Ghost Child Indicator Model - detect gap between births and 0-1 year enrollments
        logger.info("Training ghost child indicator model...")
        self._train_ghost_child_model(df_prepared)
        
        # Train System Integrity Shield Model - detect unusual repeating patterns
        logger.info("Training system integrity shield model...")
        self._train_integrity_shield_model(df_prepared)
        
        # Train Financial Inclusion Scout Model - detect active mobile update regions
        logger.info("Training financial inclusion scout model...")
        self._train_financial_inclusion_model(df_prepared)
        
        logger.info("All models trained successfully!")
    
    def detect_inclusion_patterns(self, df: pd.DataFrame) -> Dict:
        """Detect low inclusion patterns using Isolation Forest. Uses anomaly score:
        bottom 5% by score are low-inclusion areas (min 1 when data exists)."""
        if self.inclusion_model is None or self.scaler is None:
            return {
                "error": "Models not trained. Call train_models() first.",
                "total_locations": 0,
                "low_inclusion_locations": 0,
                "low_inclusion_percentage": 0.0,
                "top_low_inclusion": []
            }
        
        if df is None or len(df) == 0:
            return {
                "total_locations": 0,
                "low_inclusion_locations": 0,
                "low_inclusion_percentage": 0.0,
                "top_low_inclusion": [],
                "error": "No data provided"
            }

        try:
            df_prepared = self.prepare_features(df)
        except Exception as e:
            logger.error(f"Error preparing features in detect_inclusion_patterns: {str(e)}")
            return {
                "total_locations": 0,
                "low_inclusion_locations": 0,
                "low_inclusion_percentage": 0.0,
                "top_low_inclusion": [],
                "error": f"Feature preparation error: {str(e)}"
            }
        feature_cols = [col for col in df_prepared.columns
                       if col not in ['state', 'district', 'pincode', 'date']]
        if not feature_cols:
            return {
                "total_locations": len(df_prepared),
                "low_inclusion_locations": 0,
                "low_inclusion_percentage": 0.0,
                "top_low_inclusion": []
            }

        try:
            X = df_prepared[feature_cols].fillna(0).values  # Convert to numpy array
            X_scaled = self.scaler.transform(X)
            scores = self.inclusion_model.score_samples(X_scaled)  # lower = more anomalous
        except Exception as e:
            logger.error(f"Error in model prediction in detect_inclusion_patterns: {str(e)}")
            return {
                "total_locations": len(df_prepared),
                "low_inclusion_locations": 0,
                "low_inclusion_percentage": 0.0,
                "top_low_inclusion": [],
                "error": f"Model prediction error: {str(e)}"
            }

        n = len(scores)
        k = max(1, min(n, int(round(n * 0.05)))) if n >= 1 else 0  # bottom 5%, at least 1
        if k > 0:
            idx = np.argsort(scores)[:k]
            low_inclusion = df_prepared.iloc[idx].copy()
            low_inclusion['inclusion_score'] = scores[idx]
        else:
            low_inclusion = pd.DataFrame()

        cols = ['state', 'district', 'pincode', 'date', 'inclusion_score']
        if len(low_inclusion) > 0:
            out = low_inclusion[cols].copy()
            out['state'] = out['state'].astype(str)
            out['district'] = out['district'].astype(str)
            out['pincode'] = out['pincode'].astype(str)
            out['date'] = pd.to_datetime(out['date']).dt.strftime('%Y-%m-%d')
            out['inclusion_score'] = out['inclusion_score'].astype(float)
            top = out.to_dict('records')
        else:
            top = []
        total = int(len(df_prepared))
        low_n = int(len(low_inclusion))
        pct = float((low_n / total * 100) if total > 0 else 0.0)

        return {
            "total_locations": total,
            "low_inclusion_locations": low_n,
            "low_inclusion_percentage": round(pct, 2),
            "top_low_inclusion": top
        }
    
    def detect_mobility_patterns(self, df: pd.DataFrame) -> Dict:
        """Detect mobility patterns - optimized to always show significant results.
        Identifies locations with noise in DBSCAN or high rate of change."""
        if self.mobility_model is None or self.scaler is None:
            return {
                "error": "Models not trained. Call train_models() first.",
                "total_locations": 0,
                "high_mobility_locations": 0,
                "top_mobility_patterns": []
            }
        
        try:
            df_prepared = self.prepare_features(df)
        except Exception as e:
            logger.error(f"Error preparing features in detect_mobility_patterns: {str(e)}")
            return {
                "error": f"Feature preparation error: {str(e)}",
                "total_locations": 0,
                "high_mobility_locations": 0,
                "top_mobility_patterns": []
            }
        
        if df_prepared.empty:
            return {
                "total_locations": 0,
                "high_mobility_locations": 0,
                "top_mobility_patterns": []
            }

        feature_cols = [col for col in df_prepared.columns 
                       if col not in ['state', 'district', 'pincode', 'date']]
        
        if not feature_cols:
            return {
                "total_locations": len(df_prepared),
                "high_mobility_locations": 0,
                "top_mobility_patterns": []
            }
        
        try:
            X = df_prepared[feature_cols].fillna(0).values
            X_scaled = self.scaler.transform(X)
            
            # Use DBSCAN to find noise/outliers within this subset
            clusters = self.mobility_model.fit_predict(X_scaled)
            
            # Also calculate a "mobility score" based on feature magnitude (more activity = more mobility)
            # We take the mean of scaled features as a proxy for activity level
            mobility_scores = np.mean(X_scaled, axis=1)
        except Exception as e:
            logger.error(f"Error in mobility analysis: {str(e)}")
            return {"error": str(e), "total_locations": len(df_prepared), "top_mobility_patterns": []}
        
        df_prepared['cluster'] = clusters
        df_prepared['mobility_score'] = mobility_scores
        
        # High mobility: noise points from DBSCAN OR top 10% by mobility score
        # Noise points are -1 in DBSCAN
        noise_points = df_prepared[clusters == -1].copy()
        
        # Ensure we always show at least some results (top 5% by score if no noise)
        n_outliers = max(1, int(len(df_prepared) * 0.05))
        top_by_score = df_prepared.nlargest(n_outliers, 'mobility_score').copy()
        
        # Combine and deduplicate
        high_mobility = pd.concat([noise_points, top_by_score]).drop_duplicates(subset=['state', 'district', 'pincode', 'date'])
        
        cols = ['state', 'district', 'pincode', 'date']
        if not high_mobility.empty:
            out = high_mobility.head(20)[cols].copy()
            out['state'] = out['state'].astype(str)
            out['district'] = out['district'].astype(str)
            out['pincode'] = out['pincode'].astype(str)
            out['date'] = pd.to_datetime(out['date']).dt.strftime('%Y-%m-%d')
            top = out.to_dict('records')
        else:
            top = []
        
        return {
            "total_locations": int(len(df_prepared)),
            "high_mobility_locations": int(len(high_mobility)),
            "top_mobility_patterns": top
        }
    
    def detect_identity_stress(self, df: pd.DataFrame) -> Dict:
        """Detect identity stress patterns - optimized to identify top 5% most anomalous areas."""
        if self.identity_stress_model is None or self.scaler is None:
            return {
                "error": "Models not trained. Call train_models() first.",
                "total_locations": 0,
                "high_stress_locations": 0,
                "high_stress_percentage": 0.0,
                "top_stress_locations": []
            }
        
        try:
            df_prepared = self.prepare_features(df)
        except Exception as e:
            logger.error(f"Error preparing features in detect_identity_stress: {str(e)}")
            return {
                "error": f"Feature preparation error: {str(e)}",
                "total_locations": 0,
                "high_stress_locations": 0,
                "high_stress_percentage": 0.0,
                "top_stress_locations": []
            }
        
        if df_prepared.empty:
            return {
                "total_locations": 0,
                "high_stress_locations": 0,
                "high_stress_percentage": 0.0,
                "top_stress_locations": []
            }

        feature_cols = [col for col in df_prepared.columns 
                       if col not in ['state', 'district', 'pincode', 'date']]
        
        if not feature_cols:
            return {
                "total_locations": len(df_prepared),
                "high_stress_locations": 0,
                "high_stress_percentage": 0.0,
                "top_stress_locations": []
            }
        
        try:
            X = df_prepared[feature_cols].fillna(0).values
            X_scaled = self.scaler.transform(X)
            
            # Predict scores (lower = more stressed/anomalous)
            scores = self.identity_stress_model.score_samples(X_scaled)
            
            # Identify top 5% most stressed
            n = len(scores)
            k = max(1, int(round(n * 0.05)))
            idx = np.argsort(scores)[:k]
            
            high_stress = df_prepared.iloc[idx].copy()
            high_stress['stress_score'] = scores[idx]
        except Exception as e:
            logger.error(f"Error in identity stress analysis: {str(e)}")
            return {"error": str(e), "total_locations": len(df_prepared), "top_stress_locations": []}
        
        cols = ['state', 'district', 'pincode', 'date', 'stress_score']
        if not high_stress.empty:
            out = high_stress.head(20)[cols].copy()
            out['state'] = out['state'].astype(str)
            out['district'] = out['district'].astype(str)
            out['pincode'] = out['pincode'].astype(str)
            out['date'] = pd.to_datetime(out['date']).dt.strftime('%Y-%m-%d')
            out['stress_score'] = out['stress_score'].astype(float)
            top = out.to_dict('records')
        else:
            top = []
        
        total = int(len(df_prepared))
        high_n = int(len(high_stress))
        
        return {
            "total_locations": total,
            "high_stress_locations": high_n,
            "high_stress_percentage": float((high_n / total * 100) if total > 0 else 0),
            "top_stress_locations": top
        }
    
    def _train_temporal_anomaly_model(self, df_prepared: pd.DataFrame):
        """Train temporal anomaly model on time series patterns - optimized with validation"""
        try:
            if df_prepared is None or len(df_prepared) == 0:
                logger.warning("No data for temporal anomaly model training")
                return
            # Prepare temporal features: rolling statistics, z-scores, rate of change
            temporal_features = []
            
            # Group by location to analyze time series
            for location_key, location_data in df_prepared.groupby(['state', 'district', 'pincode'], sort=False):
                location_data = location_data.sort_values('date')
                if len(location_data) < 3:  # Need at least 3 points for temporal analysis
                    continue
                
                # Get numeric columns (excluding location/date)
                numeric_cols = [col for col in location_data.columns 
                              if col not in ['state', 'district', 'pincode', 'date'] 
                              and pd.api.types.is_numeric_dtype(location_data[col])]
                
                for col in numeric_cols:
                    values = location_data[col].values
                    if len(values) < 3:
                        continue
                    
                    # Calculate temporal features
                    for i in range(1, len(values)):
                        prev_val = values[i-1] if i > 0 else values[0]
                        curr_val = values[i]
                        
                        # Rate of change
                        if prev_val != 0:
                            rate_change = (curr_val - prev_val) / prev_val
                        else:
                            rate_change = 999.0 if curr_val > 0 else 0.0
                        
                        # Rolling mean (using previous 3 values)
                        window = min(3, i)
                        rolling_mean = np.mean(values[max(0, i-window):i]) if i > 0 else curr_val
                        
                        # Z-score relative to rolling window
                        if window > 1:
                            rolling_std = np.std(values[max(0, i-window):i])
                            if rolling_std > 0:
                                z_score = (curr_val - rolling_mean) / rolling_std
                            else:
                                z_score = 0.0
                        else:
                            z_score = 0.0
                        
                        # Absolute change
                        abs_change = abs(curr_val - prev_val)
                        
                        # Relative position in series
                        position = i / len(values) if len(values) > 0 else 0.0
                        
                        temporal_features.append({
                            'rate_change': rate_change,
                            'z_score': z_score,
                            'abs_change': abs_change,
                            'rolling_mean': rolling_mean,
                            'position': position,
                            'value': curr_val
                        })
            
            if len(temporal_features) == 0:
                logger.warning("No temporal features generated for training")
                return
            
            # Convert to DataFrame
            temp_df = pd.DataFrame(temporal_features)
            
            # Select features for training - convert to numpy array to avoid feature name warnings
            feature_cols = ['rate_change', 'z_score', 'abs_change', 'rolling_mean', 'position']
            X = temp_df[feature_cols].fillna(0).values  # Convert to numpy array
            
            # Scale features
            self.temporal_scaler = StandardScaler()
            X_scaled = self.temporal_scaler.fit_transform(X)
            
            # Train Isolation Forest for temporal anomalies with validation
            if len(X_scaled) < 10:
                logger.warning(f"Insufficient data for temporal anomaly model ({len(X_scaled)} samples)")
                return
            
            self.temporal_anomaly_model = IsolationForest(
                contamination=min(0.1, max(0.05, 10.0 / len(X_scaled))),  # Adaptive contamination
                random_state=42,
                n_estimators=50,
                n_jobs=-1,
                max_samples=min(256, len(X_scaled))  # Limit samples for efficiency
            )
            self.temporal_anomaly_model.fit(X_scaled)
            logger.info(f"Temporal anomaly model trained on {len(X)} temporal features with {len(X_scaled)} samples")
        except Exception as e:
            logger.error(f"Error training temporal anomaly model: {str(e)}")
            self.temporal_anomaly_model = None
            self.temporal_scaler = None
    
    def detect_temporal_anomalies(self, df: pd.DataFrame) -> Dict:
        """Detect temporal anomalies (sudden spikes, drops, unusual patterns) in time series data"""
        if self.temporal_anomaly_model is None or self.temporal_scaler is None:
            return {
                "error": "Temporal anomaly model not trained",
                "total_time_points": 0,
                "anomaly_count": 0,
                "anomaly_percentage": 0.0,
                "anomalies": []
            }
        
        if df is None or len(df) == 0:
            return {
                "error": "No data provided",
                "total_time_points": 0,
                "anomaly_count": 0,
                "anomaly_percentage": 0.0,
                "anomalies": []
            }
        
        try:
            df_prepared = self.prepare_features(df)
        except Exception as e:
            logger.error(f"Error preparing features for temporal anomalies: {str(e)}")
            return {
                "error": f"Feature preparation error: {str(e)}",
                "total_time_points": 0,
                "anomaly_count": 0,
                "anomaly_percentage": 0.0,
                "anomalies": []
            }
        
        anomalies = []
        total_points = 0
        
        # Get numeric columns
        numeric_cols = [col for col in df_prepared.columns 
                       if col not in ['state', 'district', 'pincode', 'date'] 
                       and pd.api.types.is_numeric_dtype(df_prepared[col])]
        
        if not numeric_cols:
            return {
                "error": "No numeric columns found for temporal analysis",
                "total_time_points": 0,
                "anomaly_count": 0,
                "anomaly_percentage": 0.0,
                "anomalies": []
            }
        
        # Analyze each location's time series
        for location_key, location_data in df_prepared.groupby(['state', 'district', 'pincode'], sort=False):
            location_data = location_data.sort_values('date')
            if len(location_data) < 3:
                continue
            
            for col in numeric_cols:
                values = location_data[col].values
                dates = location_data['date'].values
                
                if len(values) < 3:
                    continue
                
                # Calculate temporal features for each point
                temporal_features = []
                for i in range(1, len(values)):
                    total_points += 1
                    prev_val = values[i-1]
                    curr_val = values[i]
                    
                    # Calculate features
                    if prev_val != 0:
                        rate_change = (curr_val - prev_val) / prev_val
                    else:
                        rate_change = 999.0 if curr_val > 0 else 0.0
                    
                    window = min(3, i)
                    rolling_mean = np.mean(values[max(0, i-window):i]) if i > 0 else curr_val
                    if window > 1:
                        rolling_std = np.std(values[max(0, i-window):i])
                        z_score = (curr_val - rolling_mean) / rolling_std if rolling_std > 0 else 0.0
                    else:
                        z_score = 0.0
                    
                    abs_change = abs(curr_val - prev_val)
                    position = i / len(values) if len(values) > 0 else 0.0
                    
                    feature_vector = np.array([[rate_change, z_score, abs_change, rolling_mean, position]])
                    
                    # Scale and predict
                    try:
                        feature_scaled = self.temporal_scaler.transform(feature_vector)
                        prediction = self.temporal_anomaly_model.predict(feature_scaled)[0]
                        score = self.temporal_anomaly_model.score_samples(feature_scaled)[0]
                        
                        # -1 indicates anomaly
                        if prediction == -1:
                            # Determine severity based on z-score and rate change
                            if abs(z_score) > 3.0 or abs(rate_change) > 2.0:
                                severity = 'high'
                            elif abs(z_score) > 2.0 or abs(rate_change) > 1.0:
                                severity = 'medium'
                            else:
                                severity = 'low'
                            
                            anomaly_type = 'spike' if rate_change > 0.5 else ('drop' if rate_change < -0.5 else 'unusual_pattern')
                            
                            anomalies.append({
                                'state': str(location_key[0]),
                                'district': str(location_key[1]),
                                'pincode': str(location_key[2]),
                                'date': pd.to_datetime(dates[i]).strftime('%Y-%m-%d'),
                                'metric': str(col),
                                'value': float(curr_val),
                                'previous_value': float(prev_val),
                                'rate_change': float(rate_change),
                                'z_score': float(z_score),
                                'anomaly_type': anomaly_type,
                                'severity': severity,
                                'anomaly_score': float(score)
                            })
                    except Exception as e:
                        logger.warning(f"Error predicting temporal anomaly: {str(e)}")
                        continue
        
        # Sort by severity and score
        severity_order = {'high': 3, 'medium': 2, 'low': 1}
        anomalies.sort(key=lambda x: (severity_order.get(x['severity'], 0), x['anomaly_score']), reverse=True)
        
        return {
            "total_time_points": total_points,
            "anomaly_count": len(anomalies),
            "anomaly_percentage": (len(anomalies) / total_points * 100) if total_points > 0 else 0.0,
            "anomalies": anomalies[:50]  # Top 50 anomalies
        }
    
    def _train_urban_growth_model(self, df_prepared: pd.DataFrame):
        """Train urban growth model to detect rapid population increases in locations - optimized with validation"""
        try:
            if df_prepared is None or len(df_prepared) == 0:
                logger.warning("No data for urban growth model training")
                return
            # Calculate growth features: total enrollments by location over time
            growth_features = []
            
            # Group by location (state, district) to analyze growth patterns
            for location_key, location_data in df_prepared.groupby(['state', 'district'], sort=False):
                location_data = location_data.sort_values('date')
                if len(location_data) < 3:
                    continue
                
                # Calculate total enrollment/population (sum of age groups or total_enrolments)
                total_cols = ['age_0_5', 'age_5_17', 'age_18_greater']
                if all(col in location_data.columns for col in total_cols):
                    totals = location_data[total_cols].sum(axis=1).values
                elif 'total_enrolments' in location_data.columns:
                    totals = location_data['total_enrolments'].values
                else:
                    continue
                
                if len(totals) < 3:
                    continue
                
                # Calculate growth metrics
                for i in range(1, len(totals)):
                    prev_total = totals[i-1] if i > 0 else totals[0]
                    curr_total = totals[i]
                    
                    if prev_total <= 0:
                        continue
                    
                    # Growth rate
                    growth_rate = (curr_total - prev_total) / prev_total
                    
                    # Rolling average growth
                    window = min(3, i)
                    rolling_avg = np.mean(totals[max(0, i-window):i]) if i > 0 else curr_total
                    
                    # Growth momentum (acceleration)
                    if i > 1:
                        prev_growth = (totals[i-1] - totals[i-2]) / totals[i-2] if totals[i-2] > 0 else 0
                        momentum = growth_rate - prev_growth
                    else:
                        momentum = 0.0
                    
                    # Time since baseline (to detect sustained growth)
                    time_position = i / len(totals) if len(totals) > 0 else 0.0
                    
                    growth_features.append({
                        'growth_rate': growth_rate,
                        'momentum': momentum,
                        'rolling_avg': rolling_avg,
                        'current_total': curr_total,
                        'position': time_position
                    })
            
            if len(growth_features) == 0:
                logger.warning("No urban growth features generated for training")
                return
            
            # Convert to DataFrame and train
            growth_df = pd.DataFrame(growth_features)
            feature_cols = ['growth_rate', 'momentum', 'rolling_avg', 'position']
            X = growth_df[feature_cols].fillna(0).values
            
            if len(X) == 0:
                logger.warning("No urban growth features after processing")
                return
            
            # Train Isolation Forest for urban growth signals with validation
            if len(X) < 10:
                logger.warning(f"Insufficient data for urban growth model ({len(X)} samples)")
                return
            
            self.urban_growth_model = IsolationForest(
                contamination=min(0.1, max(0.05, 10.0 / len(X))),
                random_state=42,
                n_estimators=50,
                n_jobs=-1,
                max_samples=min(256, len(X))
            )
            self.urban_growth_model.fit(X)
            logger.info(f"Urban growth model trained on {len(X)} features")
        except Exception as e:
            logger.error(f"Error training urban growth model: {str(e)}")
            self.urban_growth_model = None
    
    def _train_population_shift_model(self, df_prepared: pd.DataFrame):
        """Train population shift model to detect demographic changes - optimized with validation"""
        try:
            if df_prepared is None or len(df_prepared) == 0:
                logger.warning("No data for population shift model training")
                return
            shift_features = []
            
            # Group by location to analyze demographic shifts
            for location_key, location_data in df_prepared.groupby(['state', 'district'], sort=False):
                location_data = location_data.sort_values('date')
                if len(location_data) < 3:
                    continue
                
                age_cols = ['age_0_5', 'age_5_17', 'age_18_greater']
                if not all(col in location_data.columns for col in age_cols):
                    continue
                
                # Calculate age group proportions over time - fix division by zero
                age_data = location_data[age_cols].values
                totals = age_data.sum(axis=1)
                # Avoid division by zero: use np.where to handle zero totals
                proportions = np.where(
                    totals[:, np.newaxis] > 0,
                    age_data / totals[:, np.newaxis],
                    0.0
                )
                
                for i in range(1, len(proportions)):
                    prev_props = proportions[i-1]
                    curr_props = proportions[i]
                    
                    # Change in age group proportions
                    prop_changes = curr_props - prev_props
                    
                    # Dominant group change
                    prev_dominant = np.argmax(prev_props)
                    curr_dominant = np.argmax(curr_props)
                    dominant_change = 1.0 if prev_dominant != curr_dominant else 0.0
                    
                    # Age distribution entropy change (diversity shift)
                    prev_entropy = -np.sum(prev_props * np.log(prev_props + 1e-10))
                    curr_entropy = -np.sum(curr_props * np.log(curr_props + 1e-10))
                    entropy_change = curr_entropy - prev_entropy
                    
                    # Maximum proportion change
                    max_prop_change = np.max(np.abs(prop_changes))
                    
                    shift_features.append({
                        'max_prop_change': max_prop_change,
                        'dominant_change': dominant_change,
                        'entropy_change': entropy_change,
                        'age_0_5_change': prop_changes[0],
                        'age_5_17_change': prop_changes[1],
                        'age_18_change': prop_changes[2]
                    })
            
            if len(shift_features) == 0:
                logger.warning("No population shift features generated for training")
                return
            
            # Convert to DataFrame and train
            shift_df = pd.DataFrame(shift_features)
            feature_cols = ['max_prop_change', 'dominant_change', 'entropy_change', 
                          'age_0_5_change', 'age_5_17_change', 'age_18_change']
            X = shift_df[feature_cols].fillna(0).values
            
            if len(X) == 0:
                logger.warning("No population shift features after processing")
                return
            
            # Train Isolation Forest for population shifts with validation
            if len(X) < 10:
                logger.warning(f"Insufficient data for population shift model ({len(X)} samples)")
                return
            
            self.population_shift_model = IsolationForest(
                contamination=min(0.1, max(0.05, 10.0 / len(X))),
                random_state=42,
                n_estimators=50,
                n_jobs=-1,
                max_samples=min(256, len(X))
            )
            self.population_shift_model.fit(X)
            logger.info(f"Population shift model trained on {len(X)} features")
        except Exception as e:
            logger.error(f"Error training population shift model: {str(e)}")
            self.population_shift_model = None
    
    def detect_urban_growth(self, df: pd.DataFrame) -> Dict:
        """Detect urban growth signals - rapid population increases in locations"""
        if self.urban_growth_model is None:
            return {
                "error": "Urban growth model not trained",
                "total_locations": 0,
                "growth_signals": 0,
                "growth_percentage": 0.0,
                "signals": []
            }
        
        if df is None or len(df) == 0:
            return {
                "error": "No data provided",
                "total_locations": 0,
                "growth_signals": 0,
                "growth_percentage": 0.0,
                "signals": []
            }
        
        try:
            df_prepared = self.prepare_features(df)
        except Exception as e:
            logger.error(f"Error preparing features for urban growth: {str(e)}")
            return {
                "error": f"Feature preparation error: {str(e)}",
                "total_locations": 0,
                "growth_signals": 0,
                "growth_percentage": 0.0,
                "signals": []
            }
        
        signals = []
        total_locations = 0
        max_locations = 200  # Reduced to prevent timeout
        max_signals = 50  # Reduced results
        
        # Analyze each location's growth pattern
        for location_key, location_data in df_prepared.groupby(['state', 'district', 'pincode'], sort=False):
            if total_locations >= max_locations or len(signals) >= max_signals:
                break
            location_data = location_data.sort_values('date')
            if len(location_data) < 3:
                continue
            
            total_locations += 1
            
            # Calculate totals
            total_cols = ['age_0_5', 'age_5_17', 'age_18_greater']
            if all(col in location_data.columns for col in total_cols):
                totals = location_data[total_cols].sum(axis=1).values
            elif 'total_enrolments' in location_data.columns:
                totals = location_data['total_enrolments'].values
            else:
                continue
            
            dates = location_data['date'].values
            
            # Limit iterations to prevent timeout
            max_iter = min(20, len(totals) - 1)
            for i in range(1, max_iter + 1):
                prev_total = totals[i-1]
                curr_total = totals[i]
                
                if prev_total <= 0:
                    continue
                
                growth_rate = (curr_total - prev_total) / prev_total
                
                window = min(3, i)
                rolling_avg = np.mean(totals[max(0, i-window):i]) if i > 0 else curr_total
                
                if i > 1:
                    prev_growth = (totals[i-1] - totals[i-2]) / totals[i-2] if totals[i-2] > 0 else 0
                    momentum = growth_rate - prev_growth
                else:
                    momentum = 0.0
                
                time_position = i / len(totals) if len(totals) > 0 else 0.0
                
                feature_vector = np.array([[growth_rate, momentum, rolling_avg, time_position]])
                
                prediction = self.urban_growth_model.predict(feature_vector)[0]
                score = self.urban_growth_model.score_samples(feature_vector)[0]
                
                if prediction == -1 and len(signals) < max_signals:  # Growth signal detected
                    severity = 'high' if growth_rate > 0.5 else ('medium' if growth_rate > 0.3 else 'low')
                    
                    date_str = pd.to_datetime(dates[i]).strftime('%Y-%m-%d') if hasattr(dates[i], 'strftime') else str(dates[i])
                    
                    signals.append({
                        'state': str(location_key[0]),
                        'district': str(location_key[1]),
                        'pincode': str(location_key[2]),
                        'date': date_str,
                        'population': float(curr_total),
                        'previous_population': float(prev_total),
                        'growth_rate': float(growth_rate * 100),  # Percentage
                        'momentum': float(momentum * 100),
                        'severity': severity,
                        'signal_strength': float(score)
                    })
        
        signals.sort(key=lambda x: (x['growth_rate'], x['signal_strength']), reverse=True)
        
        return {
            "total_locations": int(total_locations),
            "growth_signals": int(len(signals)),
            "growth_percentage": float((len(signals) / total_locations * 100) if total_locations > 0 else 0.0),
            "signals": signals[:50]  # Top 50 signals
        }
    
    def detect_population_shift(self, df: pd.DataFrame) -> Dict:
        """Detect population shift trends - demographic changes over time"""
        if self.population_shift_model is None:
            return {
                "error": "Population shift model not trained",
                "total_locations": 0,
                "shift_signals": 0,
                "shift_percentage": 0.0,
                "trends": []
            }
        
        if df is None or len(df) == 0:
            return {
                "error": "No data provided",
                "total_locations": 0,
                "shift_signals": 0,
                "shift_percentage": 0.0,
                "trends": []
            }
        
        try:
            df_prepared = self.prepare_features(df)
        except Exception as e:
            logger.error(f"Error preparing features for population shift: {str(e)}")
            return {
                "error": f"Feature preparation error: {str(e)}",
                "total_locations": 0,
                "shift_signals": 0,
                "shift_percentage": 0.0,
                "trends": []
            }
        
        trends = []
        total_locations = 0
        max_locations = 200  # Reduced to prevent timeout
        max_trends = 50  # Reduced results
        
        age_cols = ['age_0_5', 'age_5_17', 'age_18_greater']
        
        for location_key, location_data in df_prepared.groupby(['state', 'district', 'pincode'], sort=False):
            if total_locations >= max_locations or len(trends) >= max_trends:
                break
            location_data = location_data.sort_values('date')
            if len(location_data) < 3:
                continue
            
            if not all(col in location_data.columns for col in age_cols):
                continue
            
            total_locations += 1
            
            age_data = location_data[age_cols].values
            totals = age_data.sum(axis=1)
            # Avoid division by zero: use np.where to handle zero totals
            proportions = np.where(
                totals[:, np.newaxis] > 0,
                age_data / totals[:, np.newaxis],
                0.0
            )
            dates = location_data['date'].values
            
            # Limit iterations to prevent timeout
            max_iter = min(20, len(proportions) - 1)
            for i in range(1, max_iter + 1):
                prev_props = proportions[i-1]
                curr_props = proportions[i]
                
                prop_changes = curr_props - prev_props
                prev_dominant = np.argmax(prev_props)
                curr_dominant = np.argmax(curr_props)
                dominant_change = 1.0 if prev_dominant != curr_dominant else 0.0
                
                prev_entropy = -np.sum(prev_props * np.log(prev_props + 1e-10))
                curr_entropy = -np.sum(curr_props * np.log(curr_props + 1e-10))
                entropy_change = curr_entropy - prev_entropy
                
                max_prop_change = np.max(np.abs(prop_changes))
                
                feature_vector = np.array([[max_prop_change, dominant_change, entropy_change,
                                          prop_changes[0], prop_changes[1], prop_changes[2]]])
                
                prediction = self.population_shift_model.predict(feature_vector)[0]
                score = self.population_shift_model.score_samples(feature_vector)[0]
                
                if prediction == -1 and len(trends) < max_trends:  # Shift signal detected
                    severity = 'high' if max_prop_change > 0.2 or dominant_change > 0 else ('medium' if max_prop_change > 0.1 else 'low')
                    
                    date_str = pd.to_datetime(dates[i]).strftime('%Y-%m-%d') if hasattr(dates[i], 'strftime') else str(dates[i])
                    
                    trends.append({
                        'state': str(location_key[0]),
                        'district': str(location_key[1]),
                        'pincode': str(location_key[2]),
                        'date': date_str,
                        'age_0_5_proportion': float(curr_props[0] * 100),
                        'age_5_17_proportion': float(curr_props[1] * 100),
                        'age_18_proportion': float(curr_props[2] * 100),
                        'max_proportion_change': float(max_prop_change * 100),
                        'dominant_group_changed': bool(dominant_change > 0),
                        'entropy_change': float(entropy_change),
                        'severity': severity,
                        'shift_strength': float(score)
                    })
        
        trends.sort(key=lambda x: (x['max_proportion_change'], x['shift_strength']), reverse=True)
        
        return {
            "total_locations": int(total_locations),
            "shift_signals": int(len(trends)),
            "shift_percentage": float((len(trends) / total_locations * 100) if total_locations > 0 else 0.0),
            "trends": trends[:50]  # Top 50 trends
        }
    
    def _train_ghost_child_model(self, df_prepared: pd.DataFrame):
        """Train Ghost Child Indicator model - detects gap between births and 0-1 year enrollments - optimized with validation"""
        try:
            if df_prepared is None or len(df_prepared) == 0:
                logger.warning("No data for ghost child model training")
                return
            ghost_features = []
            
            # Group by location to analyze enrollment patterns for 0-1 year olds
            for location_key, location_data in df_prepared.groupby(['state', 'district'], sort=False):
                location_data = location_data.sort_values('date')
                if len(location_data) < 2:
                    continue
                
                # Check for age_0_5 column (0-5 years includes 0-1)
                if 'age_0_5' not in location_data.columns:
                    continue
                
                age_0_5_values = location_data['age_0_5'].values
                dates = location_data['date'].values
                
                # Calculate enrollment rate and patterns with temporal day-of-year features
                for i in range(1, len(age_0_5_values)):
                    prev_enrollment = age_0_5_values[i-1]
                    curr_enrollment = age_0_5_values[i]
                    curr_date = pd.to_datetime(dates[i])
                    
                    # Enrollment rate change
                    if prev_enrollment > 0:
                        enrollment_rate = (curr_enrollment - prev_enrollment) / prev_enrollment
                    else:
                        enrollment_rate = 999.0 if curr_enrollment > 0 else 0.0
                    
                    # Days between records (day-to-day gap)
                    days_diff = (curr_date - pd.to_datetime(dates[i-1])).days
                    
                    # Temporal features for year-over-year/day-of-year analysis
                    day_of_year = curr_date.dayofyear
                    is_weekend = 1.0 if curr_date.dayofweek >= 5 else 0.0
                    
                    # Expected enrollment based on trend
                    window = min(3, i)
                    if window > 0:
                        expected = np.mean(age_0_5_values[max(0, i-window):i]) if i > 0 else curr_enrollment
                        enrollment_gap = expected - curr_enrollment if expected > 0 else 0
                    else:
                        enrollment_gap = 0
                    
                    # Enrollment consistency
                    consistency = 1.0 if curr_enrollment > 0 else 0.0
                    
                    ghost_features.append({
                        'enrollment_rate': enrollment_rate,
                        'enrollment_gap': enrollment_gap,
                        'consistency': consistency,
                        'days_diff': float(days_diff),
                        'day_of_year': float(day_of_year),
                        'is_weekend': is_weekend,
                        'current_enrollment': float(curr_enrollment)
                    })
            
            if len(ghost_features) == 0:
                logger.warning("No ghost child features generated for training")
                return
            
            ghost_df = pd.DataFrame(ghost_features)
            feature_cols = ['enrollment_rate', 'enrollment_gap', 'consistency', 'days_diff', 'day_of_year', 'is_weekend']
            X = ghost_df[feature_cols].fillna(0).values
            
            if len(X) == 0:
                return
            
            # Train Isolation Forest for ghost child detection with validation
            if len(X) < 10:
                logger.warning(f"Insufficient data for ghost child model ({len(X)} samples)")
                return
            
            self.ghost_child_model = IsolationForest(
                contamination=min(0.1, max(0.05, 10.0 / len(X))),
                random_state=42,
                n_estimators=50,
                n_jobs=-1,
                max_samples=min(256, len(X))
            )
            self.ghost_child_model.fit(X)
            logger.info(f"Ghost child model trained on {len(X)} features")
        except Exception as e:
            logger.error(f"Error training ghost child model: {str(e)}")
            self.ghost_child_model = None
    
    def _train_integrity_shield_model(self, df_prepared: pd.DataFrame):
        """Train System Integrity Shield model - detects unusual repeating patterns - optimized with validation"""
        try:
            if df_prepared is None or len(df_prepared) == 0:
                logger.warning("No data for integrity shield model training")
                return
            integrity_features = []
            
            # Group by location to detect unusual update patterns
            for location_key, location_data in df_prepared.groupby(['state', 'district', 'pincode'], sort=False):
                location_data = location_data.sort_values('date')
                if len(location_data) < 3:
                    continue
                
                # Check for unusual patterns: same values repeated, frequent updates
                numeric_cols = [col for col in location_data.columns 
                               if col not in ['state', 'district', 'pincode', 'date'] 
                               and pd.api.types.is_numeric_dtype(location_data[col])]
                
                if len(numeric_cols) == 0:
                    continue
                
                for col in numeric_cols[:3]:  # Limit to first 3 columns for efficiency
                    values = location_data[col].values
                    
                    # Calculate repetition patterns
                    repetition_count = 0
                    update_frequency = 0
                    value_changes = 0
                    
                    for i in range(1, len(values)):
                        if abs(values[i] - values[i-1]) < 0.01:  # Same value
                            repetition_count += 1
                        else:
                            value_changes += 1
                    
                    # Frequency of updates (non-zero changes)
                    update_frequency = value_changes / len(values) if len(values) > 0 else 0
                    repetition_rate = repetition_count / len(values) if len(values) > 0 else 0
                    
                    # Variance (low variance might indicate stale data)
                    variance = np.var(values) if len(values) > 1 else 0
                    
                    # Unusual pattern score
                    pattern_score = repetition_rate * (1 - update_frequency)
                    
                    integrity_features.append({
                        'repetition_rate': repetition_rate,
                        'update_frequency': update_frequency,
                        'variance': variance,
                        'pattern_score': pattern_score,
                        'value_changes': value_changes
                    })
            
            if len(integrity_features) == 0:
                logger.warning("No integrity shield features generated for training")
                return
            
            integrity_df = pd.DataFrame(integrity_features)
            feature_cols = ['repetition_rate', 'update_frequency', 'variance', 'pattern_score']
            X = integrity_df[feature_cols].fillna(0).values
            
            if len(X) == 0:
                return
            
            # Train Isolation Forest for integrity anomalies with validation
            if len(X) < 10:
                logger.warning(f"Insufficient data for integrity shield model ({len(X)} samples)")
                return
            
            self.integrity_shield_model = IsolationForest(
                contamination=min(0.1, max(0.05, 10.0 / len(X))),
                random_state=42,
                n_estimators=50,
                n_jobs=-1,
                max_samples=min(256, len(X))
            )
            self.integrity_shield_model.fit(X)
            logger.info(f"Integrity shield model trained on {len(X)} features")
        except Exception as e:
            logger.error(f"Error training integrity shield model: {str(e)}")
            self.integrity_shield_model = None
    
    def _train_financial_inclusion_model(self, df_prepared: pd.DataFrame):
        """Train Financial Inclusion Scout model - detects regions with active mobile updates - optimized with validation"""
        try:
            if df_prepared is None or len(df_prepared) == 0:
                logger.warning("No data for financial inclusion model training")
                return
            inclusion_features = []
            
            # Group by location to analyze update activity
            for location_key, location_data in df_prepared.groupby(['state', 'district'], sort=False):
                location_data = location_data.sort_values('date')
                if len(location_data) < 2:
                    continue
                
                # Look for columns that might indicate mobile/contact updates
                # We'll use update frequency and data freshness as proxies
                numeric_cols = [col for col in location_data.columns 
                               if col not in ['state', 'district', 'pincode', 'date'] 
                               and pd.api.types.is_numeric_dtype(location_data[col])]
                
                if len(numeric_cols) == 0:
                    continue
                
                # Calculate update activity
                total_updates = 0
                recent_updates = 0
                update_rate = 0.0
                
                for col in numeric_cols[:5]:  # Check first 5 columns
                    values = location_data[col].values
                    for i in range(1, len(values)):
                        if abs(values[i] - values[i-1]) > 0.01:  # Value changed
                            total_updates += 1
                            # Check if recent (last 30% of data)
                            if i >= len(values) * 0.7:
                                recent_updates += 1
                
                if len(location_data) > 1:
                    update_rate = total_updates / (len(location_data) * len(numeric_cols[:5]))
                    recent_activity = recent_updates / total_updates if total_updates > 0 else 0
                else:
                    recent_activity = 0.0
                
                # Data freshness (how recent is the latest data)
                if len(location_data) > 0:
                    latest_date = pd.to_datetime(location_data['date'].iloc[-1])
                    freshness_days = (pd.Timestamp.now() - latest_date).days
                    freshness_score = 1.0 / (1.0 + freshness_days / 30.0)  # Decay over 30 days
                else:
                    freshness_score = 0.0
                
                inclusion_features.append({
                    'update_rate': update_rate,
                    'recent_activity': recent_activity,
                    'freshness_score': freshness_score,
                    'total_updates': total_updates
                })
            
            if len(inclusion_features) == 0:
                logger.warning("No financial inclusion features generated for training")
                return
            
            inclusion_df = pd.DataFrame(inclusion_features)
            feature_cols = ['update_rate', 'recent_activity', 'freshness_score']
            X = inclusion_df[feature_cols].fillna(0).values
            
            if len(X) == 0:
                return
            
            # Train Isolation Forest for high-activity regions with validation
            if len(X) < 10:
                logger.warning(f"Insufficient data for financial inclusion model ({len(X)} samples)")
                return
            
            self.financial_inclusion_model = IsolationForest(
                contamination=min(0.15, max(0.05, 10.0 / len(X))),
                random_state=42,
                n_estimators=50,
                n_jobs=-1,
                max_samples=min(256, len(X))
            )
            self.financial_inclusion_model.fit(X)
            logger.info(f"Financial inclusion model trained on {len(X)} features")
        except Exception as e:
            logger.error(f"Error training financial inclusion model: {str(e)}")
            self.financial_inclusion_model = None
    
    def detect_ghost_children(self, df: pd.DataFrame) -> Dict:
        """Detect Ghost Children - gap between expected births and 0-1 year enrollments"""
        if self.ghost_child_model is None:
            return {
                "error": "Ghost child model not trained",
                "total_locations": 0,
                "ghost_children_count": 0,
                "gap_percentage": 0.0,
                "indicators": []
            }
        
        if df is None or len(df) == 0:
            return {
                "error": "No data provided",
                "total_locations": 0,
                "ghost_children_count": 0,
                "gap_percentage": 0.0,
                "indicators": []
            }
        
        try:
            df_prepared = self.prepare_features(df)
        except Exception as e:
            logger.error(f"Error preparing features for ghost child detection: {str(e)}")
            return {
                "error": f"Feature preparation error: {str(e)}",
                "total_locations": 0,
                "ghost_children_count": 0,
                "gap_percentage": 0.0,
                "indicators": []
            }
        
        indicators = []
        total_locations = 0
        max_locations = 200  # Reduced to prevent timeout
        max_indicators = 50  # Reduced results
        
        if 'age_0_5' not in df_prepared.columns:
            return {
                "error": "Age 0-5 data not available",
                "total_locations": 0,
                "ghost_children_count": 0,
                "gap_percentage": 0.0,
                "indicators": []
            }
        
        for location_key, location_data in df_prepared.groupby(['state', 'district', 'pincode'], sort=False):
            if total_locations >= max_locations:
                break
            location_data = location_data.sort_values('date')
            if len(location_data) < 2:
                continue
            
            total_locations += 1
            age_0_5_values = location_data['age_0_5'].values
            dates = location_data['date'].values
            
            # Limit iterations to prevent timeout
            max_iter = min(20, len(age_0_5_values) - 1)
            for i in range(1, max_iter + 1):
                prev_enrollment = age_0_5_values[i-1]
                curr_enrollment = age_0_5_values[i]
                curr_date = pd.to_datetime(dates[i])
                
                if prev_enrollment > 0:
                    enrollment_rate = (curr_enrollment - prev_enrollment) / prev_enrollment
                else:
                    enrollment_rate = 999.0 if curr_enrollment > 0 else 0.0
                
                days_diff = (curr_date - pd.to_datetime(dates[i-1])).days
                day_of_year = curr_date.dayofyear
                is_weekend = 1.0 if curr_date.dayofweek >= 5 else 0.0
                
                window = min(3, i)
                expected = np.mean(age_0_5_values[max(0, i-window):i]) if i > 0 else curr_enrollment
                enrollment_gap = expected - curr_enrollment if expected > 0 else 0
                consistency = 1.0 if curr_enrollment > 0 else 0.0
                
                # Updated feature vector with temporal day-of-year features
                feature_vector = np.array([[enrollment_rate, enrollment_gap, consistency, float(days_diff), float(day_of_year), is_weekend]])
                prediction = self.ghost_child_model.predict(feature_vector)[0]
                score = self.ghost_child_model.score_samples(feature_vector)[0]
                
                if prediction == -1 and len(indicators) < max_indicators:  # Ghost child indicator detected
                    severity = 'high' if enrollment_gap > 50 or curr_enrollment == 0 else ('medium' if enrollment_gap > 20 else 'low')
                    
                    date_str = pd.to_datetime(dates[i]).strftime('%Y-%m-%d') if hasattr(dates[i], 'strftime') else str(dates[i])
                    
                    indicators.append({
                        'state': str(location_key[0]),
                        'district': str(location_key[1]),
                        'pincode': str(location_key[2]),
                        'date': date_str,
                        'expected_enrollment': float(expected),
                        'actual_enrollment': float(curr_enrollment),
                        'enrollment_gap': float(enrollment_gap),
                        'gap_percentage': float((enrollment_gap / expected * 100) if expected > 0 else 0),
                        'severity': severity,
                        'indicator_strength': float(score)
                    })
        
        indicators.sort(key=lambda x: (x['enrollment_gap'], x['indicator_strength']), reverse=True)
        
        return {
            "total_locations": int(total_locations),
            "ghost_children_count": int(len(indicators)),
            "gap_percentage": float((len(indicators) / total_locations * 100) if total_locations > 0 else 0.0),
            "indicators": indicators[:50]
        }
    
    def detect_integrity_anomalies(self, df: pd.DataFrame) -> Dict:
        """Detect System Integrity anomalies - unusual repeating patterns"""
        if self.integrity_shield_model is None:
            return {
                "error": "Integrity shield model not trained",
                "total_locations": 0,
                "anomalies_detected": 0,
                "anomaly_percentage": 0.0,
                "anomalies": []
            }
        
        if df is None or len(df) == 0:
            return {
                "error": "No data provided",
                "total_locations": 0,
                "anomalies_detected": 0,
                "anomaly_percentage": 0.0,
                "anomalies": []
            }
        
        try:
            df_prepared = self.prepare_features(df)
        except Exception as e:
            logger.error(f"Error preparing features for integrity detection: {str(e)}")
            return {
                "error": f"Feature preparation error: {str(e)}",
                "total_locations": 0,
                "anomalies_detected": 0,
                "anomaly_percentage": 0.0,
                "anomalies": []
            }
        
        anomalies = []
        total_locations = 0
        max_locations = 200  # Reduced to prevent timeout
        max_anomalies = 50  # Reduced results
        
        numeric_cols = [col for col in df_prepared.columns 
                       if col not in ['state', 'district', 'pincode', 'date'] 
                       and pd.api.types.is_numeric_dtype(df_prepared[col])]
        
        for location_key, location_data in df_prepared.groupby(['state', 'district', 'pincode'], sort=False):
            if total_locations >= max_locations or len(anomalies) >= max_anomalies:
                break
            location_data = location_data.sort_values('date')
            if len(location_data) < 3:
                continue
            
            total_locations += 1
            
            for col in numeric_cols[:3]:
                values = location_data[col].values
                dates = location_data['date'].values
                
                repetition_count = sum(1 for i in range(1, len(values)) if abs(values[i] - values[i-1]) < 0.01)
                value_changes = sum(1 for i in range(1, len(values)) if abs(values[i] - values[i-1]) >= 0.01)
                
                update_frequency = value_changes / len(values) if len(values) > 0 else 0
                repetition_rate = repetition_count / len(values) if len(values) > 0 else 0
                variance = np.var(values) if len(values) > 1 else 0
                pattern_score = repetition_rate * (1 - update_frequency)
                
                feature_vector = np.array([[repetition_rate, update_frequency, variance, pattern_score]])
                prediction = self.integrity_shield_model.predict(feature_vector)[0]
                score = self.integrity_shield_model.score_samples(feature_vector)[0]
                
                if prediction == -1 and len(anomalies) < max_anomalies:  # Unusual pattern detected
                    severity = 'high' if repetition_rate > 0.8 or pattern_score > 0.7 else ('medium' if repetition_rate > 0.5 else 'low')
                    
                    date_str = pd.to_datetime(dates[-1]).strftime('%Y-%m-%d') if hasattr(dates[-1], 'strftime') else str(dates[-1])
                    
                    anomalies.append({
                        'state': str(location_key[0]),
                        'district': str(location_key[1]),
                        'pincode': str(location_key[2]),
                        'date': date_str,
                        'metric': str(col),
                        'repetition_rate': float(repetition_rate * 100),
                        'update_frequency': float(update_frequency * 100),
                        'pattern_score': float(pattern_score),
                        'severity': severity,
                        'anomaly_strength': float(score)
                    })
        
        anomalies.sort(key=lambda x: (x['pattern_score'], x['anomaly_strength']), reverse=True)
        
        return {
            "total_locations": int(total_locations),
            "anomalies_detected": int(len(anomalies)),
            "anomaly_percentage": float((len(anomalies) / total_locations * 100) if total_locations > 0 else 0.0),
            "anomalies": anomalies[:50]
        }
    
    def detect_financial_inclusion_regions(self, df: pd.DataFrame) -> Dict:
        """Detect Financial Inclusion regions - optimized to always show top ready regions."""
        if self.financial_inclusion_model is None:
            return {
                "error": "Financial inclusion model not trained",
                "total_regions": 0,
                "ready_regions": 0,
                "readiness_percentage": 0.0,
                "regions": []
            }
        
        if df is None or len(df) == 0:
            return {
                "error": "No data provided",
                "total_regions": 0,
                "ready_regions": 0,
                "readiness_percentage": 0.0,
                "regions": []
            }
        
        try:
            df_prepared = self.prepare_features(df)
        except Exception as e:
            logger.error(f"Error preparing features for financial inclusion: {str(e)}")
            return {
                "error": f"Feature preparation error: {str(e)}",
                "total_regions": 0,
                "ready_regions": 0,
                "readiness_percentage": 0.0,
                "regions": []
            }
        
        if df_prepared.empty:
            return {
                "total_regions": 0,
                "ready_regions": 0,
                "readiness_percentage": 0.0,
                "regions": []
            }

        regions = []
        total_regions = 0
        max_regions = 200
        max_results = 50
        
        numeric_cols = [col for col in df_prepared.columns 
                       if col not in ['state', 'district', 'pincode', 'date'] 
                       and pd.api.types.is_numeric_dtype(df_prepared[col])]
        
        if not numeric_cols:
            return {
                "total_regions": 0,
                "ready_regions": 0,
                "readiness_percentage": 0.0,
                "regions": []
            }

        for (state, district, pincode), location_data in df_prepared.groupby(['state', 'district', 'pincode'], sort=False):
            if total_regions >= max_regions:
                break
            
            location_data = location_data.sort_values('date')
            total_regions += 1
            
            # Calculate metrics
            total_updates = 0
            recent_updates = 0
            for col in numeric_cols[:5]:
                values = location_data[col].values
                for i in range(1, len(values)):
                    if abs(values[i] - values[i-1]) > 0.01:
                        total_updates += 1
                        if i >= len(values) * 0.7:
                            recent_updates += 1
            
            update_rate = total_updates / (len(location_data) * len(numeric_cols[:5])) if len(location_data) > 0 else 0
            recent_activity = recent_updates / total_updates if total_updates > 0 else 0
            
            latest_date = pd.to_datetime(location_data['date'].iloc[-1])
            freshness_days = (pd.Timestamp.now() - latest_date).days
            freshness_score = 1.0 / (1.0 + freshness_days / 30.0)
            
            # Use model to get a score
            feature_vector = np.array([[update_rate, recent_activity, freshness_score]])
            score = float(self.financial_inclusion_model.score_samples(feature_vector)[0])
            
            # Determine readiness level based on a mix of score and raw metrics
            # We want to identify areas with HIGH update rates and RECENT activity
            if update_rate > 0.1 or freshness_score > 0.8:
                readiness = 'high' if update_rate > 0.25 and freshness_score > 0.85 else ('medium' if update_rate > 0.1 else 'low')
                
                regions.append({
                    'state': str(state),
                    'district': str(district),
                    'pincode': str(pincode),
                    'update_rate': float(update_rate * 100),
                    'recent_activity': float(recent_activity * 100),
                    'freshness_score': float(freshness_score * 100),
                    'readiness_level': readiness,
                    'readiness_score': float(score)
                })
        
        # Sort by update rate and score to show most "ready" first
        regions.sort(key=lambda x: (x['update_rate'], x['readiness_score']), reverse=True)
        
        return {
            "total_regions": int(total_regions),
            "ready_regions": int(len(regions)),
            "readiness_percentage": float((len(regions) / total_regions * 100) if total_regions > 0 else 0.0),
            "regions": regions[:max_results]
        }
    
    def detect_age_group_anomalies(self, df: Optional[pd.DataFrame] = None) -> Dict:
        """Detect anomalies where age groups are not updated (stale data for 2+ days), missing (zero values), sudden spikes (unexpected large increases), or unusual distributions (>95% in one group).
        
        Severity levels:
        - High: Missing data, stale >5 days, or sudden spikes (>300% increase)
        - Medium: Stale 2-5 days or moderate spikes (150-300% increase)
        - Low: Unusual distributions (>95% in one age group) or small spikes (100-150% increase)
        """
        if df is None:
            df = self.features_df
        
        if df is None or len(df) == 0:
            logger.warning("No data available for age group anomaly detection.")
            return {
                "error": "No data available",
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
        
        # Required columns for age group analysis
        age_group_cols = ['age_0_5', 'age_5_17', 'age_18_greater']
        required_cols = ['state', 'district', 'pincode', 'date'] + age_group_cols
        
        # Check if required columns exist
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            logger.error(f"Missing required columns for age group anomaly detection: {missing_cols}")
            return {
                "error": f"Missing required columns: {missing_cols}",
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
        
        # Optimized: Sort by location and date (only if needed)
        if not df.index.is_monotonic_increasing:
            df = df.sort_values(['state', 'district', 'pincode', 'date'])
        
        anomalies = []
        max_locations = 200  # Reduced to prevent timeout
        max_anomalies = 100  # Reduced results
        location_count = 0
        
        # Optimized: Group by location to analyze temporal patterns
        for location_key, location_data in df.groupby(['state', 'district', 'pincode'], sort=False):
            if location_count >= max_locations or len(anomalies) >= max_anomalies:
                break
            location_count += 1
            location_data = location_data.sort_values('date')
            
            if len(location_data) < 2:
                # Single data point - check if age groups are zero or missing
                row = location_data.iloc[0]
                age_sum = sum([row.get(col, 0) or 0 for col in age_group_cols])
                if age_sum == 0:
                    anomalies.append({
                        'state': str(location_key[0]),
                        'district': str(location_key[1]),
                        'pincode': str(location_key[2]),
                        'date': pd.to_datetime(row['date']).strftime('%Y-%m-%d') if hasattr(row['date'], 'strftime') else str(row['date']),
                        'anomaly_type': 'missing_age_data',
                        'age_0_5': float(row.get('age_0_5', 0) or 0),
                        'age_5_17': float(row.get('age_5_17', 0) or 0),
                        'age_18_greater': float(row.get('age_18_greater', 0) or 0),
                        'days_since_update': None,
                        'severity': 'high'
                    })
                continue
            
            # Check for locations where age groups haven't changed over time
            # Limit iterations to prevent timeout
            max_iterations = min(50, len(location_data) - 1)
            for i in range(1, max_iterations + 1):
                prev_row = location_data.iloc[i-1]
                curr_row = location_data.iloc[i]
                
                # Calculate age group values
                prev_ages = {
                    'age_0_5': float(prev_row.get('age_0_5', 0) or 0),
                    'age_5_17': float(prev_row.get('age_5_17', 0) or 0),
                    'age_18_greater': float(prev_row.get('age_18_greater', 0) or 0)
                }
                
                curr_ages = {
                    'age_0_5': float(curr_row.get('age_0_5', 0) or 0),
                    'age_5_17': float(curr_row.get('age_5_17', 0) or 0),
                    'age_18_greater': float(curr_row.get('age_18_greater', 0) or 0)
                }
                
                # Calculate days between records
                days_diff = (curr_row['date'] - prev_row['date']).days
                
                # Check if age groups are identical (not updated)
                ages_unchanged = all(
                    abs(prev_ages[col] - curr_ages[col]) < 0.01 
                    for col in age_group_cols
                )
                
                # Check if all age groups are zero
                all_zero = all(curr_ages[col] == 0 for col in age_group_cols)
                
                # Calculate total for current and previous
                prev_total = sum(prev_ages.values())
                curr_total = sum(curr_ages.values())
                
                # Check if age groups haven't changed for 2+ days (stale data)
                if ages_unchanged and days_diff >= 2:
                    # Determine severity based on days since update
                    if days_diff > 5:
                        severity = 'high'
                    elif days_diff >= 2:  # 2-5 days
                        severity = 'medium'
                    else:
                        severity = 'low'
                    
                    anomalies.append({
                        'state': str(location_key[0]),
                        'district': str(location_key[1]),
                        'pincode': str(location_key[2]),
                        'date': pd.to_datetime(curr_row['date']).strftime('%Y-%m-%d') if hasattr(curr_row['date'], 'strftime') else str(curr_row['date']),
                        'anomaly_type': 'stale_age_data',
                        'age_0_5': curr_ages['age_0_5'],
                        'age_5_17': curr_ages['age_5_17'],
                        'age_18_greater': curr_ages['age_18_greater'],
                        'days_since_update': int(days_diff),
                        'severity': severity
                    })
                elif all_zero:
                    # Missing data is always high severity
                    anomalies.append({
                        'state': str(location_key[0]),
                        'district': str(location_key[1]),
                        'pincode': str(location_key[2]),
                        'date': pd.to_datetime(curr_row['date']).strftime('%Y-%m-%d') if hasattr(curr_row['date'], 'strftime') else str(curr_row['date']),
                        'anomaly_type': 'missing_age_data',
                        'age_0_5': 0,
                        'age_5_17': 0,
                        'age_18_greater': 0,
                        'days_since_update': int(days_diff) if days_diff > 0 else None,
                        'severity': 'high'
                    })
                # Check for sudden spikes/drops using temporal model or rule-based detection
                elif not ages_unchanged and days_diff > 0:
                    # Calculate rate of change
                    if prev_total > 0:
                        rate_change = (curr_total - prev_total) / prev_total
                    elif curr_total > 0:
                        rate_change = 999.0  # Infinite increase
                    else:
                        rate_change = 0.0
                    
                    # Use temporal model if available for faster, more accurate detection
                    use_temporal_model = (self.temporal_anomaly_model is not None and 
                                        self.temporal_scaler is not None and 
                                        len(location_data) >= 3)
                    
                    is_anomaly = False
                    anomaly_type = 'sudden_spike'
                    severity = 'low'
                    
                    if use_temporal_model:
                        try:
                            # Calculate temporal features for this point
                            window = min(3, i)
                            prev_values = [sum([
                                float(location_data.iloc[max(0, i-j)].get('age_0_5', 0) or 0),
                                float(location_data.iloc[max(0, i-j)].get('age_5_17', 0) or 0),
                                float(location_data.iloc[max(0, i-j)].get('age_18_greater', 0) or 0)
                            ]) for j in range(1, window + 1) if i - j >= 0]
                            
                            if len(prev_values) > 0:
                                rolling_mean = np.mean(prev_values)
                                rolling_std = np.std(prev_values) if len(prev_values) > 1 else 1.0
                                z_score = (curr_total - rolling_mean) / rolling_std if rolling_std > 0 else 0.0
                                
                                feature_vector = np.array([[rate_change, z_score, abs(curr_total - prev_total), rolling_mean, i / len(location_data)]])
                                feature_scaled = self.temporal_scaler.transform(feature_vector)
                                prediction = self.temporal_anomaly_model.predict(feature_scaled)[0]
                                
                                if prediction == -1:  # Anomaly detected
                                    is_anomaly = True
                                    # Determine type and severity
                                    if rate_change < -0.5:
                                        anomaly_type = 'sudden_drop'
                                        severity = 'high' if abs(rate_change) > 0.75 else ('medium' if abs(rate_change) > 0.6 else 'low')
                                    elif rate_change > 1.0:
                                        anomaly_type = 'sudden_spike'
                                        severity = 'high' if rate_change > 3.0 or rate_change >= 999.0 else ('medium' if rate_change > 1.5 else 'low')
                                    else:
                                        anomaly_type = 'unusual_pattern'
                                        severity = 'high' if abs(z_score) > 3.0 else ('medium' if abs(z_score) > 2.0 else 'low')
                        except Exception as e:
                            logger.debug(f"Temporal model error, using rule-based: {str(e)}")
                            use_temporal_model = False
                    
                    # Fall back to rule-based detection if temporal model not available or failed
                    if not use_temporal_model:
                        if rate_change > 1.0 or (prev_total == 0 and curr_total > 100):
                            is_anomaly = True
                            anomaly_type = 'sudden_spike'
                            spike_ratio = rate_change if rate_change < 999.0 else 999.0
                            severity = 'high' if spike_ratio > 3.0 or spike_ratio >= 999.0 else ('medium' if spike_ratio > 1.5 else 'low')
                        elif rate_change < -0.5:  # Sudden drop (more than 50% decrease)
                            is_anomaly = True
                            anomaly_type = 'sudden_drop'
                            drop_ratio = abs(rate_change)
                            severity = 'high' if drop_ratio > 0.75 else ('medium' if drop_ratio > 0.6 else 'low')
                    
                    if is_anomaly:
                        # Convert date to string to avoid JSON serialization errors
                        date_str = pd.to_datetime(curr_row['date']).strftime('%Y-%m-%d') if hasattr(curr_row['date'], 'strftime') else str(curr_row['date'])
                        
                        anomaly_record = {
                            'state': str(location_key[0]),
                            'district': str(location_key[1]),
                            'pincode': str(location_key[2]),
                            'date': date_str,
                            'anomaly_type': anomaly_type,
                            'age_0_5': float(curr_ages['age_0_5']),
                            'age_5_17': float(curr_ages['age_5_17']),
                            'age_18_greater': float(curr_ages['age_18_greater']),
                            'previous_total': float(prev_total),
                            'current_total': float(curr_total),
                            'days_since_update': int(days_diff),
                            'severity': severity
                        }
                        
                        if anomaly_type == 'sudden_spike':
                            spike_ratio = rate_change if rate_change < 999.0 else 999.0
                            anomaly_record['spike_ratio'] = spike_ratio
                        elif anomaly_type == 'sudden_drop':
                            anomaly_record['drop_ratio'] = abs(rate_change)
                        
                        anomalies.append(anomaly_record)
                
                # Check for unusual age distributions (e.g., one age group >95% of total)
                # This check is independent and can occur with other anomalies
                if days_diff > 0 and not all_zero:
                    total = sum(curr_ages.values())
                    if total > 0:
                        # Check if one age group dominates (>95%)
                        for col in age_group_cols:
                            if curr_ages[col] / total > 0.95:
                                anomalies.append({
                                    'state': location_key[0],
                                    'district': location_key[1],
                                    'pincode': location_key[2],
                                    'date': pd.to_datetime(curr_row['date']).strftime('%Y-%m-%d') if hasattr(curr_row['date'], 'strftime') else str(curr_row['date']),
                                    'anomaly_type': 'unusual_distribution',
                                    'age_0_5': curr_ages['age_0_5'],
                                    'age_5_17': curr_ages['age_5_17'],
                                    'age_18_greater': curr_ages['age_18_greater'],
                                    'days_since_update': int(days_diff),
                                    'dominant_group': col,
                                    'severity': 'low'
                                })
                                break
        
        # Sort by severity, spike ratio (for spikes), and days since update
        severity_order = {'high': 3, 'medium': 2, 'low': 1}
        anomalies.sort(
            key=lambda x: (
                severity_order.get(x.get('severity', 'low'), 0),
                x.get('spike_ratio', 0) if x.get('anomaly_type') == 'sudden_spike' else 0,
                x.get('days_since_update', 0) if x.get('days_since_update') is not None else 0
            ),
            reverse=True
        )
        
        # Count by anomaly type
        anomaly_counts = {}
        for anomaly in anomalies:
            anomaly_type = anomaly.get('anomaly_type', 'unknown')
            anomaly_counts[anomaly_type] = anomaly_counts.get(anomaly_type, 0) + 1
        
        # Optimized: Count locations efficiently
        total_locations = int(len(df.groupby(['state', 'district', 'pincode'])))
        
        return {
            "total_locations_analyzed": total_locations,
            "total_anomalies": int(len(anomalies)),
            "anomaly_breakdown": anomaly_counts,
            "top_anomalies": anomalies[:50],  # Top 50 most severe
            "summary": {
                "stale_data_count": int(anomaly_counts.get('stale_age_data', 0)),
                "missing_data_count": int(anomaly_counts.get('missing_age_data', 0)),
                "sudden_spike_count": int(anomaly_counts.get('sudden_spike', 0)),
                "sudden_drop_count": int(anomaly_counts.get('sudden_drop', 0)),
                "unusual_distribution_count": int(anomaly_counts.get('unusual_distribution', 0))
            }
        }
