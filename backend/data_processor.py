import pandas as pd
from pathlib import Path
from typing import Optional, Dict
from datetime import datetime
import logging

from config import BIOMETRIC_DATA_DIR, DEMOGRAPHIC_DATA_DIR, ENROLMENT_DATA_DIR

logger = logging.getLogger(__name__)

class DataProcessor:
    def __init__(self):
        self.biometric_df: Optional[pd.DataFrame] = None
        self.demographic_df: Optional[pd.DataFrame] = None
        self.enrolment_df: Optional[pd.DataFrame] = None
        self.combined_df: Optional[pd.DataFrame] = None
    
    def load_csv_files(self, directory: Path) -> pd.DataFrame:
        """Load all CSV files from a directory and combine them - optimized"""
        all_files = list(directory.glob("*.csv"))
        if not all_files:
            raise FileNotFoundError(f"No CSV files found in {directory}")
        
        dfs = []
        for file in sorted(all_files):  # Sort for consistent loading
            try:
                # Optimized: Use chunking for very large files
                df = pd.read_csv(file, low_memory=False)
                dfs.append(df)
                logger.info(f"Loaded {file.name}: {len(df)} rows")
            except Exception as e:
                logger.error(f"Error loading {file.name}: {str(e)}")
                continue  # Continue with other files instead of failing
        
        if not dfs:
            raise ValueError(f"No valid CSV files could be loaded from {directory}")
        
        # Optimized: Use more efficient concat
        combined_df = pd.concat(dfs, ignore_index=True, sort=False)
        logger.info(f"Total rows loaded: {len(combined_df)}")
        return combined_df
    
    def load_all_data(self):
        """Load all data from CSV files"""
        logger.info("Loading biometric data...")
        self.biometric_df = self.load_csv_files(BIOMETRIC_DATA_DIR)
        
        logger.info("Loading demographic data...")
        self.demographic_df = self.load_csv_files(DEMOGRAPHIC_DATA_DIR)
        
        logger.info("Loading enrolment data...")
        self.enrolment_df = self.load_csv_files(ENROLMENT_DATA_DIR)
        
        # Normalize column names in each DF before concat to ensure alignment
        mapping = {
            'state': ['state', 'states', 'st_name', 'State'],
            'district': ['district', 'districts', 'dist_name', 'District'],
            'date': ['date', 'dates', 'reg_date', 'enrol_date', 'Date'],
            'pincode': ['pincode', 'pin', 'zip', 'zipcode', 'postcode', 'Pincode']
        }
        
        for df_name in ['biometric_df', 'demographic_df', 'enrolment_df']:
            df = getattr(self, df_name)
            if df is not None:
                rename = {}
                for target, variations in mapping.items():
                    if target not in df.columns:
                        for col in df.columns:
                            if col.lower() in [v.lower() for v in variations]:
                                rename[col] = target
                                break
                if rename:
                    setattr(self, df_name, df.rename(columns=rename))
                
                # Ensure pincode exists in each DF to avoid NaNs during concat
                df = getattr(self, df_name)
                if 'pincode' not in df.columns:
                    df['pincode'] = 'UNK'
                else:
                    # Clean up pincode in each DF
                    df['pincode'] = df['pincode'].fillna('UNK').astype(str).str.replace('\.0$', '', regex=True)
                    df['pincode'] = df['pincode'].replace(['nan', 'NaN', 'None', 'null', ''], 'UNK')

        # If some datasets are missing pincodes, fill using demographic data (mode by state/district)
        demo_map = None
        if self.demographic_df is not None and all(col in self.demographic_df.columns for col in ['state', 'district', 'pincode']):
            demo_clean = self.demographic_df[['state', 'district', 'pincode']].copy()
            demo_clean['state'] = demo_clean['state'].fillna('UNK').astype(str).str.strip()
            demo_clean['district'] = demo_clean['district'].fillna('UNK').astype(str).str.strip()
            demo_clean['pincode'] = demo_clean['pincode'].fillna('UNK').astype(str).str.replace(r'\.0$', '', regex=True).str.strip()
            demo_clean = demo_clean[demo_clean['pincode'] != 'UNK']
            if len(demo_clean) > 0:
                demo_map = demo_clean.groupby(['state', 'district'])['pincode'].agg(lambda s: s.value_counts().index[0])

        def fill_pincode_from_demo(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
            if df is None or demo_map is None:
                return df
            if not all(col in df.columns for col in ['state', 'district', 'pincode']):
                return df
            missing = df['pincode'].fillna('UNK').astype(str).isin(['UNK', 'nan', 'NaN', 'None', 'null', ''])
            if missing.any():
                keys = list(zip(df.loc[missing, 'state'].astype(str), df.loc[missing, 'district'].astype(str)))
                filled = pd.Series(keys, index=df.loc[missing].index).map(demo_map)
                df.loc[missing, 'pincode'] = filled.fillna('UNK')
            return df

        self.biometric_df = fill_pincode_from_demo(self.biometric_df)
        self.enrolment_df = fill_pincode_from_demo(self.enrolment_df)

        # Combine all data
        logger.info("Combining data...")
        self.combined_df = pd.concat([
            self.biometric_df,
            self.demographic_df,
            self.enrolment_df
        ], ignore_index=True)
        
        # Final cleanup on combined dataframe for consistent filtering/output
        for col in ['state', 'district', 'pincode']:
            if col in self.combined_df.columns:
                if col == 'pincode' and pd.api.types.is_numeric_dtype(self.combined_df[col]):
                    self.combined_df[col] = self.combined_df[col].apply(lambda x: str(int(x)) if pd.notnull(x) else 'UNK')
                else:
                    self.combined_df[col] = self.combined_df[col].fillna('UNK').astype(str)
                self.combined_df[col] = self.combined_df[col].replace(['nan', 'NaN', 'None', 'null', ''], 'UNK')
                self.combined_df[col] = self.combined_df[col].str.replace(r'\.0$', '', regex=True).str.strip()

        if 'date' in self.combined_df.columns:
            self.combined_df['date'] = pd.to_datetime(self.combined_df['date'], errors='coerce')
        
        logger.info(f"Combined data shape: {self.combined_df.shape}")
        logger.info("Data loaded successfully!")
    
    def get_combined_data(self) -> Optional[pd.DataFrame]:
        """Get the combined dataframe"""
        return self.combined_df
    
    def get_data_summary(self) -> Dict:
        """Get summary statistics of all loaded data"""
        def get_date_range(df: pd.DataFrame) -> Optional[Dict]:
            if df is None or len(df) == 0:
                return None
            if 'date' not in df.columns:
                return None
            try:
                # Sample if too large for performance
                if len(df) > 100000:
                    sample_df = df.sample(n=100000, random_state=42)
                else:
                    sample_df = df
                dates = pd.to_datetime(sample_df['date'], errors='coerce', dayfirst=True).dropna()
                if len(dates) == 0:
                    return None
                return {
                    "start": dates.min().isoformat(),
                    "end": dates.max().isoformat()
                }
            except Exception as e:
                logger.error(f"Error calculating date range: {str(e)}")
                return None
        
        return {
            "biometric": {
                "rows": len(self.biometric_df) if self.biometric_df is not None else 0,
                "columns": len(self.biometric_df.columns) if self.biometric_df is not None else 0,
                "date_range": get_date_range(self.biometric_df)
            },
            "demographic": {
                "rows": len(self.demographic_df) if self.demographic_df is not None else 0,
                "columns": len(self.demographic_df.columns) if self.demographic_df is not None else 0,
                "date_range": get_date_range(self.demographic_df)
            },
            "enrolment": {
                "rows": len(self.enrolment_df) if self.enrolment_df is not None else 0,
                "columns": len(self.enrolment_df.columns) if self.enrolment_df is not None else 0,
                "date_range": get_date_range(self.enrolment_df)
            },
            "combined": {
                "rows": len(self.combined_df) if self.combined_df is not None else 0,
                "columns": len(self.combined_df.columns) if self.combined_df is not None else 0
            }
        }
