"""
Predictor Engine for TG EAPCET / TS EAMCET College Admission.
Author: Senior AI Architect
Description:
    Core prediction logic that loads cutoff rankings, applies category and gender
    mapping rules, aggregates cutoffs, computes historical trends, and predicts
    admission probabilities for the year 2026.
    
    Updated:
    - Added a global College-Branch Desirability Index (Quality Score) based on OC General cutoffs.
    - Added a Monte Carlo simulation (10,000 iterations) to determine admission probabilities.
    - Results are sorted by Quality Preference Order, matching expert counseling guidelines.
    - Fixed groupby/pivot logic: group ONLY by (college_code, branch_code, year) to
      avoid duplicate rows when college_name or other metadata varies across years.
      Metadata is looked up from the LATEST YEAR's record for each college_code+branch_code.
"""

import os
import math
import numpy as np
import pandas as pd

class PredictorEngine:
    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.df = None
        self.quality_map = {} # (college_code, branch_code) -> quality_rank (1 is best)
        self.load_data()
        self.compute_quality_index()
        
    def load_data(self):
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"Master CSV file not found at {self.csv_path}")
            
        self.df = pd.read_csv(self.csv_path)
        self.df['year'] = self.df['year'].astype(int)
        self.df['cutoff_rank'] = self.df['cutoff_rank'].astype(float)
        
    def compute_quality_index(self):
        """
        Computes a desirability/quality index for each college-branch combination.
        The quality is based on the median cutoff rank for Open Category (OC) Male/General
        in the latest year (2025) or previous years if not available.
        A lower closing rank means top students chose this option, indicating higher quality/popularity.
        """
        print("Computing College-Branch Quality/Desirability Index...")
        # Filter for OC-M (which represents the general/open pool benchmark)
        oc_df = self.df[(self.df['category'] == 'OC') & (self.df['gender'] == 'M')].copy()
        
        if oc_df.empty:
            # Fallback if no OC-M data (should not happen)
            oc_df = self.df.copy()
            
        # Get the latest year cutoff for each college-branch
        # If a college-branch is present in 2025, use that. Otherwise use the most recent year available.
        latest_idx = oc_df.groupby(['college_code', 'branch_code'])['year'].idxmax()
        latest_oc = oc_df.loc[latest_idx]
        
        # Sort by cutoff_rank ascending (lower rank = more competitive = higher quality)
        latest_oc_sorted = latest_oc.sort_values(by='cutoff_rank')
        
        # Assign ranks: 1 is the best (lowest closing rank, e.g. JNTUH CSE, CBIT CSE)
        quality_rank = 1
        for _, row in latest_oc_sorted.iterrows():
            key = (row['college_code'], row['branch_code'])
            self.quality_map[key] = quality_rank
            quality_rank += 1
            
        print(f"Quality index computed for {len(self.quality_map)} college-branch options.")

    def get_unique_categories(self):
        return sorted(self.df['category'].unique())
        
    def get_unique_genders(self):
        return sorted(self.df['gender'].unique())
        
    def get_unique_districts(self):
        return sorted(self.df['district'].dropna().unique())
        
    def get_unique_branches(self):
        branch_df = self.df[['branch_code', 'branch_name']].drop_duplicates()
        branch_df = branch_df.sort_values(by='branch_code')
        return dict(zip(branch_df['branch_code'], branch_df['branch_name']))

    def get_unique_colleges(self):
        col_df = self.df[['college_code', 'college_name']].drop_duplicates()
        col_df = col_df.sort_values(by='college_code')
        return dict(zip(col_df['college_code'], col_df['college_name']))

    def get_eligible_pools(self, category, gender):
        genders = ['M']
        if gender == 'F':
            genders.append('F')
            
        categories = ['OC']
        if category != 'OC':
            categories.append(category)
            
        # Special SC mapping rules
        if category in ('SC', 'SC_I', 'SC_II', 'SC_III'):
            for sc_cat in ('SC', 'SC_I', 'SC_II', 'SC_III'):
                if sc_cat not in categories:
                    categories.append(sc_cat)
                    
        return [(cat, gen) for cat in categories for gen in genders]

    def _build_metadata_lookup(self, filtered_df):
        """
        Build a metadata lookup table keyed by (college_code, branch_code).
        For each pair, take the record from the LATEST year available in filtered_df
        so that the most current college_name, branch_name, place, district, etc. is used.
        This prevents duplicates caused by metadata varying across years.
        """
        meta_cols = ['college_code', 'branch_code', 'college_name', 'branch_name',
                     'place', 'district', 'college_type', 'affiliation', 'year']
        # Keep only columns we need and deduplicate
        meta_df = filtered_df[meta_cols].drop_duplicates()
        
        # For each (college_code, branch_code), keep only the row with the max year
        latest_idx = meta_df.groupby(['college_code', 'branch_code'])['year'].idxmax()
        latest_meta = meta_df.loc[latest_idx].set_index(['college_code', 'branch_code'])
        
        # Drop the year column from the lookup (it was only used for selection)
        latest_meta = latest_meta.drop(columns=['year'])
        
        return latest_meta

    def predict(self, student_rank, category, gender, 
                selected_branches=None, selected_districts=None, selected_types=None):
        """
        Generates predictions for all college-branch combinations based on student parameters.
        Runs a Monte Carlo simulation (10,000 iterations per option) to get admission probabilities.
        
        Key fix: Groups/pivots ONLY by (college_code, branch_code, year) to avoid duplicates
        when college_name or other metadata fields differ across years for the same college_code.
        """
        # 1. Determine eligible category-gender combinations
        pools = self.get_eligible_pools(category, gender)
        
        # 2. Filter dataset to eligible records
        query_mask = pd.Series(False, index=self.df.index)
        for cat, gen in pools:
            if cat in ('SC_I', 'SC_II', 'SC_III'):
                query_mask |= (self.df['category'] == cat) & (self.df['gender'] == gen) & (self.df['year'] == 2025)
            elif cat == 'SC':
                query_mask |= (self.df['category'] == 'SC') & (self.df['gender'] == gen)
            else:
                query_mask |= (self.df['category'] == cat) & (self.df['gender'] == gen)
                
        filtered_df = self.df[query_mask].copy()
        
        # Apply filters
        if selected_branches:
            filtered_df = filtered_df[filtered_df['branch_code'].isin(selected_branches)]
        if selected_districts:
            filtered_df = filtered_df[filtered_df['district'].isin(selected_districts)]
        if selected_types:
            filtered_df = filtered_df[filtered_df['college_type'].isin(selected_types)]
            
        if filtered_df.empty:
            return pd.DataFrame()
        
        # ---------- FIX: Build metadata lookup BEFORE aggregation ----------
        # This ensures each (college_code, branch_code) gets metadata from its latest year
        metadata_lookup = self._build_metadata_lookup(filtered_df)
            
        # 3. Aggregate maximum cutoff rank for eligible pools by year
        #    Group ONLY by (college_code, branch_code, year) — NOT by college_name etc.
        gp = filtered_df.groupby(['college_code', 'branch_code', 'year'])
        agg_year_df = gp['cutoff_rank'].max().reset_index()
        
        # 4. Pivot years to columns — index is ONLY (college_code, branch_code)
        pivot_df = agg_year_df.pivot(
            index=['college_code', 'branch_code'],
            columns='year',
            values='cutoff_rank'
        ).reset_index()
        
        year_cols = [c for c in pivot_df.columns if isinstance(c, int)]
        
        # Prepare parameters for Monte Carlo simulation
        options_data = []
        for _, row in pivot_df.iterrows():
            cc = row['college_code']
            bc = row['branch_code']
            
            years = []
            cutoffs = []
            for yr in year_cols:
                val = row[yr]
                if not pd.isna(val):
                    years.append(int(yr))
                    cutoffs.append(float(val))
                    
            if not cutoffs:
                continue
                
            n = len(cutoffs)
            latest_year = max(years)
            latest_cutoff = row[latest_year]
            
            mean_val = np.mean(cutoffs)
            
            # Trend calculation
            if n >= 2:
                try:
                    x = np.array(years)
                    y = np.array(cutoffs)
                    x_shifted = x - 2021
                    slope, _ = np.polyfit(x_shifted, y, 1)
                except Exception:
                    slope = 0.0
            else:
                slope = 0.0
                
            # Standard deviation
            if n >= 3:
                std_val = np.std(cutoffs)
            else:
                std_val = 0.10 * mean_val
                
            # Floor standard deviation to prevent zero variance
            if std_val < 0.05 * mean_val:
                std_val = 0.08 * mean_val
                
            # Predict 2026 Cutoff
            max_trend_change = 0.15 * latest_cutoff
            trend_contribution = np.clip(slope * (2026 - latest_year), -max_trend_change, max_trend_change)
            predicted_cutoff = latest_cutoff + trend_contribution
            
            # Clip prediction
            min_hist = min(cutoffs)
            max_hist = max(cutoffs)
            predicted_cutoff = np.clip(predicted_cutoff, 0.75 * min_hist, 1.25 * max_hist)
            
            # Get quality rank (default to a high number if not in map)
            q_rank = self.quality_map.get((cc, bc), 99999)
            
            # Look up metadata from the latest-year lookup table
            if (cc, bc) in metadata_lookup.index:
                meta = metadata_lookup.loc[(cc, bc)]
                college_name = meta['college_name']
                branch_name = meta['branch_name']
                place = meta['place']
                district = meta['district']
                college_type = meta['college_type']
                affiliation = meta['affiliation']
            else:
                # Fallback: should not happen, but handle gracefully
                college_name = cc
                branch_name = bc
                place = ''
                district = ''
                college_type = ''
                affiliation = ''
            
            options_data.append({
                "college_code": cc,
                "college_name": college_name,
                "branch_code": bc,
                "branch_name": branch_name,
                "place": place,
                "district": district,
                "college_type": college_type,
                "affiliation": affiliation,
                "latest_cutoff": int(latest_cutoff),
                "predicted_cutoff": int(predicted_cutoff),
                "std_dev": std_val,
                "quality_rank": q_rank,
                "history": {yr: int(row[yr]) for yr in years}
            })
            
        if not options_data:
            return pd.DataFrame()
            
        # 5. Monte Carlo Simulation (10,000 runs per option)
        # Vectorized generation of random samples for all options
        num_options = len(options_data)
        num_simulations = 10000
        
        # Arrays of shape (num_options, 1)
        pred_cutoffs = np.array([opt["predicted_cutoff"] for opt in options_data]).reshape(-1, 1)
        std_devs = np.array([opt["std_dev"] for opt in options_data]).reshape(-1, 1)
        
        # Generate random samples from normal distribution
        # shape: (num_options, num_simulations)
        simulated_cutoffs = np.random.normal(loc=pred_cutoffs, scale=std_devs, size=(num_options, num_simulations))
        
        # Calculate fraction of simulations where simulated cutoff >= student rank
        # shape: (num_options,)
        probabilities = np.mean(simulated_cutoffs >= student_rank, axis=1)
        
        # 6. Build final list with simulated probabilities
        final_predictions = []
        for i, opt in enumerate(options_data):
            prob = float(probabilities[i])
            
            # Choice status categorization
            if prob >= 0.70:
                status = "Safe"
            elif prob >= 0.30:
                status = "Moderate"
            else:
                status = "Ambitious"
                
            final_predictions.append({
                "college_code": opt["college_code"],
                "college_name": opt["college_name"],
                "branch_code": opt["branch_code"],
                "branch_name": opt["branch_name"],
                "place": opt["place"],
                "district": opt["district"],
                "college_type": opt["college_type"],
                "affiliation": opt["affiliation"],
                "latest_cutoff": opt["latest_cutoff"],
                "predicted_cutoff": opt["predicted_cutoff"],
                "probability": prob,
                "status": status,
                "quality_rank": opt["quality_rank"],
                "history": opt["history"]
            })
            
        pred_df = pd.DataFrame(final_predictions)
        
        # 7. Sort by Quality Rank (1 is best college/branch)
        # This provides the exact preference order for counseling!
        pred_df = pred_df.sort_values(by="quality_rank", ascending=True).reset_index(drop=True)
        
        # Create a sequential preference index (1, 2, 3...) for the results
        pred_df['preference_order'] = pred_df.index + 1
        
        return pred_df
