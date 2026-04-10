import flopy
import numpy as np
import pandas as pd
from pathlib import Path 
import re

crs = "epsg:26911"
from src.get import (
    load_model_structure, GeneralHeadBuilder
)

class NewPumpingBuilder:
    def __init__(self,model_workspace,crs,order):
        self.model_workspace = model_workspace
        self.crs = crs
        self.order = order
        
        self.pumping_df = self._load_new_pumping()
        self.lookup = self._load_lookup()

        self.mnw_df = self._stack_mnw_df()
        
    def _load_new_pumping(self,pumping_path:Path=Path('../Data/received/2025-12-16 pumping from PP/SGP_Monthly_Pumping_forModel_WY 2018-24.xlsx')):
        df = pd.read_excel(
            pumping_path,
            sheet_name="MonData"
        )[['Primary_ID','Date','Amount _af']].fillna(0)
        df.Date = pd.to_datetime(df.Date)
        df.rename(
            columns = {
                'Date':'date',
                'Primary_ID':'wellid',
                'Amount _af':'q_af'
            },
            inplace=True
        )
        df = df.set_index('date')
        df['q_af']=df['q_af'].apply(pd.to_numeric, errors='coerce').fillna(0)
        df['days_in_month'] = df.index.days_in_month
        df['q_m3d']  = df['q_af'] * 1233.48184 / df['days_in_month']
        
        
        start_date = pd.Timestamp('2020-01-01')
        df['stress_period'] = ((df.index.year - start_date.year) * 12 + (df.index.month - start_date.month)).astype(int)


        return df
    
    def _load_lookup(self, lookup_path:Path=Path('pumping/well_lookup.xlsx')):
        df = pd.read_excel(
            lookup_path,
            index_col="Name"
        )

        if self.order=="lower":
            df = df.loc[df.Lay>1]
            df.Lay -= 1
        elif self.order =="upper":
            df = df.loc[df.Lay==1]
        else:
            raise ValueError("model order is not one of (lower, upper)")

        df[['k','i','j']] = df[['Lay','Row','Col']]-1

        return df 
    
    def _stack_mnw_df(self):
        
        mnw_df = pd.DataFrame()
        for stress_period in self.pumping_df.stress_period.unique():
            if stress_period<=0:
                continue
            sp_df = self.pumping_df.loc[
                self.pumping_df.stress_period==stress_period
            ]
            records = []
            for name in self.lookup.index:
                k,i,j= self.lookup.loc[name,['k','i','j']]
                q = sp_df.loc[sp_df.wellid==name,'q_m3d']
   
                if len(q)==0:
                    continue 
                else:
                    q = q.item()

                record = [k,i,j,-q]
                for col in ['MN','QWval','Rw','Skin']:
                    record.append(self.lookup.loc[name,col])
                record.append(stress_period)
                records.append(
                    record
                )
                

            mnw_df = pd.concat(
                [
                    mnw_df,
                    pd.DataFrame(
                        records,
                        columns=['k','i','j','q','mn','qwval','rw','skin','stress_period']
                                      )
                                      ]
            )

        return mnw_df.reset_index(drop=True)

class NewGeneralHeadBuilder:
    def __init__(self, model_workspace):
        self.model_workspace = Path(model_workspace)
        self.model = load_model_structure(self.model_workspace)
        
        self.updated_ghb = self.find_new_ghb_relationship()
        self.stress_period_dict = self._to_dictionary(self.updated_ghb)
        
    def load_key_waterlevels(self):
        df = pd.read_csv('observations/head/usgs_observed_head_raw.csv')
        
        east_head = df.loc[
            (df.targetname.str.contains('20F')) | (df.targetname.str.contains('10P001'))
            ].set_index('datetime')[['targetname','head_m'] ] 
        
        return east_head.pivot(columns='targetname',values='head_m')
        
    def load_model_ghb_waterlevels(self):
        ghb  = GeneralHeadBuilder(self.model_workspace) 
        ghb_head = ghb.dataframe
        date_map = dict(
                enumerate(pd.date_range('1-1-1970','12-31-2019',freq='ME'))
        )
        ghb_head['date'] = ghb_head['stress_period'].map(date_map)
        ghb_head = ghb_head.set_index('date')['bhead'].resample('ME').mean() 


        return ghb_head 
    
    def find_new_ghb_relationship(self):
        ghb_head = self.load_model_ghb_waterlevels()
        obs_df = self.load_key_waterlevels()
        
        obs_df.index = pd.to_datetime(obs_df.index)
        ghb_head.index = pd.to_datetime(ghb_head.index)
        obs_df.index = obs_df.index.normalize()
        ghb_head.index = ghb_head.index.normalize()
        
        ghb_well = '003S003E10P001S'
        reference_well = '003S004E20F003S'
        obs_df = obs_df[[ghb_well,reference_well]]
        # Find overlapping date window across both observation wells and GHB head
        obs_start = min(obs_df[ghb_well].dropna().index.min(),
                        obs_df[reference_well].dropna().index.min())
        obs_end = max(obs_df[ghb_well].dropna().index.max(),
                      obs_df[reference_well].dropna().index.max())
        ghb_start = ghb_head.dropna().index.min()
        ghb_end = ghb_head.dropna().index.max()
        start = max(obs_start, ghb_start)
        end = min(obs_end, ghb_end)

        overlap = obs_df.loc[start:end].drop_duplicates()
        daily_index = pd.date_range(start, end, freq='D')

        # Interpolate both observation wells to daily frequency
        obs_daily = overlap.reindex(daily_index).interpolate(method='time')
        
        df = obs_daily.dropna().loc[:obs_df[ghb_well].dropna().index.max()]

        # Linear regression: 10P = intercept + slope * 20F
        x = df[reference_well].to_numpy()
        y = df[ghb_well].to_numpy()
        slope, intercept = np.polyfit(x, y, 1)
        y_pred = intercept + slope * x

        # Goodness of fit
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan

        result_df = df.copy()
        result_df['10P_pred_from_20F'] = intercept + slope * result_df[reference_well]
        result_df['residual'] = result_df[ghb_well] - result_df['10P_pred_from_20F']

        stats = {
            'slope': slope,
            'intercept': intercept,
            'r2': r2,
            'n': len(result_df),
            'start': start,
            'end': end
        }

        
        
        with pd.ExcelWriter("ghb/monitoring well regression.xlsx") as writer:
            result_df.to_excel(writer, sheet_name="resulting fit")
            pd.DataFrame(stats, index=['stat']).to_excel(writer, sheet_name="stats")
            result_df.residual.describe(percentiles=[0.1,0.25,0.5,0.75,0.95]).to_frame().to_excel(writer, sheet_name='residuals')
        
        
        obs_df['predicted_bhead'] = obs_df[reference_well] * slope + intercept
        later_index = pd.date_range(
            obs_df[reference_well].dropna().index[0], obs_df[reference_well].dropna().index[-1],
            freq='D'
        )
        new_head_df = obs_df[['predicted_bhead']].drop_duplicates().reindex(later_index).interpolate(method='time')
        new_head_df = new_head_df.loc[ghb_head.index[-1]:]
        new_head_df = new_head_df.resample('ME').mean()
        
        offset_adjustment = (new_head_df.loc[ghb_head.index[-1]] - ghb_head.loc[ghb_head.index[-1]]).item()
        new_head_df -= offset_adjustment
        new_head_df = new_head_df.loc[new_head_df.index[1]:]
        
        complete_ghb = pd.concat(
            [
                ghb_head, new_head_df['predicted_bhead']
            ]
        )
        complete_ghb = complete_ghb.loc[~complete_ghb.index.duplicated(keep='first')]
        
        
        return complete_ghb
    
    def _to_dictionary(self, updated_head_series: pd.Series):
        """
        Build a GHB-style dictionary using updated water levels.
        Returns:
            dict with:
              - cell_set: set of (layer, row, col)
              - conductance_ts: DataFrame indexed by date with (layer,row,col) columns
              - stress_period_data: dict matching MODFLOW GHB stress period structure
        """
        ghb = GeneralHeadBuilder(self.model_workspace)
        df = ghb.dataframe.copy()

        # Map stress periods to dates (consistent with load_model_ghb_waterlevels)
        date_map = dict(
            enumerate(pd.date_range('1-1-1970', '12-31-2019', freq='ME'))
        )
        df['date'] = df['stress_period'].map(date_map)

        # Cells used by the existing GHB package
        kij_set = set(
            zip(
                df['layer'] - 1,
                df['row'] - 1,
                df['col'] - 1
            )
        )

        # Conductance time series by cell
        conductance_ts = (
            df.pivot_table(
                index='date',
                values='cond',
                aggfunc='mean'
            )
            .sort_index()
        )

        # Align updated heads to the GHB date index
        updated_head = updated_head_series.copy()
        updated_head.index = pd.to_datetime(updated_head.index).normalize()
        
        timeseries_df = pd.concat(
            [conductance_ts, updated_head.to_frame()],
            axis=1
        ).rename(columns={0:'bhead'})
        timeseries_df.fillna(timeseries_df['cond'].mean(), inplace=True)
        
        

        # Build stress period data with updated heads
        
        stress_period_data = {}
        for stress_period, (_,row) in enumerate(timeseries_df.iterrows()):
            bhead = row['bhead']
            cond = row['cond']
            
            rows = []
            for (k,i,j) in kij_set:
                rows.append(
                    [k,i,j,bhead,cond]
                )
            stress_period_data[stress_period] = rows
        

        return stress_period_data
         
        
        
def organize_WEL_lookup():
    pass


def extend_infil_climate_inputs(
    new_precip_path=Path("models/infil/2025ClimateUpdate/updated_prcp_in.xlsx"), 
    new_tmin_path=Path("models/infil/2025ClimateUpdate/updated_tmin_F.xlsx"), 
    new_tmax_path=Path("models/infil/2025ClimateUpdate/updated_tmax_F.xlsx"), 
    sheet_to_use="forinfil",
    old_precip_path=Path('models/infil/old climate data/!old_Updated_preci.csv'),
    old_tmin_path=Path('models/infil/old climate data/!old_Updated_tmin.csv'),
    old_tmax_path=Path('models/infil/old climate data/!old_Updated_tmax.csv'), 
    write_base=Path('models/infil/2021 model/Updated_2026_.csv')
):
    new_precip = pd.read_excel(
        new_precip_path, 
        sheet_name=sheet_to_use,
        index_col=0, parse_dates=True
    )
    new_tmin = pd.read_excel(
        new_tmin_path, 
        sheet_name=sheet_to_use,
        index_col=0, parse_dates=True
    )
    new_tmax = pd.read_excel(
        new_tmax_path, 
        sheet_name=sheet_to_use,
        index_col=0, parse_dates=True
    )
    
    
    old_precip = pd.read_csv(
        old_precip_path
    )
    old_tmin = pd.read_csv(
        old_tmin_path
    )
    old_tmax = pd.read_csv(
        old_tmax_path
    )
    
    def add_old_date_columns(df):
        df = df.copy()
        idx = df.index

        df.insert(0, "ydy", idx.dayofyear)
        df.insert(0, "day", idx.day)
        df.insert(0, "mon", idx.month)
        df.insert(0, "year", idx.year)
        df.insert(0, "daynumb", np.arange(1, len(df) + 1))

        return df

    
    # station columns expected from old
    station_cols = old_precip.columns[5:]

    # add missing station columns to new_precip
    new_precip_aligned = new_precip.copy()
    new_precip_aligned[station_cols.difference(new_precip.columns)] = -9999

    # reorder columns to match old_precip
    new_precip_aligned = new_precip_aligned[station_cols]
    new_precip_aligned = add_old_date_columns(new_precip_aligned)

    
    precip_full = pd.concat(
        [old_precip, new_precip_aligned],
        axis=0,
        ignore_index=True
    )
    
    precip_full.drop_duplicates(['year','mon','day'], inplace=True)
    precip_full["daynumb"] = np.arange(1, len(precip_full) + 1)

    
    def reconcile_and_concat(old_df, new_df):
        station_cols = old_df.columns[5:]

        new_df = new_df.copy()
        new_df[station_cols.difference(new_df.columns)] = -9999
        new_df = new_df[station_cols]
        new_df = add_old_date_columns(new_df)

        out = pd.concat([old_df, new_df], ignore_index=True)
        out.drop_duplicates(['year','mon','day'], inplace=True)
        out["daynumb"] = np.arange(1, len(out) + 1)

        return out


    precip_full = reconcile_and_concat(old_precip, new_precip)
    tmin_full   = reconcile_and_concat(old_tmin,   new_tmin)
    tmax_full   = reconcile_and_concat(old_tmax,   new_tmax)

    precip_full.fillna(-9999).to_csv(
        str(write_base).replace(".csv","precip.csv"),
        float_format="%.2f",
        index=False
    )
    tmin_full.fillna(-9999).to_csv(
        str(write_base).replace(".csv","tmin.csv"),
        float_format="%.2f",
        index=False
    )
    tmax_full.fillna(-9999).to_csv(
        str(write_base).replace(".csv","tmax.csv"),
        float_format="%.2f",
        index=False
    )
    
if __name__ == "__main__":
    extend_infil_climate_inputs()