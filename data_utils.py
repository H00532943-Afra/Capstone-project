"""Dataset handling for SolarScope. Raw campus records are never bundled."""
import io
import re
import zipfile
import numpy as np
import pandas as pd

CAMPUS = 'UAE0140'
REPLIT_URL = 'https://4d10a32f-124f-4cef-aba4-29f9a8ac8851-00-1qr34xldgh4un.pike.replit.dev'

def synthetic_data():
    """Transparent demo records, not observations from HCT."""
    rng = np.random.default_rng(4913)
    dates = pd.date_range('2025-01-01', periods=420, freq='D')
    day = np.arange(len(dates))
    seasonal = 3600 + 1050 * np.sin(2*np.pi*(day-65)/365)
    sun = np.clip(rng.normal(seasonal, 350), 900, 6500)
    simulated = np.clip(sun*1.12 + rng.normal(0,180,len(day)), 600, 7600)
    ratio = np.clip(rng.normal(.975, .065,len(day)), .77, 1.12)
    deviations = rng.choice(len(day), 30, replace=False)
    ratio[deviations] *= rng.uniform(.57,.78,len(deviations))
    actual = np.maximum(0, simulated*ratio)
    return pd.DataFrame({'date': dates, 'production_kwh':actual.round(2), 'simulation_kwh':simulated.round(2), 'irradiation_whm2':sun.round(2), 'availability_pct':rng.uniform(94,100,len(day)).round(2), 'performance_ratio_pct':rng.uniform(65,93,len(day)).round(2), 'source':'SYNTHETIC EXAMPLE'})

def load_zip(blob:bytes):
    """Read the supplied daily TSV-as-CSV exports; retain UAE0140 exclusively."""
    rows=[]; issues=[]
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        entries=[n for n in archive.namelist() if re.search(r'performanceOverview_\d{4}-\d{2}-\d{2}\.csv$',n) and '__MACOSX' not in n]
        if not entries:
            raise ValueError('No performanceOverview_YYYY-MM-DD.csv records found in the archive.')
        for entry in entries:
            dt=re.search(r'(\d{4}-\d{2}-\d{2})\.csv$',entry).group(1)
            try:
                df=pd.read_csv(io.BytesIO(archive.read(entry)),sep='\t',encoding='utf-8-sig')
                df.columns=[str(c).strip().strip('"') for c in df.columns]
                matching=df[df['System'].astype(str).str.contains(CAMPUS,regex=False)]
                if len(matching)!=1:
                    issues.append(f'{dt}: expected one Academic City record, found {len(matching)}')
                    continue
                r=matching.iloc[0]
                def n(name):
                    val=str(r.get(name,'')).replace(',','').strip()
                    return pd.to_numeric(val,errors='coerce')
                rows.append(dict(date=pd.Timestamp(dt),production_kwh=n('Production [kWh]'),simulation_kwh=n('Simulation [kWh]'),irradiation_whm2=n('Sensor irradiation [Wh/m²]'),availability_pct=n('Availability [%%]'),performance_ratio_pct=n('PR [%%]'),source='GENERAL SERVICES / UPLOADED'))
            except Exception as exc:
                issues.append(f'{entry}: {type(exc).__name__}: {exc}')
    if not rows: raise ValueError('No usable Dubai Academic City records.')
    out=pd.DataFrame(rows).drop_duplicates('date',keep='last').sort_values('date').reset_index(drop=True)
    if out.production_kwh.notna().sum()<30: raise ValueError('At least 30 valid daily observations are required.')
    return out,issues

def prepare_features(df):
    """Forecast tomorrow from previous *calendar* days only; missing dates stay missing."""
    d=df.copy().sort_values('date').set_index('date')
    d=d[~d.index.duplicated(keep='last')]
    d=d.asfreq('D')
    d['source']=d['source'].ffill()
    d['underperformance']=((d['simulation_kwh']>0) & (((d['simulation_kwh']-d['production_kwh'])/d['simulation_kwh']) > .20)).astype(float)
    d.loc[d['production_kwh'].isna() | d['simulation_kwh'].isna() | (d['simulation_kwh']<=0),'underperformance']=np.nan
    for lag in (1,2,3,7,14):
        d[f'production_lag{lag}']=d['production_kwh'].shift(lag)
        d[f'shortfall_lag{lag}']=d['underperformance'].shift(lag)
    d['mean7']=d['production_kwh'].shift(1).rolling(7,min_periods=7).mean()
    d['mean14']=d['production_kwh'].shift(1).rolling(14,min_periods=14).mean()
    d['irradiation_lag1']=d['irradiation_whm2'].shift(1)
    d['availability_lag1']=d['availability_pct'].shift(1)
    d['weekday']=d.index.dayofweek
    d['month_sin']=np.sin(2*np.pi*d.index.dayofyear/365.25)
    d['month_cos']=np.cos(2*np.pi*d.index.dayofyear/365.25)
    return d.reset_index()

FEATURES=['production_lag1','production_lag2','production_lag3','production_lag7','production_lag14','mean7','mean14','irradiation_lag1','availability_lag1','weekday','month_sin','month_cos','shortfall_lag1','shortfall_lag2','shortfall_lag3']

def feature_frame(df):
    d=prepare_features(df)
    return d.dropna(subset=FEATURES).copy()

def latest_input(df):
    """Predict day after last observation, only if 14 uninterrupted previous days exist."""
    d=df.copy()
    last=d.date.max()
    next_date=last+pd.Timedelta(days=1)
    new=pd.concat([d,pd.DataFrame([{'date':next_date,'production_kwh':np.nan,'simulation_kwh':np.nan,'irradiation_whm2':np.nan,'availability_pct':np.nan,'performance_ratio_pct':np.nan,'source':d.source.iloc[-1]}])],ignore_index=True)
    f=prepare_features(new)
    current=f[f.date==next_date].iloc[0]
    return next_date,current[FEATURES].to_frame().T.astype(float)
