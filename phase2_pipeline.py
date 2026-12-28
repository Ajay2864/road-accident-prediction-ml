"""IU DLMCSPCSP01 Phase 2. Spyder: run F5. Real data only; no invented results."""
from pathlib import Path
import zipfile, json, sys, platform, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingRegressor, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, mean_absolute_error, mean_squared_error
import sklearn

ROOT = Path(r'E:\S M. Nabeel\Daily Progress\UC-11157\Phase 2 Files')  # Your confirmed Windows project folder
ARCHIVE = ROOT / 'archive.zip'
OUT = ROOT / 'outputs'
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
MAX_SAMPLE = 60000  # reduce to 20000 for slow laptops
ACC = ['Accident_Index','Date','Time','Year','Accident_Severity','Latitude','Longitude','Police_Force','Road_Type','Speed_limit','Weather_Conditions','Light_Conditions','Road_Surface_Conditions','Urban_or_Rural_Area','Number_of_Vehicles','Day_of_Week']
VEH = ['Accident_Index','Vehicle_Type']

def log(msg): print(msg, flush=True)
def dates(s): return pd.to_datetime(s, format='%Y-%m-%d', errors='coerce')
def save_json(name,obj): (OUT/name).write_text(json.dumps(obj,indent=2,default=str),encoding='utf-8')
def read_chunks(z,filename,cols):
    with z.open(filename) as f:
        yield from pd.read_csv(f,usecols=cols,chunksize=75000,low_memory=False,na_values=['NA',''],on_bad_lines='error',encoding='latin1')

def prepare():
    if not ARCHIVE.exists(): raise FileNotFoundError(f'Place archive.zip at {ARCHIVE}')
    rng=np.random.default_rng(SEED)
    samples=[]; month_counts={}; cells={}; total=0; years={}; missing={}; severity={}
    with zipfile.ZipFile(ARCHIVE) as z:
        expected={'Accident_Information.csv','Vehicle_Information.csv'}
        if not expected.issubset(set(z.namelist())): raise ValueError('ZIP is missing expected CSV filenames')
        for ch in read_chunks(z,'Accident_Information.csv',ACC):
            total+=len(ch)
            for c in ACC: missing[c]=missing.get(c,0)+int(ch[c].isna().sum())
            dt=dates(ch['Date']); ch['parsed_date']=dt
            yr=dt.dt.year.value_counts()
            for y,n in yr.items(): years[str(int(y))]=years.get(str(int(y)),0)+int(n)
            sev=ch['Accident_Severity'].value_counts(dropna=False)
            for v,n in sev.items(): severity[str(v)]=severity.get(str(v),0)+int(n)
            valid=dt.notna()
            m=ch.loc[valid].assign(month=dt[valid].dt.to_period('M').astype(str)).groupby(['Police_Force','month']).size()
            for k,v in m.items(): month_counts[k]=month_counts.get(k,0)+int(v)
            lat=pd.to_numeric(ch['Latitude'],errors='coerce');lon=pd.to_numeric(ch['Longitude'],errors='coerce')
            ok=lat.between(49,61)&lon.between(-9,3)&valid
            g=pd.DataFrame({'lat':lat[ok].round(1),'lon':lon[ok].round(1),'month':dt[ok].dt.to_period('M').astype(str)})
            for k,v in g.groupby(['lat','lon','month']).size().items(): cells[k]=cells.get(k,0)+int(v)
            # Globally uniform priority sample (smallest random keys, bounded memory)
            ch['_priority']=rng.random(len(ch)); samples.append(ch.nsmallest(min(3500,len(ch)),'_priority'))
            if len(samples)>=12: samples=[pd.concat(samples,ignore_index=True).nsmallest(MAX_SAMPLE,'_priority')]
            if total%600000<75000: log(f'Scanned {total:,} accident rows')
        sample=pd.concat(samples,ignore_index=True).nsmallest(MAX_SAMPLE,'_priority').copy()
        ids=set(sample['Accident_Index'].dropna().astype(str)); vehcounts={}; vehtypes={}
        for ch in read_chunks(z,'Vehicle_Information.csv',VEH):
            sub=ch[ch['Accident_Index'].astype(str).isin(ids)]
            for aid, grp in sub.groupby('Accident_Index'):
                aid=str(aid);vehcounts[aid]=vehcounts.get(aid,0)+len(grp)
                types=grp['Vehicle_Type'].dropna().astype(str).value_counts()
                if not types.empty:
                    vehtypes.setdefault(aid,{});
                    for typ,n in types.items(): vehtypes[aid][typ]=vehtypes[aid].get(typ,0)+int(n)
    sample['vehicle_rows']=sample['Accident_Index'].astype(str).map(vehcounts).fillna(0)
    sample['vehicle_type_mode']=sample['Accident_Index'].astype(str).map(lambda x:max(vehtypes.get(x,{}),key=vehtypes.get(x,{}).get) if vehtypes.get(x) else 'Unknown')
    sample=sample.drop(columns=['_priority']);sample.to_csv(OUT/'classification_sample.csv',index=False)
    monthly=pd.DataFrame([(p,m,n) for (p,m),n in month_counts.items()],columns=['Police_Force','month','count'])
    monthly.to_csv(OUT/'police_force_monthly_counts.csv',index=False)
    geo=pd.DataFrame([(a,b,m,n) for (a,b,m),n in cells.items()],columns=['latitude_cell','longitude_cell','month','count'])
    geo.to_csv(OUT/'grid_cell_monthly_counts.csv',index=False)
    save_json('dataset_audit.json',{'total_accident_rows':total,'sample_rows':len(sample),'years':years,'severity':severity,'missing_values':missing,'columns_accident':ACC,'columns_vehicle':VEH})
    log(f'Loaded {total:,} accident records; sampled {len(sample):,} for classification')
    return sample,monthly,geo

def classify(df):
    log('Training Random Forest and Gradient Boosting severity models...')
    df=df.copy();df['severity']=df['Accident_Severity'].astype(str).str.strip().str.lower()
    mapping={'fatal':'Fatal','serious':'Serious','slight':'Slight','1':'Fatal','2':'Serious','3':'Slight'}
    df['severity']=df['severity'].map(mapping)
    df=df.dropna(subset=['severity','parsed_date']).sort_values(['parsed_date','Accident_Index'])
    df['hour']=pd.to_numeric(df['Time'].astype(str).str.slice(0,2),errors='coerce')
    df['month_number']=df['parsed_date'].dt.month
    cat=['Road_Type','Weather_Conditions','Light_Conditions','Road_Surface_Conditions','Urban_or_Rural_Area','vehicle_type_mode']
    num=['Speed_limit','Number_of_Vehicles','vehicle_rows','hour','month_number']
    cols=cat+num
    for c in cat: df[c]=df[c].fillna('Unknown').astype(str)
    for c in num: df[c]=pd.to_numeric(df[c],errors='coerce')
    if len(df)<500: raise ValueError('Too few valid labelled accidents')
    # Use a calendar-date boundary so an individual date never occurs in both sets.
    cut=int(len(df)*.8)
    split_date=df.iloc[cut]['parsed_date']
    tr=df.loc[df['parsed_date'] < split_date].copy()
    te=df.loc[df['parsed_date'] >= split_date].copy()
    if tr.empty or te.empty:
        raise ValueError('Cannot create a nonempty date-separated training and testing set')
    pre=lambda:ColumnTransformer([('categorical',OneHotEncoder(handle_unknown='ignore',min_frequency=30,sparse_output=False),cat),('numeric',SimpleImputer(strategy='median'),num)])
    models={'RandomForest':RandomForestClassifier(n_estimators=100,min_samples_leaf=4,class_weight='balanced_subsample',n_jobs=-1,random_state=SEED),'GradientBoosting':GradientBoostingClassifier(n_estimators=70,random_state=SEED)}
    summary=[]
    for name,model in models.items():
        pipe=Pipeline([('preprocess',pre()),('model',model)])
        pipe.fit(tr[cols],tr['severity']);pred=pipe.predict(te[cols])
        rep=classification_report(te['severity'],pred,labels=['Fatal','Serious','Slight'],zero_division=0,output_dict=True)
        pd.DataFrame(rep).T.to_csv(OUT/f'{name}_classification_metrics.csv')
        cm=confusion_matrix(te['severity'],pred,labels=['Fatal','Serious','Slight'])
        ConfusionMatrixDisplay(cm,display_labels=['Fatal','Serious','Slight']).plot(values_format='d')
        plt.title(name+' chronological holdout');plt.tight_layout();plt.savefig(OUT/f'{name}_confusion.png',dpi=140);plt.close()
        summary.append({'model':name,'accuracy':rep['accuracy'],'macro_precision':rep['macro avg']['precision'],'macro_recall':rep['macro avg']['recall'],'macro_f1':rep['macro avg']['f1-score'],'weighted_f1':rep['weighted avg']['f1-score']})
    pd.DataFrame(summary).to_csv(OUT/'classification_comparison.csv',index=False)
    save_json('classification_split.json',{'train_rows':len(tr),'test_rows':len(te),'train_end':str(tr['parsed_date'].max()),'test_start':str(te['parsed_date'].min()),'date_boundary':str(split_date),'overlapping_dates':False})

def national_lstm(monthly):
    log('Forecasting national monthly counts with seasonal baseline and LSTM...')
    ser=monthly.groupby('month')['count'].sum();ser.index=pd.PeriodIndex(ser.index,freq='M');ser=ser.sort_index().asfreq('M',fill_value=0)
    y=ser.to_numpy(float); lag=12;cut=int(len(y)*.8)
    if cut<=lag+12: raise ValueError('Insufficient months for LSTM')
    mean=y[:cut].mean();sd=max(y[:cut].std(),1);scaled=(y-mean)/sd
    X=np.array([scaled[i-lag:i] for i in range(lag,len(y))])[:,:,None]
    target=np.array([scaled[i] for i in range(lag,len(y))]);ntr=cut-lag
    actual=y[cut:];naive=y[cut-12:len(y)-12]
    score=lambda pred:{'MAE':float(mean_absolute_error(actual,pred)),'RMSE':float(np.sqrt(mean_squared_error(actual,pred)))}
    metrics={'SeasonalNaive':score(naive)}
    try: import tensorflow as tf
    except ImportError as e:
        (OUT/'LSTM_NOT_RUN.txt').write_text('TensorFlow is required: python -m pip install tensorflow\n'+str(e));save_json('forecast_metrics.json',metrics);raise RuntimeError('TensorFlow unavailable; LSTM is required by conception') from e
    tf.keras.utils.set_random_seed(SEED)
    model=tf.keras.Sequential([tf.keras.layers.Input(shape=(lag,1)),tf.keras.layers.LSTM(20),tf.keras.layers.Dense(1)])
    model.compile(optimizer='adam',loss='mse')
    model.fit(X[:ntr],target[:ntr],epochs=35,batch_size=16,shuffle=False,verbose=0,validation_split=.15,callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=6,restore_best_weights=True)])
    pred=model.predict(X[ntr:],verbose=0).ravel()*sd+mean
    metrics['LSTM']=score(pred)
    pd.DataFrame({'month':ser.index[cut:].astype(str),'actual':actual,'seasonal_naive':naive,'lstm_prediction':pred}).to_csv(OUT/'forecast_predictions.csv',index=False)
    pd.DataFrame(metrics).T.to_csv(OUT/'forecast_metrics.csv')
    plt.figure(figsize=(10,4));plt.plot(range(len(actual)),actual,label='Observed');plt.plot(range(len(actual)),pred,label='LSTM');plt.plot(range(len(actual)),naive,label='Seasonal naive');plt.legend();plt.xlabel('Holdout month index');plt.ylabel('Accidents');plt.tight_layout();plt.savefig(OUT/'forecast_comparison.png',dpi=140);plt.close()
    model.save(OUT/'lstm_model.keras');save_json('forecast_metrics.json',metrics)

def zone_hotspots(geo):
    """Predict next-month counts per grid cell using lag features; historical count is not future risk."""
    log('Training grid-cell next-month frequency prediction...')
    # Restrict to top 100 historically observed cells to keep memory practical.
    totals=geo.groupby(['latitude_cell','longitude_cell'])['count'].sum().nlargest(100)
    cells=set(totals.index.tolist()); g=geo[geo.set_index(['latitude_cell','longitude_cell']).index.isin(cells)].copy()
    all_months=pd.period_range(g['month'].min(),g['month'].max(),freq='M')
    frames=[]
    for (lat,lon),part in g.groupby(['latitude_cell','longitude_cell']):
        s=part.set_index(pd.PeriodIndex(part['month'],freq='M'))['count'].reindex(all_months,fill_value=0)
        t=pd.DataFrame({'lat':lat,'lon':lon,'month':all_months.astype(str),'target':s.to_numpy()})
        for lag in [1,2,3,12]:t[f'lag_{lag}']=t['target'].shift(lag)
        t['month_of_year']=all_months.month
        frames.append(t.dropna())
    panel=pd.concat(frames,ignore_index=True).sort_values('month')
    months=sorted(panel['month'].unique()); boundary=months[int(len(months)*.8)]
    tr=panel[panel.month<boundary];te=panel[panel.month>=boundary]
    feats=['lat','lon','lag_1','lag_2','lag_3','lag_12','month_of_year']
    model=HistGradientBoostingRegressor(max_iter=120,max_leaf_nodes=20,l2_regularization=10,random_state=SEED)
    model.fit(tr[feats],tr['target']);pred=np.maximum(0,model.predict(te[feats]))
    baseline=te['lag_12'].to_numpy()
    metrics={'grid_model_MAE':float(mean_absolute_error(te.target,pred)),'grid_model_RMSE':float(np.sqrt(mean_squared_error(te.target,pred))),'seasonal_baseline_MAE':float(mean_absolute_error(te.target,baseline)),'seasonal_baseline_RMSE':float(np.sqrt(mean_squared_error(te.target,baseline))),'test_month_start':boundary,'cells':len(cells)}
    save_json('zone_forecast_metrics.json',metrics)
    out=te[['lat','lon','month','target']].copy();out['predicted_count']=pred;out.to_csv(OUT/'zone_holdout_predictions.csv',index=False)
    # One-step-ahead prediction after final observed month using observed last 12 months.
    latest=pd.Period(months[-1],freq='M')
    next_month=latest+1
    # Build next-month lag values from the latest observed data.
    predictions=[]
    for (lat,lon),part in g.groupby(['latitude_cell','longitude_cell']):
        s=part.set_index(pd.PeriodIndex(part['month'],freq='M'))['count'].reindex(all_months,fill_value=0)
        if len(s)<12:continue
        predictions.append({'lat':lat,'lon':lon,'lag_1':float(s.iloc[-1]),'lag_2':float(s.iloc[-2]),'lag_3':float(s.iloc[-3]),'lag_12':float(s.iloc[-12]),'month_of_year':next_month.month})
    future=pd.DataFrame(predictions);future['predicted_accidents']=np.maximum(0,model.predict(future[feats]));future['forecast_month']=str(next_month)
    future.sort_values('predicted_accidents',ascending=False).to_csv(OUT/'next_month_hotspot_ranking.csv',index=False)
    top=future.nlargest(15,'predicted_accidents');plt.figure(figsize=(10,5));plt.barh([f'{r.lat:.1f}, {r.lon:.1f}' for r in top.iloc[::-1].itertuples()],top.iloc[::-1]['predicted_accidents']);plt.xlabel('Predicted reported accidents next month');plt.tight_layout();plt.savefig(OUT/'predicted_hotspot_ranking.png',dpi=140);plt.close()
    (OUT/'HOTSPOT_INTERPRETATION.txt').write_text('Predicted future reported accident counts for 0.1-degree cells; not per-vehicle risk. Only 100 historically busiest cells are considered. Cell sizes vary geographically. Historical data cannot establish current risk. Predictions are exploratory and must not be used operationally.\n')

def main():
    save_json('run_environment.json',{'python':sys.version,'platform':platform.platform(),'pandas':pd.__version__,'numpy':np.__version__,'sklearn':sklearn.__version__,'seed':SEED,'sample_cap':MAX_SAMPLE})
    sample,monthly,geo=prepare()
    classify(sample)
    zone_hotspots(geo)
    national_lstm(monthly)
    log('SUCCESS. Inspect outputs in '+str(OUT))

if __name__=='__main__':main()
