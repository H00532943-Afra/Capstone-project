"""Chronological regression + conservative underperformance classification."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier
from sklearn.metrics import mean_absolute_error,mean_squared_error,precision_score,recall_score,f1_score,confusion_matrix,accuracy_score
from data_utils import FEATURES, feature_frame, latest_input

@dataclass
class Results:
    train:pd.DataFrame
    test:pd.DataFrame
    forecast_model:object
    classifier:object
    forecast_method:str
    regression:dict
    classification:dict
    predictions:pd.DataFrame
    next_date:object
    next_energy:float
    next_probability:float|None
    positive_train:int
    positive_test:int


def train_and_evaluate(df):
    data=feature_frame(df)
    data=data.dropna(subset=['production_kwh','underperformance']).reset_index(drop=True)
    if len(data)<50: raise ValueError('At least 50 consecutive feature-complete dates are needed to train and evaluate.')
    cut=int(len(data)*.8)
    train,test=data.iloc[:cut].copy(),data.iloc[cut:].copy()
    x_train=train[FEATURES].astype(float); x_test=test[FEATURES].astype(float)
    y_train=train.production_kwh; y_test=test.production_kwh
    rf=RandomForestRegressor(n_estimators=130,max_depth=8,min_samples_leaf=3,random_state=4913,n_jobs=-1)
    rf.fit(x_train,y_train)
    pred_rf=rf.predict(x_test)
    pred_baseline=test.mean7.to_numpy(float)
    def metrics(y,p):
        nonzero=np.asarray(y)>0
        return {'MAE (kWh)':round(float(mean_absolute_error(y,p)),2),'RMSE (kWh)':round(float(np.sqrt(mean_squared_error(y,p))),2),'MAPE (%)':round(float(np.mean(np.abs((np.asarray(y)[nonzero]-np.asarray(p)[nonzero])/np.asarray(y)[nonzero]))*100),2) if nonzero.any() else None}
    rm={'Random Forest':metrics(y_test,pred_rf),'7-day Historical Average':metrics(y_test,pred_baseline)}
    method=min(rm,key=lambda m:rm[m]['MAE (kWh)'])
    forecast_pred=pred_rf if method=='Random Forest' else pred_baseline
    clf=None; classification={}; probabilities=np.full(len(test),np.nan)
    pos_tr=int(train.underperformance.sum());pos_te=int(test.underperformance.sum())
    if train.underperformance.nunique()>=2:
        clf=RandomForestClassifier(n_estimators=180,max_depth=6,min_samples_leaf=3,class_weight='balanced',random_state=4913,n_jobs=-1)
        clf.fit(x_train,train.underperformance.astype(int))
        probabilities=clf.predict_proba(x_test)[:,list(clf.classes_).index(1)]
        predicted=(probabilities>=.5).astype(int)
        real=test.underperformance.astype(int)
        classification={'accuracy':float(accuracy_score(real,predicted)), 'precision':float(precision_score(real,predicted,zero_division=0)),'recall':float(recall_score(real,predicted,zero_division=0)),'f1':float(f1_score(real,predicted,zero_division=0)),'confusion':confusion_matrix(real,predicted,labels=[0,1]).tolist()}
    pred=pd.DataFrame({'Date':test.date,'Actual kWh':y_test.to_numpy(),'Random Forest kWh':pred_rf,'Historical Average kWh':pred_baseline,'Selected Forecast kWh':forecast_pred,'Underperformance Actual':test.underperformance.astype(int).to_numpy(),'Underperformance Probability':probabilities})
    next_date,next_x=latest_input(df)
    if next_x.isna().any(axis=None):
        next_energy=float('nan');next_probability=None
    else:
        next_energy=float(rf.predict(next_x)[0]) if method=='Random Forest' else float(next_x.mean7.iloc[0])
        next_probability=float(clf.predict_proba(next_x)[0,list(clf.classes_).index(1)]) if clf is not None else None
    return Results(train,test,rf,clf,method,rm,classification,pred,next_date,next_energy,next_probability,pos_tr,pos_te)
