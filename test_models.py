import io,unittest,zipfile
import numpy as np
import pandas as pd
from data_utils import synthetic_data,load_zip,feature_frame,latest_input
from models import train_and_evaluate
class ModelsTest(unittest.TestCase):
    def test_demo_runs_and_has_both_labels(self):
        df=synthetic_data();self.assertEqual(len(df),420)
        result=train_and_evaluate(df)
        self.assertGreater(len(result.test),0)
        self.assertIn('Random Forest',result.regression)
        self.assertGreater(result.positive_train,0)
        self.assertIsNotNone(result.classifier)
    def test_missing_day_breaks_lags(self):
        df=synthetic_data().drop(index=[200]).reset_index(drop=True)
        d=feature_frame(df)
        target=synthetic_data().date.iloc[201]
        self.assertFalse((d.date==target).any())
    def test_no_same_day_target_in_feature(self):
        df=synthetic_data();a=feature_frame(df)
        changed=df.copy();changed.loc[200,'production_kwh']=0
        b=feature_frame(changed)
        # Feature row for date 200 uses previous dates, so changing today's label/actual cannot change its feature columns
        from data_utils import FEATURES
        np.testing.assert_allclose(a.loc[a.date==df.date.iloc[200],FEATURES].to_numpy(dtype=float),b.loc[b.date==df.date.iloc[200],FEATURES].to_numpy(dtype=float))
    def test_zip_filters_to_academic_city(self):
        csv='System\tProduction [kWh]\tSimulation [kWh]\tSensor irradiation [Wh/m²]\tAvailability [%%]\tPR [%%]\n'
        for i in range(35):
            pass
        raw=io.BytesIO()
        with zipfile.ZipFile(raw,'w') as z:
            for dt in pd.date_range('2026-01-01',periods=35):
                data=csv+'UAE0140 | HCT - Dubai Academic City Campus\t1000\t1200\t2300\t99\t80\nUAE0141 | HCT - Dubai Al Nahda Campus\t9999\t9999\t9999\t99\t80\n'
                z.writestr('performanceOverview_'+dt.strftime('%Y-%m-%d')+'.csv',data)
        out,issues=load_zip(raw.getvalue())
        self.assertEqual(len(out),35)
        self.assertTrue((out.production_kwh==1000).all())
    def test_next_date_is_after_last_observation(self):
        df=synthetic_data();dt,row=latest_input(df)
        self.assertEqual(dt,df.date.max()+pd.Timedelta(days=1))
        self.assertFalse(row.isna().any(axis=None))
if __name__=='__main__':unittest.main()
