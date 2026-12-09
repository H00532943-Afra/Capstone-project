import unittest
import numpy as np
from data_utils import synthetic_data, latest_input
from models import train_and_evaluate

class IntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = synthetic_data()
        cls.result = train_and_evaluate(cls.df)

    def test_sample_predictions_are_finite(self):
        _,x = latest_input(self.df)
        self.assertFalse(x.isna().any(axis=None))
        forecast=float(self.result.forecast_model.predict(x)[0])
        self.assertTrue(np.isfinite(forecast))
        self.assertGreaterEqual(forecast,0)

    def test_probability_is_bounded(self):
        self.assertIsNotNone(self.result.classifier)
        _,x=latest_input(self.df)
        probs=self.result.classifier.predict_proba(x)
        self.assertAlmostEqual(float(probs.sum(axis=1)[0]),1.0,places=6)
        self.assertGreaterEqual(float(probs.min()),0.)
        self.assertLessEqual(float(probs.max()),1.)

    def test_test_period_is_later_than_training(self):
        self.assertLess(self.result.train.date.max(),self.result.test.date.min())

    def test_all_displayed_methods_are_evaluated(self):
        self.assertIn(self.result.forecast_method,self.result.regression)
        self.assertIn('Random Forest',self.result.regression)
        self.assertIn('7-day Historical Average',self.result.regression)

if __name__=='__main__':unittest.main()
