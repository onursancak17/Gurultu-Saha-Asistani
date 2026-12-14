import unittest
from guide_assessment import (BANDS, tonal_analysis, tonal_correction, pure_source,
                              impulse_correction, low_frequency_correction, energy_mean, energy_sum, spectrum_consistency)

class GuideRules(unittest.TestCase):
    def test_thresholds_and_both_neighbours(self):
        for hz, threshold in [(25,15),(125,15),(160,8),(400,8),(500,5),(10000,5)]:
            for extra, status in [(0.1,"Tonal"),(0,"Eşik — uzman kontrolü"),(-0.1,"Tonal değil")]:
                levels=dict.fromkeys(BANDS,40.0)
                levels[hz]=40+threshold+extra
                row=next(r for r in tonal_analysis(levels) if r["Hz"]==hz)
                self.assertEqual(row["Sonuç"],status)
            levels=dict.fromkeys(BANDS,40.0)
            levels[hz]=40+threshold+2
            levels[BANDS[BANDS.index(hz)+1]]=levels[hz]-1
            self.assertEqual(next(r for r in tonal_analysis(levels) if r["Hz"]==hz)["Sonuç"],"Tonal değil")

    def test_multiple_tones_and_missing(self):
        levels=dict.fromkeys(BANDS,40.0)
        levels[63]=57
        levels[1000]=48
        self.assertEqual(tonal_correction(tonal_analysis(levels)),6)
        self.assertIsNone(tonal_correction(tonal_analysis({1000:60})))
        self.assertEqual(tonal_correction(tonal_analysis(dict.fromkeys(BANDS,40))),0)

    def test_background(self):
        self.assertIsNone(pure_source(60,57.1))
        self.assertAlmostEqual(pure_source(75,66),74.4156,places=3)
        self.assertEqual(pure_source(70,60),70)
        self.assertAlmostEqual(pure_source(63,60),59.9794,places=3)

    def test_impulse(self):
        self.assertEqual(impulse_correction(94,86),5)
        self.assertEqual(impulse_correction(86,82),2)
        self.assertEqual(impulse_correction(82,80),0)
        self.assertIsNone(impulse_correction(None,80))

    def test_low_frequency(self):
        self.assertEqual(low_frequency_correction(50,65,True),0)
        self.assertEqual(low_frequency_correction(50,65.1,True),5)
        self.assertEqual(low_frequency_correction(50,66,False),0)
        self.assertIsNone(low_frequency_correction(50,66,None))

class EnergyAndSimulationTests(unittest.TestCase):
    def test_energy(self):
        self.assertAlmostEqual(energy_sum([60,60]),63.0103,places=4)
        self.assertAlmostEqual(energy_mean([60,70]),67.4036,places=4)
        self.assertAlmostEqual(energy_mean([60,70],[9,1]),62.7875,places=4)
        self.assertIsNone(energy_mean([60,70],[1,0]))
        self.assertIsNone(energy_sum([60,None]))

    def test_consistency(self):
        from main import A_WEIGHT, C_WEIGHT, FREQUENCIES, average_centi, average_bands, Measurement, simulate, svl
        from datetime import datetime
        from random import Random
        for weighting in ("A","Z"):
            for variable in (False,True):
                config=Measurement("SIMTEST",datetime(2026,12,14,12),300,65,72,
                                   variable_spectrum=variable,spectrum_filter=weighting)
                data=simulate(config,Random(42))
                self.assertEqual(len(average_bands(data)),31)
                self.assertAlmostEqual(average_centi(data.a)/100,65,delta=0.02)
                self.assertAlmostEqual(average_centi(data.c)/100,72,delta=0.02)
                diagnostic=spectrum_consistency([v/100 for v in average_bands(data)],
                  A_WEIGHT,C_WEIGHT,weighting,65,72,censored=bool(data.octave_floor))
                self.assertIsNotNone(diagnostic)
                if not data.octave_floor:
                    self.assertLess(abs(diagnostic["A farkı"]),0.1)
                    self.assertLess(abs(diagnostic["C farkı"]),0.1)
                payload=svl(config,data)
                self.assertTrue(payload.startswith(b"SvanPC"))
                self.assertIn(b"SIMULATION - TRAINING / SOFTWARE TEST ONLY",payload)

    def test_period_boundaries(self):
        from main import Measurement,music_period_windows
        from datetime import datetime
        config=Measurement("SIMTEST",datetime(2026,12,14,18,59,30),60,65,72)
        windows=list(music_period_windows(config))
        self.assertEqual([(p,l,e-s) for p,l,_,s,e in windows],
                         [("Gündüz",60,30),("Akşam",55,30)])

if __name__=="__main__":
    unittest.main()
