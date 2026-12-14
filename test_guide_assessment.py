import unittest
from guide_assessment import (BANDS, tonal_analysis, tonal_correction, pure_source,
                              impulse_correction, low_frequency_correction)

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

if __name__=="__main__":
    unittest.main()
