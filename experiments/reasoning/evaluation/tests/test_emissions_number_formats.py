"""Source notation regressions; scale and unsupported claims must remain distinct."""
import unittest
from experiments.reasoning.evaluation import sustainability_emissions_inventory as ev

class TestSourceNumberFormats(unittest.TestCase):
    def matches(self, a, b):
        c=ev.compare_numbers(a,b)
        self.assertEqual((c['tp'],c['fp'],c['fn']),(1,0,0),c)

    def test_indian_grouping(self):
        self.matches('22,95,431 Metric tonnes of CO2 equivalent','2295431 tCO2e')
        self.matches('22,95,431.50 tCO2e','2295431.50 tCO2e')
        self.assertTrue(ev.parse_number_field('2,295,43 tCO2e')[1])

    def test_mega_and_metric_tons_are_distinct(self):
        self.matches('37.5 Mt CO2 eq','37.5 million tonnes CO2e')
        self.matches('37.5 MT CO2e','37.5 metric tons CO2e')
        self.assertFalse(ev.compare_numbers('37.5 Mt CO2e','37.5 MT CO2e')['exact'])

    def test_scale_spellings(self):
        for a,b in [('1.7 Metric kiloton CO2eq','1.7 thousand tCO2e'),('0.11 kt CO2e','0.11 thousand tCO2e'),('11.745 mln tons CO2-eq','11.745 million tCO2e'),('28.2 millions metric tons CO2e','28.2 million tCO2e'),('2.8 000s tonnes CO2e','2.8 thousand tCO2e')]:
            with self.subTest(a=a): self.matches(a,b)
        self.matches('1000 tonnes CO2e','1,000 tCO2e')
        self.assertFalse(ev.compare_numbers('2.8 tonnes CO2e','2.8 000s tonnes CO2e')['exact'])
        self.assertFalse(ev.compare_numbers('1700 tCO2e','1.7 Metric kiloton CO2eq')['exact'])

    def test_source_unit_spellings(self):
        self.matches('3491 te CO2','3491 tonnes CO2')
        self.matches('54,281 t. CO2','54281 tonnes CO2')
        self.matches('139,608 tonnes','139608 metric tons')
        self.assertFalse(ev.compare_numbers('139608 tonnes CO2e','139608 tonnes')['exact'])
        for value in ('1 tonne/person','10 tonnes per year','29 million','20'):
            with self.subTest(value=value): self.assertTrue(ev.parse_number_field(value)[1])

    def test_decimal_dot_not_globally_a_thousands_separator(self):
        self.assertEqual(ev.parse_number_field('216.836 tonnes')[0][0]['value'],'216.836')
        self.assertFalse(ev.compare_numbers('216.836 tonnes','216836 tonnes')['exact'])

if __name__=='__main__':unittest.main()
