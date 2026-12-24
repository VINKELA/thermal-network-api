import unittest
import numpy as np
from api.utils.break_even import validate_options
from api.utils.demand_sizing import demand_sizing_analysis


class DemandSizingTests(unittest.TestCase):
    def options(self, **kwargs):
        return validate_options(dict(maximum_length_m=100, selected_length_m=100,
            loss_coefficient=0, **kwargs))

    def test_peak_pipe_serves_every_hour_and_hp_balances_load_only_above_cap(self):
        load=np.array([10.,10.,20.,100.])
        result=demand_sizing_analysis(load,self.options())
        rows={r['key']:r for r in result['selected']}
        self.assertTrue(rows['peak']['feasible'])
        self.assertLessEqual(rows['average']['diameter_mm'],rows['peak']['diameter_mm'])
        hourly=result['hourly']
        direct=np.array(hourly['direct_hp_case_kw']);hp=np.array(hourly['hp_output_kw'])
        np.testing.assert_allclose(direct+hp,load)
        np.testing.assert_allclose(hp,np.maximum(load-hourly['trunk_capacity_kw'],0))
        self.assertAlmostEqual(rows['hp']['annual_hp_kwh'],float(hp.sum()/3))
        self.assertAlmostEqual(rows['hp']['annual_source_kwh'],float(direct.sum()))
        self.assertAlmostEqual(rows['hp']['hp_capacity_kw'],float(hp.max()))
        self.assertTrue(rows['hp']['feasible'])
        self.assertEqual(rows['hp']['unmet_kwh'],0)

    def test_flat_load_needs_no_peak_hp_or_fixed_hp_capital(self):
        result=demand_sizing_analysis(np.full(4,50.),self.options())
        rows={r['key']:r for r in result['selected']}
        self.assertEqual(rows['average']['diameter_mm'],rows['peak']['diameter_mm'])
        self.assertEqual(rows['hp']['hp_hours'],0)
        self.assertEqual(rows['hp']['components']['node_capex'],0)
        self.assertAlmostEqual(rows['hp']['npc'],rows['peak']['npc'])

    def test_boilers_are_sized_for_average_or_peak_and_fuel_is_not_double_counted(self):
        load=np.array([10.,20.,30.,100.])
        result=demand_sizing_analysis(load,self.options())
        rows={r['key']:r for r in result['selected']}
        self.assertAlmostEqual(rows['peak']['boiler_capacity_kw'],100)
        for key in ('average','hp','tes'):
            self.assertAlmostEqual(rows[key]['boiler_capacity_kw'],40)
            self.assertAlmostEqual(rows[key]['trunk_capacity_kw'],40)
            self.assertLessEqual(rows[key]['annual_source_kwh'],40*len(load)+1e-6)
        self.assertNotIn('source_heat_pv',rows['hp']['components'])
        self.assertIn('boiler_fuel_pv',rows['hp']['components'])
        self.assertAlmostEqual(rows['hp']['annual_boiler_fuel_kwh'],rows['hp']['annual_source_kwh']/.9)
        self.assertAlmostEqual(rows['hp']['boiler_capex'],10000+200*40)
        for row in rows.values():
            self.assertAlmostEqual(row['npc'],sum(row['components'].values()))

    def test_exact_mean_boiler_cannot_cover_storage_losses_when_shifting_heat(self):
        result=demand_sizing_analysis(np.array([20.,60.]*12),self.options())
        rows={r['key']:r for r in result['selected']}
        self.assertFalse(rows['tes']['feasible'])
        self.assertGreater(rows['tes']['unmet_kwh'],0)

    def test_no_storage_never_gets_free_backup_and_failures_are_excluded(self):
        result=demand_sizing_analysis(np.array([1.,1.,1.,300.]),self.options(
            tes_capacity_kwh=0,tes_charge_kw=0,tes_discharge_kw=0))
        rows={r['key']:r for r in result['selected']}
        self.assertFalse(rows['tes']['feasible'])
        self.assertGreater(rows['tes']['unmet_kwh'],0)
        self.assertGreater(rows['average']['unmet_kwh'],0)
        self.assertNotIn(result['winner'],('tes','average'))

    def test_sizing_does_not_depend_on_manually_selected_original_diameters(self):
        load=np.array([5.,30.,200.])
        a=demand_sizing_analysis(load,self.options(small_diameter_mm=50,large_diameter_mm=80))
        b=demand_sizing_analysis(load,self.options(small_diameter_mm=200,large_diameter_mm=400))
        for key in a['curves']:
            self.assertEqual(a['curves'][key],b['curves'][key])


if __name__=='__main__':unittest.main()
