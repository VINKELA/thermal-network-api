"""Load-derived sizing; direct 80/50-style trunk with independent peak-only HP."""
import math
import numpy as np
from .break_even import evaluate, prepare_strategies, storage_dispatch, asset_cost


def demand_sizing_analysis(load, options, residual=False, progress=lambda message: None):
    load = np.asarray(load, dtype=float)
    average, peak = float(np.mean(load)), float(np.max(load))
    mean_target = average * options['average_sizing_factor']
    # A short zero-node case is sufficient for sizing pressure and velocity.
    base = dict(key='sizing', label='Sizing', diameter_mm=50,
        supply=options['supply_c'], ret=options['return_c'], profile=np.array([0.]),
        hp_kwh=0., aux_kwh=0., node_capex=0., node_life=options['hp_life'],
        node_om=options['hp_om'], physical_ok=True, node_reason='')

    def probe(diameter, heat, length, settings=options):
        return evaluate(dict(base, diameter_mm=diameter, profile=np.array([heat])), length, settings)

    step = options['sizing_diameter_step_mm']
    low_index, high_index = math.ceil(10 / step), math.floor(3000 / step)
    design_options = dict(options, max_velocity=min(options['max_velocity'], options['sizing_velocity_target']))

    def diameter_for(demand, length):
        lo, hi = low_index, high_index
        if not probe(hi * step, demand, length, design_options)['feasible']:
            return None
        while lo < hi:
            mid = (lo + hi) // 2
            if probe(mid * step, demand, length, design_options)['feasible']:
                hi = mid
            else:
                lo = mid + 1
        return float(lo * step)

    def delivery_capacity(diameter, length):
        if not probe(diameter, 0, length)['feasible']:
            return 0.
        lo, hi = 0., max(1., peak)
        for _ in range(40):
            if not probe(diameter, hi, length)['feasible']:
                break
            hi *= 2
        else:
            raise ValueError('Could not bracket trunk delivery capacity.')
        for _ in range(38):
            mid = (lo + hi) / 2
            if probe(diameter, mid, length)['feasible']:
                lo = mid
            else:
                hi = mid
        return lo

    labels = dict(peak='Peak pipe + peak boiler', average='Average pipe + average boiler',
        hp='Average pipe + average boiler + peak HP', tes='Average pipe + average boiler + TES')
    pv_factor = sum((1 + options['discount_rate']) ** -year for year in range(1, options['years'] + 1))
    lengths = sorted(set(np.linspace(0, options['maximum_length_m'], 81).tolist()
                         + [float(options['selected_length_m'])]))
    curves = {k: [] for k in labels}
    selected = []
    selected_hourly = None
    for index, length in enumerate(lengths):
        if index % 8 == 0:
            progress(f'Sizing average/peak alternatives: distance {index + 1} of {len(lengths)}')
        avg_d, peak_d = diameter_for(mean_target, length), diameter_for(peak, length)
        if avg_d is None or peak_d is None:
            for key in labels:
                curves[key].append(dict(length_m=length, npc=None, feasible=False, service_feasible=False,
                    diameter_mm=None, reasons=['No diameter up to 3000 mm satisfies the sizing criteria.']))
            continue
        pipe_cap = delivery_capacity(avg_d, length)
        loss_kw = options['loss_coefficient'] * length * (
            options['supply_c'] + options['return_c'] - 2 * options['ground_c']) / 1000
        average_boiler_kw, peak_boiler_kw = mean_target + loss_kw, peak + loss_kw
        # Boiler output includes warm-trunk losses; only the remaining heat reaches the node.
        cap = min(pipe_cap, max(0., average_boiler_kw - loss_kw))
        direct = np.minimum(load, cap)
        deficit = np.maximum(0., load - direct)
        hp_output = deficit
        hp_peak = float(np.max(hp_output))
        cop = options['peak_assist_cop']
        tes_options = dict(options, tes_delivery_cap_kw=cap)
        storage = storage_dispatch(load, tes_options)
        # Existing volume and installed transfer-equipment cost functions are reused.
        tes_case = prepare_strategies(np.array([0.]), tes_options)[0]['tes']
        tes_case.update(profile=storage['profile'], physical_ok=storage['feasible'],
            node_reason=f"Storage cannot serve the full year: {storage['unmet_kwh']:.1f} kWh unmet.",
            aux_kwh=float(np.count_nonzero(storage['charges'] + storage['discharges'] > 1e-8)) * options['tes_aux_kw'])
        cases = {
            'peak': dict(base, profile=load, diameter_mm=peak_d),
            'average': dict(base, profile=direct, diameter_mm=avg_d),
            'hp': dict(base, profile=direct, diameter_mm=avg_d,
                hp_kwh=float(np.sum(hp_output) / cop),
                node_capex=options['hp_fixed_cost'] + options['hp_cost_per_kw'] * hp_peak if hp_peak > 1e-6 else 0.),
            'tes': dict(tes_case, diameter_mm=avg_d),
        }
        rows = []
        for key, case in cases.items():
            case.update(key=key, label=labels[key])
            row = evaluate(case, length, options, residual)
            boiler_kw = peak_boiler_kw if key == 'peak' else average_boiler_kw
            boiler_capex = options['boiler_fixed_cost'] + options['boiler_cost_per_kw'] * boiler_kw
            boiler_asset = asset_cost(boiler_capex, options['boiler_life'], options['boiler_om'], options, residual)
            fuel_kwh = row['annual_source_kwh'] / options['boiler_efficiency']
            annual_fuel_cost = fuel_kwh * options['boiler_fuel_price']
            old_source_pv = row['components'].pop('source_heat_pv')
            row['components'].update(boiler_capex=boiler_capex, boiler_fuel_pv=annual_fuel_cost * pv_factor)
            row['components']['maintenance_pv'] += boiler_asset['maintenance_pv']
            row['components']['replacements_pv'] += boiler_asset['replacement_pv']
            row['components']['residual_credit_pv'] -= boiler_asset['residual_pv']
            row['npc'] = sum(row['components'].values())
            row['annual_energy_cost'] += annual_fuel_cost - old_source_pv / pv_factor
            row.update(boiler_capacity_kw=boiler_kw, boiler_capex=boiler_capex,
                boiler_asset_pv=boiler_asset['total'], annual_boiler_fuel_kwh=fuel_kwh,
                annual_boiler_fuel_cost=annual_fuel_cost, pipe_delivery_capacity_kw=pipe_cap)
            row.update(length_m=float(length), trunk_capacity_kw=cap,
                unmet_kwh=float(np.sum(deficit)) if key == 'average' else storage['unmet_kwh'] if key == 'tes' else 0.,
                hp_capacity_kw=hp_peak if key == 'hp' else 0.,
                hp_hours=int(np.count_nonzero(hp_output > 1e-6)) if key == 'hp' else 0,
                annual_hp_heat_kwh=float(np.sum(hp_output)) if key == 'hp' else 0.)
            if key == 'average' and row['unmet_kwh'] > 1e-5:
                row['feasible'] = False
                row['service_feasible'] = False
                row['reasons'].append('Average boiler/trunk cannot supply peak demand without assistance.')
            if key == 'tes' and float(np.max(deficit)) > options['tes_discharge_kw'] + 1e-6:
                row['reasons'].append('TES discharge power is below the peak heat shortfall.')
            row['npc_vs_peak'] = row['npc'] - rows[0]['npc'] if rows else 0.
            rows.append(row)
            curves[key].append({field: row[field] for field in (
                'length_m', 'npc', 'npc_vs_peak', 'feasible', 'service_feasible', 'diameter_mm',
                'unmet_kwh', 'trunk_capacity_kw', 'hp_capacity_kw', 'hp_hours', 'annual_hp_heat_kwh',
                'max_pressure_pa', 'max_velocity', 'reasons', 'boiler_capacity_kw', 'boiler_capex',
                'annual_boiler_fuel_kwh', 'pipe_delivery_capacity_kw')})
        if abs(length - options['selected_length_m']) < 1e-7:
            selected = rows
            selected_hourly = dict(load_kw=load.tolist(), direct_hp_case_kw=direct.tolist(),
                hp_output_kw=hp_output.tolist(), tes_trunk_kw=storage['profile'].tolist(),
                tes_soc_kwh=storage['states'], trunk_capacity_kw=cap,
                pipe_delivery_capacity_kw=pipe_cap, average_boiler_capacity_kw=average_boiler_kw,
                peak_boiler_capacity_kw=peak_boiler_kw)
    eligible = [r for r in selected if r['feasible']]
    return dict(version='load-derived-sizing-v2-boilers', labels=labels, curves=curves, selected=selected,
        hourly=selected_hourly, average_kw=average, average_design_kw=mean_target, peak_kw=peak,
        selected_length_m=options['selected_length_m'],
        winner=min(eligible, key=lambda r: r['npc'])['key'] if eligible else None,
        assumptions=[
            'At EACH route length, choose the smallest internal diameter from a 10–3000 mm grid satisfying the SAME sizing velocity target and operating pressure allowance; include both-leg heat losses. Diameters are study candidates, not a commercial pipe catalogue.',
            'Peak pipe is sized for the hourly profile maximum. Average pipe is sized for annual mean demand times the editable multiplier. Sizes are reselected at each distance; cost steps reflect diameter increments.',
            'All new alternatives use the baseline supply/return temperatures. Existing full-time low-temperature HP curves are separate and are not reused here.',
            'Peak case boiler thermal capacity equals peak load plus trunk losses. All average cases use a boiler sized to mean load times the average multiplier plus trunk losses. Delivered trunk capacity is the smaller of pipe capacity and boiler output after losses.',
            'Every case includes installed boiler cost, maintenance, replacements and optional residual credit. Boiler fuel equals generated heat divided by efficiency. Fuel price replaces the old source-heat tariff; it is not added on top.',
            'Independent-source HP supplies max(0, load minus allowable boiler/trunk delivery). It is OFF when direct delivery can meet demand, and sized for the largest residual at each distance. Its environmental/ground heat is not charged as boiler fuel.',
            'Peak HP COP and installed-cost coefficients are illustrative. External source collection, electrical connection upgrades and cold-weather capacity derating require calibration; choose coefficients that cover the intended installation.',
            'TES uses the same average pipe, usable energy, power limits, efficiencies, losses and cyclic annual operation. No unmet demand is silently assigned to a free backup heater.',
            'A boiler sized at exactly mean demand plus pipe losses leaves no annual energy for TES inefficiency or standing losses. Rounding the pipe diameter does not increase boiler capacity. Check unmet energy and vary the average multiplier.',
            'Only feasible full-demand designs are ranked. Infeasible-case cost values are diagnostics and are not comparable full-service alternatives.',
        ])
