"""RBDR + EPT fitness model, 24 h, 1 h step (fixed model of the project).

The only decision variable is EPT, the electricity price threshold used by the
rule-based demand response (RBDR) strategy:

  * discharge state  : tariff > EPT and load > PV -> the battery supplies the
                       net load (Eq. 2-4 of the paper),
  * charge state 1   : tariff <= EPT -> PV and the grid charge the battery
                       (Eq. 5-10),
  * charge state 2   : tariff > EPT and PV > load -> surplus PV charges it,
  * constraint check : power limits, 20-90 % SoC and SoC_f = SoC_i
                       (Eq. 13-15), penalised with 1e6 per unit of violation,
  * objective        : daily energy consumption cost ECC, imports priced at the
                       hourly tariff and exports not credited (Eq. 18).
"""
import json
from pathlib import Path

import numpy as np

DATA = json.load(open(Path(__file__).resolve().parent / 'data.json'))
SEASONS = ['autumn', 'winter', 'summer', 'spring']
CAP = 600.0      # battery capacity, kWh
PBMAX = 150.0    # battery power limit, kW
SOC0 = 50.0      # initial and final state of charge, %
SOCL = 20.0
SOCU = 90.0
PENALTY = 1e6
EXPORT_CREDIT = False   # exports earn nothing: EC = max(Pg, 0) * PR

PAPER = {'autumn': (3954.17, 7.3166), 'winter': (1897.40, 7.0423),
         'summer': (4718.79, 8.1729), 'spring': (2226.03, 6.9894)}


class Season:
    def __init__(self, name):
        d = DATA[name]
        self.name = name
        self.price = np.array(d['price'], float)
        self.load = np.array(d['load'], float)
        self.pv = np.array(d['pv'], float)
        self.lo = float(self.price.min())
        self.hi = float(self.price.max())


def simulate(S, ept, detail=False):
    pr, Pd, Ppv = S.price, S.load, S.pv
    T = pr.size
    td = (pr > ept) & (Pd > Ppv)                 # discharging hours
    tc1 = (pr <= ept)                            # charging state 1
    tc2 = (pr > ept) & (Ppv > Pd)                # charging state 2 (PV surplus)
    Pbd = np.where(td, Pd - Ppv, 0.0)            # Eq 2
    Ebd = Pbd.sum()
    Ebc = Ebd                                    # Eq 3-4
    Ppvc = np.where(tc1, Ppv, 0.0) + np.where(tc2, Ppv - Pd, 0.0)   # Eq 5
    Epvc = Ppvc.sum()                            # Eq 6
    Pgc = np.where(tc1, PBMAX, 0.0)              # Eq 8
    Egc = Pgc.sum()                              # Eq 9
    charge = np.zeros(T)
    if Ebc <= 1e-9:
        pass
    elif Epvc <= Ebc:                            # rules 2 and 4
        Cg = (Ebc - Epvc) / Egc if Egc > 0 else 0.0
        charge = Ppvc + Cg * Pgc                 # Eq 10
    else:                                        # rules 3 and 5
        Cpv = Ebc / Epvc                         # Eq 7
        charge = Cpv * Ppvc

    # constraint violations (Eq 13-15)
    viol = 0.0
    if Epvc + Egc < Ebc - 1e-9:
        viol += Ebc - Epvc - Egc                 # Eq 15
    viol += np.maximum(charge - PBMAX, 0).sum()
    viol += np.maximum(Pbd - PBMAX, 0).sum()     # Eq 14
    soc = np.zeros(T + 1)
    soc[0] = SOC0
    for t in range(T):
        soc[t + 1] = soc[t] + (charge[t] - Pbd[t]) / CAP * 100.0
    soc_v = (np.maximum(soc[1:] - SOCU, 0).sum()
             + np.maximum(SOCL - soc[1:], 0).sum())
    viol += soc_v
    viol += abs(soc[-1] - SOC0)                  # SoC_f = SoC_i
    soc_v = soc_v + abs(soc[-1] - SOC0)

    Pb = Pbd - charge                            # + discharge, - charge
    Pg = Pd - Ppv - Pb                           # Eq 12 (+ import, - export)
    EC = Pg * pr if EXPORT_CREDIT else np.maximum(Pg, 0) * pr   # Eq 18
    cost = float(EC.sum())

    if not detail:
        return cost + PENALTY * viol

    peak = pr > ept
    return dict(cost=cost, viol=float(viol), soc=soc, Pb=Pb, Pg=Pg, EC=EC,
                pdis=Pbd, pchg=charge, soc_viol=float(soc_v),
                peak_import=float(np.maximum(Pg[peak], 0).sum()) if peak.any() else 0.0,
                peak_import_max=float(np.maximum(Pg[peak], 0).max()) if peak.any() else 0.0,
                peak_import_any_hour=float(np.maximum(Pg, 0).max()))
