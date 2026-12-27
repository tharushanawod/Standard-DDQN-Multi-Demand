"""Fixed, reproducible transformations of the 24 bundled Mandl matrices."""
import hashlib
import json
from transit_rl.evaluation import create_scenarios

# Destinations attract more demand in the morning, then generate more in the evening.
# Each tuple specifies stops, additional relative weight and total volume factor.
TRAIN = {
    "shift_A": ((1, 2), .50, 1.00),
    "shift_B": ((4, 5, 12), .60, 1.05),
    "shift_C": ((7, 9), .70, 1.00),
    "shift_D": ((10, 11), .45, 1.05),
    "shift_E": ((6, 8, 13), .60, 1.15),
}
VALID = {"val_shift": ((2, 7, 11), .55, 1.03)}
TEST = {"test_shift": ((1, 9, 12), .65, 1.08)}


def redistribute(day, stops, boost, factor):
    result = []
    for hour, od in enumerate(day):
        if 6 <= hour <= 10:
            attraction = lambda i, j: int(j in stops)
        elif 15 <= hour <= 19:
            attraction = lambda i, j: int(i in stops)
        else:
            attraction = lambda i, j: (int(i in stops) + int(j in stops)) / 2
        weights = {(i,j): v*(1 + boost*attraction(i,j)) for (i,j),v in od.items()}
        total = round(sum(od.values()) * factor)
        scale = total / (sum(weights.values()) or 1)
        raw = {k:v*scale for k,v in weights.items()}
        rounded = {k:int(v) for k,v in raw.items()}
        order = sorted(raw, key=lambda k: (rounded[k]-raw[k], k))
        for k in order[:total-sum(rounded.values())]:
            rounded[k] += 1
        assert sum(rounded.values()) == total
        result.append(rounded)
    return result


def splits(day):
    def spatial(spec):
        return {name:redistribute(day,*args) for name,args in spec.items()}
    def scaled(f):
        return [{k:round(v*f) for k,v in od.items()} for od in day]
    return ({**create_scenarios(day), **spatial(TRAIN)},
            {"val_108": scaled(1.08), **spatial(VALID)},
            {"test_110": scaled(1.10), **spatial(TEST)})


def fingerprint(cases):
    return {name:hashlib.sha256(json.dumps([sorted(d.items()) for d in day]).encode()).hexdigest()
            for name,day in cases.items()}
