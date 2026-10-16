import math

from btcmr.regime.vol_label import vol_label, vol_line


def test_g3_is_g1_or_g2():
    assert vol_label(0.7, 1.0)["g3"] and vol_label(0.7, 1.0)["g1"]
    assert vol_label(0.3, 1.6)["g3"] and vol_label(0.3, 1.6)["g2"]
    assert not vol_label(0.59, 1.49)["g3"]
    assert vol_label(0.6, 1.5) == {"g1": True, "g2": True, "g3": True, "adr_so_far": 0.6,
                                    "adr_prev": 1.5}  # fmt: skip


def test_missing_values_never_switch_it_on():
    v = vol_label(math.nan, None)
    assert not v["g3"] and v["adr_so_far"] is None
    assert vol_line(v).startswith("G3 tắt")
