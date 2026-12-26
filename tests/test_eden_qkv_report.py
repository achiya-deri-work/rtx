import pytest

from benchmarks.report_eden_qkv import effects


def test_balanced_orders_and_interactions():
    values = {"native": 2, "q": 3, "k": 4, "v": 5, "qk": 7, "qv": 6, "kv": 7, "qkv": 16}
    # Main effects 1,2,3. Q×K contributes 2 and Q×K×V contributes 6.
    e = effects(values, "qkv", "native")
    assert e["interaction_qk"] == 2
    assert e["interaction_qkv"] == 6
    assert (e["q"], e["k"], e["v"]) == (4, 5, 5)
    assert e["q_min"] == 1 and e["q_max"] == 9
    assert e["total"] == 14


def test_operand_removal():
    e = effects({"decoded": 1, "x": 0.9, "w": 0.8, "xw": 0.5}, "xw", "decoded")
    assert e["x"] == pytest.approx(-0.2)
    assert e["w"] == pytest.approx(-0.3)
    with pytest.raises(ValueError):
        effects({"decoded": 1, "x": 0.9, "w": 0.8}, "xw", "decoded")
