from pystamps.measurement import local_gauge, local_consolidate

def test_gauge():
    local_gauge.selftest()

def test_consolidate():
    local_consolidate.selftest()
