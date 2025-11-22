import numpy as np

from app.utils.model import convert_input, get_interpretation


def test_convert_input_shape_and_values():
    class Dummy:
        age = 1
        sex = 0
        bmi = 2
        bp = 3
        s1 = 4
        s2 = 5
        s3 = 6
        s4 = 7
        s5 = 8
        s6 = 9

    patient = Dummy()
    arr = convert_input(patient)
    assert isinstance(arr, np.ndarray)
    assert arr.shape == (1, 10)
    assert arr[0, 0] == 1


def test_get_interpretation_boundaries():
    assert get_interpretation(50) == "Below average progression"
    assert get_interpretation(120) == "Average progression"
    assert get_interpretation(200) == "Above average progression"
