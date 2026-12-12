import unittest

import numpy as np
import pandas as pd
from pydantic import ValidationError

from bank_reco.api import Profile
from bank_reco.data import parse_product_flags
from bank_reco.features import MISSING_CATEGORY, clean_category


class ValidationTests(unittest.TestCase):
    def test_missing_categories(self):
        source = pd.Series([None, np.nan, pd.NA, " ", " A "], dtype=object)
        self.assertEqual(clean_category(source).tolist(), [MISSING_CATEGORY] * 4 + ["A"])

    def test_binary_flags_and_missing_values(self):
        source = pd.Series(["0", " 1.0 ", None, "", " "], name="ind_nomina_ult1")
        flags = parse_product_flags(source)
        self.assertEqual(flags.tolist(), [0, 1, -1, -1, -1])

    def test_invalid_product_flags(self):
        for value in ("2", "-1", "0.5", "ошибка"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "ind_nomina_ult1"):
                parse_product_flags(pd.Series([value], name="ind_nomina_ult1"))

    def test_tenure_accepts_integers_and_floats(self):
        for value in (0, 12, 12.5):
            with self.subTest(value=value):
                result = Profile(antiguedad=value).antiguedad
                self.assertEqual(result, value)
                self.assertIs(type(result), type(value))

    def test_tenure_rejects_invalid_values(self):
        for value in ("12", True, -1, -0.5, float("inf")):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                Profile.model_validate({"antiguedad": value})
