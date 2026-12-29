import unittest
from unittest.mock import patch

import originals


class OriginalsTests(unittest.TestCase):
    def test_match_real_ocr(self):
        self.assertEqual(len(originals.pages()), 400)
        self.assertEqual(originals.suggest(
            "ن صلاه المسافر من جنس De القيم فانه قد سلم جاهير Lidl ان بعلي هذا خلف هذا .كنا يصلي الظهر خلف من يصلي ad وليس هذا كن صل الظهر قضاء خلف من يصلي"), 103)
        self.assertEqual(originals.suggest("هل لمسافه القصر قدر جدود عن الشارع صلي الله عليه وسل فاحاب السنه ان يقصر المسافر الصلاه"), 10)

    def test_no_weak_match(self):
        self.assertIsNone(originals.suggest("صلاة المسافر"))
        self.assertIsNone(originals.suggest("البحر الجبل السماء المصباح الشرفة الغرفة المكتب الكرسي السقف الباب الخشب"))
        text = "صلاة المسافر في سفره له قصر الصلاة بين الظهر والعصر"
        pairs = originals.signature(text)
        with patch("originals.pages", return_value=[pairs, set(), pairs]):
            self.assertIsNone(originals.suggest(text))

    def test_titles(self):
        with patch("originals.catalog", return_value={"تفسير ابن كثير":"abc", "book":"x"}):
            self.assertEqual(originals.lookup("Book.pdf"), "x")
            self.assertEqual(originals.lookup("تفسير ابن كثير 1"), "abc")
            self.assertIsNone(originals.lookup("../../secrets.pdf"))
