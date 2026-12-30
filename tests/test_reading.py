import unittest
import reading as r


class Reading(unittest.TestCase):
    def test_labels(self):
        for n, expected in [(21,"٢١"),(37,"٣٧")]:
            self.assertEqual(r.arabic_title(f"ar_{n}_Fatawa_Ibn_Taymiyyah"),
                             "مجموع الفتاوى لابن تيمية · المجلد " + expected)
        self.assertEqual(r.arabic_title("Book A"),"Book A")

    def test_no_guessing(self):
        page = {"page":103}
        source = {"digest":r.DIGEST}
        self.assertIsNone(r.note("صلاة المسافر",page,{"digest":"unknown"}))
        self.assertIsNone(r.note("صلاة المسافر",{"page":104},source))
        self.assertIsNone(r.note("صلاة المسافر الجمعة",page,source))
        self.assertIn("جمهور",r.note("صلاة المسافر",page,source)[1])

    def test_context(self):
        text = "مقدمة " * 100 + "فَإِنْ قِيلَ ما الحكم هنا ما لم يحصل هذا الأمر"
        part = r.snippet("الحكم",text)
        self.assertTrue(text.endswith(part[2:]))
        self.assertEqual([a for a,b in r.guide(part)][:2],["فَإِنْ قِيلَ","ما لم"])
        self.assertFalse(r.snippet("الصلاة","abc "*30+" الصلاة"))
        self.assertFalse(r.guide("المسافر"))

    def test_other_topics(self):
        for query in ("ما حكم زكاة الفطر؟", "الوضوء", "الصيام", "التوبة", "صلاه الاستخاره", "بر الوالدين"):
            self.assertTrue(r.matches(query),query)
        for query in ("زكاة الفطر نقدا", "نية الصيام للمريض", "الوضوء بماء البحر", "صلاة المسافر الجمعة"):
            self.assertFalse(r.matches(query),query)
        for note in r.NOTES:
            self.assertIn(note,r.matches(note["question"]))
            self.assertFalse(r.detail(note["question"],{"page":note["page"]},{"digest":"other"}))

    def test_preserve_text(self):
        text = "فَإِنْ قِيلَ لا يلزمه ذلك، لم يجب عليه شيء."
        parts = r.annotated(text)
        self.assertEqual("".join(x for x,_ in parts),text)
        self.assertNotIn(("يلزمه","يجب عليه"),parts)
        self.assertNotIn(("يجب عليه","عليه أن يفعل ذلك"),parts)
        self.assertIn(("لا يلزمه","ليس واجبًا عليه"),parts)
