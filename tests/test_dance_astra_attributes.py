"""Only mark the exact claim for checking. Never drop the interval."""

import copy
import unittest

from dance_pe import astra_attributes as attributes


class AttributeChecks(unittest.TestCase):
    def setUp(self):
        self.event = {
            "f": [7, 8],
            "text": "Hold two fingertips upright.",
            "uncertainty": "",
            "blind": [0],
        }
        self.notes = [
            {
                "f": [7, 8],
                "text": "Separate the fingertips.",
                "uncertain": "The exact raised digits are indistinct.",
            }
        ]

    def test_mark_new_precision(self):
        original = copy.deepcopy(self.event)
        issues = attributes.check(self.event, self.notes)
        self.assertEqual(issues[0]["phrase"], "two fingertips")
        self.assertEqual(issues[0]["caveats"][0]["watch_index"], 0)
        self.assertFalse(issues[0]["also_named_in_watch"])
        self.assertEqual(original, self.event)

    def test_count_survives_adjective(self):
        self.notes[0]["text"] = "Pause with two separated fingertips upright."
        self.assertTrue(
            attributes.check(self.event, self.notes)[0]["also_named_in_watch"]
        )
        self.notes[0]["text"] = "Pause with three raised fingertips."
        self.assertFalse(
            attributes.check(self.event, self.notes)[0]["also_named_in_watch"]
        )

    def test_no_cross_body_or_out_of_time_transfer(self):
        for reason in [
            "The hem obscures the shoe.",
            "The foot blurs. The hands are visible.",
            "",
        ]:
            self.notes[0]["uncertain"] = reason
            self.assertFalse(attributes.check(self.event, self.notes))
        self.notes[0].update(f=[9, 15], uncertain="The fingers are blurred.")
        self.assertFalse(attributes.check(self.event, self.notes))
        self.notes[0].update(f=[5, 8], uncertain="The screen-left fingers are blurred.")
        self.event.update(text="Hold up the screen-right thumb.")
        self.assertFalse(attributes.check(self.event, self.notes))

    def test_no_generic_finger_flag(self):
        self.event.update(text="Bend the fingers.")
        self.assertEqual(attributes.check(self.event, self.notes), [])

    def test_review_ambiguity_with_prior_claim(self):
        self.notes[0].update(text="Lift the thumb.", uncertain="")
        self.event.update(
            text="Curl the fingers with the thumb up.", uncertainty="The fingers blur."
        )
        issues = attributes.check(self.event, self.notes)
        self.assertTrue(issues[0]["also_named_in_watch"])
        self.assertEqual(issues[0]["caveats"][0]["stage"], "review")


if __name__ == "__main__":
    unittest.main()
