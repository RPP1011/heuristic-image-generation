import unittest

from clarity.adjacent import horizontal


class TestAdjacency(unittest.TestCase):
    def test_symmetric(self):
        for phrase in ["adjacent to", "next to", "alongside", "beside"]:
            self.assertEqual(
                horizontal(
                    f"blue desk {phrase} the red coffee cup", ["desk", "coffee cup"]
                ),
                phrase,
            )

    def test_leave_alone(self):
        for text in (
            "desk over mug",
            "desk not beside mug",
            "desk beside mug to the right",
            "two desks beside mug",
            "desk beside mug and pot",
            "mug beside",
        ):
            self.assertIsNone(horizontal(text, ["desk", "mug", "pot"]))
