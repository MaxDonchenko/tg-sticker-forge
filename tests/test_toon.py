"""Offline checks for the minimalist rigged stickers (no AI): python -m unittest"""
import unittest

import numpy as np

from stickerforge import toon
from stickerforge.config import TGS_MAX_BYTES

SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">
<g id="tail" data-pivot="330 430"><path d="M330 430 C400 420 420 340 380 300" fill="none"
 stroke="#2E2A2B" stroke-width="22" stroke-linecap="round"/></g>
<g id="body" data-pivot="256 462"><ellipse cx="256" cy="390" rx="110" ry="72" fill="#8F9CAB"
 stroke="#2E2A2B" stroke-width="7"/></g>
<g id="ear_l" data-pivot="200 220"><path d="M180 230 L195 150 L240 210 Z" fill="#8F9CAB"/></g>
<g id="ear_r" data-pivot="312 220"><polygon points="272,210 317,150 332,230" fill="#8F9CAB"/></g>
<g id="head" data-pivot="256 320"><circle cx="256" cy="255" r="80" fill="#8F9CAB"/></g>
<g id="eye_l" data-pivot="225 250"><circle cx="225" cy="250" r="14" fill="#D3D84A"/></g>
<g id="eye_r" data-pivot="287 250"><circle cx="287" cy="250" r="14" fill="#D3D84A"/></g>
<g id="mouth" data-pivot="256 285"><path d="M244 282 Q256 295 268 282" fill="none" stroke="#000" stroke-width="5"/></g>
<g id="fx_1" data-pivot="400 120"><path d="M400 140 C360 110 380 80 400 100 C420 80 440 110 400 140Z" fill="#F0607A"/></g>
<g id="head_2" data-pivot="120 200"><circle cx="120" cy="160" r="40" fill="#2C2B30"/></g>
</svg>"""


class ToonTest(unittest.TestCase):
    def setUp(self):
        self.parts = toon.parse_svg(SVG)

    def test_parse(self):
        ids = [p["id"] for p in self.parts]
        self.assertEqual(ids[:3], ["tail", "body", "ear_l"])
        roles = {p["id"]: (p["role"], p["char"]) for p in self.parts}
        self.assertEqual(roles["head_2"], ("head", 2))
        self.assertEqual(roles["fx_1"][0], "fx")
        self.assertEqual(self.parts[1]["pivot"], [256.0, 462.0])

    def test_every_action_is_valid_and_loops(self):
        for action in toon.ACTIONS:
            anim = toon.build_lottie(self.parts, action, "t")
            data = toon.encode(anim)
            self.assertEqual(toon.validate(anim, data), [], action)
            self.assertLess(len(data), TGS_MAX_BYTES)
            self.assertEqual(anim["op"], 180)
            f178, f179, f0 = (np.asarray(f, np.int16) for f in toon.render_frames(data, [178, 179, 0], 128))
            # seamless: the step across the loop point is no bigger than an ordinary step
            wrap = np.abs(f179 - f0).mean()
            step = np.abs(f178 - f179).mean()
            self.assertLess(wrap, 2 * step + 1.0, action)

    def test_parenting(self):
        anim = toon.build_lottie(self.parts, "tilt", "t")
        by = {L["nm"]: L for L in anim["layers"]}
        self.assertEqual(by["ear_l"]["parent"], by["head"]["ind"])
        self.assertEqual(by["head"]["parent"], by["body"]["ind"])
        self.assertEqual(by["body"]["parent"], by["root"]["ind"])
        self.assertNotIn("parent", by["fx_1"])

    def test_fit_canvas(self):
        anim = toon.fit_canvas(self.parts, "hop", "t")
        ok, _ = toon.bounds_ok(anim)
        self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main()
