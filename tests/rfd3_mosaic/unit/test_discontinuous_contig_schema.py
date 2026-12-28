"""The cyclic interface shorthand preserves one ordered path and one rigid seed."""

import unittest

from pydantic import ValidationError

from rfd3_mosaic.schema import UserDesignSpec
from rfd3_mosaic.schema.hoyeung_contig import parse_fragment


def _design(contig: str) -> UserDesignSpec:
    return UserDesignSpec.model_validate(
        {"name": "split-seed", "input": "seed.pdb", "symmetry": "C4", "contig": contig}
    )


class DiscontinuousContigSchemaTest(unittest.TestCase):
    def test_split_sides_preserve_order_and_geometry_group(self):
        design = _design("[Y30-33 / 3 / B10-14 / 40-55 / X10-14 / 2-6 / A21]")
        links = [
            (
                link.from_selector,
                link.to_selector,
                link.orbit_offset,
                link.length.minimum,
                link.length.maximum,
            )
            for link in design.generation
        ]
        self.assertEqual(
            links,
            [
                ("B30-33", "B10-14", 0, 3, 3),
                ("B10-14", "A10-14", "nearest_adjacent", 40, 55),
                ("A10-14", "A21-21", 0, 2, 6),
            ],
        )
        self.assertEqual(
            [constraint.selector for constraint in design.constraints],
            ["A10-14", "A21-21", "B10-14", "B30-33"],
        )
        for constraint in design.constraints:
            self.assertEqual(constraint.kind, "fixed_xyz")
            self.assertEqual(constraint.coupling_group, "supplied_interface")
        expanded = design.model_dump(mode="json", exclude_none=True)
        self.assertNotIn("contig", expanded)
        self.assertEqual(UserDesignSpec.model_validate(expanded), design)

    def test_only_one_side_split(self):
        for contig, expected in (
            ("A1-3/9/B5-7/2/B20-22", ["nearest_adjacent", 0]),
            ("AA1-3/1/AA8/2/AA11/9/BB5-7", [0, 0, "nearest_adjacent"]),
        ):
            with self.subTest(contig=contig):
                offsets = [link.orbit_offset for link in _design(contig).generation]
                self.assertEqual(offsets, expected)

    def test_aliases_apply_only_in_shorthand(self):
        self.assertEqual(parse_fragment("X2-3"), ("X", 2, 3))
        self.assertEqual(_design("X2-3/1/Y5").generation[0].from_selector, "A2-3")

    def test_rejects_ambiguous_or_malformed_contigs(self):
        for contig, message in (
            ("X1-5/3/A5-8/10/Y12", "overlap"),
            ("A1-6/2/A20-22/3/A2/9/B1", "overlap"),
            ("A2/1/B1/4/B1", "overlap"),
            ("A1/3/X5/4/A8", "one chain transition"),
            ("A1/3/B1/4/X8", "one chain transition"),
            ("A1/3/B1/4/C8", "one chain transition"),
            ("A1/3/B1/2/B12-10", "range is reversed"),
            ("A1/3/B1/7-4/B8", "linker range is reversed"),
            ("A1/3/B1/0/B8", "positive length"),
            ("A1/3/B1//B8", "positive length"),
            ("A1/3/B1/B8", "explicit linker"),
            ("A1/3/B1/4", "explicit linker"),
            ("A1, A8/3/B1", "Invalid contig fragment"),
        ):
            with self.subTest(contig=contig):
                with self.assertRaisesRegex(ValidationError, message):
                    _design(contig)
