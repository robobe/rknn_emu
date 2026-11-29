"""Regression tests for UAV123 replay and scoring."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from rknn_nanotrack import iou, replay, summarize
from uav_data import Sequence


class FakeModels:
    timings = {}

    def backbone(self, image):
        return np.zeros((1, 96, 8, 8))

    def head(self, template, search):
        return np.zeros((1, 2, 15, 15)), np.full((1, 4, 15, 15), 20.0)


class ReplayTests(unittest.TestCase):
    def test_iou(self):
        box = (0, 0, 2, 2)
        self.assertEqual(iou(box, box), 1.0)
        self.assertEqual(iou(box, (2, 0, 2, 2)), 0.0)
        self.assertAlmostEqual(iou(box, (1, 0, 2, 2)), 1 / 3)

    def test_segment_initialization_and_missing_annotation(self):
        truth = (15.0, 15.0, 20.0, 20.0)
        record = Sequence("shared_2", "shared", 251, 254, [None, truth, None, truth])
        with TemporaryDirectory() as directory:
            dataset = Path(directory)
            folder = dataset / "data_seq/UAV123_10fps/shared"
            folder.mkdir(parents=True)
            for number in range(251, 255):
                self.assertTrue(cv2.imwrite(str(folder / f"{number:06d}.jpg"), np.zeros((60, 60, 3), np.uint8)))
            rows = [row for _, row in replay(dataset, record, FakeModels())]
        self.assertEqual([row["frame"] for row in rows], [252, 253, 254])
        self.assertEqual([row["initialization"] for row in rows], [True, False, False])
        self.assertIsNone(rows[0]["iou"])
        self.assertIsNone(rows[1]["iou"])
        self.assertIsNone(rows[1]["ground_truth"])
        self.assertTrue(rows[1]["estimated"])
        self.assertEqual(summarize(rows)["scored_frames"], 1)


if __name__ == "__main__":
    unittest.main()
