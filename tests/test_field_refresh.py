"""使用小型网格验证同名覆盖、物理场切换和实际 VTK 色标。"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import vtk_visualizer as viewer


class HeadlessWindow(viewer.VTKCompareWindow):
    def _init_vtk(self):
        # 只检查渲染输入和色表，无需创建交互式 OpenGL 窗口。
        self.ren_l, self.ren_r = viewer.vtk.vtkRenderer(), viewer.vtk.vtkRenderer()
        self.marker_ren_l, self.marker_ren_r = viewer.vtk.vtkRenderer(), viewer.vtk.vtkRenderer()

    def _start_background_task(self, worker, title, finished_callback):
        results = []
        worker.finished.connect(lambda *args: results.append(args))
        worker.run()
        if results[0][1]:
            raise AssertionError(results[0][1])
        finished_callback(*results[0])


class FieldRefreshTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = viewer.QtWidgets.QApplication.instance() or viewer.QtWidgets.QApplication([])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        mesh = self.root / "mesh.inp"
        mesh.write_text("*Node\n1,0,0\n2,1,0\n3,0,1\n*Element,type=CAX3\n1,1,2,3\n")
        self.w = HeadlessWindow()
        self.addCleanup(self.w.deleteLater)
        with patch.object(viewer.QFileDialog, "getOpenFileName", return_value=(str(mesh), "")):
            self.w.open_inp()

    def load(self, side, filename, values):
        path = self.root / filename
        path.parent.mkdir(exist_ok=True)
        np.save(path, np.asarray(values, dtype=np.float32))
        with patch.object(self.w, "update_both_views", wraps=self.w.update_both_views) as update:
            self.w._load_csv_async(side, [str(path)])
            update.assert_called_once()

    def check_ranges(self, left, right=None):
        for side, expected in (("l", left), ("r", right)):
            bar = getattr(self.w, "scalarbar_" + side)
            self.assertEqual(bool(bar.GetVisibility()), expected is not None)
            if expected is not None:
                self.assertEqual(bar.GetLookupTable().GetRange(), expected)
                self.assertEqual(getattr(self.w, "mapper_" + side).GetScalarRange(), expected)

    def test_replace_same_name(self):
        w = self.w
        self.load("left", "old/stress.npy", [[0, 1, 1300], [1, 2, 3], [2, 3, 4]])
        w.slider.setValue(2)
        self.load("left", "new/stress.npy", [[0, 1, 1073], [1, 961, 3]])
        self.assertEqual((w.current_frame, w.slider.value(), w.slider.maximum()), (1, 1, 1))
        self.assertEqual(w.combo_left.toolTip(), str(self.root / "new/stress.npy"))
        self.check_ranges((1, 961))
        scalars = w.mapper_l.GetInput().GetPointData().GetScalars()
        np.testing.assert_array_equal(viewer.vtk_to_numpy(scalars), [1, 961, 3])
        w.slider.setValue(0)
        self.check_ranges((0, 1073))

    def test_change_left_field_and_restore_matching_right(self):
        w = self.w
        self.load("left", "stress.npy", [[1, 2, 3], [4, 5, 6]])
        self.load("right", "rom/stress.npy", [[3, 4, 5]])
        self.load("right", "rom/temperature.npy", [[100, 200, 300]])
        self.load("left", "temperature.npy", [[90, 100, 200]])
        self.check_ranges((90, 300), (90, 300))
        w.combo_left.setCurrentText("stress")
        self.assertEqual(w.combo_right.currentText(), "stress")
        self.assertEqual(w.slider.maximum(), 1)
        self.check_ranges((1, 5), (1, 5))

    def test_right_selection_and_modes(self):
        w = self.w
        self.load("left", "stress.npy", [[1, 2, 3], [4, 5, 6]])
        self.load("right", "rom/stress.npy", [[0, 2, 7]])
        w.slider.setValue(1)
        self.check_ranges((0, 7), (0, 7))
        self.load("right", "new/stress.npy", [[-1, 2, 3], [5, 8, 9]])
        self.check_ranges((4, 9), (4, 9))
        self.load("right", "prediction.npy", [[3, 5, 100], [2, 4, 8]])
        self.check_ranges((2, 8), (2, 8))
        w.combo_right.setCurrentText("stress")
        self.check_ranges((4, 9), (4, 9))
        dialog = viewer.ColorRangeDialog(w)
        shared = dialog.editors["shared"]
        shared["mode"].setCurrentIndex(1)
        self.assertTrue(dialog.apply_settings())
        self.check_ranges((-1, 9), (-1, 9))
        shared["mode"].setCurrentIndex(2)
        shared["lower"].setText("0")
        shared["upper"].setText("5")
        self.assertTrue(dialog.apply_settings())
        self.check_ranges((0, 5), (0, 5))
        self.assertEqual(w.grid_r.GetPointData().GetScalars().GetRange(), (5, 9))
        dialog._reset()
        self.assertTrue(dialog.apply_settings())
        self.check_ranges((4, 9), (4, 9))

    def test_error_range_and_invalidation(self):
        w = self.w
        self.load("left", "stress.npy", [[1, 2, 3], [4, 5, 6]])
        self.load("right", "rom/stress.npy", [[2, 5, 7], [6, 8, 9]])
        w.generate_error_fields_async("stress", "stress", ["absolute"], viewer.ErrorFieldDialog(w))
        w.slider.setValue(1)
        self.check_ranges((4, 6), (2, 3))
        dialog = viewer.ColorRangeDialog(w)
        dialog.editors["error"]["mode"].setCurrentIndex(1)
        self.assertTrue(dialog.apply_settings())
        self.check_ranges((4, 6), (1, 4))
        self.load("left", "new/stress.npy", [[1, 2, 3], [1, np.nan, 12]])
        self.assertFalse(w.error_fields)
        self.check_ranges((1, 12), (1, 12))
