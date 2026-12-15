"""Tests for neural_network_designer_v6.py. Run them with: py -m unittest"""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import neural_network_designer_v6 as program


class DesignerTest(unittest.TestCase):
    def setUp(self):
        # The tests never start Tkinter's event loop, so the window stays invisible.
        # An error message would wait for a click, so it fails the test instead.
        patch = mock.patch.object(program.messagebox, "showerror", lambda title, text: self.fail(f"{title}: {text}"))
        patch.start()
        self.addCleanup(patch.stop)
        self.app = program.NeuralNetworkDesigner()
        self.addCleanup(self.app.destroy)

    def train(self, rows):
        self.app.task_var.set("Regression")
        self.app.architecture_var.set("2, 1")
        self.app.epochs_var.set("1")
        self.app.data_text.delete("1.0", "end")
        self.app.data_text.insert("1.0", "\n".join(",".join(map(str, row)) for row in rows))
        self.app._start_training()
        self.app.training_thread.join()
        self.app._poll_training_queue()

    def export(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "parameters.csv")
            with mock.patch.object(program.filedialog, "asksaveasfilename", return_value=str(path)):
                self.app._export_parameters_csv()
            with path.open(encoding="utf-8", newline="") as handle:
                return list(csv.reader(handle))

    def test_constant_input_gets_a_spread_of_one(self):
        # Rounding gives 100 copies of 1124.96 a spread of about 2e-12 instead of 0.
        self.train([(0, 1124.96, 0), (4, 1124.96, 1)] * 50)
        self.assertEqual(self.app.model.x_std.tolist(), [[2.0, 1.0]])

    def test_export_starts_with_each_inputs_mean_and_spread(self):
        self.train([(0, 10, 0), (4, 16, 1)])
        rows = self.export()[1:]
        self.assertEqual(
            rows[:4],
            [
                ["1", "Input", "Output", "input mean (subtract it)", "1", "", "2"],
                ["1", "Input", "Output", "input spread (then divide by it)", "1", "", "2"],
                ["1", "Input", "Output", "input mean (subtract it)", "2", "", "13"],
                ["1", "Input", "Output", "input spread (then divide by it)", "2", "", "3"],
            ],
        )
        self.assertEqual(rows[4][:6], ["1", "Input", "Output", "weight", "1", "1"])

    def test_export_without_normalization_has_only_weights_and_biases(self):
        self.app.normalize_var.set(False)
        self.train([(0, 10, 0), (4, 16, 1)])
        self.assertEqual({row[3] for row in self.export()[1:]}, {"weight", "bias"})


if __name__ == "__main__":
    unittest.main()
