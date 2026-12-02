"""Unit and API tests for LSTM Virtual Lab backend."""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from fastapi.testclient import TestClient

from app.main import app
from app.math_engine import lstm_step_numpy
from app.sandbox import execute_python_sandboxed


class BackendTestCase(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_health(self):
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "ok")
        self.assertIn("torch", data["engines"])

    def test_numpy_lstm_matches_canonical_values(self):
        res = lstm_step_numpy(
            x_t=[0.8],
            h_prev=[0.4],
            c_prev=[0.6],
            W_f=[[0.5, 0.7]],
            b_f=[0.2],
            W_i=[[0.6, 0.9]],
            b_i=[-0.1],
            W_c=[[0.4, 0.8]],
            b_c=[0.05],
            W_o=[[0.7, 0.5]],
            b_o=[0.1],
        )
        self.assertAlmostEqual(res["a_f"][0], 0.96, places=6)
        self.assertAlmostEqual(res["a_i"][0], 0.86, places=6)
        self.assertAlmostEqual(res["a_C"][0], 0.85, places=6)
        self.assertAlmostEqual(res["a_o"][0], 0.78, places=6)

    def test_pytorch_training_endpoint(self):
        res = self.client.post(
            "/api/train",
            json={
                "dataset": "sine_wave",
                "sequenceLength": 6,
                "hiddenUnits": 8,
                "epochs": 10,
                "learningRate": 0.02,
                "architecture": "lstm",
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(len(data["history"]), 10)
        self.assertLess(data["history"][-1]["trainLoss"], data["history"][0]["trainLoss"])
        self.assertIn("rmse", data["metrics"])

    def test_sandbox_executes_numpy_and_blocks_os(self):
        ok = execute_python_sandboxed("import numpy as np\nprint(float(np.mean([1, 2, 3])))")
        self.assertTrue(ok["success"])
        self.assertIn("2.0", ok["stdout"])

        blocked = self.client.post(
            "/api/sandbox/execute",
            json={"code": "import os\nprint(os.listdir('.'))"},
        )
        self.assertEqual(blocked.status_code, 200)
        self.assertFalse(blocked.json()["success"])
        self.assertIn("Blocked", blocked.json()["stderr"])

    def test_state_persistence(self):
        put_res = self.client.put(
            "/api/state/test_learner",
            json={"state": {"completedLessons": ["m1-1"], "streak": 3}},
        )
        self.assertEqual(put_res.status_code, 200)
        get_res = self.client.get("/api/state/test_learner")
        self.assertEqual(get_res.status_code, 200)
        self.assertEqual(get_res.json()["state"]["streak"], 3)

    def test_spa_static_serving_and_api_404(self):
        root_res = self.client.get("/")
        self.assertEqual(root_res.status_code, 200)
        self.assertIn("LSTM Virtual Lab", root_res.text)
        missing_api = self.client.get("/api/nonexistent")
        self.assertEqual(missing_api.status_code, 404)


if __name__ == "__main__":
    unittest.main()
