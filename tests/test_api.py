import json
import os
import unittest
from unittest.mock import patch
from uuid import UUID

from fastapi.testclient import TestClient

from bank_reco.api import LOGGER, MAX_BODY_BYTES, MAX_PARALLEL_SCORES, app
from bank_reco.features import PRODUCTS


def request_body(owned=True):
    products = dict.fromkeys(PRODUCTS, 0)
    products["ind_cco_fin_ult1"] = int(owned)
    return {"top_k": 3, "clients": [{"owned_products": products, "profile": {"antiguedad": 25.5}}]}


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"MODEL_PATH": "models/model.bin"}))
        self.client = self.enterContext(TestClient(app))

    def assert_request_id(self, response):
        request_id = response.headers["X-Request-ID"]
        self.assertEqual(response.json()["request_id"], request_id)
        self.assertEqual(UUID(hex=request_id).version, 4)
        return request_id

    def test_batch_and_alias(self):
        body = request_body()
        body["clients"].append({"owned_products": dict.fromkeys(PRODUCTS, 1)})
        predict = self.client.post("/predict", json=body)
        alias = self.client.post("/recommend", json=body)
        self.assertEqual(predict.status_code, 200)
        self.assertEqual(alias.status_code, 200)
        self.assertNotEqual(self.assert_request_id(predict), self.assert_request_id(alias))
        self.assertEqual(predict.json()["predictions"], alias.json()["predictions"])
        first, second = predict.json()["predictions"]
        self.assertEqual(len(first["recommendations"]), 3)
        self.assertNotIn("ind_cco_fin_ult1", [item["product"] for item in first["recommendations"]])
        self.assertEqual(second["recommendations"], [])

    def test_health_version_and_missing_model(self):
        healthy = self.client.get("/health")
        version = self.client.get("/version")
        self.assertEqual(healthy.status_code, 200)
        self.assertEqual(healthy.json()["model_version"], version.json()["model_version"])
        self.assert_request_id(healthy)
        self.assert_request_id(version)
        with patch.object(app.state, "model", None):
            self.assertEqual(self.client.get("/health/live").status_code, 200)
            self.assertIsNone(self.client.get("/version").json()["model_version"])
            for response in (self.client.get("/health"), self.client.post("/predict", json=request_body())):
                self.assertEqual(response.status_code, 503)
                self.assert_request_id(response)

    def test_logging_fields_and_validation_redaction(self):
        private_value = "synthetic-private-marker"
        body = request_body()
        body["clients"][0]["profile"][private_value] = private_value
        encoded = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json", "X-Request-ID": private_value}
        with self.assertLogs(LOGGER, level="INFO") as logged:
            response = self.client.post(f"/predict?private={private_value}", content=encoded, headers=headers)
            missing = self.client.get(f"/{private_value}")
        self.assertEqual(response.status_code, 422)
        self.assertEqual(missing.status_code, 404)
        request_id = self.assert_request_id(response)
        validation_log, missing_log = [json.loads(record.getMessage()) for record in logged.records]
        self.assertEqual(validation_log["request_id"], request_id)
        self.assertEqual(validation_log["input_bytes"], len(encoded))
        self.assertEqual(validation_log["status"], 422)
        self.assertGreaterEqual(validation_log["duration_ms"], 0)
        self.assertIsNone(validation_log["inference_ms"])
        self.assertIsNone(validation_log["result_count"])
        self.assertEqual(missing_log["route"], "<другой>")
        self.assertNotIn(private_value, response.text + "".join(logged.output))

    def test_body_limits_and_busy_response(self):
        excessive = b" " * (MAX_BODY_BYTES + 1)
        chunked = iter((excessive[:100_000], excessive[100_000:]))
        response = self.client.post("/predict", content=chunked, headers={"Content-Type": "application/json"})
        self.assertEqual(response.status_code, 413)
        self.assert_request_id(response)
        wrong_type = self.client.post("/predict", content="text", headers={"Content-Type": "text/plain"})
        self.assertEqual(wrong_type.status_code, 415)
        self.assert_request_id(wrong_type)
        slots = app.state.scoring_slots
        for _ in range(MAX_PARALLEL_SCORES):
            slots.acquire()
        try:
            busy = self.client.post("/predict", json=request_body())
        finally:
            for _ in range(MAX_PARALLEL_SCORES):
                slots.release()
        self.assertEqual(busy.status_code, 503)
        self.assertEqual(busy.headers["Retry-After"], "1")
        self.assert_request_id(busy)

    def test_internal_error_keeps_request_id(self):
        private_value = "synthetic-error-marker"
        with patch.object(app.state.model, "score", side_effect=ValueError(private_value)):
            with self.assertLogs(LOGGER, level="INFO") as logged:
                response = self.client.post("/predict", json=request_body())
        self.assertEqual(response.status_code, 500)
        request_id = self.assert_request_id(response)
        event = json.loads(logged.records[0].getMessage())
        self.assertEqual(event["request_id"], request_id)
        self.assertEqual(event["error_type"], "ValueError")
        self.assertEqual(event["batch_size"], 1)
        self.assertNotIn(private_value, response.text + "".join(logged.output))

    def test_empty_body_does_not_invoke_model(self):
        with patch.object(app.state.model, "score") as score:
            for response in (
                self.client.post("/predict", json={}),
                self.client.post("/predict", content=b"", headers={"Content-Type": "application/json"}),
            ):
                self.assertEqual(response.status_code, 422)
                self.assert_request_id(response)
            score.assert_not_called()


if __name__ == "__main__":
    unittest.main()
