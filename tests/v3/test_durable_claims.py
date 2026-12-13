import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rfdi_v3.runtime import IdempotencyConflict, LeaseLost, RuntimeStore


class DurableClaimTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = RuntimeStore(self.root, lease_seconds=10)
        self.params = dict(content=b"original", idempotency_key="first", media_type="text/plain",
                           route="cheap", fault_once=None)
        self.doc, _ = self.store.ingest(**self.params)

    def test_aliases_and_routes_survive_restart(self):
        second = dict(self.params, idempotency_key="second")
        self.assertEqual(self.store.ingest(**second), (self.doc, False))
        store = RuntimeStore(self.root)
        for key in ("first", "second"):
            for changed in (dict(route="donut"), dict(media_type="image/png"), dict(content=b"different")):
                with self.subTest(key=key, change=changed), self.assertRaises(IdempotencyConflict):
                    store.ingest(**dict(self.params, idempotency_key=key, **changed))
        self.assertEqual(store.metrics()["pending_jobs"], 1)

    def test_crashed_worker_cannot_finalize_or_retry_superseded_claim(self):
        stale = self.store.claim()
        other = RuntimeStore(self.root)
        self.assertIsNone(other.claim())
        expiry = stale["job"]["lease_until"]
        with patch("rfdi_v3.runtime.time.time", return_value=expiry):
            with self.assertRaises(LeaseLost):
                self.store.commit_prediction(stale, {}, {}, 0.9, 0)
            other.replay(self.doc)
            current = other.claim()
            self.assertEqual(current["job"]["attempts"], 2)
            self.assertNotEqual(current["job"]["claim_token"], stale["job"]["claim_token"])
            with self.assertRaises(LeaseLost):
                self.store.retry(stale["job"]["id"], self.doc, "stale", claim_token=stale["job"]["claim_token"])
            with self.assertRaises(LeaseLost):
                self.store.commit_prediction(stale, {}, {}, 0.9, 0)
            other.commit_prediction(current, {}, {}, 0.9, 0)
            self.assertEqual(other.metrics()["finalization_commits"], 1)
            self.assertIsNone(self.store.claim())

    def test_restart_recovers_legacy_claim(self):
        stale = self.store.claim()
        with self.store.connect() as db:
            db.execute("UPDATE jobs SET claim_token=NULL, lease_until=NULL")
        other = RuntimeStore(self.root)
        self.assertEqual(other.claim()["job"]["id"], stale["job"]["id"])
