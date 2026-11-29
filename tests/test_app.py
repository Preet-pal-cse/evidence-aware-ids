"""Headless UI tests for the Streamlit dashboard (streamlit.testing AppTest).

These run the real app script against the trained models in ``models/``; they are skipped when the
models have not been trained yet (run ``python main.py`` first).
"""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_config

CFG = load_config(PROJECT_ROOT / "config" / "settings.yaml")
MODELS_READY = all((CFG.paths.models_dir / f"{m}.joblib").exists() for m in CFG.models.train)

try:
    from streamlit.testing.v1 import AppTest
except Exception:  # pragma: no cover
    AppTest = None


@unittest.skipUnless(AppTest is not None and MODELS_READY, "requires streamlit and trained models")
class TestDashboard(unittest.TestCase):
    def _app(self) -> "AppTest":
        return AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=300)

    def test_batch_mode_renders_all_tabs_without_errors(self) -> None:
        at = self._app().run()
        self.assertEqual([e.value for e in at.exception], [])
        self.assertEqual(len(at.tabs), 6)
        self.assertGreaterEqual(len(at.dataframe), 5)
        self.assertTrue(any("Executive summary" in s.value for s in at.subheader))

    def test_every_model_can_be_selected(self) -> None:
        at = self._app().run()
        for model in CFG.models.train:
            at.sidebar.selectbox[0].set_value(model)
            at.sidebar.button[0].click().run()
            self.assertEqual([e.value for e in at.exception], [], model)

    def test_live_replay_streams_flows(self) -> None:
        at = self._app().run()
        at.segmented_control(key="app_mode").set_value("Live monitoring").run()
        at.toggle(key="live_persist").set_value(False).run()
        at.button(key="live_toggle").click().run()
        for _ in range(3):
            time.sleep(1.1)
            at.run()
        self.assertEqual([e.value for e in at.exception], [])
        sess = at.session_state["live_session"]
        self.assertTrue(at.session_state["live_running"])
        self.assertGreater(sess.total, 0)
        at.button(key="live_reset").click().run()
        self.assertIsNone(at.session_state["live_session"])


if __name__ == "__main__":
    unittest.main()
