import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# .env 에 실제 키가 있어도 테스트는 절대 외부 서비스(Gemini·Cloudflare·Supabase)를 부르지 않게 비운다.
_EXTERNAL = ["GEMINI_API_KEY", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN",
             "SUPABASE_URL", "SUPABASE_SERVICE_KEY", "APP_PASSWORD"]


@pytest.fixture(autouse=True)
def _no_external_services(monkeypatch):
    for k in _EXTERNAL:
        monkeypatch.setenv(k, "")
    monkeypatch.setenv("AI_PROVIDER", "auto")
