""".env 값을 Streamlit Cloud Secrets 형식(TOML)으로 바꿔 '배포용_secrets.toml' 로 저장.

실행:  .venv\\Scripts\\python.exe scripts\\make_secrets.py
만들어진 파일 내용을 Streamlit Cloud > App settings > Secrets 에 그대로 붙여 넣는다.
(이 파일은 .gitignore 에 들어 있어 GitHub 에 올라가지 않는다)
"""
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
KEYS = ["GEMINI_API_KEY", "GOOGLE_GEMINI_BASE_URL", "GEMINI_API_VERSION", "GEMINI_IMAGE_MODEL",
        "GEMINI_VISION_MODEL", "SUPABASE_URL", "SUPABASE_SERVICE_KEY", "SUPABASE_BUCKET", "APP_PASSWORD",
        "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_IMAGE_MODEL", "AI_PROVIDER"]
REQUIRED = ["GEMINI_API_KEY", "SUPABASE_URL", "SUPABASE_SERVICE_KEY", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"]


def main() -> None:
    env = dotenv_values(ROOT / ".env")
    missing = [k for k in REQUIRED if not (env.get(k) or "").strip()]
    lines = []
    for k in KEYS:
        v = (env.get(k) or "").strip()
        if v:
            lines.append(f'{k} = "{v.replace(chr(92), chr(92) * 2).replace(chr(34), chr(92) + chr(34))}"')
    out = ROOT / "배포용_secrets.toml"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"저장: {out}")
    if missing:
        print("아직 비어 있는 필수 값:", ", ".join(missing))


if __name__ == "__main__":
    main()
