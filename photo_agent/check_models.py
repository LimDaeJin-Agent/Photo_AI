"""AI 연결 확인: Cloudflare AI 보정 시험 + 내 키로 쓸 수 있는 Gemini 모델 목록.

실행:  .venv\\Scripts\\python.exe -m photo_agent.check_models
'image' 가 들어간 이름을 .env 의 GEMINI_IMAGE_MODEL 에 넣으면 된다.
"""
from .config import get_settings


def check_cloudflare(s) -> None:
    """작은 시험 사진 1장으로 Cloudflare AI 보정 연결 확인 (무료 사용량 약 1장 분량 사용)."""
    if not s.has_cloudflare:
        print("[Cloudflare] CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_TOKEN 이 .env 에 없습니다.")
        return
    import time

    from PIL import Image

    from . import cloudflare_client
    img = Image.new("RGB", (480, 360), (70, 90, 120))
    t = time.monotonic()
    try:
        out = cloudflare_client.edit_image(img, "Make this photo slightly brighter.", s)
        print(f"[연결 OK] Cloudflare {s.cloudflare_image_model} — 결과 {out.size[0]}x{out.size[1]}, "
              f"{time.monotonic() - t:.1f}초")
    except Exception as e:
        print(f"[연결 실패] Cloudflare {s.cloudflare_image_model}: {str(e)[:300]}")


def main() -> None:
    s = get_settings()
    check_cloudflare(s)
    print(f"AI 보정에 쓰는 곳: {s.ai_editor_label}\n")
    if not s.has_gemini:
        print("GEMINI_API_KEY 가 .env 에 없습니다.")
        return
    from .gemini_client import make_client
    client = make_client(s)
    try:
        names = sorted(m.name.replace("models/", "") for m in client.models.list())
    except Exception as e:
        print(f"모델 목록을 받을 수 없습니다 (중계 서비스는 목록 기능이 없을 수 있음): {e}")
        names = []
    for label, model in (("VISION", s.vision_model), ("IMAGE", s.image_model)):
        try:
            client.models.generate_content(model=model, contents="ping")
            print(f"[연결 OK] {label} = {model}")
        except Exception as e:
            print(f"[연결 실패] {label} = {model}: {str(e)[:150]}")
    print("[이미지 편집 후보]")
    for n in names:
        if "image" in n:
            print("  ", n)
    print("\n[전체]")
    for n in names:
        print("  ", n)
    print(f"\n현재 설정: IMAGE={s.image_model}  VISION={s.vision_model}")


if __name__ == "__main__":
    main()
