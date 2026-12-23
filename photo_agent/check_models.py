"""내 키로 쓸 수 있는 Gemini 모델 목록 출력.

실행:  .venv\\Scripts\\python.exe -m photo_agent.check_models
'image' 가 들어간 이름을 .env 의 GEMINI_IMAGE_MODEL 에 넣으면 된다.
"""
from .config import get_settings


def main() -> None:
    s = get_settings()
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
