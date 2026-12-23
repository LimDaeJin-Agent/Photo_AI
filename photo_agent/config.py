"""설정: 경로, 임계값, .env 로딩. 다른 모듈은 값을 여기서만 읽는다."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_DIR / ".env", override=False)

SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class Settings:
    root: Path = field(default_factory=lambda: Path((os.getenv("PHOTO_ROOT") or "").strip() or PROJECT_DIR))
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip())
    image_model: str = field(default_factory=lambda: os.getenv("GEMINI_IMAGE_MODEL", "gemini-2.5-flash-image").strip())
    vision_model: str = field(default_factory=lambda: os.getenv("GEMINI_VISION_MODEL", "gemini-3.6-flash").strip())
    # 중계 서비스(예: ucanai.kr)를 쓸 때의 주소와 API 버전. 비우면 Google 직접 연결
    gemini_base_url: str = field(default_factory=lambda: os.getenv("GOOGLE_GEMINI_BASE_URL", "").strip())
    gemini_api_version: str = field(default_factory=lambda: os.getenv("GEMINI_API_VERSION", "v1beta").strip())

    # AI 보정: Cloudflare Workers AI (무료 하루 약 80~100장)
    cloudflare_account_id: str = field(default_factory=lambda: os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip())
    cloudflare_api_token: str = field(default_factory=lambda: os.getenv("CLOUDFLARE_API_TOKEN", "").strip())
    cloudflare_image_model: str = field(default_factory=lambda: os.getenv(
        "CLOUDFLARE_IMAGE_MODEL", "@cf/black-forest-labs/flux-2-klein-4b").strip())
    # AI 보정에 쓸 곳: auto(Cloudflare 우선) | cloudflare | gemini
    ai_provider: str = field(default_factory=lambda: os.getenv("AI_PROVIDER", "auto").strip().lower())

    # 인터넷 배포용: Supabase(DB+Storage). 비우면 PC 폴더에 저장
    supabase_url: str = field(default_factory=lambda: os.getenv("SUPABASE_URL", "").strip())
    supabase_key: str = field(default_factory=lambda: os.getenv("SUPABASE_SERVICE_KEY", "").strip())
    supabase_bucket: str = field(default_factory=lambda: os.getenv("SUPABASE_BUCKET", "photos").strip())
    # 접속 비밀번호. 비우면 잠금 없음
    app_password: str = field(default_factory=lambda: os.getenv("APP_PASSWORD", "").strip())

    # 기능 1: 그룹화
    group_threshold: float = 0.22
    group_time_window_sec: float = 600.0
    phash_weight: float = 0.7

    # 기능 2: 품질 가중치
    quality_weights: dict = field(default_factory=lambda: {
        "sharpness": 0.35, "exposure": 0.20, "contrast": 0.10, "face": 0.15, "eyes": 0.20,
    })

    # 기능 3: 이질감 검사 기준
    min_global_ssim: float = 0.80
    min_face_ssim: float = 0.75
    min_face_identity: float = 0.55

    analysis_max_side: int = 1024   # 분석용 축소 크기
    tag_max_side: int = 768         # Gemini 태그 전송 크기
    edit_max_side: int = 1536       # Gemini 보정 전송 크기

    @property
    def has_gemini(self) -> bool:
        return bool(self.gemini_api_key)

    @property
    def has_cloudflare(self) -> bool:
        return bool(self.cloudflare_account_id and self.cloudflare_api_token)

    @property
    def ai_editor(self) -> str | None:
        """AI 보정에 실제로 쓸 곳: 'cloudflare' | 'gemini' | None(키 없음)."""
        if self.ai_provider == "gemini":
            return "gemini" if self.has_gemini else None
        if self.ai_provider == "cloudflare":
            return "cloudflare" if self.has_cloudflare else None
        if self.has_cloudflare:
            return "cloudflare"
        return "gemini" if self.has_gemini else None

    @property
    def ai_editor_label(self) -> str:
        return {"cloudflare": f"Cloudflare {self.cloudflare_image_model.split('/')[-1]}",
                "gemini": f"Gemini {self.image_model}"}.get(self.ai_editor or "", "없음")

    @property
    def use_cloud(self) -> bool:
        return bool(self.supabase_url and self.supabase_key)

    # ---- 폴더 ----
    @property
    def data_dir(self) -> Path: return self.root / "data"
    @property
    def uploads_dir(self) -> Path: return self.data_dir / "uploads"
    @property
    def work_dir(self) -> Path: return self.data_dir / "work"
    @property
    def index_path(self) -> Path: return self.data_dir / "index.json"
    @property
    def people_path(self) -> Path: return self.data_dir / "people.json"
    @property
    def models_dir(self) -> Path: return self.root / "models"
    @property
    def saved_dir(self) -> Path: return self.root / "saved"
    @property
    def original_dir(self) -> Path: return self.saved_dir / "original"
    @property
    def enhanced_dir(self) -> Path: return self.saved_dir / "enhanced"
    @property
    def manifest_path(self) -> Path: return self.saved_dir / "manifest.jsonl"

    def ensure_dirs(self) -> None:
        for d in (self.uploads_dir, self.work_dir, self.models_dir,
                  self.original_dir, self.enhanced_dir):
            d.mkdir(parents=True, exist_ok=True)


def get_settings(**overrides) -> Settings:
    s = Settings(**overrides)
    s.ensure_dirs()
    return s
