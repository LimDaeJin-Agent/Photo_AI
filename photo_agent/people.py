"""기능 5-2: 인물 등록과 사진 속 인물 찾기 (models/ 에 YuNet·SFace 모델이 있을 때).

data/people.json = {"엄마": [[특징벡터...], ...], ...}
"""
from __future__ import annotations

import json

import numpy as np

from .config import Settings
from .faces import cosine, face_embeddings, has_identity_model
from .ingest import load_bgr

MATCH_THRESHOLD = 0.40  # SFace 코사인 유사도 권장 기준(0.363)보다 약간 엄격


def available(settings: Settings) -> bool:
    return has_identity_model(settings.models_dir)


def load_people(settings: Settings) -> dict[str, list[list[float]]]:
    if settings.use_cloud:
        from . import cloud
        out: dict[str, list[list[float]]] = {}
        for r in cloud.table(settings, "people").select("name,embedding").execute().data or []:
            out.setdefault(r["name"], []).append(r["embedding"])
        return out
    if settings.people_path.exists():
        return json.loads(settings.people_path.read_text(encoding="utf-8"))
    return {}


def register_person(name: str, image_path: str, settings: Settings) -> int:
    """얼굴 사진으로 인물을 등록. 등록된 얼굴 수 반환 (사진에 얼굴이 정확히 1개여야 함)."""
    if not available(settings):
        raise RuntimeError("models/ 폴더에 얼굴 모델이 없어 인물 등록을 할 수 없습니다.")
    embs = face_embeddings(load_bgr(image_path, max_side=1280), settings.models_dir)
    if len(embs) != 1:
        raise ValueError(f"얼굴이 1개인 사진을 올려 주세요 (검출된 얼굴: {len(embs)}개).")
    if settings.use_cloud:
        from . import cloud
        cloud.table(settings, "people").insert({"name": name.strip(), "embedding": embs[0].tolist()}).execute()
        return len(load_people(settings).get(name.strip(), []))
    people = load_people(settings)
    people.setdefault(name.strip(), []).append(embs[0].tolist())
    settings.people_path.write_text(json.dumps(people, ensure_ascii=False), encoding="utf-8")
    return len(people[name.strip()])


def photo_embeddings(image_path: str, settings: Settings) -> list[list[float]]:
    if not available(settings):
        return []
    return [e.tolist() for e in face_embeddings(load_bgr(image_path, max_side=1280), settings.models_dir)]


def people_in_photo(face_embs: list[list[float]], settings: Settings,
                    people: dict[str, list[list[float]]] | None = None) -> list[str]:
    people = load_people(settings) if people is None else people
    found = []
    for name, refs in people.items():
        refs_np = [np.asarray(r, dtype=np.float32) for r in refs]
        if any(cosine(np.asarray(f, dtype=np.float32), r) >= MATCH_THRESHOLD
               for f in face_embs for r in refs_np):
            found.append(name)
    return found
