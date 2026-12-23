"""포토 정리 에이전트 모듈.

기능별 모듈
  1 중복 그룹화      grouping.py
  2 대표 선정        quality.py
  3 자동 보정        enhance.py (+ guard.py 이질감 검사)
  4 비교·승인 저장   storage.py (화면은 app.py)
  5 테마 검색        tagging.py, people.py, search.py
공통
  config.py, ingest.py, faces.py, gemini_client.py, photo_index.py, pipeline.py
"""
