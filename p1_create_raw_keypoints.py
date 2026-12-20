"""수업 p1의 3D 좌표 추출을 로컬 영상과 사진 점검용으로 변경."""
import os

import numpy as np

from .common import (ROOT, VIDEOS, RAW, OUT, DEV, LABELS, SUFFIXES, folders,
                     manifest_path, read_json, save_csv, save_json, sha256)

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
VERSION = "pose_full_1_v1"


def pose_model(photo=False):
    import mediapipe as mp
    # 영상별로 새 추적기를 사용해 이전 사람의 상태가 남지 않도록 한다.
    return mp.solutions.pose.Pose(static_image_mode=photo, model_complexity=1,
                                  smooth_landmarks=not photo, enable_segmentation=False,
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5)


def detect(model, frame):
    import cv2
    result = model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if not result.pose_world_landmarks or not result.pose_landmarks:
        return None, None
    pts = result.pose_world_landmarks.landmark
    if len(pts) != 33:
        return None, None
    # 수업 코드와 동일하게 y의 부호만 반전한다.
    values = np.array([[p.x, -p.y, p.z, p.visibility] for p in pts], dtype=np.float32)
    return values, result.pose_landmarks


def preview(frame, landmarks, path):
    """영상 위에 MediaPipe가 계산한 실제 2D 위치를 그려 검출 오류를 확인한다."""
    import mediapipe as mp
    import cv2
    h, w = frame.shape[:2]
    dots = [(int(p.x*w), int(p.y*h)) for p in landmarks.landmark]
    img = frame.copy()
    r = max(3, int(min(h, w) / 150))
    for i, j in mp.solutions.pose.POSE_CONNECTIONS:
        cv2.line(img, dots[i], dots[j], (70, 255, 170), max(2, r//2), cv2.LINE_AA)
    for i, pt in enumerate(dots):
        color = (0, 135, 255) if landmarks.landmark[i].visibility < 0.75 else (255, 80, 20)
        cv2.circle(img, pt, r+1, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, pt, r, color, -1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(path))


def photos():
    import cv2
    rows = []
    with pose_model(photo=True) as model:
        for label in LABELS:
            files = sorted((ROOT/"examples").glob(label+".*"))
            if not files:
                raise ValueError("examples 폴더에서 예시 사진을 찾을 수 없습니다.")
            img = cv2.imdecode(np.fromfile(str(files[0]), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"사진을 읽지 못했습니다. {files[0].name}")
            values, marks = detect(model, img)
            if values is None:
                print(label, "검출 실패")
                continue
            preview(img, marks, OUT/"photos"/(label+".jpg"))
            print(f"{label:10} {len(values)}개 | 왼팔꿈치 {values[13,3]:.3f}  "
                  f"오른팔꿈치 {values[14,3]:.3f}  왼손목 {values[15,3]:.3f}  오른손목 {values[16,3]:.3f}")
            for i, (x, y, z, v) in enumerate(values):
                rows.append(dict(example=label, landmark=i, x=x, y=y, z=z, visibility=v))
    save_csv(OUT/"photo_check.csv", rows)
    print("사진 점검만 실행했습니다. 학습·정확도 계산에 쓰지 않습니다.")
    print("결과 위치", OUT/"photos")


def extract_3d_keypoints(video, dest, digest):
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"열 수 없는 영상입니다. H.264 MP4로 변환해 보세요. {video.name}")
    frames = []
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    last = -1
    try:
        with pose_model() as model:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                values, marks = detect(model, frame)
                if values is None:
                    # 검출이 안 된 시점도 보존해야 누락 길이를 잴 수 있다.
                    values = np.full((33, 4), np.nan, dtype=np.float32)
                elif last < 0 or (last < expected//2 <= len(frames)):
                    last = len(frames)
                    rel = video.relative_to(VIDEOS)
                    preview(frame, marks, OUT/"preview"/rel.parent/(rel.name+".jpg"))
                frames.append(values)
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"읽힌 프레임이 없습니다. {video.name}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, pose=np.stack(frames), fps=fps, expected=expected,
                        sha256=digest, version=VERSION)
    tmp.replace(dest)


def prepare(is_test=False):
    """원본이 있으면 새 파일만 추출한다. 원본 없이 재실행할 때는 저장한 목록을 쓴다."""
    folders()
    parts = ("test",) if is_test else DEV
    manifest = manifest_path(is_test)
    paths = [p for s in parts for c in LABELS for p in sorted((VIDEOS/s/c).iterdir())
             if p.is_file() and p.suffix.lower() in SUFFIXES]
    if not paths:
        if manifest.is_file():
            print("원본 영상이 없어 저장된 키포인트 목록으로 재실행합니다.", manifest.name)
            return read_json(manifest)
        raise ValueError(f"영상이 없습니다. 예시 경로  data/raw_videos/{parts[0]}/forehand/f01.mp4")
    seen = {}
    records = []
    for path in paths:
        name = path.relative_to(VIDEOS).as_posix()
        digest = sha256(path)
        if digest in seen:
            raise ValueError(f"동일한 영상을 두 번 넣었습니다. {seen[digest]} / {name}")
        seen[digest] = name
        records.append(dict(file=name, sha256=digest))
    if is_test and manifest_path(False).exists():
        used = {r["sha256"] for r in read_json(manifest_path(False))}
        for record in records:
            if record["sha256"] in used:
                raise ValueError("학습 또는 검증과 동일한 테스트 영상이 있습니다. " + record["file"])
    for record in records:
        name, digest = record["file"], record["sha256"]
        dest = RAW/(name+".npz")
        if dest.exists():
            try:
                with np.load(dest, allow_pickle=False) as saved:
                    if str(saved["sha256"]) == digest and str(saved["version"]) == VERSION:
                        continue
            except (OSError, ValueError, KeyError):
                print("손상된 키포인트를 다시 추출합니다.", name)
        print("좌표 추출 중", name, flush=True)
        extract_3d_keypoints(VIDEOS/name, dest, digest)
    save_json(manifest, records)
    return records
