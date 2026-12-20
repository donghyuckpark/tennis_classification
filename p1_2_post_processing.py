"""누락 구간의 길이를 확인하고 내부 1~2프레임만 보간한다."""
from pathlib import Path

import numpy as np
from .common import RAW, OUT, LABELS, DEV, save_csv


def repair(xyz):
    valid = np.isfinite(xyz).all(axis=(1, 2))
    ids = np.flatnonzero(valid)
    if len(ids) < 2:
        return None, 0, "자세가 거의 검출되지 않음"
    if not (valid[0] and valid[-1]):
        return None, 0, "처음 또는 끝에 누락이 있음. 양끝을 확인하고 다시 자르세요."
    if np.diff(ids).max() > 3:
        return None, 0, "3프레임 이상 연속 누락. 해당 구간을 확인하세요."
    fixed = xyz.copy()
    for a, b in zip(ids[:-1], ids[1:]):
        for t in range(a+1, b):
            fixed[t] = xyz[a] + (xyz[b]-xyz[a]) * ((t-a)/(b-a))
    return fixed, int((~valid).sum()), "OK"


def inspect_records(records, is_test=False):
    from .p1_create_raw_keypoints import VERSION
    if not records:
        raise ValueError("저장된 키포인트 목록이 비어 있습니다.")
    rows, videos, seen = [], [], set()
    for record in records:
        filename = record["file"]
        key = Path(filename)
        if len(key.parts) != 3 or key.is_absolute() or ".." in key.parts:
            raise ValueError("키포인트 목록의 파일 경로를 확인하세요.")
        split, label, name = key.parts
        if split not in (("test",) if is_test else DEV) or label not in LABELS:
            raise ValueError("분할 또는 라벨이 올바르지 않습니다. " + filename)
        if record["sha256"] in seen:
            raise ValueError("같은 영상이 중복되었습니다. " + filename)
        seen.add(record["sha256"])
        with np.load(RAW/(filename+".npz"), allow_pickle=False) as z:
            if record["sha256"] != str(z["sha256"]):
                raise ValueError("키포인트와 원본 정보가 다릅니다. " + filename)
            if str(z["version"]) != VERSION:
                raise ValueError("좌표 추출 버전이 다릅니다. 원본으로 다시 추출하세요. " + filename)
            pose, fps, expected = z["pose"], float(z["fps"]), int(z["expected"])
        if pose.ndim != 3 or pose.shape[1:] != (33, 4):
            raise ValueError("키포인트 배열의 크기가 올바르지 않습니다. " + filename)
        xyz = pose[:, :, :3]
        valid = np.isfinite(xyz).all(axis=(1, 2))
        fixed, count, status = repair(xyz)
        if expected > len(xyz)+2:
            status = "읽힌 프레임이 영상 정보보다 적습니다. MP4 변환 후 다시 확인하세요."
            fixed = None
        if fixed is not None and len(fixed) < 30:
            status = "30프레임 미만. 30프레임 비교를 위해 더 긴 영상을 사용하세요."
            fixed = None
        low = ((pose[:, 15:17, 3] < 0.75).any(axis=1) & valid).sum()
        elbows = ((pose[:, 13:15, 3] < 0.75).any(axis=1) & valid).sum()
        bad = np.flatnonzero(~valid)
        print(f"{filename} | 검출 {valid.sum()}/{len(xyz)} | 보간 {count} | 손목 가시성 낮음 {low} | 팔꿈치 가시성 낮음 {elbows} | {status}")
        rows.append(dict(file=filename, fps=round(fps, 2), frames=len(xyz), detected=int(valid.sum()),
                         missing=len(bad), missing_index_0based=" ".join(map(str, bad)), interpolated=count,
                         low_wrist_frames=int(low), low_elbow_frames=int(elbows), status=status))
        if fixed is not None:
            videos.append(dict(file=filename, split=split, y=LABELS.index(label), xyz=fixed))
    save_csv(OUT/("quality_test.csv" if is_test else "quality_train_val.csv"), rows)
    return videos
