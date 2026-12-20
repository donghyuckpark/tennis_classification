"""입력 영상 하나에 정답 하나. 수업의 30/15 방식과 초안의 32시점 방식을 분리한다."""
import numpy as np
from .common import LABELS, DEV


def create_sequences(motion, mode):
    x = motion.reshape(len(motion), 99)
    if mode == "baseline":
        # 원본 p2와 동일하게 30프레임을 15프레임 간격으로 수집한다.
        return np.stack([x[i:i+30] for i in range(0, len(x)-30+1, 15)])
    # 한 타구의 양 끝을 포함한 32개 시점. 중간 좌표는 선형 보간한다.
    times = np.linspace(0, len(x)-1, 32)
    a = np.floor(times).astype(int)
    b = np.minimum(a+1, len(x)-1)
    seq = x[a] + (x[b]-x[a]) * (times-a)[:, None].astype(np.float32)
    if mode in ("delta", "gru"):
        # 첫 시점의 차이는 0이다. 차이는 초당 속도가 아니라 정규화된 시간 간격당 변화량이다.
        diff = np.diff(seq, axis=0, prepend=seq[:1])
        seq = np.concatenate([seq, diff], axis=1)
    return seq[None].astype(np.float32)


def build_dataset(videos, mode, is_test=False):
    data = {}
    for split in (("test",) if is_test else DEV):
        clips = [v for v in videos if v["split"] == split]
        counts = [sum(v["y"] == i for v in clips) for i in range(len(LABELS))]
        print(split, "영상 수", dict(zip(LABELS, counts)))
        if min(counts) == 0:
            raise ValueError(f"{split}에 각 동작이 1개 이상 있어야 합니다. data/raw_videos 및 results/quality 파일을 확인하세요.")
        seqs = [create_sequences(v["xyz"], mode) for v in clips]
        n = [len(s) for s in seqs]
        labels = np.asarray([v["y"] for v in clips], dtype=np.int64)
        data[split] = dict(x=np.concatenate(seqs), y=labels, windows=n,
                           files=[v["file"] for v in clips], y_windows=np.repeat(labels, n))
        print("입력 모양", data[split]["x"].shape, "  (구간 수, 시점 수, 시점당 특징 수)")
    return data
