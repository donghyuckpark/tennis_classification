"""검증으로 고른 한 모델에만 독립 테스트를 적용한다."""
from pathlib import Path
import torch

from .common import LABELS, ROOT, OUT, VIDEOS, read_json, manifest_path
from .compare import select_best
from .p1_create_raw_keypoints import prepare
from .p1_2_post_processing import inspect_records
from .p2_create_dataset import build_dataset
from .p3_train_mlp import make_model, evaluate, report


def test_selected(mode=None, *, clips=True):
    selected = select_best()
    if mode is not None and mode != selected:
        raise ValueError(f"검증에서 선정한 모델은 {selected}입니다. python start.py test 로 실행하세요.")
    mode = selected
    torch.set_num_threads(1)
    ckpt = ROOT/"checkpoints"/(mode+".pth")
    saved = torch.load(ckpt, map_location="cpu", weights_only=True)
    cfg = saved["settings"]
    if (cfg != read_json(OUT/mode/"val"/"settings.json")
            or cfg["labels"] != list(LABELS) or cfg["mode"] != mode
            or cfg["train_val_files"] != read_json(manifest_path(False))):
        raise ValueError("가중치에 기록된 학습 설정과 검증 기록이 다릅니다. 다시 학습하세요.")
    records = prepare(is_test=True)
    used = {r["sha256"] for r in cfg["train_val_files"]}
    if any(r["sha256"] in used for r in records):
        raise ValueError("학습·검증과 동일한 테스트 영상이 있습니다. 독립 영상을 사용하세요.")
    videos = inspect_records(records, is_test=True)
    if len(videos) != len(records):
        raise ValueError("읽을 수 없는 테스트 영상이 있습니다. results/quality_test.csv를 확인하세요.")
    part = build_dataset(videos, mode, is_test=True)["test"]
    model = make_model(mode, cfg["shape"])
    model.load_state_dict(saved["state"])
    stats, rows = evaluate(model, part)
    report(OUT/mode/"test", stats, rows)
    if clips:
        for row in rows:
            src = VIDEOS/row["file"]
            if src.exists():
                from .demo import render
                dst = OUT/"demo"/mode/row["true"]/(Path(row["file"]).name+".mp4")
                render(src, dst, row["true"], row["pred"], row["score"])
    return mode
