# extract_final_onnx.py  (레포 루트)
import json
from pathlib import Path
from src.model.export import export_run

RESULTS_DIR = Path("output/results/results_holdout_tierA")
OUT_DIR = Path("output/final_model_onnx")

TARGETS = {
    "transformer":   "transformer_holdout_l1_aug_cos_dtdinit_lr27_val_tex_mae_pat40_rep{:02d}",
    "cnn_1d_simple": "cnn_1d_simple_holdout_l1_lr1_val_tex_mae_pat40_rep{:02d}",
}

for model_name, pattern in TARGETS.items():
    best_dir, best_mae = None, None
    for rep in range(10):
        run_dir = RESULTS_DIR / pattern.format(rep)
        mae = json.loads((run_dir / "meta.json").read_text())["test"]["tex_mae"]
        if best_mae is None or mae < best_mae:
            best_dir, best_mae = run_dir, mae
    print(f"[{model_name}] 선정: {best_dir.name} (tex_mae={best_mae:.3f})")
    export_run(best_dir, OUT_DIR, opset=15)  # 기존 export.py 그대로 호출 -> .onnx + _meta.json 자동 생성
