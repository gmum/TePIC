"""Add the TePIC reward hyper-parameters (--purity_*, --concept_*) to the installed ms-swift.

ms-swift injects reward constructor arguments from its CLI arguments by name, and upstream has no
generic way to declare new ones, so GRPOArgumentsMixin gets a few extra fields. Idempotent.

  pip install "ms-swift==3.10.0" && python scripts/patch_swift.py
"""
import importlib.util
from pathlib import Path

FIELDS = """\
    # TePIC rewards (tepic/rewards.py)
    purity_model_name: str = 'resnet34'
    purity_custom_weights_path: Optional[str] = None
    purity_num_classes: int = 1000
    purity_flux_model_id: str = 'black-forest-labs/FLUX.1-schnell'
    purity_gen_steps: int = 4
    purity_guidance_scale: float = 0.0
    purity_gen_resolution: int = 256
    purity_num_prototypes_per_prompt: int = 4
    purity_log_every_n_steps: int = 50
    purity_log_max_groups: int = 2
    purity_shared_seeds: bool = False
    concept_sibling_lambda: float = 0.5
    concept_gate_tau: float = 0.0
    concept_len_min: int = 4
    concept_len_target: int = 12
    concept_len_max: int = 30
    concept_copy_tau: float = 0.4
    concept_require_tag: bool = False
    concept_gen_chunk: int = 16

"""
ANCHOR = "    reward_model: Optional[List[str]] = None\n"
MARK = "# TePIC rewards"


def main():
    spec = importlib.util.find_spec("swift")
    assert spec and spec.origin, "ms-swift is not installed (pip install 'ms-swift==3.10.0')"
    path = Path(spec.origin).parent / "trainers" / "arguments.py"
    src = path.read_text()
    if MARK in src:
        print(f"[patch_swift] {path}: already patched")
        return
    assert src.count(ANCHOR) == 1, f"anchor not found in {path}: is this ms-swift 3.10.x?"
    path.write_text(src.replace(ANCHOR, FIELDS + ANCHOR))
    print(f"[patch_swift] added {FIELDS.count(' = ')} fields to {path}")


if __name__ == "__main__":
    main()
