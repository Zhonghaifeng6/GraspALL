from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


@dataclass
class GraspALLConfig:
    data_roots: Tuple[Path, ...] = (
        Path("data/Bed"),
        Path("data/SofaTestModel/Sofa"),
    )
    output_dir: Path = Path("outputs")
    image_size: int = 384
    num_classes: int = 9
    class_names: Tuple[str, ...] = (
        "background",
        "hat",
        "scarf",
        "sock",
        "tie",
        "top",
        "trousers",
        "underpants",
        "glove",
    )
    class_aliases: dict = field(default_factory=lambda: {
        "background": "background",
        "unlabelled": "background",
        "unlabeled": "background",
        "brief": "underpants",
        "underpants": "underpants",
        "socks": "sock",
        "sock": "sock",
    })

    num_curves: int = 12
    curve_nodes: int = 256
    plc_temperature: float = 0.07
    base_channels: int = 64
    encoder_levels: int = 4
    library_alpha: float = 0.05
    illumination_count: int = 12
    max_groups_per_scene: int = 882
    train_groups_per_scene: int = 542
    eval_groups_per_scene: int = 17
    test_groups_per_scene: int = 323

    batch_size: int = 1
    epochs: int = 100
    stage1_batch_size: int = 1
    stage2_batch_size: int = 1
    stage3_batch_size: int = 2
    stage1_epochs: int = 50
    stage2_epochs: int = 50
    stage3_epochs: int = 25
    seed: int = 42
    early_stop_patience: int = 20
    early_stop_min_delta: float = 0.002
    lr: float = 2e-4
    num_workers: int = 2
    device: str = "cuda"
    save_every: int = 1
    vis_every: int = 1
    stage1_checkpoint: str = "best"
    stage2_checkpoint: str = "best"
    lambda_recon: float = 1.0
    lambda_sc: float = 0.1
    lambda_plc_kmeans: float = 0.05
    lambda_plc_balance: float = 0.05
    lambda_plc_entropy: float = 0.002
    lambda_plc_diversity: float = 0.02
    lambda_bce: float = 1.0
    lambda_edge_dice: float = 0.5
    lambda_seg: float = 1.0
    lambda_dice: float = 0.5
    lambda_retinex: float = 0.02
    oracle_routing: bool = False

    def ensure_output(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @property
    def stage1_dir(self) -> Path:
        return self.output_dir / "stage1"

    @property
    def stage2_dir(self) -> Path:
        return self.output_dir / "stage2"

    @property
    def stage3_dir(self) -> Path:
        return self.output_dir / "stage3"

    def class_index(self, name: str) -> int:
        key = name.strip().lower()
        key = self.class_aliases.get(key, key)
        if key not in self.class_names:
            return 0
        return self.class_names.index(key)
