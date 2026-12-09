"""Strict, JSON-serializable experiment configuration; paths are relative to cwd."""
from dataclasses import asdict, dataclass, field
import math
from pathlib import Path


E1_TRANSFORMS = (
    'identity', 'center_0.8', 'power_0.5', 'power_2',
    'temperature_0.5', 'temperature_2',
    'local_noise', 'missed_patch', 'extra_patch',
)


@dataclass(frozen=True)
class ExperimentConfig:
    manifest: str
    objects: str
    output: str
    prompt_version: str = 'v2'
    protocol: str = 'text'
    source: str = 'real'
    representation: str = 'raw'
    dino: str = 'none'
    backbone: str = 'small'
    head: str = 'direct'
    parameter_matched: bool = False
    seed: int = 0
    steps: int = 1500
    batch_size: int = 4
    lr: float = 0.001
    optimizer: str = 'adam'
    weight_decay: float = 0.0
    bce_weight: float = 1.0
    dice_weight: float = 1.0
    points: int = 2048
    neighbors: int = 16
    binary_threshold: float = 0.5
    output_thresholds: list = field(default_factory=lambda: [0.3, 0.4, 0.5, 0.6, 0.7])
    coverage_threshold: float = 0.1
    transforms: list = field(default_factory=lambda: ['identity'])
    train_ids: dict | None = None
    pca: str | None = None
    device: str = 'cpu'
    threads: int = 4
    log_every: int = 100
    pn_centroids: list = field(default_factory=lambda: [256, 64])
    pn_radii: list = field(default_factory=lambda: [0.2, 0.4])
    pn_neighbors: int = 32

    def __post_init__(self):
        if type(self.parameter_matched) is not bool:
            raise ValueError('parameter_matched must be a JSON boolean')
        if not isinstance(self.prompt_version, str) or not self.prompt_version:
            raise ValueError('prompt_version must be a nonempty string')
        choices = {
            'protocol': ('text', 'click'), 'source': ('real', 'sim', 'legacy', 'mixed'),
            'representation': ('raw', 'binary', 'augment', 'rank'),
            'dino': ('none', 'pca64', 'shuffled'), 'backbone': ('small', 'pointnet2'),
            'head': ('direct', 'residual'), 'optimizer': ('adam', 'adamw'),
        }
        for key, options in choices.items():
            if getattr(self, key) not in options:
                raise ValueError(f'{key} must be one of {options}')
        for key in ('steps', 'batch_size', 'points', 'neighbors', 'threads', 'log_every', 'pn_neighbors'):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f'{key} must be a positive integer')
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError('seed must be a nonnegative integer')
        if self.source == 'mixed' and self.batch_size % 2:
            raise ValueError('50/50 mixed training requires an even batch_size')
        for key in ('lr', 'weight_decay', 'bce_weight', 'dice_weight'):
            value = getattr(self, key)
            if not math.isfinite(value) or value < 0 or (key == 'lr' and value == 0):
                raise ValueError(f'Invalid {key}')
        if self.bce_weight + self.dice_weight == 0:
            raise ValueError('At least one loss weight must be positive')
        if not 0 < self.binary_threshold < 1 or not 0 <= self.coverage_threshold <= 1:
            raise ValueError('Invalid prompt threshold')
        if not self.output_thresholds or any(not 0 < t < 1 for t in self.output_thresholds):
            raise ValueError('output_thresholds must lie strictly in (0,1)')
        if not self.transforms or self.transforms[0] != 'identity' or len(set(self.transforms)) != len(self.transforms):
            raise ValueError('Unique evaluation transforms must start with identity')
        if any(t not in E1_TRANSFORMS for t in self.transforms):
            raise ValueError(f'transforms must be drawn from {E1_TRANSFORMS}')
        if self.dino == 'none' and self.pca is not None:
            raise ValueError('pca must be null without DINO')
        if self.parameter_matched and (self.dino != 'none' or self.backbone != 'small'):
            raise ValueError('Parameter-matched control is the small network without DINO')
        if self.train_ids is not None and set(self.train_ids) != {'file', 'key'}:
            raise ValueError('train_ids requires exactly file and key')
        if len(self.pn_centroids) != 2 or any(type(n) is not int or n < 1 for n in self.pn_centroids):
            raise ValueError('pn_centroids requires two positive integers')
        if len(self.pn_radii) != 2 or any(not math.isfinite(r) or r <= 0 for r in self.pn_radii):
            raise ValueError('pn_radii requires two positive radii')
        for key in ('manifest', 'objects', 'output'):
            if not str(getattr(self, key)).strip():
                raise ValueError(f'{key} is required')

    def to_dict(self):
        return asdict(self)

    def resolved(self):
        values = self.to_dict()
        for key in ('manifest', 'objects', 'output', 'pca'):
            if values[key] is not None:
                values[key] = str(Path(values[key]).resolve())
        if values['train_ids']:
            values['train_ids']['file'] = str(Path(values['train_ids']['file']).resolve())
        return ExperimentConfig(**values)
