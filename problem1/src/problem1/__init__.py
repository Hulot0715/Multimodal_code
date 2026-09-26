"""问题一多模态特征提取与时序对齐项目。"""

from .config import ConfigurationError, PipelineConfig, load_pipeline_config
from .review import (
    PendingReviewError,
    ReviewDataError,
    automatic_alignment_decision,
    automatic_source_decision,
    merge_alignment_review,
    merge_source_review,
)
from .manifest import (
    ManifestDataError,
    ManifestResult,
    assemble_quality_manifest,
    assemble_source_manifest,
    build_source_manifest_from_config,
)
from .package import PackageResult, PackagingError, build_final_package_from_config
from .runner import (
    GROUPS,
    STAGES,
    StageExecutionError,
    StageResult,
    StageSpec,
    resolve_stage_names,
    run_pipeline,
)
from .schema import SchemaValidationError, ValidationReport, validate_feature_package

__all__ = [
    "ConfigurationError",
    "PipelineConfig",
    "PendingReviewError",
    "ReviewDataError",
    "SchemaValidationError",
    "ValidationReport",
    "load_pipeline_config",
    "ManifestDataError",
    "ManifestResult",
    "PackageResult",
    "PackagingError",
    "StageExecutionError",
    "StageResult",
    "StageSpec",
    "STAGES",
    "GROUPS",
    "assemble_quality_manifest",
    "assemble_source_manifest",
    "automatic_alignment_decision",
    "automatic_source_decision",
    "merge_alignment_review",
    "merge_source_review",
    "build_final_package_from_config",
    "build_source_manifest_from_config",
    "resolve_stage_names",
    "run_pipeline",
    "validate_feature_package",
]
