"""Step 2 package exports: arithmetic task generator, strict parser/verifier, and TRL adapter."""
try:
    from .checker import (
        CheckResult,
        DEFAULT_CONFIG,
        Outcome,
        RewardConfig,
        evaluate_completion,
        extract_completion_text,
        strip_thinking,
    )
    from .tasks import (
        ABSTAIN_HINTS,
        ALL_TIER_NAMES,
        ALL_TIER_SPECS,
        CONTROL_TIER,
        SYSTEM_PROMPT,
        TIER_NAMES,
        TIER_SPECS,
        TierSpec,
        build_splits,
        build_system_prompt,
        build_user_message,
        canonical_expression,
        parse_tier_weights,
        save_datasets,
    )
    from .trl_integration import (
        CollapseTracker,
        make_trl_reward_func,
        summarize_outcomes,
    )
except ImportError:
    from checker import (
        CheckResult,
        DEFAULT_CONFIG,
        Outcome,
        RewardConfig,
        evaluate_completion,
        extract_completion_text,
        strip_thinking,
    )
    from tasks import (
        ABSTAIN_HINTS,
        ALL_TIER_NAMES,
        ALL_TIER_SPECS,
        CONTROL_TIER,
        SYSTEM_PROMPT,
        TIER_NAMES,
        TIER_SPECS,
        TierSpec,
        build_splits,
        build_system_prompt,
        build_user_message,
        canonical_expression,
        parse_tier_weights,
        save_datasets,
    )
    from trl_integration import (
        CollapseTracker,
        make_trl_reward_func,
        summarize_outcomes,
    )

__all__ = [
    "ABSTAIN_HINTS",
    "ALL_TIER_NAMES",
    "ALL_TIER_SPECS",
    "CONTROL_TIER",
    "CheckResult",
    "CollapseTracker",
    "DEFAULT_CONFIG",
    "Outcome",
    "RewardConfig",
    "SYSTEM_PROMPT",
    "TIER_NAMES",
    "TIER_SPECS",
    "TierSpec",
    "build_splits",
    "build_system_prompt",
    "build_user_message",
    "canonical_expression",
    "evaluate_completion",
    "extract_completion_text",
    "make_trl_reward_func",
    "parse_tier_weights",
    "save_datasets",
    "strip_thinking",
    "summarize_outcomes",
]
