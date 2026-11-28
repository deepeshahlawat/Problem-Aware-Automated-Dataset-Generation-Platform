"""Central configuration.

README rule 9: thresholds, weights and half-lives live here, not hard-coded in stages.
Values are starting defaults to be tuned during evaluation, not proven constants.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import AliasChoices, BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelPrice(BaseModel):
    """USD per 1M tokens."""

    input: float
    output: float


# List prices (USD / 1M tokens). Fallback for cost reporting only: OpenRouter
# responses carry the actual billed cost, which takes precedence when present.
MODEL_PRICES: dict[str, ModelPrice] = {
    # Anthropic first-party, cached 2026-11-03
    "claude-opus-5-5": ModelPrice(input=4.00, output=20.00),
    "claude-sonnet-5-5": ModelPrice(input=2.00, output=10.00),
    "claude-haiku-5-5": ModelPrice(input=0.10, output=0.50),
    # OpenRouter, from /api/v1/models on 2026-11-14
    "meta/muse-ember": ModelPrice(input=0.10, output=0.50),
    "openai/gpt-6-luna": ModelPrice(input=0.10, output=0.50),
    "xiaomi/mimo-v2.6-flash": ModelPrice(input=0.14, output=0.28),
    "anthropic/claude-haiku-5.5": ModelPrice(input=0.10, output=0.50),
    "deepseek/deepseek-v4.1-flash-1017": ModelPrice(input=0.038, output=0.50),
    "openai/gpt-6.1-terra": ModelPrice(input=1.00, output=5.00),
}


class TrustWeights(BaseModel):
    """README section 13.1."""

    authority: float = 0.35
    freshness: float = 0.20
    coverage: float = 0.20
    structure: float = 0.15
    accessibility: float = 0.10


class AuthorityScores(BaseModel):
    official: float = 1.0
    academic_or_open_repo: float = 0.8
    community: float = 0.6
    commercial_scrape: float = 0.5
    unknown: float = 0.3


class ExtractionFactors(BaseModel):
    """README section 13.3. LLM + unverified is rejected outright (no factor)."""

    api: float = 1.0
    file: float = 1.0
    html_table: float = 0.95
    jsonld: float = 0.9
    llm_verified: float = 0.75
    derived: float = 1.0


class RelevanceConfig(BaseModel):
    """README section 16. Fusion weights are justified by ablation E11, not assumed."""

    w_model: float = 0.40
    w_stat: float = 0.30
    w_semantic: float = 0.30
    tier_high: float = 0.70
    tier_medium: float = 0.40
    tier_low: float = 0.15
    id_unique_ratio: float = 0.95
    leakage_r2: float = 0.98
    leakage_auc: float = 0.99
    pair_leakage_r2: float = 0.98  # log(target) ~ log(a) + log(b): target = a*b or a = target/b
    near_constant_share: float = 0.99
    too_good_score: float = 0.99  # holdout score at or above this is flagged as suspicious
    holdout_share: float = 0.2  # final test split, untouched until the single final score
    max_rows_signals: int = 20_000  # rows sampled for signals and strategy CV (speed)
    permutation_repeats: int = 5
    semantic_neutral: float = 0.5  # used when no LLM is available (reported)
    lgbm_params: dict = Field(default_factory=lambda: {
        "n_estimators": 200, "learning_rate": 0.05, "num_leaves": 31,
        "min_child_samples": 10, "subsample": 0.9, "subsample_freq": 1,
        "colsample_bytree": 0.9, "verbose": -1,
    })


class SelectionConfig(BaseModel):
    """README section 16.4 (three strategies, nested CV)."""

    epsilon_relative: float = 0.005
    max_candidate_sources: int = 8
    max_no_improvement: int = 2
    outer_folds: int = 5
    inner_folds: int = 3
    random_seed: int = 42


class RecencyConfig(BaseModel):
    """README section 14."""

    min_weight: float = 0.05
    half_life_fast: float = 2.0
    half_life_medium: float = 5.0
    half_life_slow: float = 15.0


class DiscoveryConfig(BaseModel):
    """Stage 2 (design spec sections 10, 13.1, 15)."""

    structure_by_kind: dict[str, float] = Field(
        default_factory=lambda: {
            "api": 1.0, "file": 1.0, "open_repo": 1.0,
            "html_table": 0.8, "jsonld": 0.7, "web_page": 0.3,
        }
    )
    # Licences treated as open (lower-case substrings).
    open_licences: list[str] = Field(
        default_factory=lambda: [
            "cc0", "cc-by", "cc by", "odbl", "odc-by", "pddl", "mit", "apache",
            "public domain", "godl", "open government", "ogl", "gpl",
        ]
    )
    accessibility_open: float = 1.0
    accessibility_unknown: float = 0.5
    freshness_unknown: float = 0.3
    min_trust: float = 0.35
    # An entity source must cover at least max(abs, frac * n_features) non-target features.
    min_feature_overlap_abs: int = 2
    min_feature_overlap_frac: float = 0.25
    max_entity_sources: int = 3
    found_coverage: float = 0.8  # >= this non-null share counts as "found", else "partial"
    sample_rows: int = 200
    min_rows_floor: int = 200
    min_rows_per_feature: int = 10
    hf_search_limit: int = 12
    # Live Hugging Face search is the fallback when no registered file fits the problem.
    hf_fallback: bool = True
    hf_cache_dir: str = "data/raw/hf"
    hf_max_bytes: int = 150_000_000
    hf_max_rows: int = 50_000  # plenty for training; keeps a live run to about a minute


class IntegrationConfig(BaseModel):
    """Stage 4 (design spec section 10, decisions D2/D3)."""

    # Currency conversion runs ONLY with a configured rate. Rates are units of
    # `currency_base` per 1 unit of the currency, with the date they were taken.
    # Example: {"EUR": 1.08, "INR": 0.012} with currency_rates_as_of="2026-11-14".
    currency_base: str = "USD"
    currency_rates: dict[str, float] = Field(default_factory=dict)
    currency_rates_as_of: Optional[str] = None
    near_dup_threshold: float = 0.9
    minhash_perm: int = 128
    signature_round_sig: int = 2  # significant digits for numeric values in the signature
    target_conflict_rel_tol: float = 0.05  # duplicates whose targets differ more are flagged
    max_impute_share: float = 0.4  # above this missing share a column is left null
    missing_category: str = "__missing__"


class ValidationConfig(BaseModel):
    """Stage 5 (design spec sections 10, 13.2, 13.3)."""

    soft_penalty: float = 0.8  # validation_factor multiplier per failed soft check
    outlier_iqr_k: float = 3.0  # flag (never delete) values beyond Q1-k*IQR / Q3+k*IQR
    max_excluded_share: float = 0.3  # more rows excluded than this -> needs review
    # A soft range/vocabulary rule broken by more than this share of non-null values is
    # treated as a spec/data mismatch (unit, currency, vocabulary), not as bad rows.
    rule_mismatch_share: float = 0.5
    agreement_confirmed: float = 1.0
    agreement_single: float = 0.9
    agreement_disagree: float = 0.6
    trust_band_high: float = 0.7
    trust_band_medium: float = 0.4
    # Numeric features whose name or unit contains one of these can never be negative.
    nonnegative_tokens: list[str] = Field(default_factory=lambda: [
        "price", "cost", "salary", "income", "area", "size", "sqft", "sqm", "weight", "kg",
        "age", "years", "distance", "km", "count", "num", "number", "bedroom", "bathroom",
        "room", "ram", "storage", "gb", "inches", "inch", "hours", "rainfall", "mm", "yield",
        "inr", "usd", "eur", "floor", "parking", "tonnes", "hectare",
    ])


def hard_min_rows(n_features: int, settings: "Settings") -> int:
    """Statistical floor below which a dataset is not delivered. The spec's own min_rows
    is the requirement analyser's guess (it once asked 3,000 rows of a 731-day series),
    so falling short of it only warns; falling short of this floor blocks."""
    d = settings.discovery
    return max(d.min_rows_floor, d.min_rows_per_feature * max(n_features, 1))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DSAGENT_",
        # the project's own .env (found wherever the app starts); a .env in the cwd overrides it
        env_file=(str(Path(__file__).resolve().parents[2] / ".env"), ".env"),
        env_file_encoding="utf-8", extra="ignore",
    )

    # "openrouter" (default: cheapest to develop on) or "anthropic".
    # Model choice rationale: docs/MODEL_CHOICE.md
    llm_provider: Literal["openrouter", "anthropic"] = "openrouter"
    llm_model_planner: str = "meta/muse-ember"
    llm_model_cheap: str = "openai/gpt-6-luna"
    openrouter_api_key: Optional[SecretStr] = Field(
        default=None, validation_alias=AliasChoices("OPENROUTER_API_KEY", "DSAGENT_OPENROUTER_API_KEY")
    )
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    llm_max_tokens: int = 16000
    llm_max_retries_invalid_output: int = 2
    prompt_cache_namespace: str = "v1"

    max_tokens_per_run: int = 500_000
    max_cost_per_run: float = 2.00
    max_pages_per_run: int = 200

    cache_db_path: Path = Path(".cache/llm_cache.sqlite")
    source_allowlist_path: Path = Path("configs/allowlist.txt")
    user_agent: str = "dsagent-research-bot/0.1 (academic project)"

    trust: TrustWeights = Field(default_factory=TrustWeights)
    authority: AuthorityScores = Field(default_factory=AuthorityScores)
    extraction: ExtractionFactors = Field(default_factory=ExtractionFactors)
    relevance: RelevanceConfig = Field(default_factory=RelevanceConfig)
    selection: SelectionConfig = Field(default_factory=SelectionConfig)
    recency: RecencyConfig = Field(default_factory=RecencyConfig)
    discovery: DiscoveryConfig = Field(default_factory=DiscoveryConfig)
    integration: IntegrationConfig = Field(default_factory=IntegrationConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    source_manifest_path: Path = Path("data/sources.json")
    context_registry_path: Path = Path("configs/context_sources.json")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
