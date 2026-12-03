from __future__ import annotations

import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import LinearSVC

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover

    class _SimpleProgress:
        def __init__(self, total: int, desc: str, **_: Any) -> None:
            self.total = total
            self.n = 0
            self.desc = desc

        def set_postfix(self, *_: Any, **__: Any) -> None:
            return

        def update(self, n: int = 1) -> None:
            self.n += n

        def close(self) -> None:
            return

    class tqdm:  # type: ignore[no-redef]
        @staticmethod
        def write(message: str) -> None:
            print(message)

        def __new__(cls, *args: Any, **kwargs: Any) -> _SimpleProgress:
            return _SimpleProgress(*args, **kwargs)


@dataclass(frozen=True)
class SplitConfig:
    test_size: float
    validation_size: float
    random_state: int


@dataclass(frozen=True)
class DataConfig:
    csv: Path
    target_label_col: str
    target_transform: str
    isbn_col: str
    dedup_by_normalized_isbn: bool
    max_rows: int | None
    # External-test mode: evaluate on a fixed CSV (e.g. the same 1,000 books
    # used by the LLM routes) and exclude those record_ids from the training pool.
    test_csv: Path | None = None
    exclude_test_ids: bool = False
    record_id_col: str = "record_id"


@dataclass(frozen=True)
class OutputConfig:
    dir: Path
    summary_file: str


@dataclass(frozen=True)
class BaselineConfig:
    routes: list[str]
    variant_codes: list[str]
    models: list[str]


@dataclass(frozen=True)
class TrainConfig:
    profile_name: str | None
    data: DataConfig
    split: SplitConfig
    output: OutputConfig
    baseline: BaselineConfig


ROUTE_TEXT = "route_text"
ROUTE_TEXT_STRUCT = "route_text_struct"
ROUTE_PRIOR = "route_prior"


TEXT_ONLY_MODELS = {"nb", "lr", "svm"}
TEXT_STRUCT_MODELS = {"lr"}


def _safe_name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", (value or "").strip()).strip("-").lower()


def _clean_cell(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() == "nan":
        return ""
    return text


def _deep_merge_dict(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dict(merged[key], value)
        else:
            merged[key] = value
    return merged


def _variant_fields_from_code(code: str) -> list[str]:
    token_to_field = {
        "T": "title",
        "A": "abstract",
        "S": "subjects_650",
        "P": "publisher",
    }

    normalized = code.strip().upper()
    if not normalized:
        return []

    fields: list[str] = []
    for token in normalized.split("+"):
        token = token.strip()
        if not token:
            continue
        if token not in token_to_field:
            raise ValueError(f"Unsupported variant token '{token}' in code '{code}'")

        field = token_to_field[token]
        if field not in fields:
            fields.append(field)
    return fields


def _normalize_isbn(value: Any) -> str:
    text = _clean_cell(value).upper()
    if not text:
        return ""

    candidates = re.findall(r"[0-9Xx][0-9Xx\-\s]{8,}[0-9Xx]", text)
    if not candidates:
        candidates = [text]

    for raw in candidates:
        compact = re.sub(r"[^0-9X]", "", raw.upper())
        if len(compact) >= 13:
            return compact[:13]
        if len(compact) >= 10:
            return compact[:10]
    return ""


def _year_bin(value: Any) -> str:
    text = _clean_cell(value)
    if not text:
        return "UNK"

    match = re.search(r"(1[5-9]\d{2}|20\d{2})", text)
    if not match:
        return "UNK"

    year = int(match.group(1))
    decade = (year // 10) * 10
    return f"{decade}s"


def _extract_ddc_int(value: Any) -> int | None:
    text = _clean_cell(value)
    if not text:
        return None
    m = re.search(r"\d{1,3}(?:\.\d+)?", text)
    if not m:
        return None
    try:
        n = int(float(m.group(0)))
    except ValueError:
        return None
    return max(0, min(999, n))


def _target_from_mode(series: pd.Series, mode: str) -> pd.Series:
    normalized_mode = (mode or "none").strip().lower()
    s = series.fillna("").astype(str).str.strip()

    if normalized_mode in {"", "none", "as_is"}:
        return s

    if normalized_mode in {"ddc_3digit", "3digit", "ddc3"}:
        return s.map(lambda x: _extract_ddc_int(x)).map(lambda n: f"{n:03d}" if n is not None else "")

    if normalized_mode in {"ddc_2digit", "2digit", "ddc2"}:
        return s.map(lambda x: _extract_ddc_int(x)).map(lambda n: f"{(n // 10):02d}" if n is not None else "")

    if normalized_mode in {"ddc_bucket", "bucket", "100"}:
        return s.map(lambda x: _extract_ddc_int(x)).map(
            lambda n: f"{(n // 100) * 100:03d}-{(n // 100) * 100 + 99:03d}" if n is not None else ""
        )

    raise ValueError(f"Unsupported target_transform: {mode}")


def _split_indices_with_fallback(
    index: pd.Index,
    y: pd.Series,
    test_size: float,
    random_state: int,
    split_name: str,
) -> tuple[pd.Index, pd.Index, bool]:
    try:
        train_idx, test_idx = train_test_split(
            index,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )
        return train_idx, test_idx, True
    except ValueError as exc:
        tqdm.write(
            f"[warn] {split_name} stratified split failed ({exc}); fallback to non-stratified split."
        )
        train_idx, test_idx = train_test_split(
            index,
            test_size=test_size,
            random_state=random_state,
            stratify=None,
        )
        return train_idx, test_idx, False


def _build_text_for_row(row: dict[str, Any], fields: list[str]) -> str:
    parts = []
    for field in fields:
        value = _clean_cell(row.get(field, ""))
        if value:
            parts.append(value)
    return " | ".join(parts)


def _load_train_config(
    config_path: Path,
    project_root: Path,
    profile: str | None = None,
) -> TrainConfig:
    if not config_path.exists():
        raise FileNotFoundError(f"Training config not found: {config_path}")

    raw_data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, dict):
        raise ValueError("Training config must be a mapping")

    selected_profile: str | None = None
    data: dict[str, Any] = raw_data
    if "profiles" in raw_data:
        profiles = raw_data.get("profiles")
        if not isinstance(profiles, dict) or not profiles:
            raise ValueError("profiles must be a non-empty mapping")

        selected_profile = (profile or raw_data.get("default_profile") or "").strip()
        if not selected_profile:
            raise ValueError(
                "Config defines profiles, but no profile was selected. "
                "Set default_profile in config or pass --profile."
            )
        if selected_profile not in profiles:
            choices = ", ".join(sorted(str(x) for x in profiles.keys()))
            raise ValueError(f"Unknown profile '{selected_profile}'. Available profiles: {choices}")

        profile_data = profiles[selected_profile]
        if not isinstance(profile_data, dict):
            raise ValueError(f"Profile '{selected_profile}' must be a mapping")

        base_data = {
            k: v for k, v in raw_data.items() if k not in {"profiles", "default_profile"}
        }
        data = _deep_merge_dict(base_data, profile_data)
    elif profile:
        raise ValueError("--profile was provided, but config does not define profiles")

    data_cfg = data.get("data", {})
    split_cfg = data.get("split", {})
    output_cfg = data.get("output", {})
    baseline_cfg = data.get("baseline", {})

    input_csv = Path(str(data_cfg.get("csv", "data/raw/cornell_filtered_plus5fields_nonempty.csv")))
    if not input_csv.is_absolute():
        input_csv = project_root / input_csv

    output_dir = Path(str(output_cfg.get("dir", "data/ml_baselines")))
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir

    max_rows = data_cfg.get("max_rows")

    test_csv_raw = data_cfg.get("test_csv")
    test_csv: Path | None = None
    if test_csv_raw not in (None, ""):
        test_csv = Path(str(test_csv_raw))
        if not test_csv.is_absolute():
            test_csv = project_root / test_csv

    return TrainConfig(
        profile_name=selected_profile,
        data=DataConfig(
            csv=input_csv,
            target_label_col=str(data_cfg.get("target_label_col", "ddc_bucket")),
            target_transform=str(data_cfg.get("target_transform", "none")),
            isbn_col=str(data_cfg.get("isbn_col", "isbn")),
            dedup_by_normalized_isbn=bool(data_cfg.get("dedup_by_normalized_isbn", True)),
            max_rows=(int(max_rows) if max_rows not in (None, "") else None),
            test_csv=test_csv,
            exclude_test_ids=bool(data_cfg.get("exclude_test_ids", False)),
            record_id_col=str(data_cfg.get("record_id_col", "record_id")),
        ),
        split=SplitConfig(
            test_size=float(split_cfg.get("test_size", 0.2)),
            validation_size=float(split_cfg.get("validation_size", 0.0)),
            random_state=int(split_cfg.get("random_state", 20260424)),
        ),
        output=OutputConfig(
            dir=output_dir,
            summary_file=str(output_cfg.get("summary_file", "ml_baseline_summary.md")),
        ),
        baseline=BaselineConfig(
            routes=[str(x).strip() for x in baseline_cfg.get("routes", [ROUTE_TEXT, ROUTE_PRIOR])],
            variant_codes=[
                str(x).strip() for x in baseline_cfg.get("variant_codes", ["T+P", "T+A", "T+S"])
            ],
            models=[
                str(x).strip().lower() for x in baseline_cfg.get("models", ["nb", "lr", "svm"])
            ],
        ),
    )


def _load_training_pool(cfg: TrainConfig) -> pd.DataFrame:
    if not cfg.data.csv.exists():
        raise FileNotFoundError(f"Training CSV not found: {cfg.data.csv}")

    df = pd.read_csv(cfg.data.csv, encoding="utf-8-sig")

    if cfg.data.max_rows is not None:
        df = df.head(cfg.data.max_rows).copy()

    if cfg.data.target_label_col not in df.columns:
        raise ValueError(f"Missing target column: {cfg.data.target_label_col}")

    df[cfg.data.target_label_col] = _target_from_mode(
        df[cfg.data.target_label_col], cfg.data.target_transform
    )

    if cfg.data.dedup_by_normalized_isbn:
        if cfg.data.isbn_col not in df.columns:
            raise ValueError(f"Missing isbn column: {cfg.data.isbn_col}")

        norm = df[cfg.data.isbn_col].map(_normalize_isbn)
        fallback_key = pd.Series([f"NOISBN-{i}" for i in range(len(df))], index=df.index)
        dedup_key = norm.where(norm != "", fallback_key)
        df = df.assign(_isbn_norm_key=dedup_key).drop_duplicates(
            subset=["_isbn_norm_key"], keep="first"
        )

    label = df[cfg.data.target_label_col].fillna("").astype(str).str.strip()
    df = df[label != ""].copy()
    return df.reset_index(drop=True)


def _build_estimator(route: str, model_name: str) -> BaseEstimator:
    if route == ROUTE_TEXT:
        if model_name == "nb":
            clf: BaseEstimator = MultinomialNB(alpha=0.5)
        elif model_name == "lr":
            clf = LogisticRegression(max_iter=1200, solver="saga")
        elif model_name == "svm":
            clf = LinearSVC()
        else:
            raise ValueError(f"Unsupported text model: {model_name}")

        return Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        ngram_range=(1, 2),
                        min_df=2,
                        max_features=120_000,
                        sublinear_tf=True,
                    ),
                ),
                ("clf", clf),
            ]
        )

    if route == ROUTE_TEXT_STRUCT:
        if model_name != "lr":
            raise ValueError("route_text_struct currently supports model 'lr' only")

        preprocess = ColumnTransformer(
            transformers=[
                (
                    "text",
                    TfidfVectorizer(
                        lowercase=True,
                        ngram_range=(1, 2),
                        min_df=2,
                        max_features=120_000,
                        sublinear_tf=True,
                    ),
                    "text_input",
                ),
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore"),
                    ["lcc_letter", "leader06", "leader07", "language", "publication_year_bin"],
                ),
            ],
            sparse_threshold=0.3,
            remainder="drop",
        )

        return Pipeline(
            steps=[
                ("prep", preprocess),
                ("clf", LogisticRegression(max_iter=1200, solver="saga")),
            ]
        )

    raise ValueError(f"Unsupported route: {route}")


def _prepare_features(df: pd.DataFrame, variant_fields: list[str]) -> pd.DataFrame:
    rows = df.to_dict(orient="records")
    text_col = [_build_text_for_row(r, variant_fields) for r in rows]

    out = pd.DataFrame(index=df.index)
    out["text_input"] = text_col
    out["lcc_letter"] = df.get("lcc_letter", "").fillna("").astype(str)
    out["leader06"] = df.get("leader06", "").fillna("").astype(str)
    out["leader07"] = df.get("leader07", "").fillna("").astype(str)
    out["language"] = df.get("language", "").fillna("").astype(str)
    out["publication_year_bin"] = df.get("publication_year", "").map(_year_bin)
    return out


def _train_and_predict(
    X_train: Any,
    X_test: Any,
    y_train: pd.Series,
    route: str,
    model_name: str,
) -> list[str]:
    estimator = _build_estimator(route=route, model_name=model_name)
    estimator.fit(X_train, y_train)
    y_pred = estimator.predict(X_test)
    return [str(x) for x in y_pred]


def _prior_predict(y_train: pd.Series, n_test: int) -> list[str]:
    if y_train.empty:
        return [""] * n_test
    top = y_train.value_counts().index[0]
    return [str(top)] * n_test


def _planned_jobs(
    routes: list[str], variants: list[str], models: list[str]
) -> list[dict[str, str]]:
    jobs: list[dict[str, str]] = []
    for variant_code in variants:
        for route in routes:
            if route == ROUTE_PRIOR:
                effective_models = ["prior"]
            elif route == ROUTE_TEXT:
                effective_models = [m for m in models if m in TEXT_ONLY_MODELS]
            elif route == ROUTE_TEXT_STRUCT:
                effective_models = [m for m in models if m in TEXT_STRUCT_MODELS]
            else:
                raise ValueError(f"Unsupported route in config: {route}")

            for model_name in effective_models:
                jobs.append(
                    {
                        "variant_code": variant_code,
                        "route": route,
                        "model_name": model_name,
                    }
                )
    return jobs


def run_ml_baselines(
    config_path: Path,
    project_root: Path,
    profile: str | None = None,
) -> dict[str, Any]:
    cfg = _load_train_config(config_path=config_path, project_root=project_root, profile=profile)
    df = _load_training_pool(cfg)

    if cfg.data.test_csv is None:
        if cfg.split.test_size <= 0 or cfg.split.test_size >= 1:
            raise ValueError("split.test_size must be in (0, 1)")
        if cfg.split.validation_size < 0 or cfg.split.validation_size >= 1:
            raise ValueError("split.validation_size must be in [0, 1)")
        if (cfg.split.test_size + cfg.split.validation_size) >= 1:
            raise ValueError("split.test_size + split.validation_size must be < 1")

    y = df[cfg.data.target_label_col].astype(str)

    if cfg.data.test_csv is not None:
        # External-test mode: use a fixed test set and keep it out of training.
        test_path = cfg.data.test_csv
        if not test_path.exists():
            raise FileNotFoundError(f"External test CSV not found: {test_path}")
        test_df = pd.read_csv(test_path, encoding="utf-8-sig")
        test_df[cfg.data.target_label_col] = _target_from_mode(
            test_df[cfg.data.target_label_col], cfg.data.target_transform
        )
        test_df = test_df[test_df[cfg.data.target_label_col].astype(str).str.strip() != ""].copy()

        rid_col = cfg.data.record_id_col
        if cfg.data.exclude_test_ids:
            if rid_col not in df.columns or rid_col not in test_df.columns:
                raise ValueError(
                    f"exclude_test_ids requires '{rid_col}' in both training and test CSVs"
                )
            test_ids = set(test_df[rid_col].astype(str).str.strip())
            before = len(df)
            df = df[~df[rid_col].astype(str).str.strip().isin(test_ids)].copy().reset_index(drop=True)
            tqdm.write(
                f"[external-test] excluded {before - len(df)} test record_ids from training pool "
                f"({before} -> {len(df)})"
            )
        y = df[cfg.data.target_label_col].astype(str)
        train_full_df = df.copy().reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)
        test_stratified = False
        tqdm.write(
            f"[external-test] train={len(train_full_df)}, test={len(test_df)} "
            f"(source: {test_path.name})"
        )
    else:
        train_full_idx, test_idx, test_stratified = _split_indices_with_fallback(
            df.index,
            y=y,
            test_size=cfg.split.test_size,
            random_state=cfg.split.random_state,
            split_name="train/test",
        )
        train_full_df = df.loc[train_full_idx].copy().reset_index(drop=True)
        test_df = df.loc[test_idx].copy().reset_index(drop=True)

    validation_stratified = None
    if cfg.split.validation_size > 0 and cfg.data.test_csv is None:
        val_relative = cfg.split.validation_size / (1.0 - cfg.split.test_size)
        y_train_full = train_full_df[cfg.data.target_label_col].astype(str)
        train_idx_rel, val_idx_rel, validation_stratified = _split_indices_with_fallback(
            train_full_df.index,
            y=y_train_full,
            test_size=val_relative,
            random_state=cfg.split.random_state,
            split_name="train/validation",
        )
        train_df = train_full_df.loc[train_idx_rel].copy().reset_index(drop=True)
        val_df = train_full_df.loc[val_idx_rel].copy().reset_index(drop=True)
    else:
        train_df = train_full_df.copy().reset_index(drop=True)
        val_df = pd.DataFrame(columns=train_full_df.columns)

    y_train = train_df[cfg.data.target_label_col].astype(str).reset_index(drop=True)
    y_val = val_df[cfg.data.target_label_col].astype(str).reset_index(drop=True)
    y_test = test_df[cfg.data.target_label_col].astype(str).reset_index(drop=True)

    cfg.output.dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_files: list[Path] = []
    summary_rows: list[dict[str, Any]] = []

    routes = [r for r in cfg.baseline.routes if r]
    variants = [v for v in cfg.baseline.variant_codes if v]
    models = [m for m in cfg.baseline.models if m]
    jobs = _planned_jobs(routes=routes, variants=variants, models=models)
    if not jobs:
        raise ValueError(
            "No ML jobs planned. Check baseline.routes, baseline.variant_codes, and baseline.models."
        )

    variant_cache: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}
    progress = tqdm(
        total=len(jobs),
        desc="ML baseline jobs",
        mininterval=0.8,
        dynamic_ncols=False,
        ascii=True,
        ncols=110,
        disable=not sys.stderr.isatty(),
    )

    try:
        for i, job in enumerate(jobs, start=1):
            variant_code = job["variant_code"]
            route = job["route"]
            model_name = job["model_name"]

            if variant_code not in variant_cache:
                variant_fields = _variant_fields_from_code(variant_code)
                X_train_df = _prepare_features(train_df, variant_fields=variant_fields)
                X_val_df = _prepare_features(val_df, variant_fields=variant_fields)
                X_test_df = _prepare_features(test_df, variant_fields=variant_fields)
                variant_cache[variant_code] = (X_train_df, X_val_df, X_test_df)

            X_train_df, X_val_df, X_test_df = variant_cache[variant_code]
            run_name = f"ml-{route}-{model_name}"
            progress.set_postfix(variant=variant_code, route=route, model=model_name)
            tqdm.write(f"[job {i}/{len(jobs)}] start {run_name} @ variant={variant_code}")
            t0 = time.perf_counter()

            if len(y_val) > 0:
                if route == ROUTE_PRIOR:
                    y_pred_val = _prior_predict(y_train=y_train, n_test=len(y_val))
                elif route == ROUTE_TEXT:
                    y_pred_val = _train_and_predict(
                        X_train=X_train_df["text_input"],
                        X_test=X_val_df["text_input"],
                        y_train=y_train,
                        route=route,
                        model_name=model_name,
                    )
                else:
                    y_pred_val = _train_and_predict(
                        X_train=X_train_df,
                        X_test=X_val_df,
                        y_train=y_train,
                        route=route,
                        model_name=model_name,
                    )
            else:
                y_pred_val = []

            if route == ROUTE_PRIOR:
                y_pred = _prior_predict(y_train=y_train, n_test=len(y_test))
            elif route == ROUTE_TEXT:
                y_pred = _train_and_predict(
                    X_train=X_train_df["text_input"],
                    X_test=X_test_df["text_input"],
                    y_train=y_train,
                    route=route,
                    model_name=model_name,
                )
            else:
                y_pred = _train_and_predict(
                    X_train=X_train_df,
                    X_test=X_test_df,
                    y_train=y_train,
                    route=route,
                    model_name=model_name,
                )

            val_accuracy = float(accuracy_score(y_val, y_pred_val)) if len(y_val) > 0 else 0.0
            val_macro_f1 = (
                float(f1_score(y_val, y_pred_val, average="macro", zero_division=0))
                if len(y_val) > 0
                else 0.0
            )
            val_weighted_f1 = (
                float(f1_score(y_val, y_pred_val, average="weighted", zero_division=0))
                if len(y_val) > 0
                else 0.0
            )
            accuracy = float(accuracy_score(y_test, y_pred))
            macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
            weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

            out_df = test_df.copy()
            out_df["true_label"] = y_test.values
            out_df["pred_label"] = y_pred
            out_df["raw_model_output"] = run_name
            out_df["variant_code"] = variant_code
            out_df["ml_route"] = route
            out_df["ml_model"] = model_name

            file_name = (
                f"ddc_predictions_model-{_safe_name(run_name)}"
                f"_variant-{_safe_name(variant_code)}_{timestamp}.csv"
            )
            output_path = cfg.output.dir / file_name
            out_df.to_csv(output_path, index=False, encoding="utf-8-sig")
            output_files.append(output_path)

            summary_rows.append(
                {
                    "run_name": run_name,
                    "route": route,
                    "model": model_name,
                    "variant_code": variant_code,
                    "train_size": int(len(train_df)),
                    "val_size": int(len(val_df)),
                    "test_size": int(len(test_df)),
                    "val_accuracy": val_accuracy,
                    "val_macro_f1": val_macro_f1,
                    "val_weighted_f1": val_weighted_f1,
                    "accuracy": accuracy,
                    "macro_f1": macro_f1,
                    "weighted_f1": weighted_f1,
                    "output_file": output_path.name,
                }
            )

            elapsed = time.perf_counter() - t0
            tqdm.write(
                f"[job {i}/{len(jobs)}] done  {run_name} @ variant={variant_code} | "
                f"weighted_f1={weighted_f1:.4f}, acc={accuracy:.4f}, elapsed={elapsed:.1f}s"
            )
            progress.update(1)
    finally:
        progress.close()

    summary_df = pd.DataFrame(summary_rows).sort_values("weighted_f1", ascending=False)

    summary_csv = cfg.output.dir / f"ml_baseline_scores_{timestamp}.csv"
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    summary_md_path = cfg.output.dir / cfg.output.summary_file
    md_lines = [
        "# ML Baseline Training Summary",
        "",
        f"- timestamp: {timestamp}",
        f"- config_profile: {cfg.profile_name or 'none'}",
        f"- input_csv: {cfg.data.csv}",
        f"- target_label_col: {cfg.data.target_label_col}",
        f"- target_transform: {cfg.data.target_transform}",
        f"- dedup_by_normalized_isbn: {cfg.data.dedup_by_normalized_isbn}",
        f"- split_test_size: {cfg.split.test_size}",
        f"- split_validation_size: {cfg.split.validation_size}",
        f"- split_random_state: {cfg.split.random_state}",
        f"- stratified_train_test: {test_stratified}",
        f"- stratified_train_val: {validation_stratified}",
        f"- training_pool_rows: {len(df)}",
        f"- train_rows: {len(train_df)}",
        f"- val_rows: {len(val_df)}",
        f"- test_rows: {len(test_df)}",
        f"- planned_jobs: {len(jobs)}",
        f"- completed_jobs: {len(summary_rows)}",
        f"- score_table_csv: {summary_csv.name}",
        "",
        "## Generated prediction files",
    ]
    md_lines.extend([f"- {p.name}" for p in output_files])

    summary_md_path.write_text("\n".join(md_lines), encoding="utf-8")

    return {
        "timestamp": timestamp,
        "input_csv": str(cfg.data.csv),
        "target_label_col": cfg.data.target_label_col,
        "target_transform": cfg.data.target_transform,
        "training_pool_rows": int(len(df)),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "summary": str(summary_md_path),
        "score_table": str(summary_csv),
        "output_files": [str(p) for p in output_files],
    }
