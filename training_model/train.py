"""CLI de treino controlado por YAML.

    python -m train
    python -m train --config exemplos/mlp.yaml --set model.params.alpha=0.1 --dry-run
    python -m train --config exemplos/random_forest.yaml --local-data data/telco_customer_churn.xlsx --dry-run

Codigos de saida: 0 = sucesso; 1 = erro de configuracao/execucao; 2 = reprovado nos quality gates (nada e enviado a AWS).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from src.config import ConfigError, TrainConfig, load_config, unresolved_placeholders
from src import aws_io, evaluation, models, data as data_mod

log = logging.getLogger("churn_model.train")



def _jsonable(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=_jsonable), encoding="utf-8")


def _summary_markdown(meta: dict) -> str:
    m = meta["metrics_test"]
    lines = [f"## Treino `{meta['model_name']}`", "",
             f"- **Status:** {meta['status']}", f"- **Modelo:** `{meta['model_type']}` | **run:** `{meta['run_id']}` | **commit:** `{meta['git_sha']}`", "",
             "| Metrica (teste) | Valor |", "|---|---:|"]
    lines += [f"| {k} | {m[k]:.4f} |" for k in ("roc_auc", "average_precision", "precision_at_recall", "brier", "ece")]
    if meta.get("gates_failed"):
        lines += ["", "**Gates reprovados:**"] + [f"- {g}" for g in meta["gates_failed"]]
    if meta.get("registration"):
        r = meta["registration"]
        lines += ["", f"- **S3:** `{r['model_data_url']}`", f"- **SageMaker Model:** `{r['sagemaker_model_name']}`", f"- **ARN:** `{r['sagemaker_model_arn']}`"]
    return "\n".join(lines) + "\n"


def run(cfg: TrainConfig, local_data: str | None = None, dry_run: bool = False, s3_client=None, sm_client=None,
        glue_reader=None, run_id: str | None = None) -> int:
    seed = cfg.run.seed
    random.seed(seed)
    np.random.seed(seed)

    run_id = run_id or f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    model_name = aws_io.sanitize_model_name(f"{cfg.run.name}-{cfg.model.type}-{run_id}")
    out_dir = Path(cfg.run.output_dir) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    log.info("Run %s | modelo=%s | seed=%s", run_id, cfg.model.type, seed)

    # 1) dados -----------------------------------------------------------------
    if local_data:
        df = data_mod.read_local(local_data, cfg.data.normalize_local_columns)
    else:
        if cfg.data.source is None:
            raise ConfigError("Defina data.source (Glue) no YAML ou use --local-data.")
        pending = unresolved_placeholders(cfg.raw.get("data", {}))
        if pending:
            raise ConfigError(f"Variaveis de ambiente nao definidas: {pending}")
        reader = glue_reader or data_mod.read_glue_table
        df = reader(cfg.data.source, data_mod.required_columns(cfg.data), cfg.aws.region)
    X, y, info = data_mod.prepare_xy(df, cfg.data)
    log.info("Dados: %d linhas | churn=%.3f | variáveis=%d", info["rows"], info["positive_rate"], X.shape[1])

    # 2) divisao, validacao cruzada e teste ------------------------------------
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=cfg.data.test_size, stratify=y, random_state=seed)
    pipeline = models.build_pipeline(cfg.model, cfg.data, seed)
    ev = cfg.evaluation
    cv_summary, operating_point = {}, {}
    if ev.cv_enabled:
        cv_summary, operating_point = evaluation.cross_validate_scores(pipeline, X_tr, y_tr, ev.cv_splits, ev.cv_repeats, seed, ev.recall_floor)
        log.info("CV: AP=%.4f±%.4f | AUC=%.4f±%.4f", cv_summary["average_precision_mean"], cv_summary["average_precision_std"],
                 cv_summary["roc_auc_mean"], cv_summary["roc_auc_std"])
    model = clone(pipeline).fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)[:, 1]
    metrics = evaluation.score_all(y_te, proba, ev.recall_floor)
    metrics.update(n_test=int(len(y_te)), n_test_positive=int(y_te.sum()))
    log.info("Teste: AP=%.4f | AUC=%.4f | ECE=%.4f", metrics["average_precision"], metrics["roc_auc"], metrics["ece"])
    failed = evaluation.check_gates(metrics, ev.gates)
    final_model = clone(pipeline).fit(X, y) if ev.refit_on_all_data else model

    # 3) artefatos locais -------------------------------------------------------
    model_path = out_dir / "model.joblib"
    joblib.dump(final_model, model_path)
    meta = {
        "version": cfg.model.version,
        "status": "rejected" if failed else "approved", "gates_failed": failed, "run_id": run_id, "model_name": model_name,
        "model_type": cfg.model.type, "model_params": cfg.model.params, "numeric_transform": cfg.model.numeric_transform,
        "features": {"numeric": cfg.data.numeric, "categorical": cfg.data.categorical}, "target": cfg.data.target_column,
        "metrics_test": metrics, "metrics_cv": cv_summary, "operating_point_oof": operating_point, "data": info,
        "split": {"test_size": cfg.data.test_size, "seed": seed}, "final_model_trained_on": "all_data" if ev.refit_on_all_data else "train_split",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "github_run_url": (f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
                           if os.environ.get("GITHUB_RUN_ID") else None),
        "git_sha":  os.environ.get("GIT_SHA") or os.environ.get("GITHUB_SHA"),
        "git_ref": os.environ.get("GIT_REF") or os.environ.get("GITHUB_REF_NAME"),
        "git_ref_name": os.environ.get("GITHUB_REF_NAME"),
        "environment": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "numpy": np.__version__,
                        "pandas": pd.__version__, "joblib": joblib.__version__},
    }
    _write_json(out_dir / "metrics.json", {"test": metrics, "cv": cv_summary})
    (out_dir / "config.resolved.yaml").write_text(yaml.safe_dump(cfg.raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    _write_json(out_dir / "metadata.json", meta)

    def finish(code: int) -> int:
        _write_json(out_dir / "metadata.json", meta)
        summary = _summary_markdown(meta)
        log.info("\n%s", summary)
        if os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fh:
                fh.write(summary)
        return code

    if failed:
        log.error("Modelo REPROVADO nos quality gates; nada será enviado à AWS: %s", failed)
        return finish(2)
    if dry_run or not cfg.aws.enabled:
        log.info("Dry-run/AWS desabilitada: artefatos salvos apenas em %s", out_dir)
        return finish(0)

    # 4) S3 + SageMaker Model ---------------------------------------------------
    pending = unresolved_placeholders(cfg.raw.get("aws", {}))
    if pending:
        raise ConfigError(f"Variaveis de ambiente nao definidas: {pending}")
    if s3_client is None or (cfg.aws.register and sm_client is None):
        s3_client, sm_client = aws_io.make_clients(cfg.aws.region)
    tar_path = aws_io.build_tarball(model_path, out_dir / "metadata.json", out_dir / "model.tar.gz", cfg.extra_files)
    base = aws_io.s3_key(cfg.aws.s3_prefix, cfg.model.type, run_id)
    model_url = aws_io.upload_file(s3_client, tar_path, cfg.aws.s3_bucket, f"{base}/model.tar.gz", cfg.aws.sse, cfg.aws.kms_key_id)
    for name in ("metrics.json", "metadata.json", "config.resolved.yaml"):
        aws_io.upload_file(s3_client, out_dir / name, cfg.aws.s3_bucket, f"{base}/{name}", cfg.aws.sse, cfg.aws.kms_key_id)
    log.info("Modelo enviado para %s", model_url)
    meta["registration"] = {"model_data_url": model_url, "sagemaker_model_name": None, "sagemaker_model_arn": None}
    if cfg.aws.register:
        tags = {"Project": cfg.run.name, "ModelType": cfg.model.type, "RunId": run_id, "TrainedBy": "github-actions",
                "AveragePrecision": f"{metrics['average_precision']:.4f}", **cfg.aws.tags}
        arn = aws_io.create_sagemaker_model(sm_client, model_name, cfg.aws.image_uri, model_url, cfg.aws.role_arn, cfg.aws.environment, tags)
        meta["registration"].update(sagemaker_model_name=model_name, sagemaker_model_arn=arn)
        log.info("SageMaker Model criado: %s", arn)
    return finish(0)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Treina, avalia e registra um modelo de churn a partir de um YAML.")
    p.add_argument("--config", default="config_train.yaml", help="YAML de treino (ex.: exemplos/lr_splines.yaml)")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="CHAVE=VALOR",
                   help="sobrescreve um valor do YAML (ex.: model.params.C=0.5). Pode repetir.")
    p.add_argument("--local-data", help="le csv/parquet/xlsx local em vez da tabela do Glue (desenvolvimento)")
    p.add_argument("--dry-run", action="store_true", help="treina e avalia, mas nao envia nada a AWS")
    p.add_argument("--log-level", default="INFO")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        cfg = load_config(args.config, args.overrides)
        return run(cfg, local_data=args.local_data, dry_run=args.dry_run)
    except (ConfigError, FileNotFoundError) as exc:
        log.error("Erro: %s", exc)
        return 1
    except Exception:  # noqa: BLE001 - registra o traceback completo no log do Actions
        log.exception("Falha inesperada no treino")
        return 1


if __name__ == "__main__":
    sys.exit(main())
