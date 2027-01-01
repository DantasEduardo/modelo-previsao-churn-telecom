import argparse
import csv
import json
import math
import statistics
import threading
import time

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import requests


_thread_local = threading.local()


def get_session():
    """Cria uma sessão HTTP independente para cada thread."""
    if not hasattr(_thread_local, "session"):
        session = requests.Session()
        session.headers.update({
            "Content-Type": "application/json",
            "Accept": "application/json",
        })
        _thread_local.session = session

    return _thread_local.session


def percentile(values, percentile_value):
    """Calcula percentil com interpolação linear."""
    if not values:
        return None

    ordered = sorted(values)

    if len(ordered) == 1:
        return ordered[0]

    position = (len(ordered) - 1) * percentile_value / 100
    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return ordered[lower]

    weight = position - lower

    return (
        ordered[lower] * (1 - weight)
        + ordered[upper] * weight
    )


def execute_request(
    url,
    payload,
    timeout,
    headers,
    validate_json=True,
):
    """Executa uma chamada e registra sua latência."""
    session = get_session()

    start = time.perf_counter_ns()

    result = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "latency_ms": None,
        "status_code": None,
        "success": False,
        "error": None,
        "response_bytes": 0,
    }

    try:
        response = session.post(
            url,
            json=payload,
            headers=headers,
            timeout=timeout,
        )

        elapsed = time.perf_counter_ns() - start

        result["latency_ms"] = elapsed / 1_000_000
        result["status_code"] = response.status_code
        result["response_bytes"] = len(response.content)

        if not 200 <= response.status_code < 300:
            result["error"] = (
                f"HTTP {response.status_code}: "
                f"{response.text[:300]}"
            )
        elif validate_json:
            try:
                response.json()
                result["success"] = True
            except ValueError:
                result["error"] = "Resposta não contém JSON válido"
        else:
            result["success"] = True

    except requests.exceptions.Timeout:
        result["error"] = "Timeout"

    except requests.exceptions.ConnectionError as exc:
        result["error"] = f"Erro de conexão: {str(exc)[:250]}"

    except requests.exceptions.RequestException as exc:
        result["error"] = f"Erro HTTP: {str(exc)[:250]}"

    except Exception as exc:
        result["error"] = f"Erro inesperado: {str(exc)[:250]}"

    finally:
        if result["latency_ms"] is None:
            elapsed = time.perf_counter_ns() - start
            result["latency_ms"] = elapsed / 1_000_000

    return result


def calculate_metrics(results, elapsed_seconds):
    """Calcula estatísticas das requisições."""
    latencies = [
        item["latency_ms"]
        for item in results
        if item["success"]
    ]

    total = len(results)
    successful = sum(item["success"] for item in results)
    failed = total - successful

    metrics = {
        "total_requests": total,
        "successful_requests": successful,
        "failed_requests": failed,
        "success_rate_percent": (
            successful / total * 100 if total else 0
        ),
        "failure_rate_percent": (
            failed / total * 100 if total else 0
        ),
        "duration_seconds": elapsed_seconds,
        "throughput_rps": (
            total / elapsed_seconds if elapsed_seconds > 0 else 0
        ),
    }

    if not latencies:
        return metrics

    metrics.update({
        "min_ms": min(latencies),
        "max_ms": max(latencies),
        "mean_ms": statistics.mean(latencies),
        "median_ms": statistics.median(latencies),
        "stddev_ms": (
            statistics.stdev(latencies)
            if len(latencies) > 1 else 0
        ),
        "p50_ms": percentile(latencies, 50),
        "p90_ms": percentile(latencies, 90),
        "p95_ms": percentile(latencies, 95),
        "p99_ms": percentile(latencies, 99),
        "p99_9_ms": percentile(latencies, 99.9),
    })

    return metrics


def run_sequential(
    url,
    payload,
    count,
    timeout,
    headers,
    validate_json,
):
    results = []

    start = time.perf_counter()

    for index in range(count):
        result = execute_request(
            url,
            payload,
            timeout,
            headers,
            validate_json,
        )
        result["request_number"] = index + 1
        results.append(result)

    elapsed = time.perf_counter() - start

    return results, elapsed


def run_concurrent(
    url,
    payload,
    count,
    concurrency,
    timeout,
    headers,
    validate_json,
):
    results = []

    start = time.perf_counter()

    with ThreadPoolExecutor(
        max_workers=concurrency
    ) as executor:

        futures = [
            executor.submit(
                execute_request,
                url,
                payload,
                timeout,
                headers,
                validate_json,
            )
            for _ in range(count)
        ]

        for index, future in enumerate(as_completed(futures)):
            result = future.result()
            result["request_number"] = index + 1
            results.append(result)

    elapsed = time.perf_counter() - start

    return results, elapsed


def save_csv(results, output_path):
    if not results:
        return

    fields = [
        "request_number",
        "timestamp",
        "latency_ms",
        "status_code",
        "success",
        "error",
        "response_bytes",
    ]

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )
        writer.writeheader()
        writer.writerows(results)


def print_metrics(title, metrics):
    print(f"\n{'=' * 55}")
    print(title)
    print(f"{'=' * 55}")

    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key:<28}: {value:.3f}")
        else:
            print(f"{key:<28}: {value}")


def parse_headers(header_values):
    headers = {}

    for value in header_values:
        if ":" not in value:
            raise ValueError(
                f"Header inválido: {value}. Use Nome:Valor."
            )

        name, content = value.split(":", 1)
        headers[name.strip()] = content.strip()

    return headers


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark HTTP para API de inferência."
    )

    parser.add_argument(
        "--url",
        default="http://localhost:8080/invocations",
        help="URL completa da API, por exemplo http://localhost:8080/predict",
    )
    parser.add_argument(
        "--payload",
        default="payload.json",
        help="Caminho do JSON de entrada.",
    )
    parser.add_argument(
        "--requests",
        type=int,
        default=1000,
        help="Quantidade de requisições medidas.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=5,
        help="Quantidade máxima de chamadas simultâneas.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Quantidade de chamadas de aquecimento.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30,
        help="Timeout de cada requisição em segundos.",
    )
    parser.add_argument(
        "--output",
        default="results",
        help="Diretório de saída dos relatórios.",
    )
    parser.add_argument(
        "--header",
        action="append",
        default=[],
        help="Header HTTP no formato Nome:Valor. Pode ser repetido.",
    )
    parser.add_argument(
        "--skip-json-validation",
        action="store_true",
        help="Não valida se a resposta é JSON.",
    )

    args = parser.parse_args()

    if args.requests < 1:
        parser.error("--requests deve ser maior que zero.")

    if args.concurrency < 1:
        parser.error("--concurrency deve ser maior que zero.")

    if args.warmup < 0 or args.timeout <= 0:
        parser.error("--warmup deve ser >= 0 e --timeout > 0.")

    with Path(args.payload).open(
        "r",
        encoding="utf-8",
    ) as file:
        payload = json.load(file)

    headers = parse_headers(args.header)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    validate_json = not args.skip_json_validation

    print(f"Endpoint: {args.url}")
    print(f"Requisições: {args.requests}")
    print(f"Concorrência: {args.concurrency}")
    print(f"Warm-up: {args.warmup}")
    print(f"Timeout: {args.timeout}s")

    # Primeira chamada: medida separadamente.
    print("\nExecutando primeira requisição...")

    first_request = execute_request(
        args.url,
        payload,
        args.timeout,
        headers,
        validate_json,
    )

    print_metrics(
        "PRIMEIRA REQUISIÇÃO",
        {
            "latency_ms": first_request["latency_ms"],
            "status_code": first_request["status_code"],
            "success": first_request["success"],
            "error": first_request["error"],
        },
    )

    # Warm-up: chamadas excluídas das estatísticas finais.
    print(f"\nExecutando {args.warmup} chamadas de warm-up...")

    for _ in range(args.warmup):
        execute_request(
            args.url,
            payload,
            args.timeout,
            headers,
            validate_json,
        )

    print("Warm-up concluído.")

    # Benchmark principal.
    print("\nIniciando benchmark...")

    if args.concurrency == 1:
        results, elapsed = run_sequential(
            args.url,
            payload,
            args.requests,
            args.timeout,
            headers,
            validate_json,
        )
    else:
        results, elapsed = run_concurrent(
            args.url,
            payload,
            args.requests,
            args.concurrency,
            args.timeout,
            headers,
            validate_json,
        )

    metrics = calculate_metrics(results, elapsed)

    print_metrics("RESULTADO DO BENCHMARK", metrics)

    # Exportação.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = output_dir / f"benchmark_{timestamp}"

    save_csv(
        results,
        Path(f"{prefix}.csv"),
    )

    report = {
        "configuration": {
            "url": args.url,
            "requests": args.requests,
            "concurrency": args.concurrency,
            "warmup": args.warmup,
            "timeout_seconds": args.timeout,
        },
        "first_request": first_request,
        "metrics": metrics,
        "errors": [
            item for item in results
            if not item["success"]
        ],
    }

    with Path(f"{prefix}.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\nRelatórios gerados:")
    print(f"CSV:  {prefix}.csv")
    print(f"JSON: {prefix}.json")


if __name__ == "__main__":
    main()




# total_requests              : 100
# successful_requests         : 100
# failed_requests             : 0
# success_rate_percent        : 100.000
# failure_rate_percent        : 0.000
# duration_seconds            : 6.566
# throughput_rps              : 15.231
# min_ms                      : 31.651
# max_ms                      : 163.489
# mean_ms                     : 65.613
# median_ms                   : 64.343
# stddev_ms                   : 14.784
# p50_ms                      : 64.343
# p90_ms                      : 75.129
# p95_ms                      : 86.623
# p99_ms                      : 104.993
# p99_9_ms                    : 157.640


# total_requests              : 100
# successful_requests         : 100
# failed_requests             : 0
# success_rate_percent        : 100.000
# failure_rate_percent        : 0.000
# duration_seconds            : 2.793
# throughput_rps              : 35.810
# min_ms                      : 36.011
# max_ms                      : 350.169
# mean_ms                     : 137.534
# median_ms                   : 123.697
# stddev_ms                   : 69.795
# p50_ms                      : 123.697
# p90_ms                      : 228.302
# p95_ms                      : 296.981
# p99_ms                      : 338.299
# p99_9_ms                    : 348.982

# total_requests              : 1000
# successful_requests         : 1000
# failed_requests             : 0
# success_rate_percent        : 100.000
# failure_rate_percent        : 0.000
# duration_seconds            : 22.833
# throughput_rps              : 43.796
# min_ms                      : 62.261
# max_ms                      : 509.991
# mean_ms                     : 113.829
# median_ms                   : 86.530
# stddev_ms                   : 61.685
# p50_ms                      : 86.530
# p90_ms                      : 179.113
# p95_ms                      : 224.874
# p99_ms                      : 381.293
# p99_9_ms                    : 497.400