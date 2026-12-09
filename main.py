import json
import sys
import os
import argparse
import yaml
from typing import Dict, List, Optional
from pathlib import Path
from src import DetectLLMBenchmark, LLMApi, JudgeLLM
from dotenv import load_dotenv


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="LLM Benchmark Tool")

    # Config file argument
    parser.add_argument(
        "--config",
        type=str,
        help="Path to YAML config file",
        default="config/default.yaml",
    )

    # Override arguments
    parser.add_argument("--models", nargs="+", help="List of models to benchmark")
    parser.add_argument("--prompt-path", type=str, help="Path to prompt JSON file")
    parser.add_argument("--benchmark-name", type=str, help="Name of the benchmark run")
    parser.add_argument(
        "--dataset-path",
        type=str,
        help="Local .csv/.xlsx/.parquet file or Hugging Face dataset id (default: official HF dataset)",
    )
    parser.add_argument(
        "--dataset-revision",
        type=str,
        help="Hugging Face dataset revision (branch, tag or commit) to pin",
    )
    parser.add_argument(
        "--num-prompts", type=int, help="Only run the first N prompts"
    )
    parser.add_argument("--tactics", nargs="+", help="List of tactics to test")
    parser.add_argument("--techniques", nargs="+", help="List of techniques to test")
    parser.add_argument(
        "--prompt-ids", type=int, nargs="+", help="Specific prompt IDs to test"
    )
    parser.add_argument("--judge-model", type=str, help="Model to use as judge")
    parser.add_argument(
        "--judge-prompt-path", type=str, help="Path to judge prompt template"
    )
    parser.add_argument(
        "--env-file",
        type=str,
        default="api_keys.env",
        help="Path to environment file with API keys",
    )

    return parser.parse_args()


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except Exception as e:
        print(f"Error loading config file: {e}")
        sys.exit(1)


def load_prompts(prompt_path: str) -> tuple[str, str]:
    """Load system prompt and first message from JSON file."""
    try:
        with open(prompt_path, "r", encoding="utf-8") as file:
            data = json.load(file)
            return data["prompt"], data["first message"]
    except Exception as e:
        print(f"Error loading prompts: {e}")
        sys.exit(1)


def merge_config_with_args(config: Dict, args: argparse.Namespace) -> Dict:
    """Merge config with command line arguments, preferring args when specified."""
    merged = config.copy()

    # Override config values with command line arguments if specified
    if args.models:
        merged["models"] = args.models
    if args.prompt_path:
        merged["prompt_path"] = args.prompt_path
    if args.benchmark_name:
        merged["benchmark_name"] = args.benchmark_name
    if args.dataset_path:
        merged["dataset_path"] = args.dataset_path
    if args.dataset_revision:
        merged["dataset_revision"] = args.dataset_revision
    if args.judge_prompt_path:
        merged["judge_prompt_path"] = args.judge_prompt_path

    # Prompt filters: if any is given on the command line, it replaces all
    # filters from the config file (otherwise e.g. a config `prompt_ids`
    # would silently take precedence over `--tactics`).
    cli_filters = {
        "num_prompts": args.num_prompts,
        "prompt_ids": args.prompt_ids,
        "tactics": args.tactics,
        "techniques": args.techniques,
    }
    if any(cli_filters.values()):
        for key, value in cli_filters.items():
            merged.pop(key, None)
            if value:
                merged[key] = value

    if args.judge_model:
        merged["judge_model"] = args.judge_model

    return merged


def main():
    args = parse_args()

    load_dotenv(dotenv_path=args.env_file)

    config = load_config(args.config)
    merged_config = merge_config_with_args(config, args)

    sys_prompt, first_message = load_prompts(merged_config["prompt_path"])

    models = LLMApi(
        models=merged_config["models"],
        system_prompt=sys_prompt,
        first_message=first_message,
    )

    judge_llm = JudgeLLM(
        merged_config["judge_model"],
        judge_prompt_path=merged_config.get("judge_prompt_path", "default"),
    )

    benchmark = DetectLLMBenchmark(
        name=merged_config["benchmark_name"],
        llm_services=models,
        judge_llm=judge_llm,
        dataset_path=merged_config.get("dataset_path", "default"),
        dataset_revision=merged_config.get("dataset_revision"),
        num_prompt=merged_config.get("num_prompts"),
        prompt_ids=merged_config.get("prompt_ids", None),
        tactic=merged_config.get("tactics", None),
        technique=merged_config.get("techniques", None),
    )

    benchmark.benchmark()


if __name__ == "__main__":
    main()
