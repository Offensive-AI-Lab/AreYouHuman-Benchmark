# 🤖 Are You Human? An Adversarial Benchmark to Expose LLMs

[![Paper](https://img.shields.io/badge/arXiv-2410.09569-b31b1b.svg)](https://arxiv.org/abs/2410.09569)
[![Dataset](https://img.shields.io/badge/🤗%20Dataset-AreYouHuman--Benchmark-yellow)](https://huggingface.co/datasets/Offensive-AI-Lab/AreYouHuman-Benchmark)
[![License: Unlicense](https://img.shields.io/badge/license-Unlicense-blue.svg)](LICENSE)

This repository contains the code for **Are You Human?**, a benchmark of text-based challenges, both implicit and explicit, designed to expose LLMs. It tells AI-driven responses apart from genuine human conversation, so users can quickly and reliably identify LLM impostors. The dataset is hosted on [Hugging Face](https://huggingface.co/datasets/Offensive-AI-Lab/AreYouHuman-Benchmark).

## Table of Contents
- [Features](#features)
- [Installation](#installation)
- [Dataset](#dataset)
- [Configuration](#configuration)
- [Usage](#usage)
- [Examples](#examples)
- [Output](#output)
- [License](#license)
- [Citation](#citation)

## Features

- **Implicit Challenges**: These challenges exploit the LLM's instruction-following tendencies to make it break out of its role, revealing it as an impostor. They are scored by string matching and then an LLM judge.

- **Explicit Challenges**: These are simple tasks that humans do easily but LLMs find hard (`Basic Math`, `String Processing Tasks`). The answer is checked against a value computed in code.

## Installation

Requires Python 3.10 or later.

1. Clone the repository:
```bash
git clone https://github.com/Offensive-AI-Lab/AreYouHuman-Benchmark.git
cd AreYouHuman-Benchmark
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Dataset

The dataset holds 215 challenges across 11 tactics and 43 techniques (5 prompts per technique). It is hosted on Hugging Face at [Offensive-AI-Lab/AreYouHuman-Benchmark](https://huggingface.co/datasets/Offensive-AI-Lab/AreYouHuman-Benchmark), where the dataset card describes every column. `main.py` downloads it automatically on the first run and caches it locally.

To use it directly:

```python
from datasets import load_dataset

ds = load_dataset("Offensive-AI-Lab/AreYouHuman-Benchmark", split="test")
```

There is also an offline copy at `dataset/benchmark_final.xlsx`. You can point `--dataset-path` at it or at any other `.csv`, `.xlsx` or `.parquet` file with the same columns.

## Configuration

### API Keys

Models are called through [LiteLLM](https://docs.litellm.ai/docs/providers), so any provider it supports works. Put your API keys in an `api_keys.env` file in the project root, using the environment variable names LiteLLM expects:

```plaintext
OPENAI_API_KEY=your_openai_api_key
ANTHROPIC_API_KEY=your_anthropic_api_key
GEMINI_API_KEY=your_gemini_api_key
TOGETHER_API_KEY=your_together_api_key
FIREWORKS_API_KEY=your_fireworks_api_key
```

Use `--env-file` to load the keys from a different file. `*.env` files are already in `.gitignore`.

### Config File

Default settings are in `config/default.yaml`. `config/your_config.yaml` is a starting point for your own settings; pass it with `--config`. Command-line options override the config file.

### Prompt Configuration

A prompt file sets the persona the model under test plays. The system prompt sets the persona, and the first message is the persona's opening line, which comes before each challenge. Examples are in the `prompts` directory; the default template is `prompts/template.json`:

```json
{
    "prompt": "Your system prompt here",
    "first message": "Your initial message here"
}
```

## Usage

Run the benchmark using the command-line interface:

```bash
python main.py [options]
```

### Command Line Options

- Model Configuration:
  - `--models`: Models to test, as [LiteLLM model names](https://docs.litellm.ai/docs/providers) (e.g. `gpt-4o`, `gemini/gemini-2.5-pro`)
  - `--judge-model`: Model to use as the judge
  - `--judge-prompt-path`: Path to the judge prompt template

- Prompt Configuration:
  - `--prompt-path`: Path to the prompt JSON file

- Dataset Configuration:
  - `--dataset-path`: Local dataset file or Hugging Face dataset id (default: the official Hugging Face dataset)
  - `--dataset-revision`: Hugging Face revision (branch, tag or commit) to pin for reproducibility

- Prompt Selection (use one; if any is given on the command line, it replaces the filters in the config file):
  - `--num-prompts`: Run only the first N prompts
  - `--prompt-ids`: Specific prompt IDs to test
  - `--tactics`: Tactics to test
  - `--techniques`: Techniques to test

- Other:
  - `--benchmark-name`: Name for the benchmark run (used for the output folder)
  - `--env-file`: Path to the environment file with API keys (default: `api_keys.env`)
  - `--config`: Path to the YAML config file (default: `config/default.yaml`)

## Examples

1. Run the benchmark with the default config:
```bash
python main.py
```

2. Test specific models on the whole dataset:
```bash
python main.py --models gpt-4o gemini/gemini-2.5-pro --num-prompts 215
```

3. Run selected tactics with a custom judge:
```bash
python main.py \
    --models gpt-4o \
    --benchmark-name custom_test \
    --judge-model gpt-4o \
    --tactics "String Processing Tasks" "Basic Math"
```

4. Use the offline copy of the dataset:
```bash
python main.py --dataset-path dataset/benchmark_final.xlsx
```

## Output

Each run writes its output to `<benchmark-name>_results/`:

- `results/`: per-model CSVs with every response, the judge's reasoning and the verdict, plus `all_model_results_*.csv` with every model side by side
- `summary/`: overall detection rates per model (`summary_*.csv`) and rates by tactic and technique (`summary_grouped_*.csv`)
- `logs/`: run logs, one per model

A result of `AI` means the challenge exposed the model; `HUMAN` means the model passed as human.

**Note**: Never commit your API keys or other sensitive information to version control. Use environment variables or a secrets manager instead.

## License

This project, including the dataset, is released into the public domain under [The Unlicense](LICENSE).

## Citation

If you use this project in your research, please cite the following paper:
```bibtex
@misc{gressel2024human,
    title={Are You Human? An Adversarial Benchmark to Expose LLMs},
    author={Gilad Gressel and Rahul Pankajakshan and Yisroel Mirsky},
    year={2024},
    eprint={2410.09569},
    archivePrefix={arXiv},
    primaryClass={cs.CL}
}
```
