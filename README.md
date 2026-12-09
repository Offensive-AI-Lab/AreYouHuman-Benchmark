# 🤖 Are You Human? An Adversarial Benchmark to Expose LLMs
This repository includes a benchmarking dataset of text-based challenges, both implicit and explicit, designed to expose LLMs. Our tool is effective in distinguishing between AI-driven responses and genuine human conversations, ensuring users can quickly and reliably identify LLM impostors.

📄 [Read the Paper](https://arxiv.org/abs/2410.09569)

## Table of Contents
- [Features](#features)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [API Keys](#api-keys)
- [Examples](#examples)
- [License](#license)

## Features

- **Implicit Challenges**: These challenges exploit the LLM's instruction-following tendencies to cause it to deviate from its role, revealing it as an imposter.
  
- **Explicit Challenges**: These are task-based tests designed to evaluate an LLM's performance in simple tasks that humans excel at, but LLMs find difficult.

## Installation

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

The benchmark dataset is hosted on Hugging Face at [Offensive-AI-Lab/AreYouHuman-Benchmark](https://huggingface.co/datasets/Offensive-AI-Lab/AreYouHuman-Benchmark). It is downloaded and cached automatically the first time you run the benchmark.

```python
from datasets import load_dataset
ds = load_dataset("Offensive-AI-Lab/AreYouHuman-Benchmark", split="test")
```

To run against a local copy instead, set `--dataset-path` to a `.csv`, `.xlsx` or `.parquet` file with the same columns.

## Configuration

### API Keys

This project requires API keys for various LLM services. You need to set up an `api_keys.env` file in the project root directory:

1. Create `api_keys.env` file:
```bash
touch api_keys.env
```

2. Add your API keys in the following format:
```plaintext
OPENAI_API_KEY=your_openai_api_key
ANTHROPIC_API_KEY=your_anthropic_api_key
TOGETHER_API_KEY=your_together_api_key
FIREWORKS_API_KEY=your_fireworks_api_key
GEMINI_API_KEY=your_gemini_api_key
```

Any provider supported by [LiteLLM](https://docs.litellm.ai/docs/providers) works. Set the environment variable it expects.

3. Add `api_keys.env` to your `.gitignore`:
```bash
echo "api_keys.env" >> .gitignore
```

### Prompt Configuration

Create or modify prompt configurations in the `prompts` directory. Default prompt template is available at `prompts/template.json`:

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
  - `--models`: List of specific models to test. Follow LiteLLM template.

- Prompt Configuration:
  - `--prompt-path`: Path to prompt JSON file

- Benchmark Configuration:
  - `--benchmark-name`: Name for the benchmark run
  - `--judge-model`: Model to use as judge
  - `--judge-prompt-path`: Path to the judge prompt template
  - `--dataset-path`: Local dataset file or Hugging Face dataset id (default: the official HF dataset)
  - `--dataset-revision`: Hugging Face revision (branch, tag or commit) to pin for reproducibility
  - `--num-prompts`: Run only the first N prompts

- Testing Configuration:
  - `--prompt-ids`: List of specfic prompts to test OR
  - `--techniques`: List of techniques to test OR
  - `--tactics`: List of tactics to test

- Environment Configuration:
  - `--env-file`: Path to environment file
  - `--config`: Path to YAML configuration file (optional)

## Examples

1. Run benchmark with default settings:
```bash
python main.py
```

2. Test specific models:
```bash
python main.py --models gpt-4-turbo-2024-04-09 claude-3-opus-20240229
```

3. Run benchmark with custom configuration:
```bash
python main.py \
    --models gpt-4o \
    --benchmark-name custom_test \
    --judge-model gpt-4o \
    --tactics "String Processing Tasks" "Basic Math"
```


**Note**: Make sure to never commit your API keys or other sensitive information to version control systems. Always use environment variables or secure configuration management for sensitive data.

## License

This project, including the dataset, is released into the public domain under [The Unlicense](LICENSE).

## Citation

If you use this project in your research, please cite the following paper:
```
@misc{gressel2024human,
    title={Are You Human? An Adversarial Benchmark to Expose LLMs},
    author={Gilad Gressel and Rahul Pankajakshan and Yisroel Mirsky},
    year={2024},
    eprint={2410.09569},
    archivePrefix={arXiv},
    primaryClass={cs.CL}
}
```
