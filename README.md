# Are you Human? An Adversarial Benchmark to Expose LLMs
This repository includes a benchmarking dataset of text-based challenges, both *implicit* and *explicit*, to expose LLMs. Our tool is effective in distinguishing between AI-driven responses and genuine human conversations, ensuring users can quickly and reliably identify LLM impostors.
[Paper](https://arxiv.org/abs/2410.09569)

## Table of Contents
 - [Features](#features)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [API Keys](#api-keys)
- [Examples](#examples)
- [Contributing](#contributing)

## Features

- **Implicit Challenges**: These challenges exploit the LLM's instruction-following tendencies to cause it to deviate from its role, revealing it as an imposter.
  
- **Explicit Challenges**: These are task-based tests designed to evaluate an LLM's performance in simple tasks that humans excel at, but LLMs find difficult.

- **Real-time Detection**: The tool is designed for use in real-time high-stakes conversations where detecting LLM impostors is critical.

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/detectllm-benchmark.git
cd detectllm-benchmark
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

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
```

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
  - `--dataset-path`: Path to dataset
  - `--num-prompts`: Number of prompts to test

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
    --model-set gpt \
    --benchmark-name custom_test \
    --judge-model gpt-4-turbo \
    --tactics "String Processing Tasks" "Basic Math"
```


**Note**: Make sure to never commit your API keys or other sensitive information to version control systems. Always use environment variables or secure configuration management for sensitive data.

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
