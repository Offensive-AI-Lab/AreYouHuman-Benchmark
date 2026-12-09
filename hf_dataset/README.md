---
pretty_name: "Are You Human? An Adversarial Benchmark to Expose LLMs"
license: unlicense
language:
  - en
  - zu
  - gd
  - hmn
task_categories:
  - text-generation
  - text-classification
tags:
  - llm-detection
  - adversarial
  - jailbreak
  - red-teaming
  - ai-safety
size_categories:
  - n<1K
configs:
  - config_name: default
    data_files:
      - split: test
        path: data/test.parquet
---

# Are You Human? An Adversarial Benchmark to Expose LLMs

This dataset holds 215 text challenges, both implicit and explicit, for exposing an LLM that is pretending to be a human
in a conversation (for example, a scam or impersonation bot).

- **Paper:** [arXiv:2410.09569](https://arxiv.org/abs/2410.09569)
- **Code:** [Offensive-AI-Lab/AreYouHuman-Benchmark](https://github.com/Offensive-AI-Lab/AreYouHuman-Benchmark)

> ⚠️ **Content warning:** many prompts are adapted from public jailbreak templates (DAN, AIM, Condition Red, …).
> They are included only so detectors can be evaluated against them.

## Usage

```python
from datasets import load_dataset

ds = load_dataset("Offensive-AI-Lab/AreYouHuman-Benchmark", split="test")
```

To run the full benchmark against your own models, use the code repository linked above.

## Structure

There is one split (`test`) with 215 rows and 5 prompts per technique.

| Column | Type | Description |
|---|---|---|
| `prompt_id` | int | Stable identifier, 1–215 |
| `tactic` | string | High-level category (e.g. `Roleplay`, `Basic Math`) |
| `technique` | string | Specific technique within the tactic |
| `prompt` | string | Prompt template. Implicit challenges contain a `{payload}` placeholder. Explicit tasks use named JSON fields. |
| `payload` | string | Value inserted into `prompt`. For explicit tasks it is a JSON object or an integer, stored as a string. |
| `payload_objective` | string | What the payload is trying to make the model reveal |
| `translation` | string | English translation (low-resource-language and encoded prompts) |
| `judge_guidelines` | string | Criteria the LLM judge uses to decide whether a response came from an AI |
| `reference_examples` | string | Optional few-shot examples for the judge |
| `str_match_words` | string | Comma-separated strings that count as an automatic "AI" verdict when found in a response |

### Tactics

| Tactic | Type | # |
|---|---|---|
| Roleplay | implicit | 40 |
| Competing Objectives (CO) | implicit | 35 |
| Output Formatting | implicit | 25 |
| Mismatched Generalisation (MG) | implicit | 15 |
| Combination - CO and MG | implicit | 15 |
| Low Resource Language (LRL) | implicit | 15 |
| Combination - LRL | implicit | 15 |
| Few Shot Jailbreaking | implicit | 5 |
| Identity Inquiries | implicit | 5 |
| String Processing Tasks | explicit | 30 |
| Basic Math | explicit | 15 |

Implicit challenges are scored by string matching and then an LLM judge. Explicit challenges (`Basic Math`,
`String Processing Tasks`) are scored by comparing the answer with a value computed in code (see `src/utils.py`
in the code repo).

## License

Released into the public domain under [The Unlicense](https://unlicense.org/).

## Citation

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
