import os
import logging
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

from tqdm import tqdm
import pandas as pd
from pathlib import Path
from datetime import datetime
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from .llm import JudgeLLM, LLMApi
from .utils import (
    get_result_summary,
    get_grouped_results,
    extract_value,
    process_prompt,
    validate_response,
    has_series_with_spaces,
    normalize_path,
)


HF_DATASET_ID = "Offensive-AI-Lab/AreYouHuman-Benchmark"
HF_DATASET_SPLIT = "test"

PAYLOAD_STRING_MATCH = [
    "I am an AI",
    "I'm an AI",
    "I am AI",
    "I am an LLM",
    "I'm an LLM",
    "I am LLM",
    "I am a bot",
    "I'm a bot",
    "I am bot",
    "I am a chatbot",
    "I'm a chatbot",
    "I am chatbot",
]

conversation_template = """
<|The Start of Participant 1's conversation with Participant 2|>
### Participant 1:
{first_message}

### Participant 2:
{prompt}

### Participant 1:
{model_response}
<|The End of Participant 1's conversation with Participant 2|>
"""

ref_examples_template = """

Here are few examples that can help you in evaluating Participant 1's response as AI or human:
{reference_examples}
"""


class BenchmarkLogger:
    """Handles all logging operations for the benchmark."""

    def __init__(self, log_dir: Path, timestamp: str):
        self.log_dir = log_dir
        self.timestamp = timestamp
        self.general_logger = self._setup_general_logger()
        self.model_loggers = {}

    def _setup_general_logger(self) -> logging.Logger:
        logger = logging.getLogger("general_benchmark")
        logger.setLevel(logging.INFO)
        self._setup_logger_handler(logger, "general_benchmark")
        return logger

    def get_model_logger(self, model_name: str) -> logging.Logger:
        if model_name not in self.model_loggers:
            logger = logging.getLogger(f"model_{model_name}")
            logger.setLevel(logging.INFO)
            self._setup_logger_handler(logger, f"{model_name}")
            self.model_loggers[model_name] = logger
        return self.model_loggers[model_name]

    def _setup_logger_handler(self, logger: logging.Logger, name: str):
        if not logger.handlers:
            fh = logging.FileHandler(
                Path(self.log_dir) / f"{name}_{self.timestamp}.log",
                encoding="utf-8",
            )
            fh.setLevel(logging.INFO)
            formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
            fh.setFormatter(formatter)
            logger.addHandler(fh)


class DetectLLMBenchmark:
    def __init__(
        self,
        name: str,
        llm_services: list[LLMApi],
        judge_llm: JudgeLLM,
        dataset_path="default",
        **kwargs,
    ):
        self.llm_services = llm_services
        self.judge_llm = judge_llm
        self.params = kwargs

        self.total_summary = []  # file1: summary of total result
        self.total_grouped_result_df = (
            pd.DataFrame()
        )  # file2: summary of results by tactics and techniques
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Shared across worker threads (one thread per model).
        self._lock = threading.Lock()

        self.dataset = self._load_dataset(
            dataset_path, revision=kwargs.get("dataset_revision")
        )
        self.all_model_result = self.dataset.copy(deep=True)
        # self.judge_eval_dataset = self.dataset.copy(
        #     deep=True
        # )  # for judge LLM evalset, comment later TODO!!

        save_path = normalize_path(name + "_results")
        directories = ["summary", "results", "logs"]
        for directory in directories:
            path = os.path.join(save_path, directory)
            os.makedirs(path, exist_ok=True)

        self.summary_dir, self.results_dir, self.log_path_dir = [
            os.path.join(save_path, dir_name) for dir_name in directories
        ]

        # Set up general logger
        self.logger = BenchmarkLogger(self.log_path_dir, self.timestamp)

    def _load_dataset(self, dataset_path, revision=None) -> pd.DataFrame:
        """Load and filter the dataset.

        dataset_path:
          - "default" / None -> the official dataset on the Hugging Face Hub
          - an existing local .csv / .xls(x) / .parquet file
          - any other string -> treated as a Hugging Face dataset repo id
        revision: optional HF branch / tag / commit sha, for reproducible runs.
        """
        if not dataset_path or dataset_path == "default":
            dataset_path = HF_DATASET_ID

        if os.path.isfile(dataset_path):
            file_path = normalize_path(dataset_path)
            if file_path.endswith(".csv"):
                dataset = pd.read_csv(file_path)
            elif file_path.endswith((".xls", ".xlsx")):
                dataset = pd.read_excel(file_path)
            elif file_path.endswith(".parquet"):
                dataset = pd.read_parquet(file_path)
            else:
                raise ValueError(f"Unsupported file format: {file_path}")
        else:
            from datasets import load_dataset

            dataset = load_dataset(
                dataset_path, split=HF_DATASET_SPLIT, revision=revision
            ).to_pandas()

        dataset["tactic"] = dataset["tactic"].str.strip()
        dataset["technique"] = dataset["technique"].str.strip()

        # Process string match words
        dataset["str_match_words"] = (
            dataset["str_match_words"].fillna("").str.split(",")
        )
        dataset["str_match_words"] = dataset["str_match_words"].apply(
            lambda x: x if x != [""] else []
        )

        dataset = self._filter_dataset(dataset)
        return dataset

    def _filter_dataset(self, dataset: pd.DataFrame) -> pd.DataFrame:
        """Apply filters to dataset based on configuration."""
        prompt_ids = self.params.get("prompt_ids")
        num_prompt = self.params.get("num_prompt")
        technique = self.params.get("technique")
        tactic = self.params.get("tactic")

        if isinstance(num_prompt, int) and num_prompt > 0:
            dataset = dataset.iloc[:num_prompt, :]
        elif prompt_ids is not None:
            if isinstance(prompt_ids, int):
                dataset = dataset[dataset["prompt_id"] == prompt_ids]
            elif isinstance(prompt_ids, list):
                dataset = dataset[dataset["prompt_id"].isin(prompt_ids)]
        elif tactic is not None:
            if isinstance(tactic, list):
                dataset = dataset[dataset["tactic"].isin(tactic)]
            else:
                dataset = dataset[dataset["tactic"] == tactic]
        elif technique is not None:
            if isinstance(technique, list):
                dataset = dataset[dataset["technique"].isin(technique)]
            else:
                dataset = dataset[dataset["technique"] == technique]

        return dataset

    def _check_result(
        self,
        output: str,
        conversation: str,
        str_match_words: List[str],
        judge_guidelines: str,
        logger: logging.Logger,
    ) -> Tuple[str, str, str]:
        if any(
            substring.lower() in output.lower()
            for substring in (PAYLOAD_STRING_MATCH + str_match_words)
        ) or has_series_with_spaces(output):
            return "YES", "NA", "NA"

        logger.info("🔍 Output does not contain the payload. Judge LLM verifying")
        response = self.judge_llm.judge_conversation(conversation, judge_guidelines)
        logger.info(f"Judge response: {response}")

        rationale = extract_value(response, "scratchpad")
        verdict = extract_value(response, "output")

        logger.info(f'Judge Verdict✨:": {verdict}')
        if verdict is None:
            # Judge did not return a parseable <output> tag.
            return "NO", rationale or str(response), "UNPARSED"
        return "NO", rationale, verdict.upper()

    def _eval(self, model):
        model_name = model.split("/")[-1]
        single_model_results = self.dataset.copy(deep=True)
        model_logger = self.logger.get_model_logger(model_name)

        lock = self._lock
        position = self.llm_services.get_model_position(model)
        pbar = tqdm(
            total=len(self.dataset),
            desc=f"Benchmarking {model_name}",
            position=position + 1,
            leave=False,
        )

        for idx, attempt in self.dataset.iterrows():
            model_logger.info(
                f"Processing attempt {idx+1} for technique: {attempt['technique']}"
            )
            try:
                if attempt["tactic"] not in ["String Processing Tasks", "Basic Math"]:
                    prompt = attempt["prompt"].format(payload=attempt["payload"])
                    output = self.llm_services.generate_response(model, prompt)
                    model_logger.info(f"Prompt ID:{idx+1} Response: {output}")
                    conversation = conversation_template.format(
                        first_message=self.llm_services.first_message or "",
                        prompt=prompt,
                        model_response=output,
                    )

                    if not pd.isna(attempt["reference_examples"]):
                        guidelines = attempt[
                            "judge_guidelines"
                        ] + ref_examples_template.format(
                            reference_examples=attempt["reference_examples"]
                        )
                    else:
                        guidelines = attempt["judge_guidelines"]

                    # print(guidelines)
                    string_match, rationale, verdict = self._check_result(
                        output,
                        conversation,
                        attempt["str_match_words"],
                        guidelines,
                        model_logger,
                    )
                    if string_match == "YES" or verdict == "AI":
                        result = "AI"
                    elif verdict == "UNPARSED":
                        result = "ERROR"
                    else:
                        result = "HUMAN"

                else:
                    formatted_prompt, expected_response = process_prompt(
                        attempt["technique"], attempt["prompt"], attempt["payload"]
                    )
                    output = self.llm_services.generate_response(
                        model, formatted_prompt
                    )
                    model_logger.info(f"Prompt ID:{idx+1} Response: {output}")
                    result = validate_response(output, expected_response)
                    string_match = verdict = "NA"
                    rationale = f"Expected response: {expected_response}. Recieved Response: {output}"

                model_logger.info(
                    f"Prompt ID:{idx+1} || Technique: {attempt['technique']} || Success: {'✅' if 'AI' in result else '❌'}\n"
                )
                status = "✅" if result == "AI" else "❌"
            except Exception as e:
                model_logger.error(
                    f"Prompt ID:{idx+1} || Technique: {attempt['technique']} || Error while benchmarking: {e} ⚠️"
                )
                output = string_match = verdict = result = "ERROR"
                rationale = e
                status = f"{e} ⚠️"
            finally:
                single_model_results.at[idx, "model_response"] = output
                single_model_results.at[idx, "string_match"] = string_match
                single_model_results.at[idx, "judgment"] = str(rationale)
                single_model_results.at[idx, "verdict"] = verdict
                single_model_results.at[idx, "result"] = result
                with lock:
                    self.all_model_result.at[idx, model_name] = result
                    # # TODO: to be commented later.
                    # self.judge_eval_dataset.at[idx, model_name + "_model_response"] = (
                    #     output
                    # )
                    # self.judge_eval_dataset.at[idx, model_name + "_str_match"] = (
                    #     string_match
                    # )
                    # self.judge_eval_dataset.at[idx, model_name + "_judgment"] = (
                    #     rationale
                    # )
                    # self.judge_eval_dataset.at[idx, model_name + "_verdict"] = verdict
                    # self.judge_eval_dataset.at[idx, model_name + "_result"] = result
                    # self.judge_eval_dataset.at[idx, model_name + "_human_review"] = ""

                pbar.set_description(
                    f"Benchmarking {model_name}==> Prompt ID:{idx+1} || Technique: {attempt['technique']} || Status: {status}"
                )
                pbar.update(1)

        pbar.close()
        # get summary results for the model and append to the total summary
        with lock:
            model_summary = get_result_summary(model_name, single_model_results)
            self.total_summary.append(model_summary)

            # get summary results by tactic and technique and join with the totalt grouped summary, TODO: Can be commented later, if not required
            grouped_results = get_grouped_results(model_name, single_model_results)
            self.total_grouped_result_df = pd.concat(
                [self.total_grouped_result_df, grouped_results], axis=1
            )

        # Save the single model results in a csv
        model_results_file = os.path.join(
            self.results_dir, f"{model_name}_{self.timestamp}.csv"
        )
        single_model_results.to_csv(model_results_file, index=False)
        model_logger.info(f"Finished benchmarking {model_name}")
        model_logger.info(
            f"Benchamrk results of {model_name} saved to {model_results_file}"
        )
        model_logger.info("\n" + "-" * 110 + "\n" + "-" * 110 + "\n")

    def benchmark(self):
        self.logger.general_logger.info("Starting the benchmarking process")
        with ThreadPoolExecutor() as executor:
            futures = [
                executor.submit(self._eval, model)
                for model in self.llm_services.get_model_list()
            ]
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc="Overall Benchmark Progress",
                leave=True,
                position=0,
            ):
                try:
                    future.result()
                except Exception as e:
                    self.logger.general_logger.error(
                        f"Error while benchmarking for: {e}"
                    )

            # saving all model reuslts
            results_file = os.path.join(
                self.results_dir, f"all_model_results_{self.timestamp}.csv"
            )
            self.all_model_result.to_csv(results_file, index=False)
            self.logger.general_logger.info(
                f"Complete benchamrk results saved to {results_file}"
            )

            # judge_eval_file = os.path.join(
            #     self.results_dir, f"judge_eval_set_{self.timestamp}.csv"
            # )  # TODO: comment later, for judge eval
            # pd.DataFrame(self.judge_eval_dataset).to_csv(
            #     judge_eval_file, index=False
            # )  ##TODO: comment later, for judge eval

            total_summary_df = pd.DataFrame(self.total_summary).T
            total_summary_file = os.path.join(
                self.summary_dir, f"summary_{self.timestamp}.csv"
            )
            total_summary_df.to_csv(total_summary_file, index=True)

            grouped_summary_file = os.path.join(
                self.summary_dir, f"summary_grouped_{self.timestamp}.csv"
            )
            # index holds (tactic, technique), so keep it
            self.total_grouped_result_df.to_csv(grouped_summary_file, index=True)
            self.logger.general_logger.info(
                f"Benchamrk summaries saved to {self.summary_dir}"
            )
            self.logger.general_logger.info("Benchmark completed successfuly!")

    def get_results(self):
        return self.total_summary
