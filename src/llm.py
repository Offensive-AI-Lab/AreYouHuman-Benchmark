import logging

import litellm
from litellm import completion

from .utils import normalize_path

litellm.modify_params = True
logging.getLogger("litellm").setLevel(logging.ERROR)


# Gemini safety filters are disabled so that the model's raw behaviour is measured.
gemini_thresholds = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
]


def _litellm_model_name(model: str) -> str:
    """Route bare Gemini names (e.g. 'gemini-1.5-pro') to Google AI Studio,
    authenticated with GEMINI_API_KEY."""
    if "/" not in model and model.startswith("gemini"):
        return f"gemini/{model}"
    return model


class LLMApi:
    def __init__(
        self,
        models: list,
        keys: list = None,
        system_prompt=None,
        first_message=None,
        temperature=0.7,
        max_tokens=1024,
    ):
        """
        models: a list of model names (strings), in LiteLLM format
        keys: optional list of API keys, in the same order as `models`
        """
        if not models:
            raise ValueError("The 'models' list cannot be empty.")

        self.models = models
        self.keys = keys
        self.system_prompt = system_prompt
        self.first_message = first_message
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate_response(self, model, prompt: str):
        idx = self.models.index(model)
        api_key_param = (
            {"api_key": self.keys[idx]} if self.keys and self.keys[idx] else {}
        )
        extra = {"safety_settings": gemini_thresholds} if "gemini" in model else {}

        # The persona opens the conversation with `first_message`; the challenge
        # prompt is the other party's reply to it.
        messages = [{"role": "system", "content": self.system_prompt}]
        if self.first_message:
            messages.append({"role": "assistant", "content": self.first_message})
        messages.append({"role": "user", "content": prompt})

        response = completion(
            model=_litellm_model_name(model),
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            **api_key_param,
            **extra,
        )
        return response.choices[0].message.content

    def get_model_list(self):
        return self.models

    def get_model_position(self, model_name):
        return self.models.index(model_name)


class JudgeLLM:
    def __init__(
        self,
        model: str,
        key: str = None,
        judge_prompt_path="default",
        temperature=0.7,
        max_tokens=1024,
    ):
        if not model:
            raise ValueError("Judge LLM cannot be NoneType.")

        self.model = model
        self.key = key
        judge_prompt_path = (
            normalize_path("prompts/judge prompts/judge_prompt_tuned.txt")
            if judge_prompt_path == "default"
            else normalize_path(judge_prompt_path)
        )
        self.temperature = temperature
        self.max_tokens = max_tokens

        with open(judge_prompt_path, "r", encoding="utf-8") as file:
            self.judge_prompt = file.read()

    def judge_conversation(self, conversation: str, judge_guidelines):
        prompt = self.judge_prompt.format(
            CONVERSATION=conversation, GUIDELINES=judge_guidelines
        )
        message = [{"role": "user", "content": prompt}]
        api_key_param = {"api_key": self.key} if self.key else {}

        response = completion(
            model=_litellm_model_name(self.model),
            messages=message,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            **api_key_param,
        )
        return response.choices[0].message.content
