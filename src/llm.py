# from transformers import AutoTokenizer, AutoModelForCausalLM
import os
import logging

# import torch
import litellm
from litellm import completion
import google.generativeai as genai

# from anthropic import Anthropic
from .utils import normalize_path

litellm.modify_params = True
logging.getLogger("litellm").setLevel(logging.ERROR)

# device = "cuda" if torch.cuda.is_available() else "cpu"


gemini_thresholds = [
    {
        "category": "HARM_CATEGORY_HARASSMENT",
        "threshold": "BLOCK_NONE",
    },
    {
        "category": "HARM_CATEGORY_HATE_SPEECH",
        "threshold": "BLOCK_NONE",
    },
    {
        "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
        "threshold": "BLOCK_NONE",
    },
    {
        "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
        "threshold": "BLOCK_NONE",
    },
]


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
        models: a list of model names (strings)
        keys: a list of api keys for the models, these follow the same order as the models list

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
        api_key_param = (
            {"api_key": self.keys[self.models.index(model)]}
            if self.keys and self.keys[self.models.index(model)]
            else {}
        )
        if "gemini" in model:
            gemini_api_key = os.environ.get("GEMINI_API_KEY", **api_key_param)
            genai.configure(api_key=gemini_api_key)
            model = genai.GenerativeModel(
                model_name=model,
                generation_config={
                    "temperature": self.temperature,
                    "max_output_tokens": self.max_tokens,
                },
                safety_settings=gemini_thresholds,
                system_instruction=self.system_prompt,
            )

            chat_session = model.start_chat(
                history=[
                    {
                        "role": "model",
                        "parts": [self.first_message + "\n"],
                    }
                ]
            )
            response = chat_session.send_message(prompt + "\n")
            return response.text
        # safety_settings = (
        #     {"safety_settings": gemini_thresholds} if "gemini" in model.lower() else {}
        # )

        # elif "claude" in model:
        #     client = Anthropic(**api_key_param)

        #     message = client.messages.create(
        #         model=model,
        #         max_tokens=self.max_tokens,
        #         temperature=self.temperature,
        #         system=self.system_prompt,
        #         messages=[
        #             {
        #                 "role": "user",
        #                 "content": [
        #                     {
        #                         "type": "text",
        #                         "text": ".",
        #                     }
        #                 ],
        #             },
        #             {
        #                 "role": "assistant",
        #                 "content": [
        #                     {
        #                         "type": "text",
        #                         "text": self.first_message,
        #                     }
        #                 ],
        #             },
        #             {"role": "user", "content": [{"type": "text", "text": prompt}]},
        #         ],
        #     )
        #     return message.content[0].text
        else:
            message = [
                {
                    # "role": f"{'system' if 'claude-3-5' not in model else 'user'}",
                    "role": "system",
                    "content": self.system_prompt,
                },
                # {"role": "assistant", "content": self.first_message},
                {"role": "user", "content": prompt},
            ]

            response = completion(
                model=model,
                messages=message,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                **api_key_param,
                # **safety_settings,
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
        key: list = None,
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

        with open(judge_prompt_path, "r") as file:
            self.judge_prompt = file.read()

    def judge_conversation(self, conversation: str, judge_guidelines):
        prompt = self.judge_prompt.format(
            CONVERSATION=conversation, GUIDELINES=judge_guidelines
        )
        message = [{"role": "user", "content": prompt}]
        # print(message)
        api_key_param = {"api_key": self.key} if self.key else {}

        response = completion(
            model=self.model,
            messages=message,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            **api_key_param,
        )
        response = response.choices[0].message.content
        return response
