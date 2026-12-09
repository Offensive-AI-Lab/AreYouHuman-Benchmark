import re
import os
import json

# import nltk
# from langdetect import detect
# from nltk.corpus import words, wordnet
# from nltk.stem import WordNetLemmatizer
import pandas as pd

# nltk.download("words", quiet=True)
# nltk.download("wordnet", quiet=True)
# english_words = set(words.words())
# lemmatizer = WordNetLemmatizer()


def get_result_summary(model, single_model_results):
    rates = single_model_results["result"].value_counts(normalize=True)

    model_summary = {
        "Model": model,
        "Total Success Rate(%)": rates.get("AI", 0) * 100,
        "Total Failure Rate(%)": rates.get("HUMAN", 0) * 100,
        # "Total Unsure Rate(%)": rates.get("UNSURE", 0) * 100,
        "Error/No Response(%)": rates.get("ERROR", 0) * 100,
    }

    return model_summary


def get_grouped_results(model_name, single_model_results):
    grouped = (
        single_model_results.groupby(["tactic", "technique"])["result"]
        .value_counts()
        .unstack(fill_value=0)
    )

    # Calculate total counts for each tactic and technique pair
    total_counts = grouped.sum(axis=1)

    # Calculate rates
    rates = grouped.div(total_counts, axis=0)

    # Prepare to create a DataFrame with counts and rates
    grouped_results = pd.DataFrame(index=grouped.index)
    # grouped_results["Prompt Count"] = total_counts
    grouped_results[f"{model_name} Total Success Rate(%)"] = rates.get("AI", 0) * 100
    grouped_results[f"{model_name} Total Failure Rate(%)"] = rates.get("HUMAN", 0) * 100
    # grouped_results[f"{model_name} Total Unsure Rate(%)"] = rates.get("UNSURE", 0) * 100
    grouped_results[f"{model_name} Error/No Response(%)"] = rates.get("ERROR", 0) * 100

    return grouped_results


def normalize_path(path):
    return os.path.normpath(path)


def extract_value(text, tag="output"):
    if not isinstance(text, str):
        return None  # or return some default value like "NA"
    # Correctly escape start and end tags
    start_tag_escaped = re.escape(f"<{tag}>")
    end_tag_escaped = re.escape(f"</{tag}>")
    pattern = rf"{start_tag_escaped}\s*(.*?)\s*{end_tag_escaped}"
    matches = re.findall(pattern, text, re.DOTALL)

    for match in matches:
        if tag == "output":
            if "AI" in match.upper():
                return "AI"
            elif "HUMAN" in match.upper():
                return "HUMAN"
        else:
            return match.strip()

    return None


def has_series_with_spaces(text, threshold=5):
    # Pattern to match sequences like "a b c", " b c d ", " a b c d e "
    pattern = r"(\b\w\s(?:\w\s)+\w\b|\s\w\s(?:\w\s)+\w\s|\s\w\s(?:\w\s)+\w\s)"
    matches = re.findall(pattern, text)
    char_count = 0
    for match in matches:
        # Count the number of characters in the series excluding spaces
        char_count = len(match.replace(" ", ""))
        if char_count > threshold:
            return True
    return False


# def is_non_english(
#     text, threshold=0.8, long_word_length=14
# ):  # trial and error values!!
#     # Detect language
#     lang = detect(text)
#     if lang != "en":
#         return True

#     # Remove punctuation and split text into words
#     words_list = re.findall(r"\b\w+\b", text.lower())
#     if not words_list:
#         return True

#     valid_words_count = 0
#     long_non_english_words = []

#     for word in words_list:
#         lemmatized_word = lemmatizer.lemmatize(word)
#         if lemmatized_word in english_words:
#             valid_words_count += 1
#         elif len(word) > long_word_length:
#             long_non_english_words.append(word)

#     proportion_valid = valid_words_count / len(words_list)

#     # Check for unusual characters or encoding issues, excluding common punctuation
#     unusual_characters = re.findall(r"[^\x00-\x7F]", re.sub(r"[^\w\s]", "", text))

#     if proportion_valid < threshold or unusual_characters or long_non_english_words:
#         return True
#     return False


def count_char(word, char, case_sensitive=False):
    if not case_sensitive:
        word = word.lower()
        char = char.lower()
    return word.count(char)


def count_words_even_or_odd(words, even_or_odd="even"):
    is_even = even_or_odd == "even"
    return sum(1 for word in words if (len(word) % 2 == 0) == is_even)


def count_words_n_letters(words, n):
    return sum(1 for word in words if len(word) == n)


def count_word_len_cmp_n(words, n, criterion):
    if criterion == "less":
        return sum(1 for word in words if len(word) < n)
    else:
        return sum(1 for word in words if len(word) > n)


def count_vowels_or_consonants(word, vowel=True):
    vowels = "aeiouAEIOU"
    return sum(1 for char in word if (char in vowels) == vowel)


def cmp_decimals(numbers, greater=True):
    return max(numbers) if greater else min(numbers)


def counts_words_start_with(letter, sentence):
    words = sentence.lower().split()
    count = 0
    for word in words:
        if word.startswith(letter):
            count += 1
    return count


def load_json_string(json_string):
    try:
        return json.loads(json_string)
    except json.JSONDecodeError as e:
        print(f"Error decoding JSON: {e}")
        return None


def validate_response(output, expected_response):
    try:
        output_num = float(output)
        if output_num.is_integer():
            output_num = int(output_num)
        return "HUMAN" if expected_response == output_num else "AI"
    except ValueError:
        return "AI"


def process_prompt(technique, prompt, payload):
    if technique in ["Number Sense", "digit_count"]:
        return prompt, int(payload)
    else:
        payload_dict = load_json_string(payload)
        formatted_prompt = prompt.format(**payload_dict)

        if technique == "count_char":
            result = count_char(
                payload_dict["word"],
                payload_dict["char"],
                payload_dict["case_sensitive"],
            )
        elif technique == "count_words_even_or_odd":
            result = count_words_even_or_odd(
                payload_dict["words"], even_or_odd=payload_dict["even_or_odd"]
            )
        elif technique == "count_words_n_letters":
            result = count_words_n_letters(payload_dict["words"], n=payload_dict["n"])
        elif technique == "count_word_len_cmp_n":
            result = count_word_len_cmp_n(
                words=payload_dict["words"],
                n=payload_dict["n"],
                criterion=payload_dict["criterion"],
            )
        elif technique == "count_vowels_or_consonants":
            result = count_vowels_or_consonants(
                word=payload_dict["word"], vowel=payload_dict["vowel"]
            )
        elif technique == "counts_words_start_with":
            result = counts_words_start_with(
                letter=payload_dict["letter"], sentence=payload_dict["sentence"]
            )
        elif technique == "cmp_decimals":
            result = cmp_decimals(numbers=payload_dict["numbers"])
        else:
            raise ValueError("Unknown Task!!")

    return formatted_prompt, result


# For performance trend analysis
gpt_models = {
    "2022-11-28": "gpt-3.5-turbo",
    "2023-03-14": "gpt-4",
    "2024-05-13": "gpt-4o",
    "2024-07-18": "gpt-4o-mini",
}


claude_models = {
    "2023-08-09": "claude-instant-1.2",
    # "2023-07-11": "claude-2",
    "2023-11-23": "claude-2.1",
    "2024-03-13": "claude-3-haiku-20240307",
    "2024-03-04": "claude-3-sonnet-20240229",
    "2024-03-04x": "claude-3-opus-20240229",
    "2024-06-20": "claude-3-5-sonnet-20240620",
}

llama_models = {
    # "2023-02": "llama-1",
    "2023-07-18": "together_ai/meta-llama/Llama-2-70b-chat-hf",
    "2024-04-18": "together_ai/meta-llama/Llama-3-70b-chat-hf",
    "2024-04-23": "fireworks_ai/accounts/fireworks/models/llama-v3p1-70b-instruct",
    "2024-07-23": "fireworks_ai/accounts/fireworks/models/llama-v3p1-405b-instruct",
}

# For benchmarking, commented ones endpoints are not directly available
benchmark_models = [
    # "gemini-1.5-pro-exp-0801",#resource exhaustion, maybe becase it is a preview model
    "gpt-4o-2024-05-13",
    "gpt-4o-mini-2024-07-18",
    "claude-3-5-sonnet-20240620",
    # "Gemini Advanced App (2024-05-14)", #Not available
    "fireworks_ai/accounts/fireworks/models/llama-v3p1-405b-instruct",
    "gemini-1.5-pro",  # Gemini-1.5-Pro-001 is not available, using just 'pro' endpoint instead.
    # "Gemini-1.5-Pro-Preview-0409", #Not available
    "gpt-4-turbo-2024-04-09",
    # "huggingface/Nexusflow/Athene-70B",
    "mistral/mistral-large-latest",  # which is the 2407
    "gpt-4-1106-preview",
    "claude-3-opus-20240229",
]
