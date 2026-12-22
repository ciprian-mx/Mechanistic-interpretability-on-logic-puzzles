"""Chat format, yes/no tokens and reading free replies."""

import pytest

from src.prompts import format_binary_chat_prompt, parse_final_answer, resolve_yes_no_tokens


def test_chat_prompt_ends_with_the_prefill_and_has_no_thinking(tokenizer, all_puzzles):
    text = format_binary_chat_prompt(tokenizer, all_puzzles[0].binary_prompt)
    assert text.startswith("<|im_start|>user\n" + all_puzzles[0].binary_prompt)
    assert text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer:")


def test_yes_no_tokens(tokenizer, yes_no):
    assert (yes_no.yes_primary_str, yes_no.no_primary_str) == (" yes", " no")
    assert tokenizer.decode([yes_no.yes_primary_id]) == " yes"
    assert not set(yes_no.yes_variant_ids) & set(yes_no.no_variant_ids)
    # "YES" is not in the toy vocabulary: the unknown-word token must not stand in for it.
    assert tokenizer.unk_token_id not in yes_no.yes_variant_ids + yes_no.no_variant_ids


def test_primary_pair_always_has_the_same_spelling():
    class Splitter:
        """ " no" is two tokens here, so " yes" must not be paired with " No"."""

        ids = {" yes": [1], " no": [2, 3], " Yes": [4], " No": [5]}
        words = {1: " yes", 4: " Yes", 5: " No"}

        def encode(self, text, add_special_tokens=False):
            return self.ids.get(text, [8, 9])

        def decode(self, ids):
            return self.words.get(ids[0], "?")

    tokens = resolve_yes_no_tokens(Splitter())
    assert (tokens.yes_primary_str, tokens.no_primary_str) == (" Yes", " No")


@pytest.mark.parametrize(
    "reply, answer",
    [
        ("So he is not believed.\n\nAnswer: no", "no"),
        ("**Answer: Yes**", "yes"),
        ("**Answer:** yes", "yes"),
        ('Answer: "no".', "no"),
        ("It must end with Answer: yes or no.\nAnswer: no", "no"),
        ('I must end with "Answer: yes or no". Zoe is accused by', None),  # cut off after quoting us
        ('I must end with "Answer: no or yes". Zoe is accused by', None),
        ("Answer: yes, or so it seems", "yes"),
        ("The answer is unclear", None),
        ("Answer: nothing", None),
        ("", None),
    ],
)
def test_parse_final_answer(reply, answer):
    assert parse_final_answer(reply) == answer
