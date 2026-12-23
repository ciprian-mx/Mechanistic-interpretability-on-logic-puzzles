"""Hidden states and lens readings must be exact."""

import pytest
import torch
from fakes import PlantedModel, truth

from src.lenses import JacobianLens, PlainLens, Readout, read_vocabulary, read_words
from src.model_utils import (
    collect_states,
    equal_length_batches,
    load_model_for_interp,
    wrap_existing_model,
    write_replies,
)


@pytest.fixture(scope="module")
def token_ids(tokenizer, all_puzzles):
    ids = tokenizer(all_puzzles[0].binary_prompt)["input_ids"][:40]
    return torch.tensor([ids, ids[::-1]])


def test_states_are_the_ones_the_model_computes(tiny_qwen, token_ids):
    positions = torch.tensor([[2, 10, -1], [5, 11, -1]])
    mask = torch.ones_like(token_ids)
    states, logits = collect_states(tiny_qwen, token_ids, mask, positions)
    reference = tiny_qwen.hf_model(token_ids, output_hidden_states=True, use_cache=False)
    rows, columns = torch.arange(2)[:, None], positions % token_ids.shape[1]
    # Hugging Face returns the input of every layer; its last entry is already normalised.
    for layer in range(tiny_qwen.n_layers):
        assert torch.equal(states[layer], reference.hidden_states[layer][rows, columns])
    assert torch.equal(logits, reference.logits[:, -1])
    assert states.shape == (tiny_qwen.n_layers + 1, 2, 3, tiny_qwen.d_model)


def test_padding_is_refused(tiny_qwen, token_ids):
    mask = torch.ones_like(token_ids)
    mask[0, 0] = 0
    with pytest.raises(ValueError, match="padding"):
        collect_states(tiny_qwen, token_ids, mask, torch.tensor([[-1], [-1]]))


def test_last_layer_readout_is_the_model_itself(tiny_qwen, token_ids):
    states, logits = collect_states(
        tiny_qwen, token_ids, torch.ones_like(token_ids), torch.tensor([[-1], [-1]])
    )
    readings = read_vocabulary(states[:, :, 0], PlainLens(), Readout(tiny_qwen))
    assert readings.dtype == torch.float32
    # The model rounds to bfloat16 and the readout does not, so allow one rounding step.
    assert (readings[-1] - logits.float()).abs().max() < 0.01 * logits.float().abs().max()


def test_float32_readout_sees_what_bfloat16_rounds_away(tokenizer, yes_no):
    """Two slightly different states can get exactly the same yes/no gap in bfloat16."""
    model = PlantedModel(tokenizer, lambda puzzle, layer: 0.0).to(torch.bfloat16)
    info = wrap_existing_model(model, tokenizer)
    words = [yes_no.yes_primary_id, yes_no.no_primary_id]
    generator = torch.Generator().manual_seed(1)
    states = (torch.ones(200, 32) + 0.02 * torch.randn(200, 32, generator=generator)).to(torch.bfloat16)
    rounded = model.lm_head(model.model.norm(states))[:, words].float()
    exact = Readout(info).word_logits(states, words)
    n_distinct = [len((logits[:, 0] - logits[:, 1]).unique()) for logits in (rounded, exact)]
    assert n_distinct[0] < 100 and n_distinct[1] > 190


def test_words_and_vocabulary_agree(tiny_qwen, token_ids):
    states, _ = collect_states(
        tiny_qwen, token_ids, torch.ones_like(token_ids), torch.tensor([[-1, 4], [-1, 4]])
    )
    readout = Readout(tiny_qwen)
    words = read_words(states, PlainLens(), readout, [7, 3])
    torch.testing.assert_close(words, read_vocabulary(states, PlainLens(), readout)[..., [7, 3]])


def test_jacobian_lens_undoes_a_rotated_space(tokenizer, sweep):
    """Until layer 6 the fake model stores its thoughts in a rotated space."""
    model = PlantedModel(tokenizer, lambda puzzle, layer: truth(puzzle.depth), turn_at=6, noise=0)
    info = wrap_existing_model(model, tokenizer)
    ids = torch.tensor([tokenizer(sweep[0].text)["input_ids"]])
    states, logits = collect_states(info, ids, torch.ones_like(ids), torch.tensor([[-1]]))
    readout = Readout(info)
    right = read_vocabulary(states[:, 0, 0], JacobianLens(model.jacobians), readout)
    for layer in range(info.n_layers):
        torch.testing.assert_close(right[layer], logits[0], atol=0.02, rtol=0.02)
    plain = read_vocabulary(states[:, 0, 0], PlainLens(), readout)
    transposed = JacobianLens({layer: J.T for layer, J in model.jacobians.items()})
    wrong = read_vocabulary(states[:, 0, 0], transposed, readout)
    assert (plain[2] - logits[0]).abs().max() > 1
    assert (wrong[2] - logits[0]).abs().max() > 1


def test_lens_files_are_checked(tiny_qwen, tmp_path):
    d, n = tiny_qwen.d_model, tiny_qwen.n_layers

    def write(name, **changes):
        content = {
            "J": {layer: torch.eye(d).half() for layer in range(n - 1)},
            "n_prompts": 5,
            "source_layers": list(range(n - 1)),
            "d_model": d,
            "provenance": {"capture_point": "block_output"},
        }
        torch.save({**content, **changes}, tmp_path / name)
        return tmp_path / name

    lens = JacobianLens.load(write("good.pt"), tiny_qwen, name="J")
    assert lens.name == "J" and lens.info["n_prompts"] == 5
    states = torch.randn(3, d)
    torch.testing.assert_close(lens.transport(states, 2), states)
    torch.testing.assert_close(lens.transport(states, n - 1), states)
    with pytest.raises(ValueError, match="d_model"):
        JacobianLens.load(write("size.pt", J={layer: torch.eye(d + 1) for layer in range(n - 1)}), tiny_qwen)
    with pytest.raises(ValueError, match="covers layers"):
        JacobianLens.load(write("layers.pt", J={0: torch.eye(d)}), tiny_qwen)
    with pytest.raises(ValueError, match="layer outputs"):
        JacobianLens.load(write("point.pt", provenance={"capture_point": "block_input"}), tiny_qwen)


def test_batches_hold_one_length_and_every_prompt():
    lengths = [5, 7, 5, 5, 7, 9]
    batches = equal_length_batches(lengths, batch_size=2)
    assert sorted(i for batch in batches for i in batch) == list(range(6))
    assert all(len({lengths[i] for i in batch}) == 1 and len(batch) <= 2 for batch in batches)


def test_replies_stop_at_the_end_of_the_chat_turn(tiny_qwen, tokenizer, monkeypatch):
    """generate() must get the chat's own stop token, not the one from the model config."""
    seen = {}

    def fake_generate(input_ids, eos_token_id, **options):
        seen["eos"] = eos_token_id
        word = tokenizer.encode(" yes", add_special_tokens=False)[0]
        new = torch.tensor([[word, eos_token_id, word]]).expand(len(input_ids), -1)
        return torch.cat([input_ids, new], dim=1)

    monkeypatch.setattr(tiny_qwen.hf_model, "generate", fake_generate)
    replies = write_replies(tiny_qwen, ["Witness", "Witness says"], show_progress=False)
    assert seen["eos"] == tokenizer.convert_tokens_to_ids("<|im_end|>")
    assert replies == [("yes", True), ("yes", True)]


def test_loading_a_saved_model(tiny_qwen, tokenizer, tmp_path):
    """The same loading path as on Colab, from a folder instead of the Hub."""
    tiny_qwen.hf_model.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    info = load_model_for_interp(str(tmp_path), device_map="cpu")
    assert info.loaded_class == "Qwen3_5ForCausalLM"
    assert info.full_attn_layers == [3, 7] and info.linear_attn_layers == [0, 1, 2, 4, 5, 6]
    assert not info.has_vision_tower
    same = info.hf_model.lm_head.weight.equal(tiny_qwen.hf_model.lm_head.weight)
    assert same and info.hf_model.dtype == torch.bfloat16


def test_the_commit_of_a_downloaded_model_is_known(tiny_qwen, tokenizer, tmp_path, monkeypatch):
    """Without it, nobody can load exactly the same weights again."""
    commit = "0123456789abcdef0123456789abcdef01234567"
    repo = tmp_path / "models--tiny--qwen"
    snapshot = repo / "snapshots" / commit
    tiny_qwen.hf_model.save_pretrained(snapshot)
    tokenizer.save_pretrained(snapshot)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(commit)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    for revision in (None, commit):
        info = load_model_for_interp("tiny/qwen", device_map="cpu", revision=revision)
        assert info.revision == commit and info.summary_dict()["revision"] == commit
    assert load_model_for_interp(str(snapshot), device_map="cpu").revision is None


def test_multimodal_model_is_read_through_its_language_part(tokenizer):
    from conftest import tiny_qwen_config
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    config = Qwen3_5Config(
        text_config=tiny_qwen_config(len(tokenizer), n_layers=4).to_dict(),
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": 48,
        },
    )
    info = wrap_existing_model(Qwen3_5ForConditionalGeneration(config), tokenizer)
    assert info.backbone_path == "model.language_model" and info.has_vision_tower
    ids = torch.randint(0, 50, (1, 12))
    states, logits = collect_states(info, ids, torch.ones_like(ids), torch.tensor([[-1]]))
    last = read_vocabulary(states[:, 0, 0], PlainLens(), Readout(info))[-1]
    torch.testing.assert_close(last, logits[0].float(), atol=1e-4, rtol=1e-4)


def test_language_part_of_a_multimodal_checkpoint_loads_completely(tokenizer, tmp_path, capsys):
    """This is what happens on Colab: the Hub has the multimodal model, and we load its text part.

    If the weight names did not match, the model would be random and nobody would notice.
    """
    from conftest import tiny_qwen_config
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    config = Qwen3_5Config(
        text_config=tiny_qwen_config(len(tokenizer), n_layers=4).to_dict(),
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": 48,
        },
        tie_word_embeddings=True,
    )
    full = Qwen3_5ForConditionalGeneration(config).to(torch.bfloat16).eval()
    full.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)

    info = load_model_for_interp(str(tmp_path), device_map="cpu")
    assert info.loaded_class == "Qwen3_5ForCausalLM" and not info.has_vision_tower
    assert "Could not load" not in capsys.readouterr().out
    original = {name.replace("model.language_model.", "model."): w for name, w in full.state_dict().items()}
    for name, weight in info.hf_model.state_dict().items():
        assert weight.equal(original[name]), name
    ids = torch.randint(0, 50, (1, 12))
    torch.testing.assert_close(info.hf_model(ids).logits, full(input_ids=ids).logits)
