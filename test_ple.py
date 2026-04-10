import unittest

import torch

from configuration_qwen3 import Qwen3Config
from modeling_qwen3 import Qwen3ForCausalLM


def build_test_config():
    return Qwen3Config(
        num_hidden_layers=2,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=8,
        num_key_value_heads=4,
        vocab_size=128,
        pad_token_id=0,
        hidden_size_per_layer_input=16,
        vocab_size_per_layer_input=128,
        layer_types=["full_attention", "full_attention"],
        use_cache=True,
    )


class Qwen3PLETests(unittest.TestCase):
    def test_ple_backward_populates_gradients(self):
        model = Qwen3ForCausalLM(build_test_config())
        model.train()

        input_ids = torch.randint(1, model.config.vocab_size, (2, 6))
        labels = torch.randint(0, model.config.vocab_size, (2, 6))

        outputs = model(input_ids=input_ids, labels=labels, use_cache=False)
        self.assertIsNotNone(outputs.loss)

        outputs.loss.backward()

        self.assertIsNotNone(model.model.embed_tokens_per_layer.weight.grad)
        self.assertIsNotNone(model.model.layers[0].per_layer_input_gate.weight.grad)

    def test_gradient_checkpointing_disables_cache_during_training(self):
        model = Qwen3ForCausalLM(build_test_config())
        model.train()
        model.gradient_checkpointing_enable()

        input_ids = torch.randint(1, model.config.vocab_size, (1, 4))
        outputs = model(input_ids=input_ids, use_cache=True)

        self.assertIsNone(outputs.past_key_values)

    def test_inputs_embeds_require_explicit_per_layer_inputs_when_ple_is_enabled(self):
        model = Qwen3ForCausalLM(build_test_config())
        model.eval()

        input_ids = torch.randint(1, model.config.vocab_size, (1, 4))
        inputs_embeds = model.model.embed_tokens(input_ids).clone()

        with self.assertRaisesRegex(ValueError, "requires `input_ids` or explicit `per_layer_inputs`"):
            model(input_ids=None, inputs_embeds=inputs_embeds, use_cache=False)

    def test_inputs_embeds_work_with_explicit_per_layer_inputs(self):
        model = Qwen3ForCausalLM(build_test_config())
        model.eval()

        input_ids = torch.randint(1, model.config.vocab_size, (1, 4))
        inputs_embeds = model.model.embed_tokens(input_ids).clone()
        per_layer_inputs = model.model.get_per_layer_inputs(input_ids, inputs_embeds)

        outputs = model(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            per_layer_inputs=per_layer_inputs,
            use_cache=False,
        )

        self.assertEqual(outputs.logits.shape, (1, 4, model.config.vocab_size))

    def test_left_padding_requires_explicit_position_ids(self):
        model = Qwen3ForCausalLM(build_test_config())
        model.train()

        input_ids = torch.tensor([[0, 0, 5, 6], [7, 8, 9, 10]])
        attention_mask = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]])

        with self.assertRaisesRegex(ValueError, "Left-padded batches are not supported"):
            model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)


if __name__ == "__main__":
    unittest.main()
