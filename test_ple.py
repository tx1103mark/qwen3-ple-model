import torch
import torch.nn as nn

# Import our modified model and config classes
from modeling_qwen3 import Qwen3ForCausalLM
from configuration_qwen3 import Qwen3Config

def main():
    config_path = "./qwen3-0.6b"
    print(f"Loading configuration from {config_path}")
    
    try:
        # Load config from json and wrap in Qwen3Config
        import json
        with open(f"{config_path}/config.json", "r") as f:
            config_dict = json.load(f)
        config = Qwen3Config(**config_dict)
    except Exception as e:
        print(f"Failed to load config from {config_path}: {e}")
        print("Creating a dummy Qwen3Config for testing...")
        config = Qwen3Config(
            num_hidden_layers=2, 
            hidden_size=256, 
            intermediate_size=512, 
            num_attention_heads=8,
            num_key_value_heads=4,
            vocab_size=1000,
            layer_types=["full_attention", "full_attention"]
        )

    # Enable PLE
    ple_dim = 64
    config.hidden_size_per_layer_input = ple_dim
    config.vocab_size_per_layer_input = config.vocab_size
    print(f"PLE Config: hidden_size_per_layer_input={config.hidden_size_per_layer_input}")

    # Initialize model from config (random weights) since we are testing structure
    print("Initializing model from config...")
    model = Qwen3ForCausalLM(config)
    
    device = "cpu" # Default to CPU for stability in remote environments if unsure
    if torch.cuda.is_available():
        device = "cuda"
    
    print(f"Moving model to {device}...")
    model.to(device)
    model.train()

    # Dummy data
    bsz = 1
    seq_len = 8
    input_ids = torch.randint(0, config.vocab_size, (bsz, seq_len)).to(device)
    labels = torch.randint(0, config.vocab_size, (bsz, seq_len)).to(device)

    print("\n--- Running Forward Pass ---")
    outputs = model(input_ids=input_ids, labels=labels)
    logits = outputs.logits
    loss = outputs.loss
    print(f"Logits shape: {logits.shape}")
    print(f"Loss: {loss.item() if loss is not None else 'None (Check loss_function implementation)'}")

    if loss is None:
        print("Warning: Loss is None. Calculating manual CrossEntropyLoss for backward check...")
        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(logits.view(-1, config.vocab_size), labels.view(-1))

    print("\n--- Running Backward Pass ---")
    model.zero_grad()
    loss.backward()

    # Verify gradients
    print("Verifying PLE gradients:")
    ple_components_found = False
    
    # Check embed_tokens_per_layer
    if hasattr(model.model, "embed_tokens_per_layer"):
        grad = model.model.embed_tokens_per_layer.weight.grad
        if grad is not None:
            print(f"  [PASS] embed_tokens_per_layer.weight grad norm: {grad.norm().item():.4e}")
            ple_components_found = True
        else:
            print("  [FAIL] embed_tokens_per_layer.weight has NO gradient.")
    
    # Check one layer's PLE components
    layer = model.model.layers[0]
    if hasattr(layer, "per_layer_input_gate"):
        grad = layer.per_layer_input_gate.weight.grad
        if grad is not None:
            print(f"  [PASS] layer[0].per_layer_input_gate grad norm: {grad.norm().item():.4e}")
            ple_components_found = True
        else:
            print("  [FAIL] layer[0].per_layer_input_gate has NO gradient.")

    if not ple_components_found:
        print("\n[CRITICAL] No PLE components were exercised in the backward pass. Check if hidden_size_per_layer_input was correctly applied.")
    else:
        print("\n[SUCCESS] PLE structure is active and trainable.")

if __name__ == "__main__":
    main()

