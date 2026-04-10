from pathlib import Path

import torch


def compute_patch_num(seq_len, patch_len, stride):
    return int((seq_len - patch_len) / stride + 2)


def _is_torch_load_restriction(error):
    message = str(error)
    return 'torch.load' in message and 'upgrade torch to at least v2.6' in message


def _load_gpt2_model_with_fallback(config, model_name_or_path):
    from transformers.models.gpt2 import GPT2Model

    try:
        return GPT2Model.from_pretrained(model_name_or_path, config=config)
    except ValueError as error:
        if not _is_torch_load_restriction(error):
            raise

        weight_path = Path(model_name_or_path) / 'pytorch_model.bin'
        if not weight_path.exists():
            raise RuntimeError(
                f'GPT-2 weights not found at {weight_path}. '
                'Upgrade torch to >= 2.6 or place pytorch_model.bin in the specified llm_path.'
            ) from error

        model = GPT2Model(config)
        state_dict = torch.load(weight_path, map_location='cpu')
        model.load_state_dict(state_dict)
        return model
