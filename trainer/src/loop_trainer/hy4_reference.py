# Copyright 2026 Tencent HunYuan Team and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The dense text-only path of HYV4FlashTextModel.forward from PR 50903.

Pinned source 0522432a32b2e89b0020fe28e8ffed350992b561. Uses the same loaded
decoder modules as the trainer to fit within one card. The runner's context,
anchor, masks and head orchestration are excluded from the reference path.
"""

import torch
from torch import Tensor
from torch.nn import functional as F
from transformers import PretrainedConfig
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

from .hy4 import Hy4Backend
from .runner import LoopRunner


def pr_text_forward(model: Hy4Backend, input_ids: Tensor) -> Tensor:
    """Port the original no-cache, no-vision forward to Transformers 4.57 masks."""
    config = model.config
    inputs_embeds = model.embed_tokens(input_ids)
    positions = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
    position_ids = positions.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
    mask_args = {
        "config": PretrainedConfig(attn_implementation="eager", sliding_window=config.sliding_window),
        "input_embeds": inputs_embeds,
        "attention_mask": None,
        "cache_position": positions,
        "past_key_values": None,
        "position_ids": None,
    }
    causal_mask_mapping = {
        "indexed_attention": create_causal_mask(**mask_args),
        "sliding_attention": create_sliding_window_causal_mask(**mask_args),
    }
    position_embeddings_mapping = {
        name: model.rotary_emb(inputs_embeds, position_ids=position_ids, layer_type=name)
        for name in model.rotary_emb.layer_types
    }

    # PR build_ngram_tokens / build_engram_inputs for one unpadded text row.
    shifted = [input_ids]
    pad_id = config.engram_pad_id
    for offset in range(1, config.engram_max_ngram_size):
        previous = F.pad(input_ids, (offset, 0), value=pad_id)[:, :input_ids.shape[1]]
        shifted.append(torch.where(positions < offset, pad_id, previous))
    ngram_tokens = torch.stack(shifted, dim=-1)
    engram_mask = input_ids != pad_id
    hidden_states = inputs_embeds.unsqueeze(2).expand(-1, -1, config.hc_mult, -1).contiguous()
    for decoder_layer in model.layers:
        layer_type = decoder_layer.attention_type
        # The PR does this immediately inside DecoderLayer.forward. Our vendored
        # layer accepts precomputed lookups, so the application is explicit here.
        if decoder_layer.engram_layer is not None:
            engram = decoder_layer.engram_layer
            hidden_states = hidden_states + engram(hidden_states, engram.lookup(ngram_tokens), engram_mask)
        hidden_states = decoder_layer(
            hidden_states, causal_mask_mapping[layer_type], position_embeddings_mapping[layer_type],
        )
    return model.norm(model.hc_head(hidden_states))


@torch.no_grad()
def check_pr_parity(model: LoopRunner, ids: Tensor) -> float:
    if not isinstance(model.backend, Hy4Backend) or ids.ndim != 2 or ids.shape[0] != 1 or not 2 <= ids.shape[1] <= 512:
        raise ValueError("The Hy4 PR parity probe requires one text row with 2 to 512 tokens")
    expected = pr_text_forward(model.backend, ids)
    hidden, _ = model.hidden_states(ids, passes=1)
    actual = model.backend.final_hidden(hidden)
    max_delta = (actual.float() - expected.float()).abs().max().item()
    atol = 2e-3 if actual.dtype == torch.bfloat16 else 1e-6
    rtol = 8e-3 if actual.dtype == torch.bfloat16 else 0
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    return max_delta
