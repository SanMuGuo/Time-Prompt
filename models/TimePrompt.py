import torch
import torch.nn as nn
from transformers.models.gpt2 import GPT2Config, GPT2Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import get_peft_model, LoraConfig, TaskType
from layers.StandardNorm import Normalize
from layers.Align import Reprogramming, CrossAlign, AdaptivePromptFusion, AdaptiveDualFusion, HardPromptPooling
from layers.Prompt import HardPromptBatch, HardPromptSample, HardPrompt, SoftPrompt
from layers.Embed import PatchEmbedding
from layers.Utils import FlattenHead
from models.common import compute_patch_num, _load_gpt2_model_with_fallback

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        # Load LLM
        if configs.llm_model == 'GPT2':
            self.gpt2_config = GPT2Config.from_pretrained(configs.llm_path)
            self.gpt2_config.num_hidden_layers = configs.llm_layers
            self.gpt2_config.output_attentions = True
            self.gpt2_config.output_hidden_states = True

            self.llm = _load_gpt2_model_with_fallback(self.gpt2_config, configs.llm_path)
            self.tokenizer = GPT2Tokenizer.from_pretrained(
                configs.llm_path,
                trust_remote_code=True,
            )
            configs.llm_dim = 768
        elif configs.llm_model == 'QWEN3':
            self.llm = AutoModelForCausalLM.from_pretrained(
                'QWEN3',
                torch_dtype="auto",
                device_map="auto",
                local_files_only=True
            )
            self.tokenizer = AutoTokenizer.from_pretrained('QWEN3')
            configs.llm_dim = 1024
        # LoRA configuration per model type
        if configs.llm_model == 'GPT2':
            lora_config = LoraConfig(
                r=8,
                lora_alpha=16,
                lora_dropout=0.1,
                target_modules=["c_attn"],
                bias="none",
                task_type=TaskType.FEATURE_EXTRACTION,
            )
        elif configs.llm_model == 'QWEN3':
            lora_config = LoraConfig(
                r=8,
                lora_alpha=16,
                lora_dropout=0.1,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                bias="none",
                task_type=TaskType.CAUSAL_LM,
            )

        # Apply LoRA
        self.llm = get_peft_model(self.llm, lora_config)

        self.llm.print_trainable_parameters()
        if self.tokenizer.eos_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        else:
            pad_token = '[PAD]'
            self.tokenizer.add_special_tokens({'pad_token': pad_token})
            self.tokenizer.pad_token = pad_token

        # Parameters

        self.training = configs.is_training
        self.llm_model = configs.llm_model
        self.prompt_hard_type = configs.prompt_hard_type
        self.prompt_hard = configs.prompt_hard
        self.prompt_soft = configs.prompt_soft
        self.is_cross = configs.is_cross
        self.word_embeddings = self.llm.get_input_embeddings().weight
        self.vocab_size = self.word_embeddings.shape[0]
        self.num_tokens = 1000
        self.top_k_hard = configs.top_k_hard
        self.patch_nums = compute_patch_num(configs.seq_len, configs.patch_len, configs.stride)
        self.pred_len = configs.pred_len
        self.d_ff = configs.d_ff
        self.nf = self.d_ff * self.patch_nums
        # Layers
        self.normalize_layers = Normalize(configs.enc_in, affine=False)
        if self.prompt_hard:
            if self.prompt_hard_type == 'all':
                self.hard_prompt_layer = HardPrompt(configs.seq_len, configs.pred_len, configs.data, configs.top_k_hard, self.tokenizer, self.llm)
            elif self.prompt_hard_type == 'batch':
                self.hard_prompt_layer_batch = HardPromptBatch(configs.seq_len, configs.pred_len, configs.data,configs.top_k_hard, self.tokenizer, self.llm)
            elif self.prompt_hard_type == 'sample':
                self.hard_prompt_layer_sample = HardPromptSample(configs.seq_len, configs.data, configs.llm_dim,self.tokenizer, self.llm)
            self.hard_prompt_pool = HardPromptPooling(configs.llm_dim, configs.top_k_hard)
        self.soft_prompt_layer = SoftPrompt(configs.prompt_length, configs.pool_size, configs.top_k_soft, configs.llm_dim, configs.embedding_key, configs.key_init, configs.prompt_init, configs.prompt_share)
        self.patch_embedding_layer = PatchEmbedding(configs.d_model, configs.patch_len, configs.stride, configs.dropout)
        self.mapping_layer = nn.Linear(self.vocab_size, self.num_tokens)
        self.reprogramming_layer = Reprogramming(configs.d_model, configs.n_heads, configs.d_ff, configs.llm_dim)
        self.align_layer = CrossAlign(configs.llm_dim, configs.n_heads, configs.d_ff)
        self.prompt_fusion_layer = AdaptivePromptFusion(configs.llm_dim)
        self.dual_fusion_layer = AdaptiveDualFusion(configs.llm_dim)
        self.feature_proj = nn.Linear(configs.llm_dim, configs.d_ff)
        self.output_projection = FlattenHead(self.nf, configs.pred_len, configs.dropout)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        # Normalize ->[B, L, N]
        B, L, N = x_enc.shape
        x_enc = self.normalize_layers(x_enc, 'norm')

        # Hard prompt [B*N, hard_token, d_llm]
        if self.prompt_hard:
            if self.prompt_hard_type == 'batch':
                hard_prompt = self.hard_prompt_layer_batch(x_enc)
            elif self.prompt_hard_type == 'sample':
                hard_prompt = self.hard_prompt_layer_sample.generate_embeddings(x_enc,x_mark_enc)
            elif self.prompt_hard_type == 'all':
                hard_prompt = self.hard_prompt_layer(x_enc,x_mark_enc)
            # Attention pooling over all prompt tokens
            hard_prompt = self.hard_prompt_pool(hard_prompt)
        
        # [B, L, N] -> [B, N, L]
        x_enc = x_enc.permute(0, 2, 1).contiguous()
        # Patch embedding [B, N, L] -> [B*N, patch_num, d_model]
        enc_out, n_vars = self.patch_embedding_layer(x_enc)
        # [num_tokens, d_llm]
        source_embeddings = self.mapping_layer(self.word_embeddings.permute(1, 0)).permute(1, 0)
        # Reprogramming [B*N, patch_num, d_model] -> [B * N, patch_num, d_llm]
        enc_out = self.reprogramming_layer(enc_out, source_embeddings, source_embeddings)

        # Soft prompt [B*N, soft_token, d_llm]
        if self.prompt_soft:
            enc_out = enc_out.reshape(B, N, enc_out.size(1), enc_out.size(2))
            soft_prompt = self.soft_prompt_layer(enc_out)
            B, N, top_k, token, d_llm = soft_prompt.shape
            soft_prompt = soft_prompt.reshape(B * N, top_k * token, d_llm)
            enc_out = enc_out.reshape(-1, enc_out.size(2), enc_out.size(3))

        # Cross align
        # -> [B*N, 3*patch_num, d_llm]
        if self.is_cross:
            if self.prompt_hard and self.prompt_soft == 0:
                enc_out_hard = self.align_layer(enc_out, hard_prompt, hard_prompt)
                enc_out = self.dual_fusion_layer(enc_out, enc_out_hard)
            if self.prompt_soft and self.prompt_hard == 0:
                enc_out_soft = self.align_layer(enc_out, soft_prompt, soft_prompt)
                enc_out = self.dual_fusion_layer(enc_out, enc_out_soft)
            if self.prompt_hard and self.prompt_soft:
                enc_out_hard = self.align_layer(enc_out, hard_prompt, hard_prompt)
                enc_out_soft = self.align_layer(enc_out, soft_prompt, soft_prompt)
                enc_out = self.prompt_fusion_layer(enc_out, enc_out_hard, enc_out_soft)
        # -> [B*N, patch_num+hard_token+soft_token, d_llm]
        else:
            if self.prompt_hard and self.prompt_soft==0:
                enc_out = torch.cat([enc_out, hard_prompt], dim=1)
            if self.prompt_hard==0 and self.prompt_soft:
                enc_out = torch.cat([enc_out, soft_prompt], dim=1)
            if self.prompt_hard and self.prompt_soft:
                enc_out = torch.cat([enc_out, soft_prompt, hard_prompt], dim=1)

        # LLM
        if self.llm_model == 'GPT2':
            model_output = self.llm(inputs_embeds=enc_out)
            if hasattr(model_output, 'last_hidden_state'):
                dec_out = model_output.last_hidden_state
            elif hasattr(model_output, 'hidden_states') and model_output.hidden_states is not None:
                dec_out = model_output.hidden_states[-1]
            else:
                dec_out = model_output.logits
        elif self.llm_model == 'QWEN3':
            with torch.no_grad():
                model_output = self.llm(inputs_embeds=enc_out, output_hidden_states=True)
            dec_out = model_output.hidden_states[-1]
        
        # Projection
        dec_out = self.feature_proj(dec_out)
        # -> [B, N, prompt_token + patch_num, d_ff]
        dec_out = torch.reshape(
            dec_out, (-1, n_vars, dec_out.shape[-2], dec_out.shape[-1]))
        # -> [B, N, d_ff, prompt_token + patch_num]
        dec_out = dec_out.permute(0, 1, 3, 2).contiguous()
        # -> [B, N, pred_len]
        dec_out = self.output_projection(dec_out[:, :, :, :self.patch_nums])
        # -> [B, pred_len, N]
        dec_out = dec_out.permute(0, 2, 1).contiguous()
        # normalize
        dec_out = self.normalize_layers(dec_out, 'denorm')
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :]
