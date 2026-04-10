import torch
import torch.nn as nn
from pathlib import Path
from typing import Union

"""
Input: [B,L,N]
Output: [B*N, token, d_llm]
"""
class HardPrompt(nn.Module):
    def __init__(self, seq_len, pred_len, data, top_k_hard, tokenizer, llm):
        super(HardPrompt, self).__init__()
        self.pred_len = pred_len
        self.seq_len = seq_len
        self.data = data
        self.description = load_content(self.data)
        self.top_k = top_k_hard
        self.tokenizer = tokenizer
        self.llm = llm
        # Single-GPU mode
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        input_templates = {
            'ILI': "The time range is from [t1] to [t2], and the time interval is weeks.",
            'chinaCarbon': "The time range is from [t1] to [t2], and the time interval is days.",
            'worldCarbon': "The time range is from [t1] to [t2], and the time interval is days.",
            'exchange_rate': "The time range is from [t1] to [t2], and the time interval is days.",
            'ETTh1': "The time range is from [t1] to [t2], and the time interval is hours.",
            'ETTh2': "The time range is from [t1] to [t2], and the time interval is hours.",
            'ETTm1': "The time range is from [t1] to [t2], and the time interval is 15 minutes.",
            'ETTm2': "The time range is from [t1] to [t2], and the time interval is 15 minutes.",
            'weather': "The time range is from [t1] to [t2], and the time interval is 10 minutes.",
            'munichCarbon': "The time range is from [t1] to [t2], and the time interval is 10 minutes."
        }
        default_template = "The time range is from [t1] to [t2]."
        self.input_template = input_templates.get(self.data, default_template)


    def forward(self, x, x_mark):
        B, L, N = x.size()
        # [B * N, L, 1]
        x = x.permute(0, 2, 1).contiguous().reshape(B * N, L, 1)
        xx = x.squeeze(-1)

        # [B*N,1]
        min_values = torch.min(x, dim=1)[0]
        # [B*N,1]
        max_values = torch.max(x, dim=1)[0]
        # [B*N,1]
        medians = torch.median(x, dim=1).values
        # [B*N,top_k]
        lags = self.calcute_lags(x)
        # [B*N,1]
        trends = x.diff(dim=1).sum(dim=1)
        # [B*N,1]
        means = torch.mean(x, dim=1)
        # [B*N,1]
        stds = torch.std(x, dim=1)
        # [B*N, prompt]
        prompt = []


        for b in range(x.shape[0]):
            min_values_str = f"{min_values[b].item():.4f}"
            max_values_str = f"{max_values[b].item():.4f}"
            mean_values_str = f"{means[b].item():.4f}"
            std_values_str = f"{stds[b].item():.4f}"
            median_values_str = f"{medians[b].item():.4f}"
            lags_values_str = str(lags[b].tolist())
            seq = xx[b].tolist()
            seq_str = ", ".join(f"{v:.4f}" for v in seq)

            prompt_ = (
                "<|start_prompt|>"
                "You are an expert in time series forecasting algorithms. Please obtain accurate forecasting results based on the following information. "
                f"Dataset description: {self.description}."
                f"Forecasting task: forecast the next {str(self.pred_len)} steps from {str(self.seq_len)} historical observations."
                "Data statistical characteristics:"
                f"Min value is {min_values_str}. "
                f"Max value is {max_values_str}. "
                f"Mean value is {mean_values_str}. "
                f"Standard deviation is {std_values_str}. "
                f"Median value is {median_values_str}. "
                f"The overall trend is {'upward' if trends[b] > 0 else 'downward'}. "
                f"Top 5 lags are {lags_values_str}."
                f"Input sequence: {seq_str}."
                "<|end_prompt|>"
            )
            prompt.append(prompt_)
        # [B, L, N]
        x = x.reshape(B, N, L).permute(0, 2, 1).contiguous()
        # [B*N, prompt_token] word embeddings
        prompt = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=2048).input_ids
        prompt = prompt.to(self.device)
        # [B*N, prompt_token, d_llm]
        prompt_embeddings = self.llm.get_input_embeddings()(prompt)
        return prompt_embeddings
    def calcute_lags(self, x):
        q_fft = torch.fft.rfft(x.permute(0, 2, 1).contiguous(), dim=-1)
        k_fft = torch.fft.rfft(x.permute(0, 2, 1).contiguous(), dim=-1)
        res = q_fft * torch.conj(k_fft)
        corr = torch.fft.irfft(res, dim=-1)
        mean_value = torch.mean(corr, dim=1)
        _, lags = torch.topk(mean_value, self.top_k, dim=-1)
        return lags

"""
Input: [B,L,N]
Output: [B*N, token, d_llm]
"""
class HardPromptBatch(nn.Module):
    def __init__(self, seq_len, pred_len, data, top_k_hard, tokenizer, llm):
        super(HardPromptBatch, self).__init__()
        self.pred_len = pred_len
        self.seq_len = seq_len
        self.data = data
        self.description = load_content(self.data)
        self.top_k = top_k_hard
        self.tokenizer = tokenizer
        self.llm = llm
        # Single-GPU mode
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def forward(self, x):
        B, L, N = x.size()
        # [B * N, L, 1]
        x = x.permute(0, 2, 1).contiguous().reshape(B * N, L, 1)
        # [B*N,1]
        min_values = torch.min(x, dim=1)[0]
        # [B*N,1]
        max_values = torch.max(x, dim=1)[0]
        # [B*N,1]
        medians = torch.median(x, dim=1).values
        # [B*N,top_k]
        lags = self.calcute_lags(x)
        # [B*N,1]
        trends = x.diff(dim=1).sum(dim=1)
        # [B*N,1]
        means = torch.mean(x, dim=1)
        # [B*N,1]
        stds = torch.std(x, dim=1)
        # Hard prompt [B*N, prompt]
        prompt = []

        for b in range(x.shape[0]):
            min_values_str = f"{min_values[b].item():.4f}"
            max_values_str = f"{max_values[b].item():.4f}"
            mean_values_str = f"{means[b].item():.4f}"
            std_values_str = f"{stds[b].item():.4f}"
            median_values_str = f"{medians[b].item():.4f}"
            lags_values_str = str(lags[b].tolist())
            prompt_ = (
                "<|start_prompt|>"
                f"Dataset description: {self.description}."
                f"Forecasting task: forecast the next {str(self.pred_len)} steps from {str(self.seq_len)} historical observations."
                "Data statistical characteristics:"
                f"Min value is {min_values_str}. "
                f"Max value is {max_values_str}. "
                f"Mean value is {mean_values_str}. "
                f"Standard deviation is {std_values_str}. "
                f"Median value is {median_values_str}. "
                f"The overall trend is {'upward' if trends[b] > 0 else 'downward'}. "
                f"Top 5 lags are {lags_values_str}."
                "<|end_prompt|>"
            )
            prompt.append(prompt_)
        # [B, L, N]
        x = x.reshape(B, N, L).permute(0, 2, 1).contiguous()
        # [B*N, prompt_token] word embeddings
        prompt = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=2048).input_ids
        prompt = prompt.to(self.device)
        # [B*N, prompt_token, d_llm]
        prompt_embeddings = self.llm.get_input_embeddings()(prompt)
        return prompt_embeddings
    def calcute_lags(self, x):
        q_fft = torch.fft.rfft(x.permute(0, 2, 1).contiguous(), dim=-1)
        k_fft = torch.fft.rfft(x.permute(0, 2, 1).contiguous(), dim=-1)
        res = q_fft * torch.conj(k_fft)
        corr = torch.fft.irfft(res, dim=-1)
        mean_value = torch.mean(corr, dim=1)
        _, lags = torch.topk(mean_value, self.top_k, dim=-1)
        return lags

"""
Input: [B, L, N] [B, L, T]
Output: [B*N, token, d_llm]
"""
class HardPromptSample(nn.Module):
    def __init__(self, seq_len, data, llm_dim, tokenizer, llm):
        super(HardPromptSample, self).__init__()
        self.data = data
        self.seq_len = seq_len
        self.llm_dim = llm_dim
        self.len = self.seq_len - 1
        self.tokenizer = tokenizer
        self.llm = llm
        # Single-GPU mode
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def _prepare_prompt(self, input_template, x, x_mark, i, j):
        # Time series value
        # Extract sequence values
        values = x[i, :, j].flatten().tolist()
        values_str = ", ".join(f"{value:.4f}" for value in values)

        # Compute trend
        trends = torch.sum(torch.diff(x[i, :, j].flatten()))
        trends_str = f"{trends.item():0f}"
        # Build time range string
        if self.data in ['ILI','chinaCarbon','worldCarbon','exchange_rate']:
            start_date = f"{int(x_mark[i,0,2]):02d}/{int(x_mark[i,0,1]):02d}/{int(x_mark[i,0,0]):04d}"
            end_date = f"{int(x_mark[i,self.len,2]):02d}/{int(x_mark[i,self.len,1]):02d}/{int(x_mark[i,self.len,0]):04d}"
        elif self.data in ['ETTh1', 'ETTh2', 'ECL','traffic']:
            start_date = f"{int(x_mark[i,0,2]):02d}/{int(x_mark[i,0,1]):02d}/{int(x_mark[i,0,0]):04d} {int(x_mark[i,0,4]):02d}:00"
            end_date = f"{int(x_mark[i,self.len,2]):02d}/{int(x_mark[i,self.len,1]):02d}/{int(x_mark[i,self.len,0]):04d} {int(x_mark[i,self.len,4]):02d}:00"
        else: # ETTm1, ETTm2, Weather, munichCarbon
            start_date = f"{int(x_mark[i,0,2]):02d}/{int(x_mark[i,0,1]):02d}/{int(x_mark[i,0,0]):04d} {int(x_mark[i,0,4]):02d}:{int(x_mark[i,0,5]):02d}"
            end_date = f"{int(x_mark[i,self.len,2]):02d}/{int(x_mark[i,self.len,1]):02d}/{int(x_mark[i,self.len,0]):04d} {int(x_mark[i,self.len,4]):02d}:{int(x_mark[i,self.len,5]):02d}"

        in_prompt = input_template.replace("value1, ..., valuen", values_str)
        in_prompt = in_prompt.replace("Trends", trends_str)
        in_prompt = in_prompt.replace("[t1]", start_date).replace("[t2]", end_date)

        tokenized_prompt = self.tokenizer(in_prompt, return_tensors="pt", padding=True, truncation=True, max_length=2048).input_ids
        tokenized_prompt = tokenized_prompt.to(self.device)
        return tokenized_prompt

    def forward(self, x, tokenized_prompt):
        with torch.no_grad():
            # prompt_embeddings = self.llm_model(tokenized_prompt).last_hidden_state
            prompt_embeddings = self.llm.get_input_embeddings()(tokenized_prompt)
            return prompt_embeddings
    def generate_embeddings(self, x, x_mark):
        input_templates = {
            'ILI': "From [t1] to [t2], the values were value1, ..., valuen every week. The total trend value was Trends",
            'chinaCarbon': "From [t1] to [t2], the values were value1, ..., valuen every day. The total trend value was Trends",
            'worldCarbon': "From [t1] to [t2], the values were value1, ..., valuen every day. The total trend value was Trends",
            'exchange_rate': "From [t1] to [t2], the values were value1, ..., valuen every day. The total trend value was Trends",
            'ETTh1': "From [t1] to [t2], the values were value1, ..., valuen every hour. The total trend value was Trends",
            'ETTh2': "From [t1] to [t2], the values were value1, ..., valuen every hour. The total trend value was Trends",
            'ECL': "From [t1] to [t2], the values were value1, ..., valuen every hour. The total trend value was Trends",
            'traffic': "From [t1] to [t2], the values were value1, ..., valuen every hour. The total trend value was Trends",
            'ETTm1': "From [t1] to [t2], the values were value1, ..., valuen every 15 minutes. The total trend value was Trends",
            'ETTm2': "From [t1] to [t2], the values were value1, ..., valuen every 15 minutes. The total trend value was Trends",
            'weather': "From [t1] to [t2], the values were value1, ..., valuen every 10 minutes. The total trend value was Trends",
            'munichCarbon': "From [t1] to [t2], the values were value1, ..., valuen every 10 minutes. The total trend value was Trends"
        }
        default_template = "From [t1] to [t2], the values were value1, ..., valuen. The total trend value was Trends"
        input_template = input_templates.get(self.data, default_template)
        # Generate prompts for each sample and variable
        tokenized_prompts = []
        max_token_count = 0
        for i in range(len(x)):
            for j in range(x.shape[2]):
                tokenized_prompt = self._prepare_prompt(input_template, x, x_mark, i, j)
                # Track max token count for padding alignment
                max_token_count = max(max_token_count, tokenized_prompt.shape[1])
                # [B, Token, N]
                tokenized_prompts.append((i, tokenized_prompt, j))

        # Initialize zero tensor [B, max_token_count, llm_dim, N]
        in_prompt_emb = torch.zeros((len(x), max_token_count, self.llm_dim, x.shape[2]),
                                    dtype=torch.float32,device=x.device)

        for i, tokenized_prompt, j in tokenized_prompts:
            # Embed [B, token, llm_dim]
            prompt_embeddings = self.forward(x, tokenized_prompt)
            # Pad tokens to max length
            padding_length = max_token_count - tokenized_prompt.shape[1]
            if padding_length > 0:
                last_token_embedding = prompt_embeddings[:, -1, :].unsqueeze(1)
                padding = last_token_embedding.repeat(1, padding_length, 1)
                prompt_embeddings_padded = torch.cat([prompt_embeddings, padding], dim=1)
            else:
                prompt_embeddings_padded = prompt_embeddings
            # [B, max_token_count, llm_dim, N]
            in_prompt_emb[i, :max_token_count, :, j] = prompt_embeddings_padded

        # [B * N, token, d_llm]
        in_prompt_emb = in_prompt_emb.permute(0, 3, 1, 2).contiguous()
        prompt_embed = in_prompt_emb.view(-1, in_prompt_emb.shape[2], in_prompt_emb.shape[3])

        return prompt_embed

"""
Input: [B, N, patch, d_llm]
Output: [B, N, top_k, token, d_llm]
"""
class SoftPrompt(nn.Module):
    def __init__(
        self,
        prompt_length: int = 3,
        pool_size: int = 30,
        top_k_soft: int = 3,
        llm_dim: int = 768,
        embedding_key="mean",
        key_init: str = "uniform",
        prompt_init: str = "uniform",
        prompt_share: bool = True,
    ):
        super().__init__()
        self.prompt_length = prompt_length
        self.pool_size = pool_size
        self.embedding_key = embedding_key

        self.top_k = top_k_soft

        self.prompt_key_shape = (pool_size, llm_dim)
        self.prompt_value_shape = (pool_size, prompt_length, llm_dim)
        self.prompt_share = prompt_share

        # Single-GPU mode
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self._init_weights(key_init, prompt_init, prompt_share)
        self.prompt_key = self.prompt_key
        self.prompt_value = self.prompt_value
    # Initialize prompt key and prompt value
    def _init_weights(
        self, key_init: str = None, prompt_init: str = None, prompt_share: bool = None
    ):
        self.prompt_key = get_prompt_param_cls(
            self.device, self.prompt_key_shape, key_init, prompt_share
        )
        self.prompt_value = get_prompt_param_cls(
            self.device, self.prompt_value_shape, prompt_init, prompt_share
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # B, N, E
        if self.embedding_key == "mean":
            x = torch.mean(x, dim=2)
        elif self.embedding_key == "max":
            x = torch.max(x, dim=2)[0]
        elif self.embedding_key == "mean_max":
            x = torch.max(x, dim=2)[0] + 2 * torch.mean(x, dim=2)
        else:
            raise NotImplementedError(
                "Not supported way of calculating embedding keys!"
            )
        # Compute similarity
        if self.prompt_share:
            similarity = torch.matmul(x, self.prompt_key.T)  # B, N, Pool_size
        else:
            similarity = torch.stack(
                [
                    torch.matmul(x[:, idx, :], key.T)  # B, 1, Pool_size
                    for idx, key in enumerate(self.prompt_key)
                ],
                dim=1,
            )  # B, N, Pool_size
        # Select top-k most similar prompts
        _, idx = torch.topk(similarity, self.top_k, dim=-1)  # B, N, top_k
        # Retrieve prompt values: (batch_size, num_components, top_k, prompt_length, llm_dim)
        prompt = get_prompt_value(self.prompt_value, idx, self.prompt_share)

        return prompt

def get_prompt_param_cls(
    device, shape: tuple, prompt_init: str = "uniform", share: bool = True
):
    if prompt_init == "zero":
        if share:
            return nn.Parameter(torch.zeros(shape,device=device))
        else:
            return nn.ParameterList([nn.Parameter(torch.zeros(shape,device=device))] * 3)
    elif prompt_init == "uniform":
        if share:
            return nn.init.uniform_(nn.Parameter(torch.randn(shape,device=device)), -1, 1)
        else:
            return nn.ParameterList(
                [nn.init.uniform_(nn.Parameter(torch.randn(shape,device=device)), -1, 1)] * 3
            )
    else:
        raise ValueError(f"Unknown prompt initialization type: {prompt_init}")

def get_prompt_value(
    prompt: Union[nn.Parameter, nn.ParameterList], idx: torch.Tensor, share: bool = True
) -> torch.Tensor:
    if share:
        return prompt[idx]  # B, N, top_k, P, E
    else:
        return torch.stack(
            [prompt[idx[:, idx_]] for idx_ in range(idx.shape[1])],  # B, top_k, P, E
            dim=1,
        )  # B, N, top_k, P, E

def load_content(data):
    if 'ETT' in data:
        file = 'ETT'
    else:
        file = data
    file_path = Path(__file__).resolve().parents[1] / 'prompts' / f'{file}.txt'

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
    except UnicodeDecodeError:
        print(
            f"Warning: Encountered UnicodeDecodeError when reading {file_path}. Using 'errors=replace' to handle invalid characters.")
        with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
            content = f.read()

    return content
