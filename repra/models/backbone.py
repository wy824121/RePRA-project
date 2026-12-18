import torch
import torch.nn as nn


class ChronosBoltBackbone(nn.Module):

    def __init__(
        self,
        model_name: str = "amazon/chronos-bolt-small",
        device: str = "cpu",
    ):
        super().__init__()
        from chronos import BaseChronosPipeline

        try:
            pipeline = BaseChronosPipeline.from_pretrained(
                model_name,
                device_map=device,
                torch_dtype=torch.float32,
            )
        except TypeError:
            pipeline = BaseChronosPipeline.from_pretrained(
                model_name,
                device_map=device,
            )

        core = self._resolve_core(pipeline)
        self.core = core
        for param in self.core.parameters():
            param.requires_grad_(False)
        self.core.eval()

        config = getattr(self.core, "config", None)
        self.d_model = int(getattr(config, "d_model", 512))
        self.context_length = int(self._read_chronos_config("context_length", 2048))

    @staticmethod
    def _resolve_core(pipeline):
        candidates = []
        model = getattr(pipeline, "model", None)
        if model is not None:
            candidates.append(model)
            nested = getattr(model, "model", None)
            if nested is not None:
                candidates.append(nested)
        candidates.append(pipeline)
        required = ("encoder", "input_patch_embedding", "patch", "instance_norm")
        for candidate in candidates:
            if candidate is not None and all(hasattr(candidate, attr) for attr in required):
                return candidate
        raise RuntimeError(
            "Unsupported Chronos-Bolt pipeline structure: encoder modules were not found."
        )

    def _read_chronos_config(self, key, default=None):
        cfg = getattr(self.core, "chronos_config", None)
        if cfg is None:
            return default
        if isinstance(cfg, dict):
            return cfg.get(key, default)
        return getattr(cfg, key, default)

    def _encode_flat(self, context: torch.Tensor) -> torch.Tensor:
        core = self.core
        device = next(core.parameters()).device
        dtype = next(core.parameters()).dtype

        context = context.to(device=device, dtype=torch.float32)
        mask = torch.isnan(context).logical_not().to(torch.float32)

        context_length = self._read_chronos_config("context_length", 2048)
        if context.shape[-1] > int(context_length):
            context = context[..., -int(context_length):]
            mask = mask[..., -int(context_length):]

        context, _ = core.instance_norm(context)
        context = context.to(dtype=dtype)
        mask = mask.to(dtype=dtype)

        patched_context = core.patch(context)
        patched_mask = torch.nan_to_num(core.patch(mask), nan=0.0)
        patched_context = patched_context.clone()
        patched_context[~(patched_mask > 0)] = 0.0
        patched_context = torch.cat([patched_context, patched_mask], dim=-1)

        attention_mask = patched_mask.sum(dim=-1) > 0
        input_embeds = core.input_patch_embedding(patched_context)

        use_reg_token = bool(self._read_chronos_config("use_reg_token", False))
        if use_reg_token:
            config = getattr(core, "config", None)
            reg_token_id = getattr(
                core, "reg_token_id", getattr(config, "reg_token_id", 0)
            )
            reg_input_ids = torch.full(
                (context.shape[0], 1),
                int(reg_token_id),
                device=input_embeds.device,
                dtype=torch.long,
            )
            reg_embeds = core.shared(reg_input_ids)
            input_embeds = torch.cat([input_embeds, reg_embeds], dim=-2)
            attention_mask = torch.cat(
                [attention_mask, torch.ones_like(attention_mask[:, :1])],
                dim=-1,
            )

        encoder_outputs = core.encoder(
            attention_mask=attention_mask,
            inputs_embeds=input_embeds,
        )
        return encoder_outputs[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(-1)
        batch_size, _, channels = x.shape
        flat = x.permute(0, 2, 1).reshape(batch_size * channels, x.shape[1])
        with torch.no_grad():
            hidden = self._encode_flat(flat)
        tokens = hidden.shape[1]
        hidden = hidden.reshape(batch_size, channels, tokens, hidden.shape[-1])
        return hidden.mean(dim=1)

    def train(self, mode: bool = True):
        super().train(mode)
        self.core.eval()
        return self
