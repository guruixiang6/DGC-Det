"""DGC-Det integration with DEIMv2 (Algorithm 1).

Custom HDPM/DGCF operations use the upstream encoder and decoder building blocks.
Adapted encoder flow depends on the DEIMv2 code under its own license.
"""
import torch
import torch.nn.functional as F
from torch import nn

from .pooled_correlation_fusion import PooledLocalCorrelation
from engine.deim.dfine_decoder import MSDeformableAttention
from engine.deim.deim_decoder import DEIMTransformer
from engine.deim.hybrid_encoder import HybridEncoder, SCDown


class FineResidualAttention(MSDeformableAttention):
    def forward(self, query, reference_points, value, spatial_shapes):
        assert len(value) == len(spatial_shapes) == 3
        # Eq. (11): q and r are shared; only the fine response is gated.
        coarse = super().forward(query, reference_points, value[:2], spatial_shapes[:2])
        fine = self.fine_attention(query, reference_points, value[2:], spatial_shapes[2:])
        return coarse + self.fine_gate(query).tanh() * fine


_installed = False


def install():
    """Install once before constructing the complete DGC-Det model."""
    global _installed
    if _installed:
        return
    original_encoder_init = HybridEncoder.__init__
    original_encoder_forward = HybridEncoder.forward
    original_decoder_init = DEIMTransformer.__init__
    original_encoder_input = DEIMTransformer._get_encoder_input
    original_decoder_input = DEIMTransformer._get_decoder_input

    def init_encoder(self, *args, **kwargs):
        original_encoder_init(self, *args, **kwargs)
        if self.feat_strides != [8, 16, 32]:
            return
        assert self.fuse_op == 'sum' and self.use_encoder_idx == [2]
        del self.pan_blocks[0]
        del self.downsample_convs[0]
        with torch.random.fork_rng(devices=[]):
            self.local_match = PooledLocalCorrelation(self.hidden_dim)
            self.decoder_feedback = nn.ModuleList(
                SCDown(self.hidden_dim, self.hidden_dim, 3, 2) for _ in range(2))
        self.decoder_feedback_gain = nn.Parameter(torch.zeros(2))
        # Eq. (8): fixed separable binomial low-pass kernel.
        taps = torch.tensor([1., 2., 1.])
        kernel = torch.outer(taps, taps).div_(16).view(1, 1, 3, 3)
        self.register_buffer('decoder_feedback_lowpass', kernel, persistent=False)

    def downsample_feedback(self, x, block):
        # Centered low-pass filter, confined to the decoder feedback path.
        channels = x.shape[1]
        weight = self.decoder_feedback_lowpass.to(dtype=x.dtype).expand(channels, 1, 3, 3).contiguous()
        return block(F.conv2d(F.pad(x, (1, 1, 1, 1), mode='reflect'), weight, groups=channels))


    def encode(self, feats):
        if self.feat_strides != [8, 16, 32]:
            return original_encoder_forward(self, feats)
        # Eq. (1–2): project HDPM and preserve the original coarse fusion.
        fine, middle, coarse = [proj(x) for proj, x in zip(self.input_proj, feats, strict=True)]
        height, width = coarse.shape[-2:]
        position = (self.build_2d_sincos_position_embedding(
            width, height, self.hidden_dim, self.pe_temperature)
            if self.training or self.eval_spatial_size is None else self.pos_embed2)
        tokens = self.encoder[0](coarse.flatten(2).permute(0, 2, 1), pos_embed=position.to(coarse.device))
        coarse = tokens.permute(0, 2, 1).reshape_as(coarse).contiguous()
        coarse = self.lateral_convs[0](coarse)
        middle = self.fpn_blocks[0](F.interpolate(coarse, scale_factor=2., mode='nearest') + middle)
        coarse = self.pan_blocks[0](self.downsample_convs[0](middle) + coarse)
        lateral = self.lateral_convs[1](middle)
        upsampled = F.interpolate(lateral, scale_factor=2., mode='nearest')
        fine = self.fpn_blocks[1](self.local_match(lateral, fine, upsampled) + fine)
        # Eq. (9–10): cascade on D16 before residual injection.
        detail16 = downsample_feedback(self, fine, self.decoder_feedback[0])
        detail32 = downsample_feedback(self, detail16, self.decoder_feedback[1])
        gain = self.decoder_feedback_gain.tanh()
        return [middle, coarse, fine,
                middle + gain[0] * detail16, coarse + gain[1] * detail32]

    def init_decoder(self, *args, **kwargs):
        original_decoder_init(self, *args, **kwargs)
        assert self.feat_strides == [16, 32] and self.num_levels == 2 and self.decoder.layer_scale == 1
        with torch.random.fork_rng(devices=[]):
            for layer in self.decoder.layers:
                attention = layer.cross_attn
                assert attention.num_points_list == [6, 6] and attention.method == 'default'
                attention.__class__ = FineResidualAttention
                attention.fine_attention = MSDeformableAttention(
                    attention.embed_dim, attention.num_heads, num_levels=1, num_points=[6],
                    method=attention.method, offset_scale=attention.offset_scale)
                attention.fine_gate = nn.Linear(attention.embed_dim, 1)
                nn.init.zeros_(attention.fine_gate.weight)
                nn.init.zeros_(attention.fine_gate.bias)

    # Keep two native proposal maps separate from the decoder's three read maps.
    from engine.deim.deim_decoder import TransformerDecoder
    original_decode = TransformerDecoder.forward

    def decode(self, target, ref_points_unact, memory, spatial_shapes, *args, **kwargs):
        if len(spatial_shapes) == 5:
            counts = [h * w for h, w in spatial_shapes]
            _, _, fine, middle, coarse = memory.split(counts, dim=1)
            memory = torch.cat((middle, coarse, fine), dim=1)
            spatial_shapes = [*spatial_shapes[3:], spatial_shapes[2]]
        return original_decode(self, target, ref_points_unact, memory, spatial_shapes, *args, **kwargs)

    def encoder_input(self, feats):
        if len(feats) == 2:
            return original_encoder_input(self, feats)
        middle, coarse, fine, *feedback = feats
        memory, shapes = original_encoder_input(self, [middle, coarse])
        assert fine.shape[1] == memory.shape[-1]
        read_maps = (fine, *feedback)
        tokens = [f.flatten(2).transpose(1, 2) for f in read_maps]
        return torch.cat((memory, *tokens), dim=1), [*shapes, *[list(f.shape[-2:]) for f in read_maps]]

    # Eq. (3): upstream Top-300 ranks pre-feedback stride-16/32 only.
    def decoder_input(self, memory, shapes, *args, **kwargs):
        if len(shapes) == 5:
            count = sum(h * w for h, w in shapes[:2])
            memory = memory[:, :count].contiguous()
            shapes = shapes[:2]
        return original_decoder_input(self, memory, shapes, *args, **kwargs)

    TransformerDecoder.forward = decode
    HybridEncoder.__init__ = init_encoder
    HybridEncoder.forward = encode
    DEIMTransformer.__init__ = init_decoder
    DEIMTransformer._get_encoder_input = encoder_input
    DEIMTransformer._get_decoder_input = decoder_input
    _installed = True
