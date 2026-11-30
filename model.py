import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))
from cct_src.cct import CCT  # noqa: E402

# Starting-point presets (tune in the hyper-parameter stage).
PRESETS = {
    #            layers heads mlp_ratio emb  conv_layers
    "small":  dict(num_layers=4, num_heads=2, mlp_ratio=2, embedding_dim=128, n_conv_layers=2),
    "medium": dict(num_layers=6, num_heads=4, mlp_ratio=2, embedding_dim=192, n_conv_layers=2),
    "large":  dict(num_layers=7, num_heads=4, mlp_ratio=2, embedding_dim=256, n_conv_layers=2),
}


def build_model(preset="small", img_size=224, num_classes=4, dropout=0.1,
                attention_dropout=0.1, stochastic_depth=0.1):
    cfg = PRESETS[preset]
    return CCT(img_size=img_size, n_input_channels=3, kernel_size=3, stride=1, padding=1,
               pooling_kernel_size=3, pooling_stride=2, pooling_padding=1,
               dropout=dropout, attention_dropout=attention_dropout,
               stochastic_depth=stochastic_depth, num_classes=num_classes,
               positional_embedding="learnable", **cfg)


def n_params(m):
    return sum(p.numel() for p in m.parameters()) / 1e6
