"""
Canonical names for PPI vs GO dual-prior fusion variants (paper / logs / filenames).

Use these codes consistently in model_name suffixes and experiment descriptions.

GFP — Global Fusion of Priors
    Learnable scalars α_PPI, α_GO with softmax over two logits; identical for every gene.
    Corresponds to implementation attention_type "global".

NPA — Node-wise Prior Attention
    Per-gene logits via lightweight MLP gates; softmax per node over PPI vs GO.
    Corresponds to implementation attention_type "node".
"""

GFP_CODE = "GFP"
NPA_CODE = "NPA"
FIXED_CODE = "FIXED"

_ATTENTION_TO_CODE = {"global": GFP_CODE, "node": NPA_CODE, "fixed": FIXED_CODE}
_CODE_TO_ATTENTION = {GFP_CODE: "global", NPA_CODE: "node", FIXED_CODE: "fixed"}

DISPLAY_NAME = {
    GFP_CODE: "Global Fusion of Priors (GFP)",
    NPA_CODE: "Node-wise Prior Attention (NPA)",
    FIXED_CODE: "Fixed α=0.5 / 0.5 fusion",
}


def code_from_attention_type(attention_type: str) -> str:
    key = (attention_type or "global").strip().lower()
    if key not in _ATTENTION_TO_CODE:
        raise ValueError(
            'attention_type must be "global", "node", or "fixed", got %r'
            % (attention_type,)
        )
    return _ATTENTION_TO_CODE[key]


def attention_type_from_code(code: str) -> str:
    c = (code or "").strip().upper()
    if c not in _CODE_TO_ATTENTION:
        raise ValueError(
            'Unknown prior fusion code %r; expected %s, %s, or %s'
            % (code, GFP_CODE, NPA_CODE, FIXED_CODE)
        )
    return _CODE_TO_ATTENTION[c]


def label_for_attention_type(attention_type: str) -> str:
    return DISPLAY_NAME[code_from_attention_type(attention_type)]
