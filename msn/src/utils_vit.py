import torch
import torch.nn as nn
import torch.nn.functional as F


from itertools import product
import random

from src.pos_embed import get_3d_sincos_pos_embed, get_1d_spectral_pos_embed_from_grid, get_2d_sincos_pos_embed_for_vanilla


# buscar as funcoes
from einops import rearrange


class BlockwisePatchEmbed(nn.Module):
    """
    Blockwise Hyperspectral Image (HSI) to Patch Embedding Layer.

    This module implements a "blockwise" patching strategy inspired by the idea
    of learning specialized embeddings for different parts of the spectrum.

    Core Logic:
    1.  The input HSI cube's spectral dimension is split into several contiguous
        "blocks".
    2.  A separate 3D Convolutional layer is assigned to each block.
    3.  Each convolution processes its corresponding spectral block, creating
        patches and embedding them in a single, efficient step. This allows the
        model to learn different features for different spectral regions.
    4.  The patch embeddings from all blocks are then concatenated to form the
        final sequence of tokens for a Transformer.
    5.  A final Layer Normalization is applied to the full sequence.
    """
    def __init__(self,
                 channels = 100,
                 patch_size=   (5, 5, 10),
                 in_chans: int = 1,
                 embed_dim: int = 768):
        """
        Args:
            img_size (Tuple[int, int, int]): The size of the input HSI cube in
                (Height, Width, Bands).
            patch_size (Tuple[int, int, int]): The size of each patch in
                (Height, Width, Bands). The number of bands in the image must
                be divisible by the number of bands in the patch.
            in_chans (int): The number of input channels for the HSI.
                Typically 1 for a single HSI cube.
            embed_dim (int): The dimensionality of the output patch embeddings.
        """
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.in_chans = in_chans

        img_b = channels
        patch_h, patch_w, patch_b = self.patch_size

        assert img_b % patch_b == 0, \
            f"Image bands ({img_b}) must be divisible by patch bands ({patch_b})."

        self.num_blocks = img_b // patch_b

        # The convolution kernel size is defined in (Bands, Height, Width)
        # to match the PyTorch Conv3d input format (B, C, D, H, W).
        kernel_size = (patch_b, patch_h, patch_w)

        # Create a separate 3D convolution projection for each spectral block.
        # Each convolution will process a chunk of the HSI with `patch_b` bands.
        self.proj= nn.ModuleList([
            nn.Conv3d(
                in_chans,
                embed_dim,
                kernel_size=kernel_size,
                stride=kernel_size
            ) for _ in range(self.num_blocks)
        ])

        # A single Layer Normalization applied after concatenating all embeddings.
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Processes the input HSI data block by block.

        Args:
            x (torch.Tensor): Input HSI tensor.
                Shape: (B, C, T, H, W), where T is the total number of bands.

        Returns:
            torch.Tensor: The final concatenated and normalized patch embeddings.
                          Shape: (B, N, E), where:
                          B is the batch size.
                          N is the total number of patches from all blocks.
                          E is the embedding dimension.
        """
        # Split the input tensor into blocks along the spectral dimension (dim=2).
        # Each chunk will have the size (B, C, patch_bands, H, W).
        chunks = torch.chunk(x, self.num_blocks, dim=2)

        block_embeddings = []
        for i, chunk in enumerate(chunks):
            # Apply the specific projection for this block.
            # Input:  (B, C, patch_b, H, W)
            # Output: (B, E, 1, H/patch_h, W/patch_w)
            embedded_chunk = self.proj[i](chunk)

            # Reshape to (B, N_spatial, E) for this block
            # N_spatial = (H/patch_h) * (W/patch_w)
            embedded_chunk = embedded_chunk.flatten(3)
            embedded_chunk = torch.einsum('bcts->btsc', embedded_chunk)
            block_embeddings.append(embedded_chunk)

        # Concatenate the embeddings from all blocks along the sequence dimension.
        embeddings = torch.cat(block_embeddings, dim=1)

        # Apply final layer normalization.
        embeddings = self.norm(embeddings)


        self.output_size = embeddings.shape

        return embeddings


class PatchEmbed(nn.Module):
    """ HSI to Patch Embedding
    """
    def __init__(self, 
                 patch_size = (5,5,10),
                 in_chans = 1,
                 embed_dim = 768):
        
        
        super().__init__()

        # Define the kernel size for the 3D convolution, which matches the patch size
        kernel_size = (patch_size[2], patch_size[0], patch_size[1])

        # Create the 3D convolution layer to project patches into a higher-dimensional space
        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=kernel_size, stride=kernel_size)

    def forward(self, x):
        """
        Processes the input HSI data.

        Args:
            x (torch.Tensor): Input tensor of shape (B, C, T, H, W).
                B: batch size
                C: channels (typically 1 for HSI)
                T: number of bands (time)
                H: image height
                W: image width
        
        Returns:
            torch.Tensor: The output tensor of patch embeddings,
                          ready for a Transformer model.
        """



        # Apply the 3D convolution to convert HSI patches into embeddings
        # Output shape: (B, embed_dim, T', H', W')
        x = self.proj(x)
        
        # Flatten the spatial and spectral dimensions into a single sequence
        x = x.flatten(3)
        
        # Rearrange the dimensions to get the desired output shape for a Transformer
        x = torch.einsum('bcts->btsc', x) # [B, T', H'* W',embed_dim]

        # Store the output size for debugging/validation
        self.output_size = x.shape
        return x



class Attention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
    ):
        super().__init__()
        assert dim % num_heads == 0, "dim should be divisible by num_heads"
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.k = nn.Linear(dim, dim, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)
       #assert attn_drop == 0.0  # do not use
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def adjust_drop_rate(self, drop_rate=0.):
        self.proj_drop = nn.Dropout(drop_rate)

    def forward(self, x, attn_bias=None):
        B, N, C = x.shape
        q = (
            self.q(x)
            .reshape(B, N, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
        )
        k = (
            self.k(x)
            .reshape(B, N, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
        )
        v = (
            self.v(x)
            .reshape(B, N, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
        )

        attn = (q @ k.transpose(-2, -1)) * self.scale
        if attn_bias is not None:
            attn += attn_bias
        attn = attn.softmax(dim=-1)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        x = x.view(B, -1, C)
        return x


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim, multiple_of=4, dropout=0.):
        super().__init__()
        hidden_dim = int(multiple_of * ((2 * hidden_dim // 3 + multiple_of - 1) // multiple_of))
        self.w1 = nn.Linear(dim, hidden_dim, bias=True)
        self.w2 = nn.Linear(hidden_dim, dim, bias=True)
        self.w3 = nn.Linear(dim, hidden_dim, bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


def drop_path(x, drop_prob: float = 0., training: bool = False, scale_by_keep: bool = True):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).

    This is the same as the DropConnect impl I created for EfficientNet, etc networks, however,
    the original name is misleading as 'Drop Connect' is a different form of dropout in a separate paper...
    See discussion: https://github.com/tensorflow/tpu/issues/494#issuecomment-532968956 ... I've opted for
    changing the layer and argument names to 'drop path' rather than mix DropConnect as a layer name and use
    'survival rate' as the argument.
    """
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0 and scale_by_keep:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """
    def __init__(self, drop_prob: float = 0., scale_by_keep: bool = True):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training, self.scale_by_keep)

    def extra_repr(self):
        return f'drop_prob={round(self.drop_prob,3):0.3f}'


class Block(nn.Module):
    """
    Transformer Block with specified Attention function
    """

    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        attn_func=Attention,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = attn_func(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp =  SwiGLU(dim, mlp_hidden_dim, mlp_ratio, drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x
    
class GatedPooling(nn.Module):
    """Gated Pooling: aprende pesos para combinar tokens via MLP"""
    def __init__(self, embed_dim, hidden_dim=None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = embed_dim // 2
        
        # MLP para gerar os pesos (gates)
        self.gate_mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, x):
        """
        Args:
            x: tensor [B, N, D] onde N é o número de tokens
        Returns:
            pooled: tensor [B, D]
        """
        # Gerar pesos para cada token
        weights = self.gate_mlp(x)  # [B, N, 1]
        weights = F.softmax(weights, dim=1)  # Normalizar com softmax
        
        # Soma ponderada
        pooled = (x * weights).sum(dim=1)  # [B, D]
        return pooled
