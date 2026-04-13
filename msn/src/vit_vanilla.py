import torch
import torch.nn as nn
import torch.nn.functional as F


from itertools import product
import random

from src.pos_embed import get_3d_sincos_pos_embed, get_1d_spectral_pos_embed_from_grid, get_2d_sincos_pos_embed_for_vanilla


# buscar as funcoes
from einops import rearrange


from src.utils_vit import BlockwisePatchEmbed, PatchEmbed, Block, GatedPooling


class VisionTransformerVanilla(nn.Module):
    """ Vision Transformer com mascaramento global (sem separação espacial/espectral)
    
    Args:
        pooling_type: Tipo de agregação final (sempre com CLS token)
            - 'cls': usa apenas o CLS token
            - 'mean': média de todos os tokens (CLS + patches)
            - 'gated': soma ponderada aprendida de todos os tokens
    """
    def __init__(self,rand_size = (60,60,150), focal_size = (30,30,150), patch_size=(5,5,150), in_chans=1, embed_dim=768, depth=12,
                 num_heads=12 ,mlp_ratio=4., qkv_bias=True, drop_rate=0., attn_drop_rate=0., drop_path_rate=0., trunc_init=True, bwpe=False,
                 pooling_type='cls', norm_layer=nn.LayerNorm, **kwargs):
        super().__init__()
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.bwpe = bwpe
        self.pooling_type = pooling_type

        self.rand_size = rand_size
        self.focal_size = focal_size # Adicionado para checagem
        self.patch_size = patch_size

        # the patch size[2] has to be the same as the number of bands in the image, otherwise the patch embedding will not work
        assert rand_size[2] == patch_size[2], \
            f"Number of bands in the image must be equal to the patch size in the spectral dimension. Got image bands {rand_size[2]} and patch bands {patch_size[2]}."


        assert rand_size[0] % patch_size[0] == 0 and rand_size[1] % patch_size[1] == 0 and rand_size[2] % patch_size[2] == 0, \
            f"Image dimensions must be divisible by the patch size. Got image size {rand_size} and patch size {patch_size}."
        
        assert focal_size[0] % patch_size[0] == 0 and focal_size[1] % patch_size[1] == 0 and focal_size[2] % patch_size[2] == 0, \
            f"Image dimensions must be divisible by the patch size. Got image size {focal_size} and patch size {patch_size}."
        
        self.patch_embed = PatchEmbed(patch_size = patch_size,
                                        in_chans = in_chans,
                                        embed_dim = embed_dim)
        
        num_rand_patches = (rand_size[0] // patch_size[0]) * (rand_size[1] // patch_size[1]) 
        num_focal_patches = focal_size[0] // patch_size[0] * (focal_size[1] // patch_size[1])  

        # Sempre adicionar +1 para o CLS token
        self.rand_pos_embed = nn.Parameter(torch.zeros(1, num_rand_patches + 1, embed_dim))
        self.foc_pos_embed = nn.Parameter(torch.zeros(1, num_focal_patches + 1, embed_dim))


        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        self.transformer_blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=drop_path_rate,
                norm_layer=norm_layer)
            for i in range(depth)])
        
        self.trunc_init = trunc_init

        self.norm = norm_layer(embed_dim)
        
        # Inicializar Gated Pooling se necessário
        if self.pooling_type == 'gated':
            self.gated_pooling = GatedPooling(embed_dim)

        self.initialize_weights()


    def initialize_weights(self):
        # now i will use the 2D positional embedding for both rand and focal, since the patch size is (5,5,150) and we are treating the spectral dimension as a whole
        rand_pos_embed = get_2d_sincos_pos_embed_for_vanilla(self.embed_dim,
                                                 self.rand_size[0] // self.patch_size[0],
                                                 self.rand_size[1] // self.patch_size[1],
                                                 cls_token=True)   
        
        self.rand_pos_embed.data.copy_(torch.from_numpy(rand_pos_embed).float())
        self.rand_pos_embed.requires_grad = False

        focal_pos_embed = get_2d_sincos_pos_embed_for_vanilla(self.embed_dim,
                                                   self.focal_size[0] // self.patch_size[0],
                                                   self.focal_size[1] // self.patch_size[1],
                                                   cls_token=True)
        self.foc_pos_embed.data.copy_(torch.from_numpy(focal_pos_embed).float())
        self.foc_pos_embed.requires_grad = False

        # Sempre criar CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        w = self.patch_embed.proj.weight.data
        if self.trunc_init:
            torch.nn.init.trunc_normal_(w)
            torch.nn.init.trunc_normal_(self.mask_token, std=0.02)
        else:
            torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
            torch.nn.init.normal_(self.mask_token, std=0.02)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            if self.trunc_init:
                nn.init.trunc_normal_(m.weight, std=0.02)
            else:
                torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def patchify(self, imgs):
        #  only 2d patchify, since the patch size is (5,5,150) and we are treating the spectral dimension as a whole
        N, _, T, H, W = imgs.shape
        p = self.patch_embed.patch_size[0]
        assert H == W and H % p == 0
        h = w = H // p  

        x = imgs.reshape(shape=(N, 1, T, h, p, w, p))
        x = torch.einsum("nctuhpwq->nthwupqc", x)
        x = x.reshape(shape=(N, T, h * w, p**2 * 1))
        self.patch_info = (N, T, H, W, p, h, w)
        return x
    
    def unpatchify(self, x):
        N, T, H, W, p, h, w = self.patch_info

        x = x.reshape(shape=(N, T, h, w, p, p, 1))

        x = torch.einsum("nthwupqc->nctuhpwq", x)
        imgs = x.reshape(shape=(N, 1, T, H, W))
        return imgs
    
    def random_masking(self, x, mask_ratio):
        """
        Mascaramento aleatório padrão do ViT/MAE.
        Remove uma fração aleatória de patches sem distinção espacial/espectral.
        
        Args:
            x: tensor de entrada [N, L, D] onde L = número total de patches
            mask_ratio: fração de patches a mascarar (0.0 a 1.0)
        
        Returns:
            x_masked: patches visíveis [N, len_keep, D]
            mask: máscara binária [N, L] (0 = visível, 1 = mascarado)
            ids_restore: índices para restaurar ordem original
            ids_keep: índices dos patches mantidos
        """
        N, L, D = x.shape  # batch, length, dim
        len_keep = int(L * (1 - mask_ratio))
        
        # Gerar ruído aleatório para cada patch
        noise = torch.rand(N, L, device=x.device)
        
        # Ordenar patches por ruído (menor ruído = mantido)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        
        # Manter apenas os primeiros len_keep patches
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))
        
        # Criar máscara binária (0 = keep, 1 = remove)
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        
        return x_masked, mask, ids_restore, ids_keep

    def forward(self, x, mask_ratio=0.0):
        """
        Forward pass do ViT vanilla com mascaramento opcional.
        
        Args:
            x: tensor de entrada [B, C, T, H, W]
            mask_ratio: razão de mascaramento (0.0 = sem mascaramento)
        
        Returns:
            x: representação final [B, embed_dim]
        """
        # 1. Patch embedding
        # Saída: (B, T, L, C) onde T=patches espectrais, L=patches espaciais
        x = self.patch_embed(x)
        N, T, L, C = x.shape
        
        # 2. Achatar para sequência única de tokens (tratamento 2D)
        # Como patch_size[2] = 150 (todas as bandas), temos T=1
        # Então a sequência é simplesmente os patches espaciais
        total_patches = T * L
        x = x.reshape(N, total_patches, C)
        
        # 3. Aplicar mascaramento aleatório (se mask_ratio > 0)
        if mask_ratio > 0:
            x, mask, ids_restore, ids_keep = self.random_masking(x, mask_ratio)
        else:
            # Sem mascaramento, todos os patches são mantidos
            ids_keep = torch.arange(total_patches, device=x.device).unsqueeze(0).repeat(N, 1)
        
        # 4. Selecionar positional embedding correto (sempre com CLS)
        if total_patches == self.rand_pos_embed.shape[1] - 1:
            pos_embed = self.rand_pos_embed.expand(N, -1, -1)
        elif total_patches == self.foc_pos_embed.shape[1] - 1:
            pos_embed = self.foc_pos_embed.expand(N, -1, -1)
        else:
            raise ValueError(
                f"Número total de patches ({total_patches}) não corresponde a "
                f"rand_size ({self.rand_pos_embed.shape[1] - 1}) nem focal_size ({self.foc_pos_embed.shape[1] - 1})."
            )
        
        # 5. Separar pos_embed do CLS token e dos patches
        cls_pos_embed = pos_embed[:, 0:1, :]
        patches_pos_embed = pos_embed[:, 1:, :]
        
        # 6. Adicionar positional embedding apenas aos patches mantidos
        patches_pos_embed = torch.gather(
            patches_pos_embed,
            dim=1,
            index=ids_keep.unsqueeze(-1).repeat(1, 1, patches_pos_embed.shape[2])
        )
        x = x + patches_pos_embed
        
        # 7. Prepend CLS token com seu positional embedding
        cls_tokens = self.cls_token.expand(N, -1, -1)
        cls_tokens = cls_tokens + cls_pos_embed
        x = torch.cat((cls_tokens, x), dim=1)
        
        # 8. Aplicar blocos Transformer
        for blk in self.transformer_blocks:
            x = blk(x)
        
        # 9. Normalização final
        x = self.norm(x)
        
        # 10. Pooling final (todas as opções têm CLS token)
        if self.pooling_type == 'cls':
            # Usar apenas o CLS token
            x = x[:, 0]
        elif self.pooling_type == 'mean':
            # Média de todos os tokens (CLS + patches)
            x = x.mean(dim=1)
        elif self.pooling_type == 'gated':
            # Soma ponderada de todos os tokens (CLS + patches)
            x = self.gated_pooling(x)
        else:
            raise ValueError(f"pooling_type inválido: {self.pooling_type}. Use 'cls', 'mean' ou 'gated'.")
        
        return x

