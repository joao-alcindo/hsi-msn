

import torch
import torch.nn as nn
import torch.nn.functional as F


from itertools import product
import random

from src.pos_embed import get_3d_sincos_pos_embed, get_1d_spectral_pos_embed_from_grid, get_2d_sincos_pos_embed_for_vanilla


# buscar as funcoes
from einops import rearrange


from src.utils_vit import BlockwisePatchEmbed, PatchEmbed, Block

class VisionTransformerSpec(nn.Module):
    """ Vision Transformer with support for patch or hybrid CNN input stage
    """
    def __init__(self,rand_size = (60,60,150), focal_size = (30,30,150), patch_size=(5,5,10), in_chans=1, embed_dim=768, depth=12,
                 num_heads=12 ,mlp_ratio=4., qkv_bias=True, drop_rate=0., attn_drop_rate=0., drop_path_rate=0., trunc_init=True, bwpe=False,
                 norm_layer=nn.LayerNorm, **kwargs):
        super().__init__()
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.bwpe = bwpe

        self.rand_size = rand_size
        self.focal_size = focal_size # Adicionado para checagem
        self.patch_size = patch_size


        assert rand_size[0] % patch_size[0] == 0 and rand_size[1] % patch_size[1] == 0 and rand_size[2] % patch_size[2] == 0, \
            f"Image dimensions must be divisible by the patch size. Got image size {rand_size} and patch size {patch_size}."
        
        # Adicionada checagem para focal_size também
        assert focal_size[0] % patch_size[0] == 0 and focal_size[1] % patch_size[1] == 0 and focal_size[2] % patch_size[2] == 0, \
            f"Image dimensions must be divisible by the patch size. Got image size {focal_size} and patch size {patch_size}."
        


        
        if self.bwpe:
            self.patch_embed = BlockwisePatchEmbed(channels = rand_size[2],
                                                patch_size = patch_size, 
                                                    in_chans   = in_chans, 
                                                    embed_dim  = embed_dim)
        else:
            self.patch_embed = PatchEmbed(patch_size = patch_size,
                                        in_chans = in_chans,
                                        embed_dim = embed_dim)
        
        num_rand_patches = (rand_size[0] // patch_size[0]) * (rand_size[1] // patch_size[1]) * (rand_size[2] // patch_size[2])
        num_focal_patches = focal_size[0] // patch_size[0] * focal_size[1] // patch_size[1] * focal_size[2] // patch_size[2]

        self.rand_pos_embed = nn.Parameter(torch.zeros(1, num_rand_patches , embed_dim))
        self.foc_pos_embed = nn.Parameter(torch.zeros(1, num_focal_patches, embed_dim))

        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        self.spec_transformer = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=drop_path_rate,
                norm_layer=norm_layer)
            for i in range(depth)])
        

        self.trunc_init = trunc_init

        self.norm = norm_layer(embed_dim)

        # get all x and return on

        self.initialize_weights()


    def initialize_weights(self):
        # rand positional embedding
        rand_pos_embed = get_1d_spectral_pos_embed_from_grid(self.embed_dim,
                                                 self.rand_size[2] // self.patch_size[2],
                                                 self.rand_size[0] // self.patch_size[0], 
                                                 self.rand_size[1] // self.patch_size[1])


        self.rand_pos_embed.data.copy_(rand_pos_embed)
        self.rand_pos_embed.requires_grad = False

        # focal positional embedding
        focal_pos_embed = get_1d_spectral_pos_embed_from_grid(self.embed_dim,
                                                   self.focal_size[2] // self.patch_size[2],
                                                   self.focal_size[0] // self.patch_size[0],
                                                   self.focal_size[1] // self.patch_size[1])
        self.foc_pos_embed.data.copy_(focal_pos_embed)
        self.foc_pos_embed.requires_grad = False

        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        
        if self.bwpe:
            for proj in self.patch_embed.proj:
                nn.init.xavier_uniform_(proj.weight)
                nn.init.constant_(proj.bias, 0)
        else:
            w = self.patch_embed.proj.weight.data

            if self.trunc_init:
                torch.nn.init.trunc_normal_(w)
                torch.nn.init.trunc_normal_(self.mask_token, std=0.02)
            else:
                torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
                torch.nn.init.normal_(self.mask_token, std=0.02)

        # initialize nn.Linear and nn.LayerNorm
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # we use xavier_uniform following official JAX ViT:
            if self.trunc_init:
                nn.init.trunc_normal_(m.weight, std=0.02)
            else:
                torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)



    def patchify(self, imgs):
        N, _, T, H, W = imgs.shape
        p = self.patch_embed.patch_size[0]
        u = self.patch_embed.patch_size[2]
        assert H == W and H % p == 0 and T % u == 0
        h = w = H // p
        t = T // u

        x = imgs.reshape(shape=(N, 1, t, u, h, p, w, p))
        x = torch.einsum("nctuhpwq->nthwupqc", x)
        x = x.reshape(shape=(N, t * h * w, u * p**2 * 1))
        self.patch_info = (N, T, H, W, p, u, t, h, w)
        return x
    

    def unpatchify(self, x):
        N, T, H, W, p, u, t, h, w = self.patch_info

        x = x.reshape(shape=(N, t, h, w, u, p, p, 1))

        x = torch.einsum("nthwupqc->nctuhpwq", x)
        imgs = x.reshape(shape=(N, 1, T, H, W))
        return imgs
    
    def get_dim_patches(self, T, L, mask_ratio):
        # Handle edge cases where T or L are < 2 (no valid pairs)
        if T < 2 or L < 2:
            len_t = 1 if T < 2 else T
            len_l = 1 if L < 2 else L
            return len_t, len_l

        # Build explicit list of (t, l) pairs
        pairs = [(i, j) for i in range(2, T + 1) for j in range(2, L + 1)]
        len_all = torch.tensor(pairs, dtype=torch.long, device='cpu')

        len_keep = float((1 - mask_ratio) * T * L)

        # Compute product for each candidate and find closest to len_keep
        lens = (len_all[:, 0].float() * len_all[:, 1].float())
        lens_diff = torch.abs(lens - len_keep)

        # indices where difference is minimal
        ind = torch.where(lens_diff == torch.min(lens_diff))[0]
        # choose randomly among ties
        r = torch.randint(0, len(ind), (1,)).item()
        index = len_all[ind[r]]

        len_t = int(index[0].item())
        len_l = int(index[1].item())
        return len_t, len_l



    def spectral_only_masking(self, x, T, L, mask_ratio):
        """
        Mascaramento Espectral (Bandas):
        T = Dimensão Espectral (número de bandas, ex: 4)
        L = Dimensão Espacial (número de patches)
        
        Remove bandas inteiras. Se a Banda 2 for removida, ela some de todos os L patches.
        """
        N, _, D = x.shape

        self.len_t, self.len_l = self.get_dim_patches(T, L, mask_ratio)

        # 1. Calcular quantas BANDAS manter
        # Ex: se T=4 e ratio=0.25, len_keep_t = 3 (mantém 3 bandas)
        len_keep_t = int(T * (1 - mask_ratio))
        
        # O total de tokens a manter é (Bandas mantidas * Total de Patches)
        len_keep = len_keep_t * self.len_l

        # 2. Gerar ruído apenas para as bandas (N, T)
        # Cada banda recebe um "score" de importância aleatório
        noise = torch.rand(N, T, device=x.device)

        # 3. Expandir o ruído para cobrir a dimensão espacial (L)
        # IMPORTANTE: Depende da ordem dos seus dados em 'x'.
        # Se x está ordenado como [B1_P1, B1_P2... B2_P1...], usamos repeat_interleave.
        # Isso cria blocos: [ruido_b1, ruido_b1... ruido_b2, ruido_b2...]
        noise = noise.repeat_interleave(L, dim=1)
        
        # 4. Ordenar (Lógica padrão de MAE)
        # Ao ordenar o ruído expandido, todos os patches da mesma banda 
        # ficarão juntos porque têm o mesmo valor de ruído.
        ids_shuffle = torch.argsort(noise, dim=1) 
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        # 5. Selecionar os tokens para manter
        ids_keep = ids_shuffle[:, :len_keep]
        
        # Extrair os dados visíveis
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        # 6. Gerar a máscara binária (0 = keep, 1 = remove)
        mask = torch.ones([N, T * L], device=x.device)
        mask[:, :len_keep] = 0
        
        # Desembaralhar a máscara para a ordem original
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_masked, mask, ids_restore, ids_keep


    def forward(self, x, mask_ratio = 0.0):
        # 1. Gerar embeddings dos patches
        # Saída: (B, T, L, C) onde T=patches espectrais, L=patches espaciais
        x = self.patch_embed(x) 
        N, T, L, C = x.shape

        # 2. Achatar para a sequência de tokens
        # Forma: (B, T*L, C)
        total_patches = T * L
        x = x.reshape(N, total_patches, C)

        # 3. Aplicar mascaramento de tokens
        # x agora tem forma [N, len_keep, C]
        x, mask, ids_restore, ids_keep = self.spectral_only_masking(x, T, L, mask_ratio)

        x = x.view(N, -1, C)

        # 4. Selecionar o embedding posicional correto
        if total_patches == self.rand_pos_embed.shape[1]:
            pos_embed = self.rand_pos_embed.expand(N, -1, -1)
        elif total_patches == self.foc_pos_embed.shape[1]:
            pos_embed = self.foc_pos_embed.expand(N, -1, -1)
        else:
            raise ValueError("O número total de patches não corresponde a 'rand_size' nem 'focal_size'.")
        
        # 5. Adicionar embedding posicional (apenas aos tokens mantidos)
        pos_embed = torch.gather(
            pos_embed,
            dim=1, 
            index=ids_keep.unsqueeze(-1).repeat(1, 1, pos_embed.shape[2])
        )
        x = x + pos_embed


        # rearanjar para calcular as atenções espectrais
        x =  rearrange(x, 'b (t l) c -> (b l) t c', t= self.len_t , l= self.len_l)


        # 6. Aplicar os blocos Transformer
        for blk in self.spec_transformer:
            x = blk(x)

        x = rearrange(x, '(b l) t c -> b (t l) c', b=N, l=self.len_l)

        # 7. Normalização final
        x = self.norm(x)

        # 8. Pooling (média) para obter a representação final
        # Forma: (B, C)
        x = x.mean(dim=1)

        return x