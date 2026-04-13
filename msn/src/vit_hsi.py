
import torch
import torch.nn as nn
import torch.nn.functional as F


from itertools import product
import random

from src.pos_embed import get_3d_sincos_pos_embed, get_1d_spectral_pos_embed_from_grid, get_2d_sincos_pos_embed_for_vanilla


# buscar as funcoes
from einops import rearrange


from src.utils_vit import BlockwisePatchEmbed, PatchEmbed, Block,GatedPooling




class VisionTransformerHSI(nn.Module):
    """ Vision Transformer with support for patch or hybrid CNN input stage
    
    Args:
        pooling_type: Tipo de agregação final
            - 'mean': média de todos os tokens
            - 'gated': soma ponderada aprendida via MLP
    """
    def __init__(self,rand_size = (60,60,150) , focal_size = (30,30,150),patch_size=(5,5,10), in_chans=1, embed_dim=768, depth=12,
                 num_heads=12 ,mlp_ratio=4., qkv_bias=True, drop_rate=0., attn_drop_rate=0., drop_path_rate=0., trunc_init=True, bwpe=False,
                 pooling_type='mean', norm_layer=nn.LayerNorm, **kwargs):
        super().__init__()
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.bwpe = bwpe
        
        # Validar pooling_type
        if pooling_type not in ['mean', 'gated']:
            raise ValueError(f"pooling_type deve ser 'mean' ou 'gated', recebido: {pooling_type}")
        self.pooling_type = pooling_type

        self.rand_size = rand_size
        self.focal_size = focal_size
        self.patch_size = patch_size

        assert rand_size[0] % patch_size[0] == 0 and rand_size[1] % patch_size[1] == 0 and rand_size[2] % patch_size[2] == 0, \
            f"Image dimensions must be divisible by the patch size. Got image size {rand_size} and patch size {patch_size}."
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


        self.vit_spatial = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=drop_path_rate,
                norm_layer=norm_layer)
            for i in range(depth)])

        self.vit_fusion = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=drop_path_rate,
                norm_layer=norm_layer)
            for i in range(3)])

        self.vit_spectral = nn.ModuleList([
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

        # get all x and return on

        self.initialize_weights()


    def initialize_weights(self):
        # rand positional embedding
        rand_pos_embed = get_3d_sincos_pos_embed(self.embed_dim,
                                                 self.rand_size[2] // self.patch_size[2],
                                                 self.rand_size[0] // self.patch_size[0], 
                                                 self.rand_size[1] // self.patch_size[1])


        self.rand_pos_embed.data.copy_(rand_pos_embed)
        self.rand_pos_embed.requires_grad = False

        # focal positional embedding
        focal_pos_embed = get_3d_sincos_pos_embed(self.embed_dim,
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
    
    def spatial_spectral_masking(self, x, T, L, mask_ratio):
        N, _, D = x.shape

        mask_1 = torch.ones([N, T * L], device=x.device)
        mask_2 = torch.ones([N, T * L], device=x.device)

        self.len_t, self.len_l = self.get_dim_patches(T, L, mask_ratio)
        len_keep_1 = self.len_t * L
        len_keep_2 = self.len_l * T
        len_keep = self.len_t * self.len_l

        noise_1 = torch.rand(N, T, device=x.device)
        noise_1 = noise_1.repeat_interleave(L, 1)
        ids_shuffle = torch.argsort(noise_1, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        mask_1[:, :len_keep_1] = 0
        mask_1 = torch.gather(mask_1, dim=1, index=ids_restore)

        noise_2 = torch.rand(N, L, device=x.device)
        noise_2 = noise_2.repeat(1, T)
        ids_shuffle = torch.argsort(noise_2, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        mask_2[:, :len_keep_2] = 0
        mask_2 = torch.gather(mask_2, dim=1, index=ids_restore)

        mask_all = mask_1 + mask_2 + torch.linspace(0, 0.5, T * L, device=x.device).unsqueeze(0).repeat(N, 1)

        # sort noise for each sample
        ids_shuffle = torch.argsort(mask_all, dim=1)  # ascend: small is keep, large is remove
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        # keep the first subset
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        # generate the binary mask: 0 is keep, 1 is remove
        mask = torch.ones([N, T * L], device=x.device)
        mask[:, :len_keep] = 0
        # unshuffle to get the binary mask
        mask = torch.gather(mask, dim=1, index=ids_restore)
        return x_masked, mask, ids_restore, ids_keep
    

    def forward(self, x, mask_ratio = 0.0):
        #embed patches
        x = self.patch_embed(x) 

        N, T, L, C = x.shape  # T: num_patches_t, L: num_patches_l


        x = x.reshape(N, T * L, C)

        
        x, mask, ids_restore, ids_keep = self.spatial_spectral_masking(x, T, L, mask_ratio)

        x = x.view(N, -1, C)



        if  (T*L ) == self.rand_pos_embed.shape[1]:
            pos_embed = self.rand_pos_embed[:, :, :].expand(N, -1, -1)

        else:
            pos_embed = self.foc_pos_embed[:, :, :].expand(N, -1, -1)  


        # add pos embedding nos patches
        pos_embed = torch.gather(
            pos_embed,
            dim=1, 
            index=ids_keep.unsqueeze(-1).repeat(1, 1, pos_embed.shape[2])
        )
        x = x + pos_embed


        # ---- separa para cada ramo ----
        # rearrange patches
        x_spatial = rearrange(x, 'b (t l) c -> (b t) l c', t=self.len_t, l=self.len_l)
        x_spectral = rearrange(x, 'b (t l) c -> (b l) t c', t=self.len_t, l=self.len_l)



        # passa pelos blocos
        for blk in self.vit_spatial:
            x_spatial = blk(x_spatial)

        for blk in self.vit_spectral:
            x_spectral = blk(x_spectral)



        x_spatial = rearrange(x_spatial, '(b t) l c -> b (t l) c', b=N, t=self.len_t)
        x_spectral = rearrange(x_spectral, '(b l) t c -> b (t l) c', b=N, l=self.len_l)

        x = x_spectral + x_spatial


        for blk in self.vit_fusion:
            x = blk(x)



        x = self.norm(x)

        # Pooling final: mean ou gated
        if self.pooling_type == 'mean':
            x = x.mean(dim=1)
        elif self.pooling_type == 'gated':
            x = self.gated_pooling(x)

        return x
    