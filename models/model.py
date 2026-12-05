from EXembed import *
from InterAttention import *
from PosEmbed import *
from STmasking import *
from InstructionGen import *
from STprompt import *
from revin_norm_ import *

class UniSTF(nn.Module):
    def __init__(self, embed_dim=512, t_patch_size=2, patch_sizeH=4, patch_sizeW=4, len_his=6, len_pre=2, time_dim=6,
                 gdPOI_dim=11, en_depth=6, en_head=8, en_depth_cd=3, en_head_cd=8, de_depth=3, num_memory=128,
                 instruct_st=True, prompt_st=True, wo_anchor=True, wo_cross_branch=True,
                 norm_layer=partial(nn.LayerNorm, eps=1e-6)):
        super(UniSTF, self).__init__()
        self.embed_dim = embed_dim
        self.t_patch_size = t_patch_size
        self.patch_sizeH = patch_sizeH
        self.patch_sizeW = patch_sizeW
        self.len_his = len_his
        self.len_pre = len_pre
        self.instruct_st = instruct_st
        self.prompt_st = prompt_st
        self.wo_cross_branch = wo_cross_branch
        self.wo_anchor = wo_anchor
        self.ST_Embedding = STdataEmbedding(d_model=embed_dim, tem_dim=time_dim, gdPOI_dim=gdPOI_dim,
                                            t_patch_size=t_patch_size, patch_sizeH=patch_sizeH, patch_sizeW=patch_sizeW)

        self.unmask_proj = TokenEmbedding(embed_dim, t_patch_size, patch_sizeH, patch_sizeW)
        # inter-domain
        trans_layer = nn.TransformerEncoderLayer(d_model=embed_dim,
                                                 nhead=en_head,
                                                 dim_feedforward=embed_dim,
                                                 dropout=0.2,
                                                 batch_first=True, norm_first=True)
        self.backbone_tr = nn.TransformerEncoder(trans_layer, num_layers=en_depth)
        self.layer_norm = clones(norm_layer(embed_dim), 2)
        if self.instruct_st:
            # Instruction Generation
            self.instruction_generator = InstructionGenerator(embed_dim)
        # cross_ST domain
        if wo_cross_branch:
            self.cross_st = Cross_ST(embed_dim=embed_dim, cross_atten_layers=en_depth_cd, heads=en_head_cd)
        if self.wo_anchor:
            # oriented averaging + linear
            self.sta_proj = nn.Linear(t_patch_size * (patch_sizeH + 1) + patch_sizeW * (t_patch_size + 1) + patch_sizeH * (
                            patch_sizeW + 1) + 1,embed_dim)

        # learnable fill-in token
        self.mask_token0 = nn.Parameter(torch.zeros(1, 1, embed_dim), requires_grad=True)
        self.mask_token1 = nn.Parameter(torch.zeros(1, 1, embed_dim), requires_grad=True)
        self.dec_transformer = nn.TransformerEncoder(trans_layer, num_layers=de_depth)

        # prompt learning, only operate within turning
        if self.prompt_st:
            num_memory = num_memory
            prompt_len = 1
            top_k = int(len_pre // t_patch_size)
            self.enc_prompt = modal_prompt(num_memory, prompt_len, embed_dim, top_k, len_his,
                                           (t_patch_size, patch_sizeH, patch_sizeW))

        self.decoder_pred = nn.Sequential(*[
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, t_patch_size * patch_sizeH * patch_sizeW)
        ])
        self.initialize_weights()

    def initialize_weights(self):
        torch.nn.init.normal_(self.mask_token0, std=0.02)
        torch.nn.init.normal_(self.mask_token1, std=0.02)
        # initialize nn.Linear and nn.LayerNorm
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def encoder_st(self, x_embed, ids_restore, ids_keep, TimeEmb, PoiEmb):
        # intra-channel modeling
        T, H, W = self.patch_info[-5], self.patch_info[-4], self.patch_info[-3]
        patch_STsize = [T, H, W]
        x_inter_domain = torch.gather(x_embed, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, x_embed.shape[-1]))
        x_inter_domain = self.backbone_tr(x_inter_domain)

        # inter-channel modeling
        if self.wo_cross_branch and self.domain_c > 1:
            x_cross_domain = self.cross_st(x_embed, self.domain_c, patch_STsize)
            x_cross_inter = torch.gather(x_cross_domain, dim=1,
                                         index=ids_keep.unsqueeze(-1).expand(-1, -1, x_embed.shape[-1]))
            x_istruc = x_inter_domain + x_cross_inter
            x_inter_domain = random_restore(x_inter_domain, ids_restore, x_inter_domain.shape[0], T, H, W,
                                            self.mask_token0)
            x_inter_domain = x_inter_domain + x_cross_domain
        else:
            x_istruc = x_inter_domain
            x_inter_domain = random_restore(x_inter_domain, ids_restore, x_inter_domain.shape[0], T, H, W,
                                            self.mask_token0)

        if self.instruct_st:
            ins_bg_st = torch.gather(TimeEmb + PoiEmb, dim=1,
                                     index=ids_keep.unsqueeze(-1).expand(-1, -1, x_embed.shape[-1]))
            adaptive_head = self.instruction_generator(ins_bg_st, x_istruc)
            return adaptive_head, x_inter_domain
        else:
            return x_inter_domain

    def patchify(self, imgs):
        """
        imgs: (N, C, T, H, W)
        x: (N, L, patch_size**2 *C)
        """
        H_ori, W_ori = imgs.shape[-2:]
        imgs = zero_pad_to_patch_size(imgs, (self.patch_sizeH, self.patch_sizeW))
        N, C, T, H, W = imgs.shape
        self.domain_c = C
        p = self.patch_sizeH
        q = self.patch_sizeW
        u = self.t_patch_size
        assert H % p == 0 and W % q == 0 and T % u == 0
        h = H // p
        w = W // q
        t = T // u
        x = imgs.reshape(shape=(N, C, t, u, h, p, w, q))
        x = torch.einsum("nctuhpwq->ncthwupq", x)
        x = x.reshape(shape=(N, C, t * h * w, u * p * q))
        self.patch_info = (N, C, T, H, W, p, q, u, t, h, w, H_ori, W_ori)
        return x

    def patchify_target(self, imgs):
        """
        imgs: (N, C, T, H, W)
        x: (N, L, patch_size**2 *C)
        """
        H_ori, W_ori = imgs.shape[-2:]
        imgs = zero_pad_to_patch_size(imgs, (self.patch_sizeH, self.patch_sizeW))
        N, C, T, H, W = imgs.shape
        p = self.patch_sizeH
        q = self.patch_sizeW
        u = self.t_patch_size
        assert H % p == 0 and W % q == 0 and T % u == 0
        h = H // p
        w = W // q
        t = T // u
        x = imgs.reshape(shape=(N, C, t, u, h, p, w, q))
        x = torch.einsum("nctuhpwq->ncthwupq", x)
        x = x.reshape(shape=(N, C, t * h * w, u * p * q))
        return x

    def unpatchify_target(self, imgs):
        """
        imgs: (N, L, t_patch_size*patch_size**2 *C)
        x: (N, C, T, H, W)
        """
        N, C, T, H, W, p, q, u, t, h, w, H_ori, W_ori = self.patch_info
        imgs = imgs.reshape(shape=(N, C, t, h, w, u, p, q))
        imgs = torch.einsum("ncthwupq->nctuhpwq", imgs)
        imgs = imgs.reshape(shape=(N, C, T, H, W))
        return imgs

    def forward_loss(self, imgs, pred, mask):
        """
        imgs: [N, C, T, H, W]
        pred: [N*C, t*h*w, u*p*q]
        mask: [N*C, t*h*w], 0 is keep, 1 is remove,
        """
        pred = pred.reshape(-1, self.domain_c, pred.shape[1], pred.shape[-1])
        mask = mask.reshape(-1, self.domain_c, mask.shape[-1]).unsqueeze(-1).expand(-1, -1, -1, pred.shape[-1])
        assert pred.shape == imgs.shape

        loss = (pred - imgs) ** 2
        loss_mask = loss * mask
        loss_all_domainAvg = torch.sqrt(loss_mask.sum() / (mask.sum()))
        return loss_all_domainAvg, imgs, pred, mask

    def channel_revNorm(self, data):
        return revin_denorm(data, self.bi_stats)

    def rev_predLoss(self, pred, target, mask, mode='training'):
        # Reverse standardisation by instance channel
        target = self.channel_revNorm(target)
        pred = self.channel_revNorm(pred)
        pred = torch.clamp(pred, min=0)
        target = torch.clamp(target, min=0)
        target = target.detach().cpu().numpy()
        pred = pred.detach().cpu().numpy()
        mask = mask.detach().cpu().numpy()

        real_loss = (target - pred) ** 2
        real_loss = real_loss * mask
        real_cr_loss_num = mask.sum()
        if real_cr_loss_num == 0:
            raise ValueError("No masked positions found for evaluation.")
        real_cr_loss_rmse = np.sqrt(real_loss.sum() / real_cr_loss_num)
        if mode == 'inference':
            real_loss_mae = np.abs(target - pred)
            real_loss_mae = real_loss_mae * mask
            real_cr_loss_mae = real_loss_mae.sum() / real_cr_loss_num

            # MAPE
            def masked_mape_np(y_true, y_pred, mask, epsilon=1e-5):
                N_mask = np.sum(mask)
                if N_mask == 0:
                    return 0.0

                denominator = np.abs(y_true) + epsilon
                ape = np.abs(y_true - y_pred) / denominator

                mape = np.sum(mask * ape) / N_mask
                return mape

            real_cr_loss_mape = masked_mape_np(target, pred, mask)

            return real_cr_loss_rmse,  real_cr_loss_mae,  real_cr_loss_mape,  real_cr_loss_num
        else:
            return real_cr_loss_rmse, real_cr_loss_num

    def forward(self, x, x_time, time_top, x_poi, mode='turning', mask_ratio_rand=0.5):
        x_ori = x.clone()
        # x: B, C, T, H, W
        # mode: 'traing', 'turning', 'training_valid','turning_valid','inference'
        TimeEmb_ori, PoiEmb_ori= self.ST_Embedding(x_time, time_top, x_poi)
        x = self.patchify(x)
        x = x.reshape(-1, x.shape[2], x.shape[3])
        # Spatiotemporal patch masking operations
        x, mask, ids_restore, ids_keep = mix_masking(x, mask_ratio_rand, self.len_his, self.len_pre, self.t_patch_size,mode)
        x = x.reshape(self.patch_info[0], self.patch_info[1], -1, x.shape[-1])
        x, self.bi_stats = revin_norm(x)
        x_ori = self.patchify_target(x_ori)
        x_ori = revin_norm_target(x_ori, self.bi_stats)
        x_emb = self.unmask_proj(x)
        if self.wo_anchor:
            patches = STA_reshape(x, self.t_patch_size,self.patch_sizeH,self.patch_sizeW)
            patches = self.sta_proj(patches)
            x_emb = x_emb + patches

        x_emb = x_emb.reshape(-1, x_emb.shape[2], x_emb.shape[3])
        x_emb = random_restore(x_emb, ids_restore, x_emb.shape[0], self.patch_info[-5], self.patch_info[-4],
                               self.patch_info[-3],self.mask_token1)
        # Feature dimension alignment
        TimeEmb = torch.repeat_interleave(TimeEmb_ori, self.patch_info[-3] * self.patch_info[-4], dim=1
                                          ).unsqueeze(1).expand(-1, self.domain_c, -1, -1)
        TimeEmb = TimeEmb.reshape(-1, TimeEmb.shape[2], TimeEmb.shape[3])
        PoiEmb = PoiEmb_ori.unsqueeze(1).repeat(1, self.patch_info[-5], 1, 1).reshape(
            PoiEmb_ori.shape[0], -1, PoiEmb_ori.shape[-1]).expand(TimeEmb.shape[0], -1, -1)
        # Spatio-temporal position encoding
        pos_embed, _ = pos_embedding(x_emb.shape[0], self.patch_info[-5:-2], self.embed_dim, ids_keep)
        assert x_emb.shape == TimeEmb.shape == PoiEmb.shape
        x_emb = x_emb + PoiEmb + TimeEmb + pos_embed
        # encoder inter- and cross-domain
        H, W = self.patch_info[-4], self.patch_info[-3]
        if self.instruct_st:
            instru_emb, x_emb = self.encoder_st(x_emb, ids_restore, ids_keep, TimeEmb, PoiEmb)
            enc_prom = x_emb[:, :int(self.len_his / self.t_patch_size * H * W)].reshape(
                                                            x_emb.shape[0], -1, H, W,x_emb.shape[-1])
            x_emb = torch.cat([instru_emb, x_emb], dim=1)
        else:
            x_emb = self.encoder_st(x_emb, ids_restore, ids_keep, TimeEmb, PoiEmb)
            enc_prom = x_emb[:, :int(self.len_his / self.t_patch_size * H * W)].reshape(
                                                            x_emb.shape[0], -1, H, W,x_emb.shape[-1])
            instru_emb = None

        if self.prompt_st:
            img_his = self.unpatchify_target(x_ori)
            p_long, p_local = self.enc_prompt(enc_prom, img_his[:, :, :self.len_his].clone(), mode)
            x_emb_his = x_emb[:, :-int(self.len_pre / self.t_patch_size * H * W)]
            x_emb_pre = x_emb[:, -int(self.len_pre / self.t_patch_size * H * W):]
            assert x_emb_pre.shape == p_long.shape == p_local.shape
            x_emb_pre = x_emb_pre + p_long + p_local
            x_emb = torch.cat([x_emb_his, x_emb_pre], dim=1)

        full_len = self.patch_info[-5] * self.patch_info[-4] * self.patch_info[-3]
        x_emb[:, -full_len:] = x_emb[:, -full_len:] + pos_embed
        x_emb = self.dec_transformer(x_emb)
        x_emb = self.decoder_pred(self.layer_norm[1](x_emb[:, -full_len:]))
        loss1, target, pred, mask = self.forward_loss(x_ori, x_emb, mask)
        return pred, target, loss1, mask