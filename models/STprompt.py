import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = out + self.shortcut(x)
        return out

class Res_Conv(nn.Module):
    def __init__(self ,in_channels, atten_layers=6):
        super(Res_Conv, self).__init__()
        self.res_layers =  nn.ModuleList([ResidualBlock(in_channels, in_channels) for i in range(atten_layers)])

    def forward(self ,x):
        for encoder_layer in self.res_layers:
            x = encoder_layer(x)
        return x

class Local_qurryEmb(nn.Module):
    def __init__(self, c_in, d_model ,patch_size )  :
        super(Local_qurryEmb, self).__init__()
        self.d_model = d_model
        self.patch_size = patch_size
        self.SDConv = Res_Conv(c_in)
        self.conv = nn.Conv3d(in_channels=1, out_channels=d_model, kernel_size=patch_size, stride=patch_size)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')

    def forward(self, x):
        x = self.SDConv(x).unsqueeze(1) # B,1,t,H,W
        x = self.conv(x).permute(0 ,2 ,3 ,4 ,1)
        return x

class Memory(nn.Module):
    """ Memory prompt
    """
    def __init__(self, num_memory, prompt_len ,memory_dim):
        super().__init__()
        self.memory_dim = memory_dim
        self.memMatrix = nn.Parameter(torch.zeros(num_memory, prompt_len, memory_dim))  # M,P,C
        self.keyMatrix = nn.Parameter(torch.zeros(num_memory, memory_dim))  # M,C
        self.x_proj = nn.Linear(memory_dim, memory_dim)

        enc_layer = nn.TransformerEncoderLayer(d_model=memory_dim, nhead=4, dim_feedforward=memory_dim
                                               ,batch_first = True)
        self.con_encoder = nn.TransformerEncoder(encoder_layer=enc_layer, num_layers=1)
        self.register_buffer('selection_freq', torch.ones(num_memory))
        self.initialize_weights()
        # print("model initialized memory")

    def initialize_weights(self):
        torch.nn.init.trunc_normal_(self.memMatrix, std=0.002)
        torch.nn.init.trunc_normal_(self.keyMatrix, std=0.002)
        # initialize nn.Linear and nn.LayerNorm
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # use xavier_uniform following official JAX ViT:
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self ,x ,top_k):
        """
        :param x: query features with size [N,C], where N is the number of query items,
                  C is same as dimension of memory slot

        :return: query output retrieved from memory, with the same size as x.
        """
        b ,t ,h ,w ,e = x.shape
        x = self.con_encoder(x.permute(0 ,2 ,3 ,1 ,4).reshape(-1 ,t ,e)).mean(dim=1)
        # dot product
        x = torch.tanh(self.x_proj(x))
        similarity = torch.matmul(x, self.keyMatrix.t())

        # Frequency Balancing – Reducing the weighting of frequently selected prompts
        balance_factor = self.selection_freq.sum( ) /(self.selection_freq + 1e-8  )
        balanced_similarity = similarity * balance_factor.unsqueeze(0)  # [B, N]
        topk_sim, idx = torch.topk(balanced_similarity, k=top_k, dim=1)

        self._update_frequency(idx)
        weights = torch.softmax(topk_sim, dim=1) # [B, K]
        # Retrieve the corresponding prompts
        batched_prompt = self.memMatrix[idx]
        batched_prompt = batched_prompt * weights.unsqueeze(-1).unsqueeze(-1)
        batched_prompt = batched_prompt.reshape(x.shape[0], -1, self.memory_dim  )
        return batched_prompt

    def _update_frequency(self, indices):
        # update select frequency
        freq_update = torch.zeros_like(self.selection_freq)
        indices_flat = indices.view(-1)  # [B*K]
        freq_update = freq_update.scatter_add(
            0, indices_flat, torch.ones_like(indices_flat, dtype=torch.float)
        )

        # Apply exponential decay update (new frequency = old frequency * decay + current selection count)
        decay_factor = 0.95
        self.selection_freq.data = self.selection_freq.data * decay_factor + freq_update

    def get_memory_state(self):
        # the memory pool status
        return {
            'keys': self.keyMatrix.data,
            'values': self.memMatrix.data,
            'selection_freq': self.selection_freq.data
        }

class modal_prompt(nn.Module):
    def __init__(self ,num_memory ,prompt_len ,memory_dim ,top_k ,his_step ,Patch_size):
        super().__init__()
        self.top_k = top_k
        self.prompt_len =prompt_len
        self.st_memory = Memory(num_memory, prompt_len, memory_dim)
        self.st_memory_local = Memory(num_memory, prompt_len, memory_dim)
        self.loacal_qurry = Local_qurryEmb(his_step, memory_dim, Patch_size)

    def forward(self, x_modal, img_his, mode='turning'):  # local_input: delitate ST features
        # x_single:[N,his_len*H*W,memory_dim]
        b, t, h, w, e = x_modal.shape
        img_his = img_his.reshape(-1, img_his.shape[2], img_his.shape[3], img_his.shape[4])
        img_his = self.loacal_qurry(img_his)  # B*C*H*W,lean_len,E
        st_prompt_long = self.st_memory(x_modal, self.top_k, mode)  # .permute(0,2,1)
        st_prompt_long = st_prompt_long.reshape(b, h, w, -1, e).permute(0, 3, 1, 2, 4).reshape(b, -1, e)
        st_prompt_local = self.st_memory_local(img_his, self.top_k, mode)  # .permute(0,2,1)
        st_prompt_local = st_prompt_local.reshape(b, h, w, -1, e).permute(0, 3, 1, 2, 4).reshape(b, -1, e)
        return st_prompt_long, st_prompt_local