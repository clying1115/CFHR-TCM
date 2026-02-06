import torch
import torch.nn as nn
import torch.nn.functional as F

class CFHRTCM(nn.Module):

    def __init__(self, batch_size, embedding_dim, data_len, device='cpu', num_heads=4, latent_dim=32):
        super(CFHRTCM, self).__init__()
        self.batch_size = batch_size
        self.embedding_dim = embedding_dim
        self.latent_dim = latent_dim
        self.sym_len = data_len[0]
        self.herb_len = data_len[1]
        self.device = torch.device(device)
        self.sym_embedding = nn.Embedding(self.sym_len, self.embedding_dim)
        self.syn_embedding = nn.Embedding(50, self.embedding_dim)
        self.treat_embedding = nn.Embedding(75, self.embedding_dim)
        self.herb_embedding = nn.Embedding(self.herb_len, self.embedding_dim)
        self.mlp_sym = nn.Linear(self.embedding_dim, self.embedding_dim)
        self.mlp_syn_2 = nn.Linear(self.embedding_dim * 2, self.embedding_dim)
        self.mlp_treat_2 = nn.Linear(self.embedding_dim * 2, self.embedding_dim)
        self.bn_layer1 = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.BatchNorm1d(self.embedding_dim),
            nn.ReLU(),
            nn.Linear(self.embedding_dim, self.embedding_dim)
        )
        self.bn_layer2 = nn.Sequential(
            nn.Linear(2 * self.embedding_dim, self.embedding_dim),
            nn.BatchNorm1d(self.embedding_dim),
            nn.ReLU(),
            nn.Linear(self.embedding_dim, self.embedding_dim)
        )
        self.bn_layer3 = nn.Sequential(
            nn.Linear(3 * self.embedding_dim, self.embedding_dim),
            nn.BatchNorm1d(self.embedding_dim),
            nn.ReLU(),
            nn.Linear(self.embedding_dim, self.embedding_dim)
        )
        self.cross_attention = nn.MultiheadAttention(embed_dim=self.embedding_dim, num_heads=num_heads, batch_first=True)
        self.encoder_mu = nn.Linear(self.embedding_dim, self.latent_dim)
        self.encoder_logvar = nn.Linear(self.embedding_dim, self.latent_dim)
        self.decoder = nn.Linear(self.latent_dim, self.embedding_dim)
        self.projection_head = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.ReLU(),
            nn.Linear(self.embedding_dim, self.embedding_dim)
        )

        self.relu = nn.ReLU()
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, symptom_OH, return_contrast=False, return_vae_loss=False):
        get_sym = torch.mm(symptom_OH, self.sym_embedding.weight)
        sym_agg = self.mlp_sym(get_sym)
        sym_agg = self.bn_layer1(sym_agg)

        judge_syndrome = torch.mm(sym_agg, self.syn_embedding.weight.T)
        get_syn = torch.mm(judge_syndrome, self.syn_embedding.weight)
        cat_sym_syn = torch.cat((sym_agg, get_syn), dim=-1)
        syn_agg = self.bn_layer2(cat_sym_syn)

        judge_treatment = torch.mm(syn_agg, self.treat_embedding.weight.T)
        get_treat = torch.mm(judge_treatment, self.treat_embedding.weight)
        cat_syn_treat = torch.cat((get_syn, get_treat), dim=-1)
        treat_agg = self.mlp_treat_2(cat_syn_treat)

        mu = self.encoder_mu(sym_agg)
        logvar = self.encoder_logvar(sym_agg)
        z = self.reparameterize(mu, logvar)
        treat_latent = self.decoder(z)
        treat_agg = treat_agg + treat_latent

        sym_input = sym_agg.unsqueeze(1)
        treat_input = treat_agg.unsqueeze(1)
        attn_output, _ = self.cross_attention(query=treat_input, key=sym_input, value=sym_input)
        treat_agg = treat_agg + attn_output.squeeze(1)
        treat_agg = self.relu(treat_agg)

        cat_all = torch.cat((sym_agg, syn_agg, treat_agg), dim=-1)
        treat_agg = self.bn_layer3(cat_all)
        judge_herb = torch.mm(treat_agg, self.herb_embedding.weight.T)

        vae_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

        if not return_contrast and not return_vae_loss:
            return judge_herb
        elif return_vae_loss:
            return judge_herb, vae_loss
        else:
            proj_sym = self.projection_head(sym_agg)
            proj_treat = self.projection_head(treat_agg)
            proj_sym = F.normalize(proj_sym, dim=-1)
            proj_treat = F.normalize(proj_treat, dim=-1)
            return judge_herb, proj_sym, proj_treat, vae_loss

def contrastive_loss(sym_embed, treat_embed, temperature=0.5):
    batch_size = sym_embed.size(0)
    sim_matrix = torch.mm(sym_embed, treat_embed.T) / temperature
    labels = torch.arange(batch_size, device=sim_matrix.device)
    loss = F.cross_entropy(sim_matrix, labels)
    return loss
