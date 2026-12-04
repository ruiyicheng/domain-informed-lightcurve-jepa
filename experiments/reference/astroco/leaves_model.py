"""AstroCo-S masked reconstruction with padding-aware batching.

All-valid inputs use the released encoder blocks unchanged. Padded inputs mask
attention keys and exclude padded positions from convolution BatchNorm stats.
"""
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent/'runtime'))
from Astroco import Astroco


def padded_block(block,x,valid):
    mask=valid[...,None]
    y,_=block.mha(x,x,x,key_padding_mask=~valid,need_weights=False)
    x=block.attn_norm(x+block.dropout(y))*mask
    residual=x
    c=block.conv_pre_ln(x).transpose(1,2)
    a,b=block.conv_pw_in(c).chunk(2,dim=1)
    c=(a*torch.sigmoid(b))*valid[:,None,:]
    c=block.conv_dw(c).transpose(1,2)
    normalized=block.conv_bn(c[valid])
    c=torch.zeros_like(c).masked_scatter(mask,normalized.reshape(-1))
    c=block.conv_pw_out(block.swish(c.transpose(1,2))).transpose(1,2)
    x=block.conv_post_ln(residual+block.dropout(c))*mask
    gate=torch.sigmoid(block.ffn_gate(x))
    val=F.gelu(block.ffn_val(x))
    return block.ffn_norm(x+block.dropout(block.ffn_out(gate*val)))*mask


class PaddingAwareAstroco(Astroco):
    def forward(self,batch):
        lc=batch['LC'];m=lc['brightness_0'];t=lc['time_0']
        valid=lc.get('valid',torch.ones(m.shape[:2],dtype=torch.bool,device=m.device))
        if bool(valid.all()):
            return super().forward(batch)
        assert not self.use_cls
        if self.use_err:m=torch.cat([m,lc['brightness_err_0']],dim=-1)
        me=self.mag_norm(F.gelu(self.mag_proj(m)))
        te=self.time_proj(emb_x=None,t=t)
        x=self.fuse_norm(F.gelu(self.fuse(torch.cat([me,te],dim=-1))))*valid[...,None]
        outputs=[x]
        for block in self.blocks:
            x=padded_block(block,x,valid);outputs.append(x)
        combined=sum(w*z for w,z in zip(F.softmax(self.layer_weights,dim=0),outputs))
        result={f'z_emb_{i}':z for i,z in enumerate(outputs)}
        result[f'z_emb_{len(self.blocks)}']=combined
        return {'LC':result},None


def sample_masks(valid):
    """Exactly rounded 50% probed, 30% masked, 10% randomized per curve."""
    n=valid.sum(1)
    order=torch.rand(valid.shape,device=valid.device).masked_fill(~valid,2.).argsort(dim=1)
    rank=order.argsort(dim=1)
    probed_count=(n.float()*.5).round().long().clamp_min(1)
    masked_count=(n.float()*.3).round().long()
    random_count=(n.float()*.1).round().long()
    probed=(rank<probed_count[:,None])&valid
    masked=(rank<masked_count[:,None])&probed
    randomized=(rank>=masked_count[:,None])&(rank<(masked_count+random_count)[:,None])&probed
    return probed,masked,randomized


class AstroCoReconstruction(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.encoder=PaddingAwareAstroco(**cfg)
        # These unused placeholders are also unchanged zeros in released weights.
        self.encoder.mag_mask_embed_raw.requires_grad_(False)
        self.encoder.time_mask_embed_raw.requires_grad_(False)
        self.reg_norm=nn.LayerNorm(self.encoder.d_model)
        self.reg_head=nn.Linear(self.encoder.d_model,1)
        self.mask_token=nn.Parameter(torch.zeros(()))

    def forward(self,raw):
        t,m,e,valid=raw[...,0:1],raw[...,1:2],raw[...,2:3],raw[...,3]>0
        probed,masked,randomized=sample_masks(valid)
        counts=valid.sum(1)
        # Collation places all valid observations before padding.
        donor=(torch.rand(valid.shape,device=raw.device)*counts[:,None]).long()
        corrupted=torch.where(randomized[...,None],m.gather(1,donor[...,None]),m)
        corrupted=torch.where(masked[...,None],self.mask_token.to(m.dtype),corrupted)
        lc={'time_0':t.masked_fill(masked[...,None],0.),'brightness_0':corrupted,
            'brightness_err_0':e.masked_fill(masked[...,None],0.),'valid':valid}
        out,_=self.encoder({'LC':lc})
        h=out['LC'][f'z_emb_{len(self.encoder.blocks)}']
        pred=self.reg_head(self.reg_norm(h)).squeeze(-1).float()
        target=m.squeeze(-1).float()
        squared=(pred-target).square().masked_select(probed)
        loss=(squared.mean()+1e-8).sqrt()
        return loss,dict(probed=probed.sum().detach(),valid=valid.sum().detach(),
                         target_rms=target.masked_select(probed).square().mean().sqrt().detach())
