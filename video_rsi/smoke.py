"""Two-layer random H3, real position packing and two denoising steps. No quality claims."""
import json
import torch
from .rollout import intervene, h3
from h3_video_only import H3VideoOnlyPipeline, MiniMaxH3DiT, enable_video_only_dit, VideoOnlyPacked


class Capture(torch.nn.Module):
    def decode_video(self,latents,**kwargs):
        self.last = latents.clone().cpu()
        return torch.zeros(1,3,5,32,32)


def main():
    torch.manual_seed(31)
    pipe = H3VideoOnlyPipeline(torch_dtype=torch.float32)
    pipe.dit = MiniMaxH3DiT(num_layers=2, token_refiner_num_layers=1, hidden_size=48,
              num_attention_heads=4, attention_head_dim=12, ffn_hidden_size=64,
              time_embed_dim=32, time_embed_hidden_size=48, adaln_out_features=864,
              final_adaln_out_features=96, rope_inv_freq_len=2).float().eval()
    enable_video_only_dit(pipe.dit)
    pipe.video_vae = Capture()
    shape = [1,24,37,4,4]
    text = torch.randn(3,5120)
    tags = torch.ones(3,dtype=torch.long)
    refs = [dict(kind='image',latent_t=1,latent_h=4,latent_w=4)]
    packed = VideoOnlyPacked().process(pipe,prompt_embeds=text,video_latents=torch.zeros(shape),
                                     text_token_tags=tags,ref_blocks=refs)['packed']
    c = dict(video_latent_shape=shape,prompt_embeds=text,text_token_tags=tags,packed=packed,
             ref_visual_anchor=torch.randn(4,96),ref_blocks=refs)
    outputs = []
    for mode in ('native','beat','half','native'):
        ctrl,_ = intervene(c,[.1+.5*i for i in range(10)],mode,.28)
        h3.sample_cached(pipe,ctrl,2,42,12.)
        outputs.append(pipe.video_vae.last)
    if not torch.equal(outputs[0],outputs[3]):
        raise RuntimeError('Native output changed')
    def rms(a,b):
        return (outputs[a]-outputs[b]).square().mean().sqrt().item()
    values = dict(native_repeat=rms(0,3),native_beat=rms(0,1),beat_half=rms(1,2))
    if not (0<values['beat_half']<float('inf') and 0<values['native_beat']<float('inf')):
        raise RuntimeError('No measurable intervention')
    print(json.dumps(values))


if __name__=='__main__':
    main()
