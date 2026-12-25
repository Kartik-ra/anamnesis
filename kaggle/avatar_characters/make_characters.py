# Anamnesis, (c) 2026 Team Sacred_coders. See LICENSE.
"""3D film-style characters for the live avatar. Every picture is drawn from text; no real person is used.

  python make_characters.py draw <model> <seeds>    text -> character portraits (run once per GPU)
  python make_characters.py crop                    same framing for every portrait
  python make_characters.py bake <shard> <shards>   LivePortrait paints each portrait with other mouths, eyes and poses
  python make_characters.py mask                    hair / skin / clothes masks, so the browser can recolour them
"""
import glob, os, sys, time
import numpy as np
import torch
from PIL import Image

OUT = 'characters'
STYLE = ('pixar style, 3d animated movie character, cute stylized cartoon {}, huge round expressive brown eyes, big head, small nose, '
         'soft smooth cartoon skin, rosy cheeks, gentle closed mouth smile, looking straight at the camera, front view portrait, '
         'head and shoulders, centered, plain light grey background, soft studio light, octane render')
BAD = ('photo, photorealistic, realistic, real person, skin pores, wrinkles, side view, open mouth, teeth, hands, text, watermark, '
       'cropped head, multiple people, deformed, hat, glasses')
ROLES = {
    'm_short': 'a friendly young indian man, short textured dark brown hair, clean shaven, warm tan skin, navy blue hoodie',
    'm_beard': 'a friendly young indian man, short dark hair, short trimmed beard and moustache, warm tan skin, navy blue hoodie',
    'm_curly': 'a cheerful young man, medium length curly dark brown hair, clean shaven, tan skin, teal t-shirt',
    'm_beard2': 'a kind man in his thirties, styled brown hair, full short beard, light brown skin, grey sweater',
    'f_long': 'a friendly young woman, long wavy brown hair over the shoulders, light tan skin, cream knitted sweater',
    'f_long2': 'a friendly young indian woman, long straight black hair, warm tan skin, maroon kurta',
    'f_bun': 'a cheerful young woman, dark brown hair in a messy bun with loose strands, warm tan skin, white t-shirt',
    'f_medium': 'a kind young woman, shoulder length wavy dark hair, light brown skin, sky blue shirt',
}
MODELS = {'dream': ('Lykon/dreamshaper-xl-v2-turbo', 9, 3.0), 'sdxl': ('stabilityai/stable-diffusion-xl-base-1.0', 28, 6.5)}


def draw(which, seeds):
    from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, StableDiffusionXLPipeline
    repo, steps, cfg = MODELS[which]
    vae = AutoencoderKL.from_pretrained('madebyollin/sdxl-vae-fp16-fix', torch_dtype=torch.float16)
    p = StableDiffusionXLPipeline.from_pretrained(repo, vae=vae, torch_dtype=torch.float16, variant='fp16', use_safetensors=True)
    p.scheduler = DPMSolverMultistepScheduler.from_config(p.scheduler.config, use_karras_sigmas=True, algorithm_type='dpmsolver++')
    p.enable_model_cpu_offload()
    p.set_progress_bar_config(disable=True)
    t = time.time()
    for role, who in ROLES.items():
        for s in range(seeds):
            img = p(STYLE.format(who), negative_prompt=BAD, num_inference_steps=steps, guidance_scale=cfg, width=1024, height=1024,
                    generator=torch.Generator().manual_seed(100 * s + 7)).images[0]
            d = f'{OUT}/{role}_{which}{s}'
            os.makedirs(d, exist_ok=True)
            img.save(f'{d}/base.png')
        print(which, role, round(time.time() - t), 's', flush=True)


def settings():
    """name -> expression controls (face_controls.delta) or a head turn"""
    out = {}
    for o in (0, 25, 50, 80, 115):
        for k, m in (('n', {}), ('s', dict(smile=.6)), ('S', dict(smile=1.2)), ('w', dict(woo=15))):
            out[f'mouth_{o}_{k}'] = dict(open=o, **m)
    for b in (10, 20, 30, 40):
        out[f'blink_{b}'] = dict(blink=b)
    out.update(look_l=dict(px=-15), look_r=dict(px=15), look_u=dict(py=10), look_d=dict(py=-10), brow_up=dict(brow=15), brow_down=dict(brow=-15))
    for y in (-24, -12, 0, 12, 24):
        for p in (-12, 0, 12):
            if y or p:
                out[f'pose_{y}_{p}'] = dict(pose=(p, y))
    return out


def bake(shard, shards):
    from face_controls import delta
    from lp import LivePortrait
    lp, t = LivePortrait(), time.time()
    print('generator on', lp.warp.get_providers()[0], flush=True)
    for d in sorted(glob.glob(f'{OUT}/*_*'))[shard::shards]:
        im = Image.open(f'{d}/base.png').convert('RGB')
        lp.set_source(np.array(im.resize((256, 256), Image.LANCZOS)))
        np.save(f'{d}/source.npy', lp.src_values)
        for name, how in settings().items():
            v = lp.src_values.copy()
            how = dict(how)
            pitch, yaw = how.pop('pose', (0, 0))
            v[0] += pitch
            v[1] += yaw
            v[6:] += delta(**how)
            Image.fromarray(lp.render(v)).save(f'{d}/{name}.webp', quality=90)
        print(d, 'pitch yaw roll', np.round(lp.src_values[:3], 1), round(time.time() - t), 's', flush=True)


def crop():
    """Frame every portrait the same way: head two thirds of the height, a little air above it."""
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
    n = 'jonathandinu/face-parsing'
    proc, m = SegformerImageProcessor.from_pretrained(n), SegformerForSemanticSegmentation.from_pretrained(n).cuda().eval()
    for d in sorted(glob.glob(f'{OUT}/*_*')):
        im = Image.open(f'{d}/base.png').convert('RGB')
        with torch.no_grad():
            lg = m(**{k: v.cuda() for k, v in proc(images=im, return_tensors='pt').items()}).logits
        lab = torch.nn.functional.interpolate(lg, im.size[::-1], mode='bilinear').argmax(1)[0].cpu().numpy()
        face = np.isin(lab, (1, 2, 4, 5, 6, 7, 10, 11, 12))
        ys, xs = np.where(face)
        top = np.where(np.isin(lab, (1, 13)))[0].min()
        chin, cx = np.percentile(ys, 99.8), np.median(xs)
        side = int(min((chin - top) / .66, 1024))
        x = int(np.clip(cx - side / 2, 0, 1024 - side)); y = int(np.clip(top - .1 * side, 0, 1024 - side))
        im.crop((x, y, x + side, y + side)).resize((1024, 1024), Image.LANCZOS).save(f'{d}/base.png')
        print(d, 'crop', x, y, side, flush=True)


def mask():
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
    n = 'jonathandinu/face-parsing'
    proc, m = SegformerImageProcessor.from_pretrained(n), SegformerForSemanticSegmentation.from_pretrained(n).cuda().eval()
    for d in sorted(glob.glob(f'{OUT}/*_*')):
        im = Image.open(f'{d}/base.png').convert('RGB')
        with torch.no_grad():
            lg = m(**{k: v.cuda() for k, v in proc(images=im, return_tensors='pt').items()}).logits
        lab = torch.nn.functional.interpolate(lg, (512, 512), mode='bilinear').argmax(1)[0].byte().cpu().numpy()
        Image.fromarray(lab).save(f'{d}/labels.png')


def sheets():
    ds = sorted(glob.glob(f'{OUT}/*_*'))
    for k in range(0, len(ds), 16):
        s = Image.new('RGB', (8 * 256, 2 * 280 * 2), 'white')
        for i, d in enumerate(ds[k:k + 16]):
            x, y = i % 8 * 256, i // 8 * 560
            s.paste(Image.open(f'{d}/base.png').resize((256, 256)), (x, y))
            if os.path.exists(f'{d}/mouth_80_s.webp'):
                s.paste(Image.open(f'{d}/mouth_80_s.webp').resize((256, 256)), (x, y + 256))
        s.save(f'{OUT}/sheet_{k // 16}.jpg', quality=88)


if __name__ == '__main__':
    a = sys.argv[1:]
    {'draw': lambda: draw(a[1], int(a[2])), 'bake': lambda: bake(int(a[1]), int(a[2])), 'crop': crop, 'mask': mask, 'sheets': sheets}[a[0]]()
