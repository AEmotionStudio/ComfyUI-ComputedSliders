"""
Computed slider LoRAs for Krea 2, MiniMax H3, Qwen Image 2.1 and MOSS Image, no training: render prompt pairs that
differ by one word, mask the concept, record what changes inside the model on the masked tokens, and write that
change into a rank-1 LoRA on the output layer of a block's MLP. v is the change, u is a ridge-regression key that
fires on the masked concept.
"""
import inspect
import math
from functools import partial
from itertools import accumulate

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from typing_extensions import override

import comfy.model_base
import comfy.model_management
import comfy.model_prefetch
import comfy.ops
import comfy.sample
import comfy.utils
import latent_preview
from comfy.ldm.minimax.model import FRAME_PER_TOKEN
from comfy_api.latest import ComfyExtension, io

SliderActivations = io.Custom("SLIDER_ACTIVATIONS")
LoraModel = io.Custom("LORA_MODEL")

PICKS = 48  # masked and unmasked tokens sampled per step for the key
TEXT_PICKS = 16  # text tokens per step, extra negatives for the key; H3 adds as many audio tokens
MIN_PATCHES = 20  # a pair is used when the mask covers this many tokens in both pictures

# Per model: the block list; the token size in latent pixels; the MLP gate, from the block module whose output [5] it
# is or from the modulation all blocks share (their mod argument); the layer whose input (Krea 2) or activated output
# holds the MLP hidden values; the layer the LoRA writes into; and whether the image comes before the text.
MODELS = {
    comfy.model_base.Krea2: dict(blocks="blocks", patch=lambda dm: dm.patch, gate="mod", hidden="mlp.down", act=None,
                                 target="mlp.down", image_first=False),
    comfy.model_base.MiniMaxH3: dict(blocks="blocks", patch=lambda dm: dm.patch_size[-1], gate="adaln_proj", hidden="mlp.fc1",
                                     act="swiglu", target="mlp.fc2", image_first=False),
    comfy.model_base.QwenImage21: dict(blocks="transformer_blocks", patch=lambda dm: 1, gate=lambda mod: mod[3][1],
                                       hidden="img_mlp.gate_up", act="swiglu", target="img_mlp.out", image_first=False),
    comfy.model_base.MOSSImage: dict(blocks="layers", patch=lambda dm: 1, gate=lambda mod: mod[5], hidden="proj.ffn_up_gate",
                                     act="situ", target="proj.ffn_down", image_first=True),
}

# agreement map colours: the weight-space page's ramp, #eaf1fb to #0d366b mixed in OKLab
RAMP = np.array([(234, 241, 251), (204, 216, 233), (175, 192, 215), (147, 168, 196), (119, 144, 178),
                 (93, 121, 161), (66, 98, 143), (41, 76, 125), (13, 54, 107)], dtype=np.float32)
INK, MUTED, PAPER = (31, 35, 40), (89, 99, 110), (255, 255, 255)


class SliderPromptPairs(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SliderPromptPairs",
            display_name="Slider Prompt Pairs",
            category="sliders",
            description="Turns prompt templates into matching A and B prompt lists, {x} replaced by each word, with one seed per template.",
            inputs=[
                io.String.Input("templates", multiline=True, placeholder="A portrait of a woman with {x}, soft window light",
                                tooltip="One prompt per line. {x} marks where the word goes."),
                io.String.Input("word_a", default="dark brown hair"),
                io.String.Input("word_b", default="blonde hair"),
                io.Int.Input("seed", default=1000, min=0, max=0xffffffffffffffff, tooltip="Template i renders with seed + i."),
            ],
            outputs=[
                io.String.Output("prompts_a", display_name="prompts_a", is_output_list=True),
                io.String.Output("prompts_b", display_name="prompts_b", is_output_list=True),
                io.Int.Output("seeds", display_name="seeds", is_output_list=True),
            ],
        )

    @classmethod
    def execute(cls, templates, word_a, word_b, seed) -> io.NodeOutput:
        lines = [t.strip() for t in templates.splitlines() if t.strip()]
        return io.NodeOutput([t.replace("{x}", word_a) for t in lines], [t.replace("{x}", word_b) for t in lines],
                             [seed + i for i in range(len(lines))])


def _spread(rows, n):
    """Up to n of the rows, evenly spaced."""
    return rows[torch.linspace(0, rows.shape[0] - 1, min(n, rows.shape[0]), device=rows.device).long()]


def _begin(state, x, named):
    """At block 0: record this model call if it is the first one of the prompt at a scheduled step."""
    state["step"] = None
    opts = named["transformer_options"]
    if "sigmas" not in state or 0 not in opts["cond_or_uncond"]:
        return
    sigma, s = float(opts["sigmas"][0]), state["sigmas"]
    step = int(np.abs(s[:-1] - sigma).argmin())
    # samplers nudge sigma off the schedule slightly (er_sde calls step 0 at 0.99997); evaluations between steps are skipped
    if state["r"][0][step] is not None or abs(s[step] - sigma) > 0.01 * abs(s[step] - s[step + 1]):
        return
    if state["h3"]:
        # one packed sequence [text | audio | video] with no batch axis; the block's modulation segments hold the video gate row
        span = {kind: slice(a, b) for a, b, kind in opts["minimax_h3_layout"].segments}
        state.update(step=step, row=slice(None), img=span["video"], txt=span["text"], audio=span["audio"],
                     mod_row=next(row for a, b, row in named["mod_segments"] if a == span["video"].start))
        return
    row = opts["cond_or_uncond"].index(0) * x.shape[0] // len(opts["cond_or_uncond"])
    # a text-to-image sequence is [text | image], or [image | text] on MOSS
    n = x.shape[1]
    cut = state["n_img"] if state["image_first"] else n - state["n_img"]
    img, txt = (slice(0, cut), slice(cut, n)) if state["image_first"] else (slice(cut, n), slice(0, cut))
    state.update(step=step, row=row, img=img, txt=txt, audio=None, mod_row=row)
    if state["mod_gate"] is not None:
        # the blocks share one modulation, so every edit block has the same MLP gate
        with comfy.model_prefetch.pause_malloc_graph():
            gate = state["mod_gate"](named["mod"])[row].float().reshape(-1)
        for b in state["gate"]:
            state["gate"][b][step] = gate


def _block(state, i, forward, signature, *args, **kwargs):
    # Qwen Image 2.1 and MOSS pass transformer_options by position, the others by name
    if i == 0:
        _begin(state, args[0], signature.bind(*args, **kwargs).arguments)
    out = forward(*args, **kwargs)
    if state.get("step") is not None:
        with comfy.model_prefetch.pause_malloc_graph():
            target = out[state["row"]][state["img"]][state["target"]]
            state["r"][i][state["step"]] = target.float().sum(0) / max(len(state["target"]), 1)
    return out


def _mod(state, b, forward, vec):
    out = forward(vec)
    if state.get("step") is not None:
        with comfy.model_prefetch.pause_malloc_graph():
            state["gate"][b][state["step"]] = out[5][state["mod_row"]].float().reshape(-1)
    return out


def _down(state, b, forward, h):
    """Krea 2: the MLP hidden values are mlp.down's input."""
    step = state.get("step")
    if step is not None:
        row = h[state["row"]]
        state["h"][b][step] = torch.cat([row[state["img"]][state["picks"][step]], _spread(row[state["txt"]], TEXT_PICKS)]).half().cpu()
    return forward(h)


def _fused(state, b, forward, x):
    """H3, Qwen Image 2.1 and MOSS run the MLP's output layer fused with its activation, so the hidden values are the
    activation of the input layer's output. They are kept in bf16 because some text tokens pass fp16's range in the deep blocks."""
    out = forward(x)
    step = state.get("step")
    if step is not None:
        with comfy.model_prefetch.pause_malloc_graph():
            seq = out[state["row"]]
            rows = [seq[state["img"]][state["picks"][step]], _spread(seq[state["txt"]], TEXT_PICKS)]
            if state["audio"] is not None:
                rows.append(_spread(seq[state["audio"]], TEXT_PICKS))
            state["h"][b][step] = comfy.ops.INPUT_ACT_EAGER[state["act"]](torch.cat(rows).float()).bfloat16().cpu()
    return out


def _record(m, state, depth, edit, spec, positive, negative, latent, mask, seed, cfg, sampler, sigmas):
    """Sample one rendered picture or clip again with recording on and return what the fit needs from it."""
    rendered = latent["samples"]
    h3 = isinstance(m.model, comfy.model_base.MiniMaxH3)
    patch = spec["patch"](m.get_model_object("diffusion_model"))
    # an H3 latent frame covers FRAME_PER_TOKEN pixel frames in turn; a still is one frame
    frames = rendered.shape[2] if rendered.ndim == 5 else 1
    ends = list(accumulate(FRAME_PER_TOKEN[t % len(FRAME_PER_TOKEN)] for t in range(frames))) if frames > 1 else [1]
    masks = mask.reshape(-1, *mask.shape[-2:])
    if frames > 1 and len(masks) != ends[-1]:
        raise ValueError(f"The mask has {len(masks)} frames and the clip {ends[-1]}. Mask every frame of the decoded clip.")
    grid = torch.nn.functional.adaptive_avg_pool2d((masks[:ends[-1]] > 0.5).float(),
                                                   (math.ceil(rendered.shape[-2] / patch), math.ceil(rendered.shape[-1] / patch)))
    grid = torch.stack([grid[a:b].mean(0) for a, b in zip([0] + ends, ends)]).flatten().numpy()
    target, other = np.flatnonzero(grid > 0.5), np.flatnonzero(grid < 0.02)
    steps = len(sigmas) - 1
    rng = np.random.default_rng(seed)
    picks = [(rng.choice(target, min(PICKS, len(target)), replace=False), rng.choice(other, min(PICKS, len(other)), replace=False))
             for _ in range(steps)]
    device = m.load_device
    state.clear()
    state.update(h3=h3, image_first=spec["image_first"], mod_gate=None if isinstance(spec["gate"], str) else spec["gate"], act=spec["act"],
                 sigmas=sigmas.float().cpu().numpy(), n_img=len(grid), target=torch.from_numpy(target).to(device),
                 picks=[torch.from_numpy(np.concatenate(p).astype(np.int64)).to(device) for p in picks],
                 r=[[None] * steps for _ in range(depth)], gate={b: [None] * steps for b in edit}, h={b: [None] * steps for b in edit})

    # the render started from an empty latent: zeros in every stream
    zeros = comfy.sample.prepare_empty_noise(rendered)
    samples = comfy.sample.sample_custom(m, comfy.sample.prepare_noise(zeros, seed), cfg, sampler, sigmas, positive, negative, zeros,
                                         callback=latent_preview.prepare_callback(m, steps),
                                         disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=seed)
    if any(r is None for r in state["r"][0]):
        raise ValueError("The sampler skipped scheduled steps. Record with a sampler that evaluates each step once, such as er_sde or euler.")
    got, want = (samples.unbind()[0], rendered.unbind()[0]) if rendered.is_nested else (samples, rendered)
    diff = float((got - want).norm() / want.norm())
    if diff > 0.02:
        raise ValueError(f"Recording did not reproduce the rendered picture ({diff:.0%} apart). "
                         "Use the same model, seed, cfg, sampler and sigmas here as in the render.")

    n_text = min(TEXT_PICKS, state["txt"].stop - state["txt"].start)
    n_audio = min(TEXT_PICKS, state["audio"].stop - state["audio"].start) if state["audio"] is not None else 0
    out = dict(tokens=len(target),
               r=torch.stack([torch.stack(r) for r in state["r"]]).cpu(),
               gate=torch.stack([torch.stack(state["gate"][b]) for b in edit]).cpu(),
               h=torch.stack([torch.cat(state["h"][b]) for b in edit]),
               step=torch.from_numpy(np.repeat(np.arange(steps), [len(ti) + len(ni) + n_text + n_audio for ti, ni in picks])),
               kind=torch.from_numpy(np.concatenate([np.repeat([1, 0, 2, 3], [len(ti), len(ni), n_text, n_audio]) for ti, ni in picks])))
    state.clear()
    return out


class SliderRecordActivations(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SliderRecordActivations",
            display_name="Record Slider Activations",
            category="sliders",
            description="Renders an A/B pair again exactly as it was rendered and records the model's activations on the masked tokens. "
                        "Works with Krea 2, Qwen Image 2.1 and MOSS Image pictures and MiniMax H3 pictures or clips. "
                        "Wire in the same seed, cfg, sampler and sigmas as the render.",
            inputs=[
                io.Model.Input("model"),
                io.Conditioning.Input("positive_a"),
                io.Conditioning.Input("positive_b"),
                io.Conditioning.Input("negative"),
                io.Latent.Input("latent_a", tooltip="The rendered A picture or clip. It is rendered again identically while recording."),
                io.Latent.Input("latent_b", tooltip="The rendered B picture or clip."),
                io.Mask.Input("mask_a", tooltip="Where the concept is in the A picture, from SAM3 Detect for example. For a clip, one mask per frame."),
                io.Mask.Input("mask_b", tooltip="Where the concept is in the B picture or clip."),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff),
                io.Float.Input("cfg", default=1.0, min=0.0, max=100.0, step=0.1, round=0.01),
                io.Sampler.Input("sampler"),
                io.Sigmas.Input("sigmas"),
                io.String.Input("blocks", default="21", tooltip="Blocks to write the slider into: one block, or several to spread it. "
                                "Krea 2: 21, or 9,13,17,21 for changes of shape. MiniMax H3: 44. "
                                "Qwen Image 2.1: 10, or 10,15,19,24 for changes of shape. MOSS Image: 37."),
            ],
            outputs=[SliderActivations.Output(display_name="activations")],
        )

    @classmethod
    def execute(cls, model, positive_a, positive_b, negative, latent_a, latent_b, mask_a, mask_b, seed, cfg, sampler, sigmas, blocks) -> io.NodeOutput:
        spec = MODELS.get(type(model.model))
        if spec is None:
            raise ValueError("Record Slider Activations works with Krea 2, MiniMax H3, Qwen Image 2.1 and MOSS Image models only.")
        edit = sorted({int(b) for b in blocks.replace(",", " ").split()})
        m = model.clone()
        if isinstance(model.model, comfy.model_base.QwenImage21):
            # its prefix cache runs the text and the picture through the blocks in separate calls
            m.model_options["transformer_options"]["qwen_image21_cache"] = {"device": "off"}
        stack = f"diffusion_model.{spec['blocks']}"
        depth = len(m.get_model_object(stack))
        state = {}
        for i in range(depth):
            name = f"{stack}.{i}.forward"
            forward = m.get_model_object(name)
            m.add_object_patch(name, partial(_block, state, i, forward, inspect.signature(forward)))
        for b in edit:
            if isinstance(spec["gate"], str):
                name = f"{stack}.{b}.{spec['gate']}.forward"
                m.add_object_patch(name, partial(_mod, state, b, m.get_model_object(name)))
            name = f"{stack}.{b}.{spec['hidden']}.forward"
            m.add_object_patch(name, partial(_fused if spec["act"] else _down, state, b, m.get_model_object(name)))
        rec_a = _record(m, state, depth, edit, spec, positive_a, negative, latent_a, mask_a, seed, cfg, sampler, sigmas)
        rec_b = _record(m, state, depth, edit, spec, positive_b, negative, latent_b, mask_b, seed, cfg, sampler, sigmas)
        return io.NodeOutput(dict(blocks=edit, target=[f"{spec['blocks']}.{b}.{spec['target']}" for b in edit], a=rec_a, b=rec_b))


def _key(recs, e, steps, held, ridge):
    """u: ridge regression from MLP hidden values to 1 on masked patches, 0 on other patches and text, fit on the
    pairs before `held`. Returns u and how often it is right on the held-out pairs' patches."""
    device = comfy.model_management.get_torch_device()
    width = recs[0]["a"]["h"].shape[-1]
    comfy.model_management.free_memory(3 * width * width * 4, device)
    gram = torch.zeros(width, width, device=device)
    rhs = torch.zeros(width, device=device)
    when = torch.tensor(steps)
    for s in (side for p in recs[:held] for side in (p["a"], p["b"])):
        keep = torch.isin(s["step"], when)
        h = s["h"][e][keep].to(device, torch.float32)
        gram.addmm_(h.T, h)
        rhs.addmv_(h.T, (s["kind"][keep] == 1).to(device, torch.float32))
    gram.diagonal().add_(ridge * float(gram.diagonal().mean()))
    u = torch.linalg.solve(gram, rhs).cpu()
    if held == len(recs):
        return u, None
    score, kind = [], []
    for s in (side for p in recs[held:] for side in (p["a"], p["b"])):
        keep = torch.isin(s["step"], when)
        score.append(s["h"][e][keep].float() @ u)
        kind.append(s["kind"][keep])
    score, kind = torch.cat(score), torch.cat(kind)
    return u, float(((score > 0.5) == (kind == 1)).float().mean())


def _response(recs, e, steps, u):
    """How strongly the key fires on the A pictures' masked patches at each step."""
    out = []
    for t in steps:
        h = torch.cat([p["a"]["h"][e][(p["a"]["step"] == t) & (p["a"]["kind"] == 1)] for p in recs])
        out.append(float((h.float() @ u).mean()))
    return torch.tensor(out)[:, None]


def _span(steps):
    return f"{steps[0]}-{steps[-1]}" if steps == list(range(steps[0], steps[-1] + 1)) and len(steps) > 1 else ", ".join(map(str, steps))


def _shade(v):
    x = min(max((v - 0.1) / 0.85, 0.0), 1.0) * (len(RAMP) - 1)
    i = min(int(x), len(RAMP) - 2)
    return tuple(int(round(c)) for c in RAMP[i] + (RAMP[i + 1] - RAMP[i]) * (x - i))


def _map(agree, edit, pairs):
    """Blocks across, denoising steps down: where the pairs' A to B changes point the same way."""
    nb, ns = agree.shape
    cell, pitch, x0, y0 = 44, 48, 120, 150
    img = Image.new("RGB", (x0 + nb * pitch + 40, y0 + ns * pitch + 170), PAPER)
    d = ImageDraw.Draw(img)
    big, mid, small = (ImageFont.load_default(size=s) for s in (32, 22, 20))
    d.text((x0, 28), "Where the A to B change agrees across pairs", font=big, fill=INK)
    d.text((x0, 76), f"{pairs} pairs · mean cosine between each pair's change and the average change", font=mid, fill=MUTED)
    for b in range(nb):
        cx = x0 + b * pitch + cell / 2
        for t in range(ns):
            y = y0 + t * pitch
            d.rounded_rectangle((x0 + b * pitch, y, x0 + b * pitch + cell, y + cell), radius=4, fill=_shade(float(agree[b, t])))
        d.text((cx, y0 + ns * pitch + 14), str(b), font=small, fill=INK if b in edit else MUTED, anchor="mt")
        if b in edit:
            d.polygon([(cx - 9, y0 - 28), (cx + 9, y0 - 28), (cx, y0 - 12)], fill=INK)
    for t in range(ns):
        d.text((x0 - 16, y0 + t * pitch + cell / 2), str(t), font=small, fill=MUTED, anchor="rm")
    label = Image.new("RGB", (240, 30), PAPER)
    ImageDraw.Draw(label).text((120, 15), "denoising step", font=mid, fill=MUTED, anchor="mm")
    img.paste(label.rotate(90, expand=True), (24, y0 + ns * pitch // 2 - 120))
    d.text((x0 + nb * pitch / 2, y0 + ns * pitch + 50), "block", font=mid, fill=MUTED, anchor="mt")
    y = y0 + ns * pitch + 110
    d.text((x0, y + 14), "agreement", font=mid, fill=MUTED, anchor="lm")
    x = x0 + 130
    for v in (0.1, 0.3, 0.5, 0.7, 0.9):
        d.rounded_rectangle((x, y, x + 28, y + 28), radius=4, fill=_shade(v))
        d.text((x + 38, y + 14), f"{v:.1f}", font=mid, fill=INK, anchor="lm")
        x += 100
    x += 40
    d.polygon([(x, y + 6), (x + 18, y + 6), (x + 9, y + 22)], fill=INK)
    d.text((x + 30, y + 14), "edited block", font=mid, fill=INK, anchor="lm")
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255)[None]


class SliderBuildLoRA(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SliderBuildLoRA",
            display_name="Build Slider LoRA",
            category="sliders",
            is_input_list=True,
            description="Fits a rank-1 slider LoRA from all recorded pairs: the A to B change, written where a key finds the masked concept. "
                        "Several recorded blocks spread the change over them.",
            inputs=[
                SliderActivations.Input("activations"),
                io.Float.Input("min_agreement", default=0.3, min=-1.0, max=1.0, step=0.05, advanced=True,
                               tooltip="Steps whose A to B change agrees across pairs at least this much are fitted; the best step when none does."),
                io.Float.Input("ridge", default=0.01, min=0.0, max=10.0, step=0.001, advanced=True,
                               tooltip="Regularisation of the key, relative to the hidden values' scale."),
            ],
            outputs=[
                LoraModel.Output(display_name="lora"),
                io.String.Output(display_name="report"),
                io.Image.Output(display_name="map"),
            ],
        )

    @classmethod
    def execute(cls, activations, min_agreement, ridge) -> io.NodeOutput:
        recs, min_agreement, ridge = activations, min_agreement[0], ridge[0]
        edit = recs[0]["blocks"]
        good = [p for p in recs if min(p["a"]["tokens"], p["b"]["tokens"]) >= MIN_PATCHES]
        if len(good) < 2:
            raise ValueError(f"Only {len(good)} of {len(recs)} pairs have {MIN_PATCHES} or more masked patches in both pictures. Check the mask.")
        d = torch.stack([p["b"]["r"] - p["a"]["r"] for p in good])
        change = d.mean(0)
        agree = torch.nn.functional.cosine_similarity(d, change[None], dim=-1).mean(0)
        held = len(recs) - len(recs) // 6
        lines = [f"{len(good)} of {len(recs)} pairs used" + (f"; {len(recs) - len(good)} had under {MIN_PATCHES} masked patches in a picture" if len(good) < len(recs) else "")]
        lora, prev = {}, None
        for e, b in enumerate(edit):
            steps = [t for t in range(agree.shape[1]) if agree[b, t] >= min_agreement] or [int(agree[b].argmax())]
            u, accuracy = _key(recs, e, steps, held, ridge)
            gate = torch.stack([p["a"]["gate"][e] for p in good]).mean(0)[steps]
            inc = change[b, steps] - (change[prev, steps] if prev is not None else 0)
            # one block takes the whole change; several each take their increment, scaled by how strongly their key fires
            a = _response(recs, e, steps, u) if len(edit) > 1 else torch.ones(len(steps), 1)
            v = (a * gate * inc).sum(0) / (a * a * gate * gate).sum(0).clamp(min=1e-4)
            key = f"diffusion_model.{recs[0]['target'][e]}"
            lora[f"{key}.lora_up.weight"] = v[:, None].contiguous()
            lora[f"{key}.lora_down.weight"] = u[None].contiguous()
            scored = f"key right on {accuracy:.0%} of held-out patches" if accuracy is not None else "key not scored (too few pairs to hold any out)"
            lines.append(f"block {b}: steps {_span(steps)} · agreement {' '.join(f'{float(agree[b, t]):.2f}' for t in range(agree.shape[1]))} · "
                         f"{scored} · write size {float(v.norm()):.0f}")
            prev = b
        return io.NodeOutput(lora, "\n".join(lines), _map(agree, edit, len(good)))


class ComputedSlidersExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [SliderPromptPairs, SliderRecordActivations, SliderBuildLoRA]


async def comfy_entrypoint() -> ComputedSlidersExtension:
    return ComputedSlidersExtension()
