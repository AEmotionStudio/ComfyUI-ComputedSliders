# comfyui-computed-sliders

Slider LoRAs for Krea 2 and MiniMax H3, computed from the model's activations instead of trained.

Render prompt pairs that differ by one word ("dark brown hair" / "blonde hair") with the same seed, mask the
concept with SAM3, record what changes inside the model on the masked tokens, and write that change into a
rank-1 LoRA on the output layer of a block's MLP (`blocks.N.mlp.down` on Krea 2, `blocks.N.mlp.fc2` on H3). The
LoRA strength is the slider: positive moves toward B, negative toward A.

- **v**, the write: the average B − A change of the masked tokens' residual stream, divided by the block's MLP gate.
- **u**, the key: a ridge regression from the MLP's hidden values that answers 1 on masked tokens and 0 elsewhere,
  text and sound included, so the edit lands on the concept and leaves the rest alone.

## Nodes

- **Slider Prompt Pairs**: templates with `{x}`, one per line, and two words. Outputs the A and B prompt lists and
  one seed per template (seed + i).
- **Record Slider Activations**: for each pair, renders A and B again exactly as they were rendered, recording on
  the way. On H3 a pair can be two stills or two clips; a clip needs one mask per decoded frame. It stops with an
  error if the result differs from the rendered latent, which means the seed, cfg, sampler or sigmas differ from
  the render.
- **Build Slider LoRA**: fits the LoRA from all pairs. Outputs a `LORA_MODEL` for the stock **Load LoRA Model**
  and **Save LoRA Weights** nodes, a short report, and a map of where the A → B change agrees across pairs, by
  block and denoising step.

## Example workflows

- `example_workflows/krea2_hair_slider.json` builds the hair lightness slider from 24 templates (dark brown →
  blonde, SAM3 "hair", er_sde and beta57 at 8 steps, cfg 1, 1024²), then renders a held-out prompt at strengths
  −2 to +3. It needs Krea 2 (`kromaKrea2_opd`), its text encoder and `qwen_image_vae`. The **Conditioning Krea2
  Rebalance** nodes come from ComfyUI-ConditioningKrea2Rebalance; bypass them if you don't use it.
- `example_workflows/minimax_h3_hair_slider.json` builds the same slider on MiniMax H3 from 1600² stills (er_sde
  and beta57 at 4 steps, cfg 1, block 44). A **String Replace** node puts each prompt into H3's prompt layout. SAM3
  gets the pictures scaled to 1008², the size it detects at, which keeps its masks small enough to run next to H3
  on a 12 GB card. It needs an H3 model (tested with `10Eros_Max_h3_raw_beta7_int8`),
  `qwen3vl_32b_minimax_h3_nvfp4_awq` and `minimax_h3_video_vae_int8_convrot`.

Both need `sam3.1_multiplex_fp16` and RES4LYF for the beta57 scheduler.

For a new slider, change the two words, the templates and the SAM3 prompt. On Krea 2, blocks `21` gives a one-block
slider, the cleanest for colour and light, and `9,13,17,21` spreads the edit over four blocks, which helps
concepts that add shape, such as a beard, at some cost in cleanliness. On H3, start with `44`.

## MiniMax H3

Tested on `10Eros_Max_h3_raw_beta7_int8` with hair, beard and a colour grade, each graded on held-out stills and
clips against a random LoRA of the same size.

- **Block 44 of 50.** Of blocks 16, 23, 30, 37 and 44, block 44 moved hair furthest for the least change elsewhere,
  whether built from stills or clips.
- **Build from clips for video.** A slider built from stills works on stills, but on clips it hazes the frame and
  changes the sound: a still has only a few audio tokens, so the key never learns to leave the sound alone. Built
  from 124-frame clips, the hair slider works on both and changes the sound a third as much.
- **Global edits are strong.** A colour-grade slider gives the full cool → warm change at strength 1 and floods
  the frame with colour from ±2. Use it at about ±0.5.
- **Shape stays hard.** A beard slider spread over four blocks (`16,23,30,37` or `23,30,37,44`) adds stubble and
  scalp hair rather than a beard, as on Krea 2.
- **Loading.** The usual loaders merge the slider into int8 weights with stochastic rounding. That moved the hair
  as far as bypass mode did, with pictures about 4/255 apart.
- **RAM.** A queue keeps every decoded clip and its masks, about 1.8 GB per pair at 864×480 and 124 frames, so 24
  pairs need about 43 GB. The example builds from stills for that reason.

## Cost

On a 12 GB card:

- Krea 2 at 1024²: about 11 s per render and 12 s per recording, so 20–25 minutes for 24 pairs.
- H3 stills at 1600²: about 10 s per render, 5 s to decode and mask, and 20 s per recorded pair, so about 25
  minutes for 24 pairs.
- H3 clips at 864×480 and 124 frames: about 35 s per render, 70 s to decode and mask, and 70 s per recorded
  pair, so about 2 hours for 24 pairs.

The records stay in ComfyUI's cache, so changing a fit setting refits in seconds. For 24 pairs they take about
1.4 GB of RAM per edit block on Krea 2 and 0.75 GB on H3.

## Limits

- Krea 2 and MiniMax H3 only. H3 was tested at cfg 1.
- Text-to-image and text-to-video renders: the recorder starts from an empty latent.
- Samplers that evaluate each step once, such as er_sde or euler.
- **Save LoRA Weights** writes to `output/loras`; move the file to `models/loras` to use it with the usual LoRA loader.
