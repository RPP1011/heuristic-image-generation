"""Independent visual reference, isolated from the non-neural model."""
import json
from pathlib import Path
from time import perf_counter

import torch
from diffusers import SanaSprintPipeline
from PIL import Image
from examples import PROMPTS, CHALLENGES


def main():
    dst = Path('runs/reference')
    dst.mkdir(parents=True, exist_ok=True)
    pipe = SanaSprintPipeline.from_pretrained('sprint-weight', torch_dtype=torch.bfloat16,
                                                local_files_only=True)
    pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    elapsed = []
    sheet = Image.new('RGB', (352*3, 352*4))
    for i, prompt in enumerate(PROMPTS+CHALLENGES):
        torch.cuda.synchronize()
        start = perf_counter()
        image = pipe(prompt=prompt, num_inference_steps=1, intermediate_timesteps=None, height=1024, width=1024,
                     generator=torch.Generator('cuda').manual_seed(331+i)).images[0]
        torch.cuda.synchronize()
        elapsed.append(perf_counter()-start)
        print(i, prompt, elapsed[-1], flush=True)
        image.save(dst/f'{i}.png')
        sheet.paste(image.resize((352, 352), Image.Resampling.LANCZOS), (352*(i%3), 352*(i//3)))
    sheet.save('sprint.jpg', quality=94)
    Path('reference.json').write_text(json.dumps(dict(prompts=PROMPTS+CHALLENGES, times=elapsed,
                                                       peak_bytes=torch.cuda.max_memory_allocated())))


if __name__ == '__main__':
    main()
