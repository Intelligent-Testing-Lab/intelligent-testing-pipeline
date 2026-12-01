import os
import tempfile
from pathlib import Path

import openai
from omegaconf import DictConfig

from stage import Stage
from utils import ensure_video


class PromptStage(Stage):
    """Caption the RGB input with a local vision-LLM and write ``prompt.txt``.

    Prompt generation is toggled by ``generate`` in the stage config:
    - ``generate: false`` -- skip the LLM entirely and write ``generic_prompt``.
    - ``generate: true``  -- call the LLM; on any failure (endpoint down,
      model error) it still falls back to the generic prompt so the
      downstream pipeline can proceed.
    """

    def __init__(self, config: DictConfig) -> None:
        super().__init__(config, stage="prompt")

    def _run(self) -> None:
        self._run_per_item(self._run_item)

    def _run_item(self) -> None:
        cfg = self.config.stage
        out = Path(self.config.run.prompt_output)
        out.parent.mkdir(parents=True, exist_ok=True)

        if not cfg.generate:
            prompt = cfg.generic_prompt
            out.write_text(prompt)
            self.logger.info(
                "Prompt generation disabled; wrote generic prompt (%d chars) to %s", len(prompt), out
            )
            return

        rgb_src = str(self.config.run.rgb_input)

        # The vision LLM consumes a video file; if the configured source is an image
        # sequence, materialise a short mp4 for it and clean it up afterwards.
        tmp_video = None
        if Path(rgb_src).is_dir():
            fd, tmp_video = tempfile.mkstemp(suffix=".mp4", prefix="prompt_rgb_")
            os.close(fd)
            video_input = ensure_video(rgb_src, tmp_video, fps=float(self.config.view.fps))
        else:
            video_input = rgb_src

        client = openai.OpenAI(
            api_key=cfg.api_key,
            base_url=cfg.base_url,
            timeout=cfg.timeout,
        )
        try:
            prompt = self._generate_prompt(client, video_input, cfg)
        except Exception as e:  # noqa: BLE001 - fall back to the generic prompt
            self.logger.warning("Prompt generation failed (%s); using generic prompt", e)
            prompt = cfg.generic_prompt
        finally:
            if tmp_video is not None:
                try:
                    os.unlink(tmp_video)
                except OSError:
                    pass

        out.write_text(prompt)
        self.logger.info("Wrote prompt (%d chars) to %s", len(prompt), out)

    @staticmethod
    def _generate_prompt(client: "openai.OpenAI", video_input: Path, cfg: DictConfig) -> str:
        resp = client.chat.completions.create(
            model=cfg.model,
            messages=[
                {"role": "system", "content": cfg.system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": cfg.user_text},
                        {"type": "video_url", "video_url": {"url": f"file://{video_input}"}},
                    ],
                },
            ],
            max_tokens=cfg.max_tokens,
            temperature=cfg.temperature,
        )
        return resp.choices[0].message.content

    def verify_completion(self) -> bool:
        def _ok() -> bool:
            out = Path(self.config.run.prompt_output)
            return out.exists() and out.stat().st_size > 0

        return self._verify_per_item(_ok)
