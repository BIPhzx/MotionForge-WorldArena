"""Backend-safe checkpoint logger for full-parameter fine-tuning.

The vendored ``diffsynth.trainers.utils.ModelLogger`` calls
``accelerator.get_state_dict(model)`` *inside* an ``if accelerator.is_main_process``
guard (utils.py:510). That is fine for DDP / ZeRO-2 (every rank holds a full
parameter replica, so the gather is local), but **deadlocks under DeepSpeed
ZeRO-3**: there ``get_state_dict`` runs a collective all-gather
(``_zero3_consolidated_16bit_state_dict``) that *every* rank must enter — if only
rank 0 calls it, the others never reach the matching collective and training hangs.

``FullStateModelLogger`` moves the gather *outside* the rank guard (all ranks call
``get_state_dict``; only rank 0 filters + writes), which is correct for DDP,
ZeRO-2 and ZeRO-3 alike. Behaviour for the existing LoRA runs is unchanged — the
same trainable-only, prefix-stripped safetensors is written by rank 0.

For full-FT this exports the *whole* DiT (every param has ``requires_grad`` when
``trainable_models=dit``), prefix-stripped via ``remove_prefix_in_ckpt`` so the
keys match ``pipe.dit`` — i.e. a drop-in replacement loadable by
``motionforge.models.pipeline.build_pipeline(full_dit_ckpt=...)``.
"""

import os

from diffsynth.trainers.utils import ModelLogger


class FullStateModelLogger(ModelLogger):
    """ModelLogger whose save is safe under DDP / ZeRO-2 / ZeRO-3.

    ``on_step_end`` / ``on_training_end`` are inherited (they call
    ``self.save_model``); ``save_model`` and ``on_epoch_end`` are overridden to
    gather the state dict on *all* ranks before rank 0 writes.

    ``full_dit_state``: export the *whole* DiT (all params under
    ``remove_prefix_in_ckpt``), not just the trainable ones. Required for
    partial-freeze full-FT (``--freeze_dit_except``) — otherwise the frozen
    tensors are dropped and the checkpoint isn't a loadable DiT. For plain LoRA
    keep it False (write the trainable-only adapter).
    """

    def __init__(self, *args, full_dit_state=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.full_dit_state = full_dit_state

    def _export_full_dit(self, state_dict):
        prefix = self.remove_prefix_in_ckpt or "pipe.dit."
        return {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}

    def _gather_and_save(self, accelerator, model, file_name):
        accelerator.wait_for_everyone()
        # Collective on every rank (required for ZeRO-3; a no-op gather for
        # DDP/ZeRO-2). Must NOT be guarded by is_main_process.
        state_dict = accelerator.get_state_dict(model)
        if accelerator.is_main_process:
            if self.full_dit_state:
                state_dict = self._export_full_dit(state_dict)
            else:
                state_dict = accelerator.unwrap_model(model).export_trainable_state_dict(
                    state_dict, remove_prefix=self.remove_prefix_in_ckpt
                )
            state_dict = self.state_dict_converter(state_dict)
            os.makedirs(self.output_path, exist_ok=True)
            path = os.path.join(self.output_path, file_name)
            accelerator.save(state_dict, path, safe_serialization=True)
            print(f"[ckpt] saved {path} ({len(state_dict)} tensors)", flush=True)
        accelerator.wait_for_everyone()

    def save_model(self, accelerator, model, file_name):
        self._gather_and_save(accelerator, model, file_name)

    def on_epoch_end(self, accelerator, model, epoch_id):
        self._gather_and_save(accelerator, model, f"epoch-{epoch_id}.safetensors")
