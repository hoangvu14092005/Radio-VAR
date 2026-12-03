"""Run the pinned Infinity trainer and export full weights after the last epoch."""
from functools import wraps
import os
from pathlib import Path

import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, StateDictType

import train as upstream
from infinity.utils import arg_util, dist


def main():
    model_output = Path(os.environ.pop("KMBC_FULL_MODEL_OUTPUT"))
    upstream_epoch = upstream.train_one_ep

    @wraps(upstream_epoch)
    def train_epoch(*args, **kwargs):
        metrics, timing = upstream_epoch(*args, **kwargs)
        trainer, config = kwargs["trainer"], kwargs["args"]
        if kwargs["ep"] + 1 == config.ep:
            if not torch.isfinite(torch.tensor(metrics["Lm"])):
                raise FloatingPointError("Native trainer reported nonfinite final loss")
            # FSDP collection is collective. Only rank zero writes the full weights.
            from trainer import fullstate_save_policy
            with FSDP.state_dict_type(trainer.gpt, StateDictType.FULL_STATE_DICT, fullstate_save_policy):
                model = trainer.gpt.state_dict()
            if dist.is_master():
                if not model:
                    raise RuntimeError("Upstream trainer did not export predictor weights")
                part = model_output.with_suffix(".part")
                torch.save(model, part)
                part.replace(model_output)
        return metrics, timing

    upstream.train_one_ep = train_epoch
    try:
        upstream.main_train(arg_util.init_dist_and_get_args())
        dist.barrier()
    finally:
        dist.finalize()


if __name__ == "__main__":
    main()
