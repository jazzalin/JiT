import math
import sys
import time
import os
import shutil
import json

import torch
import torchvision
from torch.utils.data import default_collate
import numpy as np
import cv2

import util.misc as misc
import util.lr_sched as lr_sched
from photocast_dataloader import prepare_inputs, frames_to_float
import torch_fidelity
import copy


def host_memory_gb():
    """Proportional set size (shared pages split between processes) of this process and its dataloader workers, in GB"""
    try:
        import psutil
        procs = [psutil.Process()]
        procs += procs[0].children(recursive=True)
        total = 0
        for p in procs:
            try:
                total += p.memory_full_info().pss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return total / 1e9
    except ImportError:
        return float('nan')


def train_one_epoch(model, model_without_ddp, data_loader, optimizer, device, epoch, log_writer=None, args=None):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20

    optimizer.zero_grad()

    if log_writer is not None:
        print('W&B run dir: {}'.format(log_writer.log_dir))

    # time per step and time spent waiting for the data loader (main process), for the W&B epoch summary
    epoch_start = step_end = time.time()
    data_wait = 0.0
    for data_iter_step, batch in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        data_wait += time.time() - step_end
        # (I0, It, It_prev, w0, wt, wt_prev, angle_mask, view_mask[, Iref, ref_age])
        tensors = [t.to(device, non_blocking=True) for t in (*batch["tensors"], *batch.get("reference", ()))]
        tensors = prepare_inputs(tensors)  # compact samples: uint8 frames to [-1, 1], single-row masks expanded
        lead = batch["lead"].to(device, non_blocking=True)  # It - I0 in hours (used by --lead_input models)
        # per iteration (instead of per epoch) lr scheduler
        lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            loss = model(*tensors, lead=lead)

        loss_value = loss.item()
        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        torch.cuda.synchronize()

        model_without_ddp.update_ema()

        metric_logger.update(loss=loss_value)
        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(lr=lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)

        step_end = time.time()

        if log_writer is not None and data_iter_step % args.log_freq == 0:
            # x-axis: fractional epoch
            host_mem = host_memory_gb()
            metric_logger.update(host_mem_gb=host_mem)
            log_writer.log({'train/loss': loss_value_reduce, 'train/lr': lr, 'train/host_mem_gb': host_mem},
                           epoch + data_iter_step / len(data_loader))

    if log_writer is not None:
        # epoch averages (main process), plotted at the end of the epoch
        steps = max(len(data_loader), 1)
        log_writer.log({'train/loss_epoch': metric_logger.meters['loss'].global_avg,
                        'train/sec_per_step': (time.time() - epoch_start) / steps,
                        'train/data_wait_fraction': data_wait / max(time.time() - epoch_start, 1e-9)}, epoch + 1)


def load_preview_sample(dataset, index, seed):
    """Loads a dataset sample with a fixed random crop, without touching the global RNG"""
    with torch.random.fork_rng():
        torch.manual_seed(seed + index)
        return dataset[index]


def evaluate(model_without_ddp, dataset, args, epoch, batch_size=64, log_writer=None):

    model_without_ddp.eval()
    world_size = misc.get_world_size()
    local_rank = misc.get_rank()
    num_steps = math.ceil(args.num_images / (batch_size * world_size))

    # Construct the folder name for saving generated images.
    img_size = args.img_size if isinstance(args.img_size, int) else 'x'.join(map(str, args.img_size))
    save_folder = os.path.join(
        args.output_dir,
        "{}-steps{}-cfg{}-image{}-res{}-ema{}-epoch{:03d}".format(
            model_without_ddp.method, model_without_ddp.steps, model_without_ddp.cfg_scale, args.num_images, img_size,
            args.sample_ema, epoch
        )
    )
    print("Save to:", save_folder)
    if misc.get_rank() == 0 and not os.path.exists(save_folder):
        os.makedirs(save_folder)

    # switch to the ema params selected by --sample_ema ("none" keeps the raw weights)
    model_state_dict = copy.deepcopy(model_without_ddp.state_dict())
    if args.sample_ema != "none":
        ema_params = model_without_ddp.ema_params1 if args.sample_ema == "1" else model_without_ddp.ema_params2
        ema_state_dict = copy.deepcopy(model_without_ddp.state_dict())
        for i, (name, _value) in enumerate(model_without_ddp.named_parameters()):
            assert name in ema_state_dict
            ema_state_dict[name] = ema_params[i]
        print("Switch to ema{}".format(args.sample_ema))
        model_without_ddp.load_state_dict(ema_state_dict)

    # fixed preview samples (same seed every epoch) so forecasts are comparable across epochs
    preview_idx = np.random.default_rng(args.seed).choice(len(dataset), min(args.num_images, len(dataset)), replace=False)
    preview_idx = np.hstack([preview_idx, np.zeros(world_size * batch_size * num_steps, dtype=int)])
    if misc.is_main_process():
        with open(save_folder + "-preview.json", "w") as f:
            previews = [dataset[int(k)] for k in preview_idx[:min(args.grid_size, args.num_images)]]
            json.dump([{"view": p["view"], "datetimes": p["datetimes"], "reference": p.get("reference_time"),
                        "i0_stale_h": int(p.get("i0_stale_h", 0))} for p in previews], f, indent=2)

    grid_images = []
    for i in range(num_steps):
        print("Generation step {}/{}".format(i, num_steps))

        start_idx = world_size * batch_size * i + local_rank * batch_size
        end_idx = start_idx + batch_size
        samples = [load_preview_sample(dataset, int(k), args.seed) for k in preview_idx[start_idx:end_idx]]

        # samples of different sizes (native field of view panoramas) are generated in groups of one size
        groups = {}
        for j, s in enumerate(samples):
            groups.setdefault(tuple(s["tensors"][0].shape), []).append(j)
        sampled_images = [None] * len(samples)
        for g, members in enumerate(groups.values()):
            batch = default_collate([samples[j] for j in members])
            tensors = prepare_inputs([t.cuda() for t in (*batch["tensors"], *batch.get("reference", ()))])
            I0, It, It_prev, w0, wt, wt_prev, angle_mask, view_mask = tensors[:8]
            reference = tensors[8:]  # (Iref, ref_age) for reference models
            lead = batch["lead"].cuda()
            # fixed noise per batch so samples are comparable across epochs; fork_rng leaves the training RNG untouched
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(args.seed + world_size * i + local_rank + 1000003 * g)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    x = model_without_ddp.generate(I0, It_prev, w0, wt, wt_prev, angle_mask, view_mask, *reference, lead=lead)
            # denormalize images
            x = ((x.float() + 1) / 2).detach().cpu()
            for j, img in zip(members, x):
                sampled_images[j] = img

        torch.distributed.barrier()

        # distributed save images
        for b_id in range(len(samples)):
            img_id = i * batch_size * world_size + local_rank * batch_size + b_id
            if img_id >= args.num_images:
                break
            if b_id + i * batch_size * world_size < args.grid_size:
                # one grid row per sample: [Iref |] It_prev | I0 | It (ground truth) | It (forecast)
                I0, It, It_prev = samples[b_id]["tensors"][:3]
                frames = (It_prev, I0, It)
                if "reference" in samples[b_id]:
                    frames = (samples[b_id]["reference"][0],) + frames
                nrow = len(frames) + 1
                for frame in frames:
                    grid_images.append(((frames_to_float(frame).float() + 1) / 2).clamp(0, 1))
                grid_images.append(sampled_images[b_id].clamp(0, 1))
            gen_img = np.round(np.clip(sampled_images[b_id].numpy().transpose([1, 2, 0]) * 255, 0, 255))
            gen_img = gen_img.astype(np.uint8)[:, :, ::-1]
            cv2.imwrite(os.path.join(save_folder, '{}.png'.format(str(img_id).zfill(5))), gen_img)

    torch.distributed.barrier()

    # back to no ema
    print("Switch back from ema")
    model_without_ddp.load_state_dict(model_state_dict)

    # sample grid from rank 0, saved next to the image folder so it survives the FID cleanup
    if misc.is_main_process() and len(grid_images) > 0:
        # square crops: one row per sample; panoramas are wide, so their four frames are stacked vertically
        # (padded with white to the widest panorama when widths differ)
        panorama = any(g.shape[-1] > g.shape[-2] for g in grid_images)
        max_w = max(g.shape[-1] for g in grid_images)
        grid_images = [torch.nn.functional.pad(g, (0, max_w - g.shape[-1]), value=1.0) for g in grid_images]
        grid = torchvision.utils.make_grid(grid_images, nrow=1 if panorama else nrow, padding=2)
        torchvision.utils.save_image(grid, save_folder + "-grid.png")
        if log_writer is not None:
            # plotted at the end of the epoch whose weights generated it
            log_writer.add_image('samples', grid, epoch + 1,
                                 caption='rows per sample: ' + ('Iref, ' if nrow == 5 else '') + 'It_prev, I0, It (truth), forecast')

    # compute FID and IS
    if log_writer is not None and not args.skip_fid:
        if args.img_size == 256:
            fid_statistics_file = 'fid_stats/jit_in256_stats.npz'
        elif args.img_size == 512:
            fid_statistics_file = 'fid_stats/jit_in512_stats.npz'
        else:
            raise NotImplementedError
        metrics_dict = torch_fidelity.calculate_metrics(
            input1=save_folder,
            input2=None,
            fid_statistics_file=fid_statistics_file,
            cuda=True,
            isc=True,
            fid=True,
            kid=False,
            prc=False,
            verbose=False,
        )
        fid = metrics_dict['frechet_inception_distance']
        inception_score = metrics_dict['inception_score_mean']
        postfix = "_cfg{}_res{}".format(model_without_ddp.cfg_scale, args.img_size)
        log_writer.log({'eval/fid{}'.format(postfix): fid, 'eval/is{}'.format(postfix): inception_score}, epoch + 1)
        print("FID: {:.4f}, Inception Score: {:.4f}".format(fid, inception_score))
        shutil.rmtree(save_folder)

    torch.distributed.barrier()
