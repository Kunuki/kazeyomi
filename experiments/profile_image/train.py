"""Profile -> image pilot (Stage 2): train the 64 px diffusion U-Net from scratch on face-and-hair crops, conditioned on the profile.

Two models in one process, so they see the same data, the same schedule and the same data refreshes:
  main      conditioned on the character's own profile;
  shuffled  the same, with the 26-facet profiles permuted across the training characters (presentation and picture kind kept):
            the chance reference. It takes one step for every --shuffled-every main steps and stops at --shuffled-max-steps, so
            the read-out compares the two at equal steps.
Conditioning vector (30): the 26 signed facet values (fused locked result, high pole minus low pole; lewdness and flirtation left
out), presentation (female / male, one-hot) and picture kind (official art / screenshot, one-hot). The loli / shota result is not an
input. The profile is dropped (zeros, flag 0) for 12% of the examples (classifier-free guidance), presentation and kind for 5%.
Training: rectified flow (model.py), AdamW, warm-up then constant learning rate, EMA of the weights, random horizontal flips only.
Train split only; the validation split gives a fixed-noise validation loss; the test franchises are never read (their profiles
are used only as sampling inputs for the monitoring sheets).

Resumable: run/ckpt.pt is written every --ckpt-minutes (atomically); the same command continues. A file run/STOP (or SIGTERM)
makes it save and exit. --hours caps the total wall time over all resumes. New crop shards (crops.py run again) are picked up
at the next checkpoint. Sheets every --sample-minutes: run/samples/<model>_step<N>.png; EMA snapshots of each model every
--snapshot-every of its own steps: run/ema/<model>_step<N>.pt (the read-out compares main and shuffled at a common step).

usage: nohup caffeinate -i -s uv run python -u experiments/profile_image/train.py --run run > data/logs/profile_image_train.log 2>&1 &
       throughput test: ... train.py --run bench --hours 1 --no-shuffled
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402

import crops as CR  # noqa: E402
import model as M  # noqa: E402

ROOT = CR.ROOT
LABELS = ROOT / "results" / "dataset_v1" / "labels.parquet"
CHARACTERS = ROOT / "results" / "dataset_v1" / "characters.parquet"
OUT = CR.OUT
SEED = 20261201
SHEET_FACETS = ("cheerfulness", "warmth", "temper", "maturity")  # single-pole pairs on the monitoring sheets


def log(msg: str, *args) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg % args if args else msg, flush=True)


# ----------------------------------------------------------------------------- conditioning


def cond_facets(labels: pl.DataFrame) -> list[str]:
    facets = [c[len("fused_"):-len("_high")] for c in labels.columns if c.startswith("fused_") and c.endswith("_high")]
    return [f for f in facets if f not in M.EXCLUDED_FACETS]


def profiles(labels: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(character ids, 26-facet signed profiles in [-1, 1], facet names) from the locked fused poles."""
    fs = cond_facets(labels)
    P = np.stack([(labels[f"fused_{f}_high"] - labels[f"fused_{f}_low"]).to_numpy() for f in fs], 1).astype(np.float32)
    return labels["character_id"].to_numpy(), P, fs


def build_cond(meta: pl.DataFrame, cids: np.ndarray, P: np.ndarray, presentation: dict[int, str], perm: dict[int, int] | None = None) -> np.ndarray:
    """(n x 30) conditioning per crop: profile (of the character, or of perm[character] for the shuffled model), presentation and
    kind of the crop's own character / picture."""
    pos = {c: i for i, c in enumerate(cids)}
    owner = meta["character_id"].to_list()
    src = [perm.get(c, c) if perm else c for c in owner]
    prof = P[[pos[c] for c in src]]
    pres = np.array([[1.0, 0.0] if presentation.get(c) == "female" else [0.0, 1.0] for c in owner], dtype=np.float32)
    kind = np.array([[1.0, 0.0] if k == "official_art" else [0.0, 1.0] for k in meta["kind"].to_list()], dtype=np.float32)
    return np.hstack([prof, pres, kind]).astype(np.float32)


def shuffle_map(chars: pl.DataFrame, seed: int = SEED) -> dict[int, int]:
    """Profiles permuted across all training characters (fixed, so it does not change when data is added)."""
    tr = np.sort(chars.filter(pl.col("split") == "train")["character_id"].to_numpy())
    rng = np.random.default_rng(seed)
    return dict(zip(tr.tolist(), rng.permutation(tr).tolist()))


def sheet_conditions(labels: pl.DataFrame, chars: pl.DataFrame, n_chars: int = 8) -> tuple[np.ndarray, list[str], list[int]]:
    """Fixed sampling inputs for the monitoring sheets: 8 test characters' profiles (each with its presentation, official art) and
    single-pole pairs (all other facets 0) for SHEET_FACETS, female and male. Returns (cond, captions, noise group): the +1 and
    -1 of a pair share their noise, so the pair differs only in that facet."""
    cids, P, fs = profiles(labels)
    have = set()
    for p in sorted(CR.CROPS.glob("meta_*.parquet")):
        have.update(pl.read_parquet(p).filter(pl.col("split") == "test")["character_id"].to_list())
    test = chars.filter(pl.col("character_id").is_in(list(have))).sort("character_id")
    pick = test.sample(min(n_chars, test.height), seed=SEED)
    pos = {c: i for i, c in enumerate(cids)}
    conds, caps, groups = [], [], []
    for c, name, pres in pick.select("character_id", "name", "presentation").iter_rows():
        conds.append(np.concatenate([P[pos[c]], [1.0, 0.0] if pres == "female" else [0.0, 1.0], [1.0, 0.0]]))
        caps.append(f"{name} ({pres[0]})")
        groups.append(len(groups))
    g0 = len(groups)
    for i, f in enumerate(SHEET_FACETS):
        for j, pres in enumerate(("female", "male")):
            for sign in (1.0, -1.0):
                v = np.zeros(len(fs), np.float32)
                v[fs.index(f)] = sign
                conds.append(np.concatenate([v, [1.0, 0.0] if pres == "female" else [0.0, 1.0], [1.0, 0.0]]))
                caps.append(f"{f}{'+' if sign > 0 else '-'} ({pres[0]})")
                groups.append(g0 + 2 * i + j)
    return np.stack(conds).astype(np.float32), caps, groups


# ----------------------------------------------------------------------------- training state


class Trainer:
    def __init__(self, cfg: dict, dev: str):
        self.cfg, self.dev = cfg, dev
        self.net = M.UNet(30, ch=cfg["ch"], ch_mult=tuple(cfg["ch_mult"]), dropout=cfg["dropout"]).to(dev)
        self.ema = M.UNet(30, ch=cfg["ch"], ch_mult=tuple(cfg["ch_mult"]), dropout=cfg["dropout"]).to(dev)
        self.ema.load_state_dict(self.net.state_dict())
        self.ema.eval().requires_grad_(False)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"], betas=(0.9, 0.99))
        self.ema_params, self.net_params = list(self.ema.parameters()), list(self.net.parameters())
        self.step = 0
        self.loss_sum, self.loss_n = 0.0, 0

    def lr_at(self, step: int) -> float:
        return self.cfg["lr"] * min(1.0, (step + 1) / self.cfg["warmup"])

    def train_step(self, x0: torch.Tensor, cond: torch.Tensor, gen: torch.Generator) -> float:
        n = x0.shape[0]
        has = (torch.rand(n, device=self.dev, generator=gen) >= self.cfg["p_drop_profile"]).float()
        keep_nuis = (torch.rand(n, device=self.dev, generator=gen) >= self.cfg["p_drop_nuisance"]).float()
        c = cond.clone()
        c[:, :-4] = c[:, :-4] * has[:, None]
        c[:, -4:] = c[:, -4:] * keep_nuis[:, None]
        for g in self.opt.param_groups:
            g["lr"] = self.lr_at(self.step)
        with torch.autocast(self.dev, dtype=torch.bfloat16, enabled=self.cfg["amp"] and self.dev == "mps"):  # bf16: no loss scaling needed
            loss = M.flow_loss(self.net, x0, c, has, gen)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        self.opt.step()
        with torch.no_grad():
            d = self.cfg["ema"] if self.step >= self.cfg["warmup"] else 0.99
            torch._foreach_lerp_(self.ema_params, self.net_params, 1 - d)
        self.step += 1
        self.loss_sum = self.loss_sum + loss.detach()  # stays on the device: no sync per step
        self.loss_n += 1
        return loss.detach()

    def state(self) -> dict:
        return {"net": self.net.state_dict(), "ema": self.ema.state_dict(), "opt": self.opt.state_dict(), "step": self.step}

    def load(self, d: dict) -> None:
        self.net.load_state_dict(d["net"])
        self.ema.load_state_dict(d["ema"])
        self.opt.load_state_dict(d["opt"])
        self.step = d["step"]


@torch.no_grad()
def val_loss(net, X: torch.Tensor, C: torch.Tensor, dev: str) -> float:
    """Fixed noise and times: comparable across steps and between the two models."""
    g = torch.Generator(device=dev).manual_seed(SEED)
    tot = 0.0
    for s in range(0, X.shape[0], 32):  # small chunks: the MPS allocator keeps whatever peak it reached
        x = X[s:s + 32]
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "mps"):
            tot += float(M.flow_loss(net, x, C[s:s + 32], torch.ones(x.shape[0], device=dev), g)) * x.shape[0]
    if dev == "mps":
        torch.mps.empty_cache()
    return tot / max(1, X.shape[0])


def to_images(x: torch.Tensor) -> np.ndarray:
    return ((x.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()


def save_sheet(imgs: np.ndarray, caps: list[str], path: Path, cols: int = 8, scale: int = 2, title: str = "") -> None:
    from PIL import Image, ImageDraw

    cell = 64 * scale
    rows = math.ceil(len(imgs) / cols)
    sheet = Image.new("RGB", (cols * cell, rows * (cell + 12) + 16), (250, 250, 250))
    d = ImageDraw.Draw(sheet)
    d.text((4, 2), title, fill=(20, 20, 20))
    for k, (a, c) in enumerate(zip(imgs, caps)):
        x0, y0 = (k % cols) * cell, 16 + (k // cols) * (cell + 12)
        sheet.paste(Image.fromarray(a).resize((cell, cell), Image.NEAREST), (x0, y0))
        d.text((x0 + 2, y0 + cell), c[:22], fill=(60, 60, 60))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


# ----------------------------------------------------------------------------- data


class Data:
    def __init__(self, dev: str, perm: dict[int, int], labels: pl.DataFrame, chars: pl.DataFrame):
        self.dev, self.perm = dev, perm
        self.cids, self.P, self.facets = profiles(labels)
        self.pres = dict(zip(chars["character_id"].to_list(), chars["presentation"].to_list()))
        self.load()

    def load(self) -> None:
        X, meta = CR.load_crops("train")
        self.n_shards = CR.n_shards()
        self.X = torch.from_numpy(X)  # uint8 n x 64 x 64 x 3 in CPU memory (GPU memory is the scarce resource); batches are copied over
        self.C = torch.from_numpy(build_cond(meta, self.cids, self.P, self.pres))
        self.Cs = torch.from_numpy(build_cond(meta, self.cids, self.P, self.pres, self.perm))
        self.cpu_gen = torch.Generator().manual_seed(SEED)
        self.n = X.shape[0]
        self.n_chars = meta["character_id"].n_unique()
        Xv, mv = CR.load_crops("validation")
        k = min(512, Xv.shape[0])
        idx = np.random.default_rng(SEED).choice(Xv.shape[0], size=k, replace=False) if k else np.zeros(0, int)
        self.Xv = self.batch_from(torch.from_numpy(Xv[idx]).to(self.dev), flip=False) if k else None
        self.Cv = torch.from_numpy(build_cond(mv[idx.tolist()], self.cids, self.P, self.pres)).to(self.dev) if k else None

    @staticmethod
    def batch_from(xb: torch.Tensor, flip: bool = True, gen: torch.Generator | None = None) -> torch.Tensor:
        x = xb.permute(0, 3, 1, 2).float() / 127.5 - 1.0
        if flip:
            f = torch.rand(x.shape[0], device=x.device, generator=gen) < 0.5
            x = torch.where(f[:, None, None, None], x.flip(3), x)
        return x.contiguous()

    def batch(self, bs: int, gen: torch.Generator, shuffled: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, self.n, (bs,), generator=self.cpu_gen)
        return self.batch_from(self.X[idx].to(self.dev), True, gen), (self.Cs if shuffled else self.C)[idx].to(self.dev)


# ----------------------------------------------------------------------------- main loop


DEFAULTS = {"ch": 64, "ch_mult": [1, 2, 4, 6], "dropout": 0.1, "batch": 16, "lr": 2e-4, "wd": 0.0, "warmup": 2000, "ema": 0.9995,
            "p_drop_profile": 0.12, "p_drop_nuisance": 0.05, "amp": True, "shuffled_every": 3, "shuffled_max_steps": 0,
            "sample_steps": 40, "sheet_guidance": [1.0, 3.0], "snapshot_every": 5000}

SHEET_GUIDANCE_PRES = 2.0  # the guided rows of the monitoring sheets also amplify female / male (model.sample guidance_pres)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run", help="run folder under data/experiments/profile_image/")
    ap.add_argument("--hours", type=float, default=72.0, help="wall-time cap over all resumes")
    ap.add_argument("--ckpt-minutes", type=float, default=60.0)
    ap.add_argument("--sample-minutes", type=float, default=180.0)
    ap.add_argument("--first-sample-minutes", type=float, default=60.0, help="the first sheet comes earlier, then every --sample-minutes")
    ap.add_argument("--no-shuffled", action="store_true", help="main model only (the throughput test)")
    for k, v in DEFAULTS.items():
        if isinstance(v, bool):
            ap.add_argument(f"--{k.replace('_', '-')}", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
        elif not isinstance(v, list):
            ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=None)
    a = ap.parse_args()
    run = OUT / a.run
    run.mkdir(parents=True, exist_ok=True)
    ck = run / "ckpt.pt"
    saved = torch.load(ck, map_location="cpu", weights_only=False) if ck.exists() else None
    cfg = dict(saved["cfg"]) if saved else dict(DEFAULTS)
    for k in DEFAULTS:
        v = getattr(a, k, None)
        if v is not None:
            cfg[k] = v
    cfg["shuffled"] = cfg.get("shuffled", not a.no_shuffled) if saved else not a.no_shuffled
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(SEED)
    labels = pl.read_parquet(LABELS).sort("character_id")
    chars = pl.read_parquet(CHARACTERS)
    perm = shuffle_map(chars)
    data = Data(dev, perm, labels, chars)
    main_t = Trainer(cfg, dev)
    shuf_t = Trainer(cfg, dev) if cfg["shuffled"] else None
    elapsed = 0.0
    history: list[dict] = []
    if saved:
        main_t.load(saved["main"])
        if shuf_t and saved.get("shuffled"):
            shuf_t.load(saved["shuffled"])
        elapsed = saved["elapsed"]
        history = saved.get("history", [])
        log("resumed at step %d (shuffled %d), %.2f h used", main_t.step, shuf_t.step if shuf_t else 0, elapsed / 3600)
    gen = torch.Generator(device=dev).manual_seed(SEED + main_t.step)
    sheet_c, sheet_caps, sheet_groups = sheet_conditions(labels, chars)
    sheet_c = torch.from_numpy(sheet_c).to(dev)
    base_noise = torch.randn((max(sheet_groups) + 1, 3, 64, 64), generator=torch.Generator().manual_seed(SEED))
    sheet_noise = base_noise[torch.tensor(sheet_groups)].to(dev)  # a single-pole pair shares its noise
    (run / "config.json").write_text(json.dumps({**cfg, "params": M.n_params(main_t.net), "facets": data.facets,
                                                 "excluded_facets": list(M.EXCLUDED_FACETS), "device": dev}, indent=1))
    log("device %s; %d train crops of %d characters; validation %d; model %.1f M parameters; config %s", dev, data.n, data.n_chars,
        0 if data.Xv is None else data.Xv.shape[0], M.n_params(main_t.net) / 1e6, json.dumps(cfg))
    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))

    def checkpoint(reason: str) -> None:
        d = {"cfg": cfg, "main": main_t.state(), "shuffled": shuf_t.state() if shuf_t else None, "elapsed": elapsed, "history": history,
             "time": time.time()}
        torch.save(d, run / "ckpt.tmp")
        os.replace(run / "ckpt.tmp", ck)
        log("checkpoint (%s) at step %d", reason, main_t.step)

    def sheets() -> None:
        for name, t in (("main", main_t), ("shuffled", shuf_t)):
            if t is None or t.step == 0:
                continue
            imgs, caps = [], []
            for w in cfg["sheet_guidance"]:
                x = torch.cat([M.sample(t.ema, sheet_c[s:s + 12], guidance=w, steps=cfg["sample_steps"], noise=sheet_noise[s:s + 12],
                                        guidance_pres=0.0 if w == 1.0 else SHEET_GUIDANCE_PRES)
                               for s in range(0, sheet_c.shape[0], 12)])
                imgs.append(to_images(x))
                caps += [f"w{w:g} {c}" for c in sheet_caps]
            save_sheet(np.concatenate(imgs), caps, run / "samples" / f"{name}_step{t.step:07d}.png",
                       title=f"{name} step {t.step}, EMA, guidance {cfg['sheet_guidance']} (female / male guidance {SHEET_GUIDANCE_PRES:g} on the guided rows); first 8 per block: test characters, then single-pole pairs")
        if dev == "mps":
            torch.mps.empty_cache()
        log("sample sheets at step %d", main_t.step)

    def snapshot(name: str, t: Trainer) -> None:
        """EMA weights (float16) at every --snapshot-every steps of each model, so main and shuffled meet at equal steps."""
        snap = {k: v.half() if v.is_floating_point() else v for k, v in t.ema.state_dict().items()}
        (run / "ema").mkdir(exist_ok=True)
        torch.save({"ema": snap, "cfg": cfg, "step": t.step}, run / "ema" / f"{name}_step{t.step:07d}.pt")

    failures = 0

    def recover(why: str) -> bool:
        """MPS can fail without raising (a command buffer runs out of memory and its results are garbage: loss 0). Restore the
        last checkpoint, free GPU memory, wait, continue; give up after 5 failures in a row."""
        nonlocal failures, elapsed
        failures += 1
        log("ERROR: GPU step failure suspected (%s); %d in a row; restoring the last checkpoint and waiting", why, failures)
        if failures > 5:
            return False
        if dev == "mps":
            torch.mps.empty_cache()
        if ck.exists():
            d = torch.load(ck, map_location="cpu", weights_only=False)
            main_t.load(d["main"])
            if shuf_t and d.get("shuffled"):
                shuf_t.load(d["shuffled"])
            elapsed = d["elapsed"]
        else:
            main_t.__init__(cfg, dev)
            if shuf_t:
                shuf_t.__init__(cfg, dev)
        main_t.loss_sum = main_t.loss_n = 0
        if shuf_t:
            shuf_t.loss_sum = shuf_t.loss_n = 0
        time.sleep(120)
        return True

    t_last = time.time()
    t_ckpt = time.time()
    t_sheet = time.time() - max(0.0, a.sample_minutes - a.first_sample_minutes) * 60
    images_seen = CR.IMAGES.stat().st_mtime
    t_log = time.time()
    steps_at_log = main_t.step
    while elapsed < a.hours * 3600 and not stop["flag"] and not (run / "STOP").exists():
        try:
            x, c = data.batch(cfg["batch"], gen)
            main_t.train_step(x, c, gen)
            shuf_due = shuf_t and (cfg["shuffled_max_steps"] <= 0 or shuf_t.step < cfg["shuffled_max_steps"]) and main_t.step % cfg["shuffled_every"] == 0
            if shuf_due:
                xs, cs = data.batch(cfg["batch"], gen, shuffled=True)
                shuf_t.train_step(xs, cs, gen)
        except RuntimeError as e:  # MPS out of memory and similar
            if not recover(str(e)[:120]):
                break
            t_last = time.time()
            continue
        if main_t.step % 200 == 0:
            if dev == "mps":
                torch.mps.synchronize()
            lv = float(main_t.loss_sum) / max(1, main_t.loss_n)
            ls = (float(shuf_t.loss_sum) / max(1, shuf_t.loss_n)) if shuf_t and shuf_t.loss_n else 1.0
            if not (np.isfinite(lv) and lv > 1e-4 and np.isfinite(ls) and ls > 1e-4):
                if not recover(f"loss {lv:.5f} / {ls:.5f}"):
                    break
                t_last = time.time()
                t_log = time.time()
                steps_at_log = main_t.step
                continue
            failures = 0
        # snapshots only from verified training (the loss check above runs every 200 steps; snapshot_every is a multiple of 200)
        if main_t.step % cfg["snapshot_every"] == 0:
            snapshot("main", main_t)
        if shuf_t and shuf_due and shuf_t.step % cfg["snapshot_every"] == 0:
            snapshot("shuffled", shuf_t)
        now = time.time()
        elapsed += now - t_last
        t_last = now
        if main_t.step % 200 == 0:
            if dev == "mps":
                torch.mps.synchronize()
            dt = time.time() - t_log
            rate = (main_t.step - steps_at_log) / max(dt, 1e-6)
            rec = {"step": main_t.step, "loss": float(main_t.loss_sum) / max(1, main_t.loss_n), "shuffled_step": shuf_t.step if shuf_t else 0,
                   "shuffled_loss": (float(shuf_t.loss_sum) / max(1, shuf_t.loss_n)) if shuf_t else None, "steps_per_s": rate,
                   "img_per_s": rate * cfg["batch"] * (1 + (1 / cfg["shuffled_every"] if shuf_t else 0)), "hours": elapsed / 3600,
                   "mem_gb": (torch.mps.driver_allocated_memory() / 1e9) if dev == "mps" else None,
                   "tensor_gb": (torch.mps.current_allocated_memory() / 1e9) if dev == "mps" else None}
            if main_t.step % 2000 == 0 and data.Xv is not None:
                rec["val_loss"] = val_loss(main_t.ema, data.Xv, data.Cv, dev)
                if shuf_t:
                    rec["shuffled_val_loss"] = val_loss(shuf_t.ema, data.Xv, data.Cv, dev)
            history.append(rec)
            main_t.loss_sum = main_t.loss_n = 0
            if shuf_t:
                shuf_t.loss_sum = shuf_t.loss_n = 0
            left = max(0.0, a.hours * 3600 - elapsed)
            log("step %d (shuffled %d) loss %.4f%s %.2f steps/s (%.0f img/s) mem %.1f GB (tensors %.1f), %.2f h used, %.1f h left (~%d more steps)%s",
                main_t.step, rec["shuffled_step"], rec["loss"], f" / {rec['shuffled_loss']:.4f}" if shuf_t else "", rate, rec["img_per_s"],
                rec["mem_gb"] or 0, rec["tensor_gb"] or 0, elapsed / 3600, left / 3600, int(left * rate),
                f"; val {rec['val_loss']:.4f}" + (f" / {rec['shuffled_val_loss']:.4f}" if shuf_t else "") if "val_loss" in rec else "")
            t_log = time.time()
            steps_at_log = main_t.step
        if now - t_sheet > a.sample_minutes * 60:
            sheets()
            t_sheet = time.time()
        if now - t_ckpt > a.ckpt_minutes * 60:
            checkpoint("periodic")
            t_ckpt = time.time()
            try:  # the data set was rebuilt with more pictures (dataset/features.py): extract their crops (only the new ones)
                if CR.IMAGES.stat().st_mtime != images_seen:
                    time.sleep(30)  # let a rebuild finish writing
                    images_seen = CR.IMAGES.stat().st_mtime
                    CR.run()
            except Exception as e:  # noqa: BLE001  (a half-written table: tried again at the next checkpoint)
                log("crop refresh failed (%s); retrying at the next checkpoint", str(e)[:120])
                images_seen = 0.0
            if CR.n_shards() != data.n_shards:
                old = data.n
                data.load()
                log("data refreshed at step %d: %d -> %d train crops (%d characters)", main_t.step, old, data.n, data.n_chars)
                history.append({"step": main_t.step, "data_refresh": [old, data.n]})
    sheets()
    checkpoint("stop file" if (run / "STOP").exists() else "signal" if stop["flag"] else "time cap")
    if (run / "STOP").exists():
        (run / "STOP").unlink()
    log("stopped at step %d after %.2f h", main_t.step, elapsed / 3600)


if __name__ == "__main__":
    main()
