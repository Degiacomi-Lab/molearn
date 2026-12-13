"""Trainer for :class:`molearn.models.DMAE`.

The objective combines reconstruction terms, which need no superposition of the
structures, with terms that keep the decoder responsive to its latent vector:

* ``dm``: CA distance-matrix loss, local and non-local pairs weighted separately, with a
  Huber threshold annealed from tight to open over ``huber_anneal_epochs``
  (:func:`~molearn.loss_functions.backbone_losses.dm_loss`);
* ``spread``: reconstructions must differ at least as much as their inputs;
* ``fape``: frame-scoped FAPE on bond lengths, bond angles and omega, leaving phi and psi
  free (:mod:`~molearn.loss_functions.fape`);
* ``rama``: pooled Ramachandran prior, which also fixes handedness
  (:mod:`~molearn.loss_functions.rama_prior`);
* ``clash``: soft repulsion between atoms far apart in sequence;
* ``extrap``: at latent vectors sampled beyond pairs of encoded structures, template FAPE,
  Ramachandran and clash terms keep the decoded backbone physical, and ``sat`` requires
  it to keep changing at a fraction ``sat_alpha`` of the rate measured on the data.

A term whose weight is 0 is not computed. The config holds the full objective; a training
protocol switches terms on and off between calls to ``run`` or ``run_until_converge``
with :meth:`DMAE_Trainer.update_hyperparameters`, which also starts a new stage with its
own best checkpoint. Validation uses a fixed random seed, so its sampled latent vectors are
the same every epoch.

**Warm up before the full objective.** Trained from random weights with every term on,
the decoder can settle on one structure for every latent vector, since FAPE, Ramachandran
and clash are satisfied by any single good structure. Train first with ``dm`` and
``spread`` only, then add the other terms; ``examples/train_dmae.py`` shows the protocol.
The logged ``valid_output_std`` (Angstrom) reads close to zero if the latent collapses.

``set_data`` measures the length scales of the loss and the encoder's ``d_max`` from the
training split (:func:`~molearn.loss_functions.loss_scales.measure`); a value given in
the config, or ``d_max`` given to ``set_autoencoder``, takes precedence.
"""
import contextlib
from dataclasses import asdict, dataclass, fields, replace
from typing import Optional

import torch
from torch.utils.data import DataLoader, TensorDataset

from ..loss_functions import fape, loss_scales, rama_prior
from ..loss_functions.backbone_losses import (clash_loss, dm_from_ca, dm_loss,
                                              make_band_mask, responsiveness,
                                              saturation_loss, spread_loss)
from ..models.dmae import ARCH_NAMES, DMAE
from .trainer import Trainer

__all__ = ["DMAE_Trainer", "DMAE_Trainer_Config"]

#: config fields that :func:`~molearn.loss_functions.loss_scales.measure` fills when unset
MEASURED_FIELDS = ("band_k", "w_dm_local", "w_dm_nonlocal", "huber_delta_start",
                   "huber_delta_end")


@dataclass
class DMAE_Trainer_Config:
    """Loss weights and settings of :class:`DMAE_Trainer`.

    The defaults are the full objective. Fields left as ``None`` are measured from the
    training split in :meth:`DMAE_Trainer.set_data`.
    """
    # distance-matrix term (measured when None)
    band_k: Optional[int] = None
    w_dm_local: Optional[float] = None
    w_dm_nonlocal: Optional[float] = None
    huber_delta_start: Optional[float] = None
    huber_delta_end: Optional[float] = None
    #: epochs over which the Huber threshold opens from its start to its end value
    huber_anneal_epochs: int = 20
    # local geometry and handedness
    w_fape: float = 1.0
    fape_clamp: float = 10.0
    w_rama: float = 1.0
    w_clash: float = 4.0
    clash_min_dist: float = 3.2
    # latent pressure
    w_spread: float = 1.0
    #: weight of all terms evaluated at sampled latent vectors
    w_extrap: float = 1.0
    w_sat: float = 1.0
    #: fraction of the data's responsiveness required at the sampled latent vectors
    sat_alpha: float = 0.5
    #: how far beyond a pair of latent vectors to sample, as a fraction of their distance;
    #: 0 samples between them only
    extrap_range: float = 0.5
    #: spread of the samples off the line through the pair, in units of the latent std
    extrap_jitter: float = 0.3
    # optimisation
    grad_clip: float = 1.0
    #: bfloat16 autocast on CUDA
    amp: bool = True
    #: seeds the weight initialisation and the validation draws
    seed: int = 0


CONFIG_FIELDS = tuple(f.name for f in fields(DMAE_Trainer_Config))


class DMAE_Trainer(Trainer):
    """Trainer for :class:`molearn.models.DMAE`; see the module documentation.

    :param config: :class:`DMAE_Trainer_Config`; the defaults if omitted.
    :param device: torch device, chosen automatically if omitted.
    :param bool json_log: write the log as JSON lines.

    :ivar scheduler: optional learning-rate scheduler, stepped after every training epoch
        while set. ``None`` keeps the learning rate constant.
    """

    def __init__(self, config=None, device=None, json_log=False):
        super().__init__(device=device, json_log=json_log)
        self.config = replace(config) if config is not None else DMAE_Trainer_Config()
        self.measured = None
        self.scheduler = None

    # ------------------------------------------------------------------ setup
    def set_data(self, data, batch_size=32, validation_split=0.1, manual_seed=None,
                 save_indices=False, indices_dir='.', num_workers=2, pin_memory=True,
                 rama_bins=72, rama_smooth=1.5):
        """Split the data, measure the loss scales and build the training references.

        The data must hold N, CA, C and O only, in that order within each residue, in
        Angstrom (``PDBData(standardise=False)``). The training loader is shuffled and
        drops its last incomplete batch, since several terms pair structures within a
        batch.

        :param data: prepared :class:`molearn.data.PDBData`.
        :param int batch_size: mini-batch size.
        :param float validation_split: fraction of frames held out for validation.
        :param manual_seed: seed of the train/validation split.
        :param bool save_indices: write ``train_indices.txt`` and ``valid_indices.txt``.
        :param str indices_dir: where to write them.
        :param int num_workers: data loader worker processes.
        :param int rama_bins: bins per angle of the Ramachandran density.
        :param float rama_smooth: width of its smoothing Gaussian, in bins.
        """
        if float(data.std) != 1.0 or float(data.mean) != 0.0:
            raise ValueError("DMAE trains on coordinates in Angstrom: prepare the data "
                             "with PDBData(standardise=False)")
        n_atoms = data.dataset.shape[1]
        n_res = n_atoms // 4
        expected = {name: torch.arange(k, 4 * n_res, 4)
                    for k, name in enumerate(("N", "CA", "C", "O"))}
        if n_atoms % 4 or any(not torch.equal(torch.as_tensor(data.indices[k]).cpu(), v)
                              for k, v in expected.items()):
            raise ValueError("DMAE needs the atoms N, CA, C and O only, in this order "
                             "within each residue: select them with "
                             "atoms=['N', 'CA', 'C', 'O']")

        super().set_data(data, batch_size=batch_size, validation_split=validation_split,
                         pin_memory=pin_memory, manual_seed=manual_seed,
                         save_indices=save_indices, indices_dir=indices_dir)
        train = data.train_dataset.float()
        valid = data.valid_dataset.float()
        self.train_dataloader = DataLoader(TensorDataset(train), batch_size=batch_size,
                                           shuffle=True, drop_last=True,
                                           num_workers=num_workers, pin_memory=pin_memory)
        self.valid_dataloader = DataLoader(TensorDataset(valid), batch_size=batch_size,
                                           shuffle=False, num_workers=num_workers,
                                           pin_memory=pin_memory)
        self.batch_size = batch_size
        self.n_res = n_res

        cfg = self.config
        self.measured = loss_scales.measure(train)
        print('loss scales measured on the training split:')
        print(loss_scales.report(self.measured))
        for key in MEASURED_FIELDS:
            if getattr(cfg, key) is None:
                setattr(cfg, key, self.measured[key])
        self.d_max = self.measured['d_max']

        # both references come from the training split only
        template = fape.build_template(train)
        self.template = {k: {kk: vv.to(self.device) for kk, vv in v.items()}
                         for k, v in template.items()}
        self.rama_grid = rama_prior.build_density(train, nbins=rama_bins,
                                                  smooth_bins=rama_smooth)
        self._rama_grid = {**self.rama_grid, 'logp': self.rama_grid['logp'].to(self.device)}
        self.mean_structure = train.mean(0)

        self.band = make_band_mask(n_res, cfg.band_k, self.device)
        idx = torch.arange(n_atoms, device=self.device)
        self.sep_mask = (idx[:, None] - idx[None, :]).abs() > 3
        self._delta = self.huber_delta_at(self.epoch)

    def set_autoencoder(self, autoencoder=DMAE, **kwargs):
        """Build the network, after :meth:`set_data`.

        ``n_res``, ``d_max`` and ``mean_structure`` default to the values obtained from
        the training split. The random seed is set from the config first.

        :param autoencoder: :class:`molearn.models.DMAE` or an instance of it.
        :param kwargs: further arguments of :class:`molearn.models.DMAE`.
        """
        if not hasattr(self, 'n_res'):
            raise RuntimeError("call set_data before set_autoencoder")
        if isinstance(autoencoder, type):
            kwargs.setdefault('n_res', self.n_res)
            kwargs.setdefault('d_max', self.d_max)
            mean_structure = kwargs.pop('mean_structure', self.mean_structure)
            torch.manual_seed(self.config.seed)
            super().set_autoencoder(autoencoder, mean_structure=mean_structure, **kwargs)
            # the mean structure is a buffer of the network, saved with its state dict
            self._autoencoder_kwargs = kwargs
        else:
            super().set_autoencoder(autoencoder)
            self._autoencoder_kwargs = self._network_kwargs(autoencoder)
        if self.autoencoder.n_res != self.n_res:
            raise ValueError(f"network has {self.autoencoder.n_res} residues, "
                             f"data has {self.n_res}")

    @staticmethod
    def _network_kwargs(model):
        enc, dec = model.encoder, model.decoder
        blk = enc.blocks[0]
        return dict(n_res=model.n_res, latent_dim=model.latent_dim,
                    dim=enc.embed.embedding_dim, heads=blk.attn.h, n_layers=len(enc.blocks),
                    n_rbf=enc.rbf.centres.numel(), d_max=enc.rbf.d_max,
                    spacing_power=enc.rbf.spacing_power, width=dec.width,
                    n_blocks=len(dec.trunk), seed_len=dec.seed_len)

    def init_from(self, checkpoint):
        """Warm start: build the network from a DMAE checkpoint and load its weights.

        Call after :meth:`set_data` and before :meth:`prepare_optimiser`, instead of
        :meth:`set_autoencoder`. The network, including ``d_max`` and the mean structure,
        is the checkpoint's; the loss scales stay those measured on the new data. The epoch
        count restarts from zero, so the Huber threshold anneals again.

        :param checkpoint: path to a checkpoint saved by this trainer.
        """
        ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if ck.get('arch') not in ARCH_NAMES:
            raise ValueError(f"{checkpoint} is not a DMAE checkpoint")
        kwargs = {k: v for k, v in ck['network_kwargs'].items() if k != 'mean_structure'}
        if int(kwargs['n_res']) != self.n_res:
            raise ValueError(f"{checkpoint} was trained on {kwargs['n_res']} residues, "
                             f"the data has {self.n_res}")
        torch.manual_seed(self.config.seed)
        super().set_autoencoder(DMAE, **kwargs)
        self.autoencoder.load_state_dict(ck['model_state_dict'])
        self._autoencoder_kwargs = kwargs
        self.d_max = kwargs['d_max']
        self.epoch = 0
        self.init_checkpoint = str(checkpoint)
        print(f"warm start from {checkpoint} (epoch {ck.get('epoch')})")

    def prepare_optimiser(self, lr=3e-4, weight_decay=1e-5, **optimiser_kwargs):
        """AdamW. Assign ``trainer.scheduler`` afterwards for a learning-rate schedule."""
        super().prepare_optimiser(lr=lr, weight_decay=weight_decay, **optimiser_kwargs)

    def update_hyperparameters(self, **kwargs):
        """Set config fields (loss weights) or trainer attributes, and start a new stage.

        e.g. ``trainer.update_hyperparameters(w_clash=4.0, w_extrap=1.0)``. The best-loss
        tracking restarts, since losses with different weights are not comparable.
        """
        for key, value in kwargs.items():
            if key in CONFIG_FIELDS:
                setattr(self.config, key, value)
            elif hasattr(self, key):
                setattr(self, key, value)
            else:
                raise ValueError(f"neither DMAE_Trainer_Config nor the trainer has {key!r}")
        if 'band_k' in kwargs and hasattr(self, 'band'):
            self.band = make_band_mask(self.n_res, self.config.band_k, self.device)
        self._reset_progress()

    # ------------------------------------------------------------------ loss
    def huber_delta_at(self, epoch):
        """Huber threshold, opened linearly over ``huber_anneal_epochs``."""
        cfg = self.config
        f = min(1.0, epoch / max(1, cfg.huber_anneal_epochs))
        return cfg.huber_delta_start + f * (cfg.huber_delta_end - cfg.huber_delta_start)

    def loss_terms(self, x):
        """Total loss and its detached terms for one batch; zero-weight terms are skipped."""
        cfg, model = self.config, self.autoencoder
        B = x.shape[0]
        z = model.encode(x)
        xr = model.decode(z)
        self._recon = xr.detach()

        ca_t, ca_p = dm_from_ca(x), dm_from_ca(xr)
        l_dm, loc, nonloc = dm_loss(ca_p, ca_t, self.band, cfg.w_dm_local,
                                    cfg.w_dm_nonlocal, self._delta)
        total = l_dm
        log = {'dm': l_dm.detach(), 'dm_local': loc, 'dm_nonlocal': nonloc}

        if cfg.w_spread > 0 and B >= 2:
            l_spread = spread_loss(ca_p, ca_t)
            total = total + cfg.w_spread * l_spread
            log['spread'] = l_spread.detach()
        if cfg.w_fape > 0:
            l_fape, fp = fape.scoped_fape(xr, target=x, clamp=cfg.fape_clamp)
            total = total + cfg.w_fape * l_fape
            log.update(fp)
        if cfg.w_rama > 0:
            # torsions in float32: atan2 and grid_sample lose too much precision in bfloat16
            with torch.autocast('cuda', enabled=False):
                l_rama = rama_prior.rama_loss(xr.float(), self._rama_grid)
            total = total + cfg.w_rama * l_rama
            log['rama'] = l_rama.detach()
        if cfg.w_clash > 0:
            l_cl = clash_loss(xr, sep_mask=self.sep_mask, min_dist=cfg.clash_min_dist)
            total = total + cfg.w_clash * l_cl
            log['clash'] = l_cl.detach()

        if cfg.w_extrap > 0 and B >= 4:
            h = B // 2
            a = torch.empty(h, *([1] * (z.dim() - 1)), device=z.device).uniform_(
                -cfg.extrap_range, 1.0 + cfg.extrap_range)
            zi = (1 - a) * z[:h] + a * z[h:2 * h]
            if cfg.extrap_jitter > 0:
                zi = zi + cfg.extrap_jitter * z.detach().std(0, keepdim=True) * \
                    torch.randn_like(zi)
            xi = model.decode(zi)

            # no target here: FAPE against the template holds bonds, angles and omega
            l_ext = 0.0
            if cfg.w_fape > 0:
                li_f, _ = fape.scoped_fape(xi, template=self.template, clamp=cfg.fape_clamp)
                l_ext = l_ext + cfg.w_fape * li_f
            if cfg.w_rama > 0:
                with torch.autocast('cuda', enabled=False):
                    l_ext = l_ext + cfg.w_rama * rama_prior.rama_loss(xi.float(),
                                                                       self._rama_grid)
            if cfg.w_clash > 0:
                l_ext = l_ext + cfg.w_clash * clash_loss(xi, sep_mask=self.sep_mask,
                                                         min_dist=cfg.clash_min_dist)
            if cfg.w_sat > 0:
                rate = cfg.sat_alpha * responsiveness(ca_t, z).detach()
                l_sat = saturation_loss(dm_from_ca(xi), zi, rate)
                l_ext = l_ext + cfg.w_sat * l_sat
                log['sat'] = l_sat.detach()
                log['rate'] = rate.detach()
            if torch.is_tensor(l_ext):
                total = total + cfg.w_extrap * l_ext
                log['extrap'] = l_ext.detach()

        return total, log

    def _autocast(self):
        if self.config.amp and self.device.type == 'cuda':
            return torch.autocast('cuda', dtype=torch.bfloat16)
        return contextlib.nullcontext()

    # ------------------------------------------------------------------ epochs
    def train_epoch(self, dry_run=False):
        """One pass over the training data; returns the per-batch means of every term."""
        self.autoencoder.train()
        self._delta = self.huber_delta_at(self.epoch)
        agg, nb = {}, 0
        for (xb,) in self.train_dataloader:
            xb = xb.to(self.device, non_blocking=True)
            if dry_run:
                with torch.no_grad(), self._autocast():
                    loss, log = self.loss_terms(xb)
            else:
                self.optimiser.zero_grad(set_to_none=True)
                with self._autocast():
                    loss, log = self.loss_terms(xb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.autoencoder.parameters(),
                                               self.config.grad_clip)
                self.optimiser.step()
            for k, v in log.items():
                agg[k] = agg.get(k, 0.0) + float(v)
            agg['loss'] = agg.get('loss', 0.0) + float(loss.detach())
            nb += 1
        if nb == 0:
            raise ValueError("no complete training batch: reduce batch_size")
        if not dry_run and self.scheduler is not None:
            self.scheduler.step()
        logs = {f'train_{k}': v / nb for k, v in agg.items()}
        logs.update(huber_delta=self._delta, lr=self.optimiser.param_groups[0]['lr'])
        return logs

    def valid_epoch(self):
        """One pass over the validation data, with a fixed random seed.

        ``valid_loss``, the checkpoint selection metric, is the total loss under the
        current weights.
        """
        self.autoencoder.eval()
        self._delta = self.huber_delta_at(self.epoch)
        devices = [self.device] if self.device.type == 'cuda' else []
        agg, nb = {}, 0
        with torch.no_grad(), torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.config.seed + 1_000_003)
            for (xb,) in self.valid_dataloader:
                xb = xb.to(self.device, non_blocking=True)
                with self._autocast():
                    loss, log = self.loss_terms(xb)
                # spread of the reconstructions across the batch, in Angstrom; close to
                # zero when the decoder ignores its latent vector
                if len(xb) > 1:
                    log['output_std'] = self._recon.float().std(0).norm(dim=-1).mean()
                for k, v in log.items():
                    agg[k] = agg.get(k, 0.0) + float(v)
                agg['loss'] = agg.get('loss', 0.0) + float(loss)
                nb += 1
        va = {k: v / nb for k, v in agg.items()}
        self.results_epoch = va
        return {f'valid_{k}': v for k, v in va.items()}

    def _checkpoint_extras(self):
        return {
            'arch': 'dmae',
            'config': asdict(self.config),
            'measured': self.measured,
            'batch_size': getattr(self, 'batch_size', None),
            'init_checkpoint': getattr(self, 'init_checkpoint', None),
            # the Ramachandran prior used in training, needed to evaluate the loss later
            'rama_density': {'logp': self.rama_grid['logp'], 'nbins': self.rama_grid['nbins'],
                             'floor': self.rama_grid['floor']},
        }
