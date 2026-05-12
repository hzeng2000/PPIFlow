from collections import defaultdict
import torch
from data import so3_utils
from data import utils as du
from scipy.spatial.transform import Rotation
from data import all_atom
import copy
import os


USE_CUDA_GRAPH_MODEL = os.environ.get("PPIFLOW_USE_CUDA_GRAPH_MODEL", "1") == "1"
RETURN_FULL_ATOM37_TRAJ = os.environ.get("PPIFLOW_RETURN_FULL_ATOM37_TRAJ", "0") == "1"
PRECOMPUTE_EDGE_MOTIF = os.environ.get("PPIFLOW_PRECOMPUTE_EDGE_MOTIF", "1") == "1"


def _centered_gaussian(num_batch, num_res, device):
    noise = torch.randn(num_batch, num_res, 3, device=device)
    return noise - torch.mean(noise, dim=-2, keepdims=True)

def _uniform_so3(num_batch, num_res, device):
    return torch.tensor(
        Rotation.random(num_batch*num_res).as_matrix(),
        device=device,
        dtype=torch.float32,
    ).reshape(num_batch, num_res, 3, 3)

def _trans_diffuse_mask(trans_t, trans_1, diffuse_mask):
    return trans_t * diffuse_mask[..., None] + trans_1 * (1 - diffuse_mask[..., None])

def _rots_diffuse_mask(rotmats_t, rotmats_1, diffuse_mask):
    return (
        rotmats_t * diffuse_mask[..., None, None]
        + rotmats_1 * (1 - diffuse_mask[..., None, None])
    )


class Interpolant:

    def __init__(self, cfg):
        self._cfg = cfg
        self._rots_cfg = cfg.rots
        self._trans_cfg = cfg.trans
        self._sample_cfg = cfg.sampling
        self._igso3 = None
        self._model_cuda_graph_cache = {}

    def _cuda_graph_model_key(self, batch):
        tensor_items = []
        for key, value in sorted(batch.items()):
            if torch.is_tensor(value):
                tensor_items.append(
                    (
                        key,
                        value.device,
                        value.dtype,
                        tuple(value.shape),
                        tuple(value.stride()),
                    )
                )
            else:
                tensor_items.append((key, type(value), value))
        return tuple(tensor_items)

    def _cuda_graph_tensor_token(self, value):
        if value.is_inference():
            version = None
        else:
            version = value._version
        return (
            id(value),
            value.data_ptr(),
            version,
        )

    def _clone_batch_for_cuda_graph(self, batch):
        return {
            k: v.detach().clone() if torch.is_tensor(v) else copy.deepcopy(v)
            for k, v in batch.items()
        }

    def _batch_tensor_tokens(self, batch):
        return {
            key: self._cuda_graph_tensor_token(value)
            for key, value in batch.items()
            if torch.is_tensor(value)
        }

    def _copy_batch_to_static(self, cache_entry, batch):
        static_batch = cache_entry["batch"]
        source_tokens = cache_entry["source_tokens"]
        for key, static_value in static_batch.items():
            value = batch[key]
            if torch.is_tensor(static_value):
                token = self._cuda_graph_tensor_token(value)
                if source_tokens.get(key) == token:
                    continue
                static_value.copy_(value)
                source_tokens[key] = token

    def _capture_model_cuda_graph(self, model, batch, key):
        static_batch = self._clone_batch_for_cuda_graph(batch)
        device = next(v.device for v in static_batch.values() if torch.is_tensor(v))

        side_stream = torch.cuda.Stream(device=device)
        side_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side_stream):
            with torch.no_grad():
                for _ in range(3):
                    static_out = model(static_batch)
        torch.cuda.current_stream(device).wait_stream(side_stream)
        torch.cuda.synchronize(device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            with torch.no_grad():
                static_out = model(static_batch)
        torch.cuda.synchronize(device)

        cache_entry = {
            "graph": graph,
            "batch": static_batch,
            "out": static_out,
            "source_tokens": self._batch_tensor_tokens(batch),
        }
        self._model_cuda_graph_cache[key] = cache_entry
        return cache_entry

    def _model_forward(self, model, batch):
        if (
            not USE_CUDA_GRAPH_MODEL
            or torch.is_grad_enabled()
            or not torch.cuda.is_available()
        ):
            with torch.no_grad():
                return model(batch)

        tensor_values = [v for v in batch.values() if torch.is_tensor(v)]
        if not tensor_values or not all(v.is_cuda for v in tensor_values):
            with torch.no_grad():
                return model(batch)

        key = self._cuda_graph_model_key(batch)
        cache_entry = self._model_cuda_graph_cache.get(key)
        if cache_entry is None:
            cache_entry = self._capture_model_cuda_graph(model, batch, key)

        self._copy_batch_to_static(cache_entry, batch)
        cache_entry["graph"].replay()
        return cache_entry["out"]

    def _maybe_precompute_edge_motif(self, model, batch):
        if not PRECOMPUTE_EDGE_MOTIF:
            return
        edge_motif_net = getattr(model, "edge_motif_net", None)
        if edge_motif_net is None:
            return
        if batch.get("trans_1") is None or batch.get("chain_idx") is None:
            return

        motif_groups_mask = batch.get("motif_groups_mask")
        if motif_groups_mask is None:
            binder_motif_mask = batch.get("binder_motif_mask")
            if binder_motif_mask is None:
                return
            motif_groups_mask = (
                binder_motif_mask[:, None, :] * binder_motif_mask[:, :, None]
            )

        with torch.no_grad():
            batch["edge_motif_embed"] = edge_motif_net(
                batch["trans_1"],
                batch["trans_1"],
                motif_groups_mask,
                batch["chain_idx"],
            )

    @property
    def igso3(self):
        if self._igso3 is None:
            sigma_grid = torch.linspace(0.1, 1.5, 1000)
            self._igso3 = so3_utils.SampleIGSO3(
                1000, sigma_grid, cache_dir='.cache')
        return self._igso3

    def set_device(self, device):
        self._device = device

    def sample_t(self, num_batch):
        t = torch.rand(num_batch, device=self._device)
        return t * (1 - 2*self._cfg.min_t) + self._cfg.min_t

    def sample_t_beta(self, num_batch, alpha=3.0, beta=5.0, min_t=0.01):
        t = torch.distributions.Beta(alpha, beta).sample((num_batch,))
        t = t.to(self._device)
        return t * (1 - 2 * min_t) + min_t

    def sample_t_piecewise(self, num_batch, cur_epoch):
        intervals = torch.tensor(self._cfg.piecewise_t_method.intervals, dtype=torch.float32)
        probs = torch.tensor(self._cfg.piecewise_t_method.probs, dtype=torch.float32)
        start_epochs = self._cfg.piecewise_t_method.start_epochs
        assert cur_epoch >= start_epochs[0]
        if cur_epoch < start_epochs[1]:
            # Choose intervals based on probabilities
            chosen_intervals = torch.multinomial(torch.tensor(probs[0]), num_batch, replacement=True)
        else:
            chosen_intervals = torch.multinomial(torch.tensor(probs[1]), num_batch, replacement=True)

        # Sample uniformly within selected intervals
        samples = torch.rand(num_batch)
        t = intervals[chosen_intervals, 0] + samples * (intervals[chosen_intervals, 1] - intervals[chosen_intervals, 0])
        t = t.to(self._device)
        return t * (1 - 2 * self._cfg.min_t) + self._cfg.min_t

    def _corrupt_trans(self, trans_1, t, res_mask, diffuse_mask, trans_scale=1):
        trans_nm_0 = _centered_gaussian(*res_mask.shape, self._device)
        trans_0 = trans_nm_0 * trans_scale
        trans_t = (1 - t[..., None]) * trans_0 + t[..., None] * trans_1
        trans_t = _trans_diffuse_mask(trans_t, trans_1, diffuse_mask)
        return trans_t * res_mask[..., None]
    
    def _corrupt_rotmats(self, rotmats_1, t, res_mask, diffuse_mask):
        num_batch, num_res = res_mask.shape
        noisy_rotmats = self.igso3.sample(
            torch.tensor([1.5]),
            num_batch*num_res
        ).to(self._device)
        noisy_rotmats = noisy_rotmats.reshape(num_batch, num_res, 3, 3)
        rotmats_0 = torch.einsum(
            "...ij,...jk->...ik", rotmats_1, noisy_rotmats)
        rotmats_t = so3_utils.geodesic_t(t[..., None], rotmats_1, rotmats_0)
        identity = torch.eye(3, device=self._device)
        rotmats_t = (
            rotmats_t * res_mask[..., None, None]
            + identity[None, None] * (1 - res_mask[..., None, None])
        )
        return _rots_diffuse_mask(rotmats_t, rotmats_1, diffuse_mask)

    def corrupt_batch(self, batch, cur_epoch):
        noisy_batch = copy.deepcopy(batch)

        # [B, N, 3]
        trans_1 = batch['trans_1']

        # [B, N, 3, 3]
        rotmats_1 = batch['rotmats_1']

        # [B, N]
        res_mask = batch['res_mask']
        diffuse_mask = batch['diffuse_mask']
        num_batch, _ = diffuse_mask.shape

        # [B, 1]
        if self._cfg.t_method == 'uniform':
            t = self.sample_t(num_batch)[:, None]
        elif self._cfg.t_method == 'beta':     # *
            t = self.sample_t_beta(num_batch, alpha=self._cfg.alpha_t)[:, None]
        elif self._cfg.t_method == 'piecewise':
            if cur_epoch >= self._cfg.piecewise_t_method.start_epochs[0]:
                t = self.sample_t_piecewise(num_batch, cur_epoch=cur_epoch)[:, None]
            else:
                t = self.sample_t(num_batch)[:, None]
        else:
            raise ValueError(f'Unknown noise level sampling method: {self._cfg.t_method}')
        so3_t = t
        r3_t = t
        noisy_batch['so3_t'] = so3_t
        noisy_batch['r3_t'] = r3_t

        # Apply corruptions
        if self._trans_cfg.corrupt:
            mask = batch['pos_fixed_mask'] if 'pos_fixed_mask' in batch else batch['diffuse_mask']
            trans_t = self._corrupt_trans(
                trans_1, r3_t, res_mask, diffuse_mask=mask, trans_scale=self._trans_cfg.var_scale)
        else:
            trans_t = trans_1
        if torch.any(torch.isnan(trans_t)):
            raise ValueError('NaN in trans_t during corruption')
        noisy_batch['trans_t'] = trans_t

        if self._rots_cfg.corrupt:
            mask = batch['pos_fixed_mask'] if 'pos_fixed_mask' in batch else batch['diffuse_mask']
            rotmats_t = self._corrupt_rotmats(
                rotmats_1, so3_t, res_mask, diffuse_mask=mask)
        else:
            rotmats_t = rotmats_1
        if torch.any(torch.isnan(rotmats_t)):
            raise ValueError('NaN in rotmats_t during corruption')
        noisy_batch['rotmats_t'] = rotmats_t
        return noisy_batch
    
    def rot_sample_kappa(self, t):
        if self._rots_cfg.sample_schedule == 'exp':
            return 1 - torch.exp(-t*self._rots_cfg.exp_rate)
        elif self._rots_cfg.sample_schedule == 'linear':
            return t
        else:
            raise ValueError(
                f'Invalid schedule: {self._rots_cfg.sample_schedule}')

    def _trans_vector_field(self, t, trans_1, trans_t):
        return (trans_1 - trans_t) / (1 - t)

    def _trans_euler_step(self, d_t, t, trans_1, trans_t):
        assert d_t > 0
        trans_vf = self._trans_vector_field(t, trans_1, trans_t)
        return trans_t + trans_vf * d_t

    def _rots_euler_step(self, d_t, t, rotmats_1, rotmats_t):
        if self._rots_cfg.sample_schedule == 'linear':
            scaling = 1 / (1 - t)
        elif self._rots_cfg.sample_schedule == 'exp':
            scaling = self._rots_cfg.exp_rate
        else:
            raise ValueError(
                f'Unknown sample schedule {self._rots_cfg.sample_schedule}')
        return so3_utils.geodesic_t(
            scaling * d_t, rotmats_1, rotmats_t)

    def sample(
            self,
            num_batch,
            num_res,
            model,
            num_timesteps=None,
            trans_0=None,
            rotmats_0=None,
            trans_1=None,
            rotmats_1=None,
            diffuse_mask=None,
            hotspot_mask=None,
            chain_idx=None,
            chain_group_idx=None,
            res_idx=None,
            aatype=None,
            motif_groups_mask=None,
            binder_motif_mask=None,
            pos_fixed_mask=None,
        ):
        res_mask = torch.ones(num_batch, num_res, device=self._device)

        # Set-up initial prior samples
        if trans_0 is None:
            trans_0 = _centered_gaussian(
                num_batch, num_res, self._device) * self._trans_cfg.var_scale
        if rotmats_0 is None:
            rotmats_0 = _uniform_so3(num_batch, num_res, self._device)
        if res_idx is None:
            res_idx = torch.arange(
                num_res,
                device=self._device,
                dtype=torch.float32)[None].repeat(num_batch, 1)
        batch = {
            'res_mask': res_mask,
            'diffuse_mask': diffuse_mask,
            'res_idx': res_idx,
            'chain_idx': chain_idx,
            'chain_group_idx': chain_group_idx,
            'trans_1': trans_1,
            'rotmats_1': rotmats_1
        }

        if hotspot_mask is not None:
            batch['hotspot_mask'] = hotspot_mask
        if aatype is not None:
            batch['aatype'] = aatype

        if motif_groups_mask is not None:
            batch['motif_groups_mask'] = motif_groups_mask
        if binder_motif_mask is not None:
            batch['binder_motif_mask'] = binder_motif_mask
        if pos_fixed_mask is not None:
            batch['pos_fixed_mask'] = pos_fixed_mask # multimotif #target_chain:0,binder_chain:1

        batch['cdr_mask'] = (1 - batch['binder_motif_mask']) * batch['pos_fixed_mask']

        motif_or_target = False
        if diffuse_mask is not None and trans_1 is not None and rotmats_1 is not None:
            motif_or_target = True
            motif_mask = ~diffuse_mask.bool().squeeze(0)
            if len(motif_mask.shape) == 1:
                motif_mask = motif_mask[None].expand((num_batch, -1))  # torch.Size([248])-->torch.Size([1, 248])
        else:
            motif_mask = None

        if motif_or_target:
            # multimotif: just fixed target pos, #else: fixed target+motif pos
            mask = batch['pos_fixed_mask'] if 'pos_fixed_mask' in batch else batch['diffuse_mask']
            rotmats_0 = _rots_diffuse_mask(rotmats_0, rotmats_1, mask)
            trans_0 = _trans_diffuse_mask(trans_0, trans_1, mask)
            if torch.isnan(trans_0).any():
                raise ValueError('NaN detected in trans_0')

        # Set-up time
        if num_timesteps is None:
            num_timesteps = self._sample_cfg.num_timesteps
        ts = torch.linspace(self._cfg.min_t, 1.0, num_timesteps)
        t_1 = ts[0]

        prot_traj = [(trans_0, rotmats_0)]
        for i, t_2 in enumerate(ts[1:]):
            # Run model.
            trans_t_1, rotmats_t_1 = prot_traj[-1]
            if self._trans_cfg.corrupt:
                batch['trans_t'] = trans_t_1
            else:
                if trans_1 is None:
                    raise ValueError('Must provide trans_1 if not corrupting.')
                batch['trans_t'] = trans_1
            if self._rots_cfg.corrupt:
                batch['rotmats_t'] = rotmats_t_1
            else:
                if rotmats_1 is None:
                    raise ValueError('Must provide rotmats_1 if not corrupting.')
                batch['rotmats_t'] = rotmats_1
            batch['t'] = torch.ones((num_batch, 1), device=self._device) * t_1
            batch['so3_t'] = batch['t']
            batch['r3_t'] = batch['t']
            d_t = t_2 - t_1

            model_out = self._model_forward(model, batch)

            # Process model output.
            pred_trans_1 = model_out['pred_trans']
            pred_rotmats_1 = model_out['pred_rotmats']
            if self._cfg.self_condition:
                if motif_or_target:
                    mask = batch['pos_fixed_mask'] if 'pos_fixed_mask' in batch else batch['diffuse_mask'] # multimotif: just fixed target pos, #else: fixed target+motif pos
                    batch['trans_sc'] = (
                        pred_trans_1 * mask[..., None]
                        + trans_1 * (1 - mask[..., None])
                    )
                else:
                    batch['trans_sc'] = pred_trans_1

            # Take reverse step
            trans_t_2 = self._trans_euler_step(
                d_t, t_1, pred_trans_1, trans_t_1)
            rotmats_t_2 = self._rots_euler_step(
                d_t, t_1, pred_rotmats_1, rotmats_t_1)

            if motif_or_target:
                mask = batch['pos_fixed_mask'] if 'pos_fixed_mask' in batch else batch['diffuse_mask']
                trans_t_2 = _trans_diffuse_mask(trans_t_2, trans_1, mask)
                rotmats_t_2 = _rots_diffuse_mask(rotmats_t_2, rotmats_1, mask)

            prot_traj.append((trans_t_2, rotmats_t_2))
            t_1 = t_2

        # We only integrated to min_t, so need to make a final step
        t_1 = ts[-1]
        trans_t_1, rotmats_t_1 = prot_traj[-1]
        if self._trans_cfg.corrupt:
            batch['trans_t'] = trans_t_1
        else:
            if trans_1 is None:
                raise ValueError('Must provide trans_1 if not corrupting.')
            batch['trans_t'] = trans_1
        if self._rots_cfg.corrupt:
            batch['rotmats_t'] = rotmats_t_1
        else:
            if rotmats_1 is None:
                raise ValueError('Must provide rotmats_1 if not corrupting.')
            batch['rotmats_t'] = rotmats_1
        batch['t'] = torch.ones((num_batch, 1), device=self._device) * t_1
        model_out = self._model_forward(model, batch)
        pred_trans_1 = model_out['pred_trans']
        pred_rotmats_1 = model_out['pred_rotmats']

        if trans_1 is not None and rotmats_1 is not None:
            mask = batch['pos_fixed_mask'] if 'pos_fixed_mask' in batch else batch['diffuse_mask']
            pred_trans_1 = _trans_diffuse_mask(pred_trans_1, trans_1, mask)
            pred_rotmats_1 = _rots_diffuse_mask(pred_rotmats_1, rotmats_1, mask)

        prot_traj.append((pred_trans_1, pred_rotmats_1))

        # Convert trajectories to atom37.
        atom37_traj = all_atom.transrot_to_atom37(prot_traj, res_mask)

        out_batch = {'pred_trans': pred_trans_1, 'pred_rotmats': pred_rotmats_1, 'rotmats_t': batch['rotmats_t'], 'pred_aatype': model_out['pred_aatype']}

        return atom37_traj, out_batch


    def sample_antibody(
            self,
            num_batch,
            num_res,
            model,
            num_timesteps=None,
            trans_1=None,
            rotmats_1=None,
            diffuse_mask=None,
            hotspot_mask=None,
            chain_idx=None,
            chain_group_idx=None,
            res_idx=None,
            aatype=None,
            motif_groups_mask=None,
            binder_motif_mask=None,
            pos_fixed_mask=None,
    ):
        res_mask = torch.ones(num_batch, num_res, device=self._device)

        # Set-up initial prior samples
        trans_0 = _centered_gaussian(num_batch, num_res, self._device) * self._trans_cfg.var_scale
        rotmats_0 = _uniform_so3(num_batch, num_res, self._device)

        if res_idx is None:
            res_idx = torch.arange(
                num_res,
                device=self._device,
                dtype=torch.float32)[None].repeat(num_batch, 1)
        batch = {
            'res_mask': res_mask,
            'diffuse_mask': diffuse_mask,
            'res_idx': res_idx,
            'chain_idx': chain_idx,
            'chain_group_idx': chain_group_idx,
            'trans_1': trans_1,
            'rotmats_1': rotmats_1
        }

        if hotspot_mask is not None:
            batch['hotspot_mask'] = hotspot_mask
        if aatype is not None:
            batch['aatype'] = aatype
        if motif_groups_mask is not None:
            batch['motif_groups_mask'] = motif_groups_mask
        if binder_motif_mask is not None:
            batch['binder_motif_mask'] = binder_motif_mask
        if pos_fixed_mask is not None:
            batch['pos_fixed_mask'] = pos_fixed_mask

        self._maybe_precompute_edge_motif(model, batch)

        pos_fixed_mask = batch['pos_fixed_mask']    # 1: framework, cdr; 0: antigen
        rotmats_0 = _rots_diffuse_mask(rotmats_0, rotmats_1, pos_fixed_mask)
        trans_0 = _trans_diffuse_mask(trans_0, trans_1, pos_fixed_mask)
        if torch.isnan(trans_0).any():
            raise ValueError('NaN detected in trans_0')

        # Set-up time
        if num_timesteps is None:
            num_timesteps = self._sample_cfg.num_timesteps
        ts = torch.linspace(self._cfg.min_t, 1.0, num_timesteps)
        t_1 = ts[0]

        if RETURN_FULL_ATOM37_TRAJ:
            prot_traj = [(trans_0, rotmats_0)]
        trans_t_1, rotmats_t_1 = trans_0, rotmats_0
        for i, t_2 in enumerate(ts[1:]):
            # Run model.
            batch['trans_t'] = trans_t_1
            batch['rotmats_t'] = rotmats_t_1

            batch['t'] = torch.ones((num_batch, 1), device=self._device) * t_1
            batch['so3_t'] = batch['t']
            batch['r3_t'] = batch['t']
            d_t = t_2 - t_1

            model_out = self._model_forward(model, batch)

            # Process model output.
            pred_trans_1 = model_out['pred_trans']
            pred_rotmats_1 = model_out['pred_rotmats']
            if self._cfg.self_condition:
                pos_fixed_mask = batch['pos_fixed_mask']
                batch['trans_sc'] = (pred_trans_1 * pos_fixed_mask[..., None] + trans_1 * (1 - pos_fixed_mask[..., None]))

            # Take reverse step
            trans_t_2 = self._trans_euler_step(d_t, t_1, pred_trans_1, trans_t_1)
            rotmats_t_2 = self._rots_euler_step(d_t, t_1, pred_rotmats_1, rotmats_t_1)

            pos_fixed_mask = batch['pos_fixed_mask']
            trans_t_2 = _trans_diffuse_mask(trans_t_2, trans_1, pos_fixed_mask)
            rotmats_t_2 = _rots_diffuse_mask(rotmats_t_2, rotmats_1, pos_fixed_mask)

            if RETURN_FULL_ATOM37_TRAJ:
                prot_traj.append((trans_t_2, rotmats_t_2))
            trans_t_1, rotmats_t_1 = trans_t_2, rotmats_t_2
            t_1 = t_2

        # We only integrated to min_t, so need to make a final step
        t_1 = ts[-1]
        batch['trans_t'] = trans_t_1
        batch['rotmats_t'] = rotmats_t_1
        batch['t'] = torch.ones((num_batch, 1), device=self._device) * t_1
        model_out = self._model_forward(model, batch)
        pred_trans_1 = model_out['pred_trans']
        pred_rotmats_1 = model_out['pred_rotmats']

        if trans_1 is not None and rotmats_1 is not None:
            pos_fixed_mask = batch['pos_fixed_mask']
            pred_trans_1 = _trans_diffuse_mask(pred_trans_1, trans_1, pos_fixed_mask)
            pred_rotmats_1 = _rots_diffuse_mask(pred_rotmats_1, rotmats_1, pos_fixed_mask)

        if RETURN_FULL_ATOM37_TRAJ:
            prot_traj.append((pred_trans_1, pred_rotmats_1))

        if RETURN_FULL_ATOM37_TRAJ:
            atom37_traj = all_atom.transrot_to_atom37(prot_traj, res_mask)
        else:
            atom37_traj = all_atom.transrot_to_atom37(
                [(pred_trans_1, pred_rotmats_1)], res_mask
            )

        out_batch = {'pred_trans': pred_trans_1, 'pred_rotmats': pred_rotmats_1, 'rotmats_t': batch['rotmats_t'], 'pred_aatype': model_out['pred_aatype']}

        return atom37_traj, out_batch
