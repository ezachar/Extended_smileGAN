import os
import torch
import math
import torch.nn.functional as F
from collections import OrderedDict
from torch.autograd import Variable
from itertools import chain as ichain

from .networks_custom import define_Linear_Mapping, define_Linear_Clustering, define_Linear_Discriminator
from .custom_utils import flat_tensor, apply_covariate_correction, apply_data_normalization
from SmileGAN_3D.Unet.Unet_model import define_Linear_Unet


#####sample from discrete uniform random variable and construct SUB variable. 
def sample_z(real_X, ncluster, fix_class=-1):
    """
    sample from discrete uniform random variable and construct SUB variable.

    :param real_X, torch tensor with real data 
    :param ncluster: int, defined number of clusters
    :param fix_class: int, can be set to certain mapping directions to generate data in only one cluster,
                           set to -1 for random sampling from discrete uniform distribution

    :return tensor with sampled or selected mapping directions & 
            tensors with shape n*k (each row is a one-hot vector depending on sampled directions) 
    """
    Tensor = torch.FloatTensor
    z = Tensor(real_X.size(0), ncluster).fill_(0)
    z_idx = torch.empty(real_X.size(0), dtype=torch.long)
    if (fix_class == -1):
        z_idx = z_idx.random_(ncluster)
        z = z.scatter_(1, z_idx.unsqueeze(1), 1.)
    else:
        z_idx[:] = fix_class
        z = z.scatter_(1, z_idx.unsqueeze(1), 1.)
        z[0,fix_class]
    z_var = Variable(z)
    return z_var, z_idx

def criterion_GAN(pred, target_is_real):
    if target_is_real:
        target_var = Variable(pred.data.new(pred.shape[0]).long().fill_(0.))
        loss=F.cross_entropy(pred, target_var)
    else:
        target_var = Variable(pred.data.new(pred.shape[0]).long().fill_(1.))
        loss = F.cross_entropy(pred, target_var)
    return loss

class dotdict(dict):
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

class WarmupCosine:
    """
    Per-step LR schedule:
      1) Linear warmup: 0 → peak_lr over [0, warmup_steps)
      2) Cosine decay: peak_lr → floor_lr over [warmup_steps, total_train_steps]

    Args:
        peak_lr (float): LR reached exactly at the end of warmup.
        total_train_steps (int): Total number of optimizer updates (global steps).
        floor_lr_ratio (float): Final LR as a fraction of peak_lr (in [0, 1]).
                                Example: 0.2 means the last-step LR is 0.2 * peak_lr.
        warmup_steps (int): Number of steps to linearly ramp LR from 0 to peak_lr.
    """
    def __init__(self, peak_lr: float, total_train_steps: int, floor_lr_ratio: float, warmup_steps: int = 3000):
        self.peak_lr = float(peak_lr)
        self.total_train_steps = total_train_steps
        self.warmup_steps = warmup_steps
        # The LR at the end of training
        self.min_lr = self.peak_lr * float(floor_lr_ratio)

    def get_lr(self, global_step: int) -> float:
        """
        Compute the learning rate for a given global (optimizer) step.
        global_step is 0-indexed: 0, 1, 2, ...
        """
        if global_step < self.warmup_steps:
            if self.warmup_steps == 0:
                return self.peak_lr
            # Linear warmup 0 → base_lr
            return self.peak_lr * (global_step / float(self.warmup_steps))

        steps_into_cosine = global_step - self.warmup_steps
        cosine_span = self.total_train_steps - self.warmup_steps
        # Normalized progress in [0, 1]
        t = min(1.0, max(0.0, steps_into_cosine / float(cosine_span)))

        # cos_frac = 1 at start of cosine, 0 at the very end
        cos_frac = 0.5 * (1.0 + math.cos(math.pi * t))
        # Interpolate from peak_lr → min_lr as t goes 0 → 1
        return self.min_lr + (self.peak_lr - self.min_lr) * cos_frac


class SmileGAN_3D:
    def __init__(self, is_Encoder_frozen: bool, trained_unet_path: str):
        self.opt = None

        ##### define device of model training 
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.is_Encoder_frozen = is_Encoder_frozen

        self.trained_unet_path = trained_unet_path
        checkpoint = SmileGAN_3D._load_checkpoint(self.trained_unet_path, self.device)
        
        ##### definition of all networks
        trained_unet = define_Linear_Unet(in_channels=1, out_channels=1).to(self.device)
        self.netEncoder = trained_unet.encoder_block
        try:
            self.netEncoder.load_state_dict(checkpoint['netEncoder'], strict=True)
            print("Weights for Encoder loaded successfully.")
        except RuntimeError as e:
            print(f"Error loading weights for Encoder: {e}")

        self.netMapping = None
        self.netClustering= None
        self.netDiscriminator = None

        ##### definition of all optimizers
        self.optimizer_M = None
        self.optimizer_D = None

        ##### definition of all criterions
        self.criterionGAN = criterion_GAN
        self.criterionChange = F.l1_loss
        self.criterionCluster=F.cross_entropy

        # This is to stop computing ema variables
        self._global_step = 0

        # definition of scheduled optimizers
        self._sched_M = None
        self._sched_D = None

        if not self.is_Encoder_frozen:
            # definition of parameters to configure extra training mechanisms
            self.use_d_cooldown = True
            self.use_wd_fallback = True

            # definition of parameters for one time D's lr cooldown
            self._lr_scale_D = 1.0
            self._d_cooldown_applied = False
            self._cooldown_d_at = 0.65 # at what percent of total steps should the cooldown be activated

            # definition of parameters for WD fallback
            self._lr_scale_M = 1.0
            self._wd_fallback_applied = False
            self.wd_spike_k = 2.5 # tune between 2.5-3.5
            self.wd_ema_beta = 0.9 # used for smoothing
            self._wd_ema = None # EWMA exponentially weighted moving average of the proxy WD distance
            self._wd_absdev_ema = 0.0 # EWMA of absolute deviation
        else:
            # disable extra converge mechanisms
            self.use_d_cooldown = False
            self.use_wd_fallback = False



    def _set_optimizer_lr(self, optimizer: torch.optim.Optimizer, lr: float, history_lr: list[float] = None) -> None:
        """
        Set the same LR for all param groups in `optimizer`.
        If `history_lr` is provided (e.g., "_lr_hist_M"), append the LR to that list.
        """
        lr = float(lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        if isinstance(history_lr, list):
            history_lr.append(lr)

    def _init_schedulers(self):
        """
        Initialize per‑step Warmup→Cosine schedulers for M and D.
        """
        self._sched_M = WarmupCosine(self.opt.lr, self.opt.total_steps, self.opt.min_lr_ratio, self.opt.ema_warmup)
        self._sched_D = WarmupCosine(self.opt.lr/5., self.opt.total_steps, self.opt.min_lr_ratio, self.opt.ema_warmup)

        # Set initial LRs at step 0
        self._set_optimizer_lr(self.optimizer_M, self._sched_M.get_lr(self._global_step), self.opt._lr_hist_M)
        self._set_optimizer_lr(self.optimizer_D, self._sched_D.get_lr(self._global_step), self.opt._lr_hist_D)

    def _step_schedulers(self):
        if self._sched_M is not None:
            self._set_optimizer_lr(self.optimizer_M, self._sched_M.get_lr(self._global_step) * self._lr_scale_M, self.opt._lr_hist_M)

        if self._sched_D is not None:
            self._set_optimizer_lr(self.optimizer_D, self._sched_D.get_lr(self._global_step) * self._lr_scale_D, self.opt._lr_hist_D)


    def create(self, opt):
        self.opt = opt
        ## definition of all networks and send to GPU
        self.netMapping = define_Linear_Mapping(self.opt.nROI,self.opt.ncluster).to(self.device)
        self.netClustering = define_Linear_Clustering(self.opt.nROI,self.opt.ncluster).to(self.device)
        self.netDiscriminator = define_Linear_Discriminator(self.opt.nROI,self.opt.ncluster).to(self.device)

        ## definition of all optimizers
        if self.is_Encoder_frozen:
            self.optimizer_M = torch.optim.Adam(ichain(self.netMapping.parameters(), self.netClustering.parameters()),
                                            lr=self.opt.lr, betas=(self.opt.beta1, 0.999),weight_decay=2.5*1e-3)
        else:
            self.optimizer_M = torch.optim.Adam(
                ichain(self.netEncoder.parameters(), self.netMapping.parameters(), self.netClustering.parameters()),
                lr=self.opt.lr, betas=(self.opt.beta1, 0.999), weight_decay=2.5 * 1e-3)

        self.optimizer_D = torch.optim.Adam(ichain(self.netDiscriminator.parameters()),
                                        lr=self.opt.lr/5., betas=(self.opt.beta1, 0.999))

        if self.opt.use_lr_schedulers:
            self._init_schedulers()

    def _wd_proxy_from_logits(self, logits_real: torch.Tensor, logits_fake: torch.Tensor) -> float:
        """
        cross entropy-2logit-friendly WD proxy
        Args:
            logits_real (float): raw logit D(real)
            logits_fake (float): raw logit D(fake)
        Returns: proxy = mean(margin_real) - mean(margin_fake)
        """
        # class 0 = “real”, class 1 = “fake”
        mr = (logits_real[:, 0] - logits_real[:, 1]).mean()  # mean margin on real
        mf = (logits_fake[:, 0] - logits_fake[:, 1]).mean()  # mean margin on fake
        return float((mr - mf).detach().cpu())  # separation proxy

    def _update_wd_and_maybe_fallback(self, wd_now: float):
        """
        Args:
            wd_now (float): Estimation of WD
        """
        # This is for the first step
        if self._wd_ema is None:
            self._wd_ema = wd_now
            return

        # Update running stats
        self._wd_ema = self.wd_ema_beta * self._wd_ema + (1 - self.wd_ema_beta) * wd_now
        absdev = abs(wd_now - self._wd_ema)
        self._wd_absdev_ema = self.wd_ema_beta * self._wd_absdev_ema + (1 - self.wd_ema_beta) * absdev

        # Spike test
        threshold = self._wd_ema + self.wd_spike_k * self._wd_absdev_ema
        if (not self._wd_fallback_applied) and (wd_now > threshold):
            self._lr_scale_M *= 0.5  # halve Mapping/Clustering LR (by default)
            self._lr_scale_D *= 0.5  # halve Discriminator LR
            self._wd_fallback_applied = True

    def train_instance(self, x, real_y):
        if self.opt.use_lr_schedulers:
            self._step_schedulers()

        if not self.is_Encoder_frozen:
            x = self.encode_flat_data(x)
            real_y = self.encode_flat_data(real_y)
            if self.opt.covariate:
                x = apply_covariate_correction(x, self.opt.covariate, self.opt.correction_variables)
                real_y = apply_covariate_correction(real_y, self.opt.covariate, self.opt.correction_variables)
            x = torch.from_numpy(apply_data_normalization(x.detach().cpu().numpy(), self.opt.normalization_variables)).to(self.device)
            real_y = torch.from_numpy(apply_data_normalization(real_y.detach().cpu().numpy(), self.opt.normalization_variables)).to(self.device)

        z_var, z_index = sample_z(x, self.opt.ncluster)
        z_var, z_index = z_var.to(self.device), z_index.to(self.device)

        fake_y = self.netMapping(x, z_var) + x

        ## Discriminator loss
        pred_fake_y = self.netDiscriminator.forward(fake_y.detach())
        loss_D_fake_y = self.criterionGAN(pred_fake_y, False)
        pred_true_y = self.netDiscriminator.forward(real_y)
        loss_D_true_y = self.criterionGAN(pred_true_y, True)
        loss_D = 0.5 * (loss_D_fake_y + loss_D_true_y)

        ## update weights of discriminator
        self.optimizer_D.zero_grad()
        loss_D.backward()
        gnorm_D = torch.nn.utils.clip_grad_norm_(self.netDiscriminator.parameters(), self.opt.max_gnorm)
        self.opt.gnorm_D_norms.append(gnorm_D.item())
        self.optimizer_D.step()

        ## Mapping/Change/Cluster loss
        pred_fake_y = self.netDiscriminator.forward(fake_y)
        loss_mapping = self.criterionGAN(pred_fake_y, True)

        reconst_z_softmax,reconst_z = self.netClustering.forward(fake_y)
        cluster_loss = self.criterionCluster(reconst_z, z_index)

        change_loss= self.criterionChange(fake_y, x)
        loss_G = loss_mapping + self.opt.lam*cluster_loss + self.opt.mu*change_loss

        ## update weights of mapping and clustering function
        self.optimizer_M.zero_grad()
        loss_G.backward()

        gnorm_M = torch.nn.utils.clip_grad_norm_(self.netMapping.parameters(), self.opt.max_gnorm)
        self.opt.gnorm_M_norms.append(gnorm_M.item())
        self.optimizer_M.step()

        ## perform weight clipping
        for p in self.netMapping.parameters():
            p.data.clamp_(-self.opt.lipschitz_k, self.opt.lipschitz_k)
        for p in self.netClustering.parameters():
            p.data.clamp_(-self.opt.lipschitz_k, self.opt.lipschitz_k)

        # Update global step
        self._global_step += 1

        # --- One-time D cooldown @ ~65% progress ---
        if self.use_d_cooldown:
            if not self._d_cooldown_applied and (self._global_step >= int(self._cooldown_d_at * self.opt.total_steps)):
                self._lr_scale_D = 0.5  # halve D LR from now on
                self._d_cooldown_applied = True

        # --- WD fallback ---
        if self.use_wd_fallback and self._global_step > self.opt.total_steps * 0.005: # can probably add this percentage in a variable
            wd_now = self._wd_proxy_from_logits(pred_true_y, pred_fake_y)
            self._update_wd_and_maybe_fallback(wd_now)

        ## Return dicts
        losses=OrderedDict([('Discriminator_loss', loss_D.item()),('Mapping_loss', loss_mapping.item()),('loss_change', change_loss.item()),('loss_cluster', cluster_loss.item()),('G_loss', loss_G.item())])

        return losses

    def predict_cluster(self,real_y):
        prediction, z = self.netClustering.forward(real_y)
        prediction = prediction.detach().cpu().numpy()
        return prediction


    def predict_Y(self, x, z):
        return self.netMapping(x, z) + x

    def encode_flat_data(self, x):
        x = self.netEncoder(x)[0] # this returns a tuple of (Encoder_output, skip_connections)
        x = flat_tensor(x)
        x = x.to(self.device)
        return x

    
    def save(self, save_dir, chk_name):
        chk_path = os.path.join(save_dir, chk_name)
        checkpoint = {
            'netEncoder':self.netEncoder.state_dict(),
            'netMapping':self.netMapping.state_dict(),
            'netDiscriminator':self.netDiscriminator.state_dict(),
            'netClustering':self.netClustering.state_dict(),
            'optimizer_D':self.optimizer_D.state_dict(),
            'optimizer_M':self.optimizer_M.state_dict(),
        }
        checkpoint.update(self.opt)
        torch.save(checkpoint, chk_path)

    def load_opt(self, checkpoint):
        self.opt = dotdict({})
        for key in checkpoint.keys():
            if key not in ['netEncoder', 'netMapping', 'netDiscriminator', 'netClustering', 'optimizer_M', 'optimizer_D']:
                self.opt[key] = checkpoint[key]
        
    @staticmethod
    def _load_checkpoint(chk_path, device):
        return torch.load(chk_path, map_location=device, weights_only=False)


    ## load trained model
    def load(self, chk_path):
        checkpoint = self._load_checkpoint(chk_path, self.device)
        self.load_opt(checkpoint)
        ##### definition of all networks and send to device
        self.netMapping = define_Linear_Mapping(self.opt.nROI,self.opt.ncluster).to(self.device)
        self.netClustering = define_Linear_Clustering(self.opt.nROI,self.opt.ncluster).to(self.device)
        self.netDiscriminator = define_Linear_Discriminator(self.opt.nROI,self.opt.ncluster).to(self.device)

        ##### definition of all optimizers
        if self.is_Encoder_frozen:
            self.optimizer_M = torch.optim.Adam(ichain(self.netMapping.parameters(), self.netClustering.parameters()),
                                                lr=self.opt.lr, betas=(self.opt.beta1, 0.999), weight_decay=2.5 * 1e-3)
        else:
            self.optimizer_M = torch.optim.Adam(
                ichain(self.netEncoder.parameters(), self.netMapping.parameters(), self.netClustering.parameters()),
                lr=self.opt.lr, betas=(self.opt.beta1, 0.999), weight_decay=2.5 * 1e-3)

        self.optimizer_D = torch.optim.Adam(ichain(self.netDiscriminator.parameters()),
                                        lr=self.opt.lr/5., betas=(self.opt.beta1, 0.999))

        if self.opt.use_lr_schedulers:
            self._init_schedulers()

        if not self.is_Encoder_frozen:
            self.netEncoder.load_state_dict(checkpoint['netEncoder'])
        self.netMapping.load_state_dict(checkpoint['netMapping'])
        self.netDiscriminator.load_state_dict(checkpoint['netDiscriminator'])
        self.netClustering.load_state_dict(checkpoint['netClustering'])
        self.optimizer_D.load_state_dict(checkpoint['optimizer_D'])
        self.optimizer_M.load_state_dict(checkpoint['optimizer_M'])
