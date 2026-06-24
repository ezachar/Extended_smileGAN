import time
import os
import json
import csv
import torch
import numpy as np
from tqdm import tqdm
from .image_dataloader import Load_numpy_batch, Load_batch_through_encoder
from .model_custom import SmileGAN_3D
from .evaluate_custom import eval_w_distances, label_change
from .custom_utils import split_files_by_diagnosis, parse_train_data, parse_train_data_after_encoder, parse_validation_data, lsort

class dotdict(dict):
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


class Smile_GAN_train_3D():
    def __init__(self, ncluster, start_saving_epoch, max_epoch, WD_threshold, AQ_threshold,
        cluster_loss_threshold, is_Encoder_frozen, trained_unet_path, diagnosis_path, dataset_path, use_lr_schedulers, lam=9, mu=5, batchSize=25, lipschitz_k = 0.5,
        beta1 = 0.5, lr = 0.0002, max_gnorm = 100, eval_freq = 25, save_epoch_freq = 5, print_freq = 1000):
        self.opt=dotdict({})
        self.opt.ncluster = ncluster
        self.opt.start_saving_epoch = start_saving_epoch
        self.opt.max_epoch = max_epoch
        self.opt.WD_threshold = WD_threshold
        self.opt.AQ_threshold = AQ_threshold
        self.opt.cluster_loss_threshold = cluster_loss_threshold
        self.opt.lam = lam
        self.opt.mu = mu
        self.opt.batchsize = batchSize
        self.opt.lipschitz_k = lipschitz_k
        self.opt.beta1 = beta1
        self.opt.lr = lr
        self.opt.max_gnorm = max_gnorm
        self.opt.save_epoch_freq = save_epoch_freq
        self.opt.print_freq = print_freq
        self.opt.eval_freq = eval_freq

        # define device for data
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Custom added variables
        self.opt.use_lr_schedulers = use_lr_schedulers
        self.diagnosis_path = diagnosis_path # SmileGAN_3D_training_data.csv / full path
        self.dataset_path = dataset_path # Datasets/Scaled_train_data'

        # Convergance loss tracker 
        self.flag_counter = 0

        self.cumulative_losses_withflag = []
        self.cumulative_losses_withoutflag = []


        self.is_Encoder_frozen = is_Encoder_frozen
        self.trained_unet_path = trained_unet_path
        self.opt.total_steps = 1500000
        # self.opt.total_steps = max_epoch * 500 # 7000000 (= epochs * steps_per_epoch) (14.000 * 500)
        self.opt.min_lr_ratio = 0.2

    def print_log(self, result_f, message):
        result_f.write(message+"\n")
        result_f.flush()
        print(message)

    def format_log(self, epoch, epoch_iter, measures, t, prefix=True):
        message = '(epoch: %d, iters: %d, time: %.3f) ' % (epoch, epoch_iter, t)
        if not prefix:
            message = ' ' * len(message)
        for key, value in measures.items():
            message += '%s: %.4f ' % (key, value)
        return message

    # data are a list of files(.npy)
    def parse_data(self, data, random_seed, data_fraction, model, covariate):
        CN_list, PT_list = split_files_by_diagnosis(data, self.diagnosis_path)

        print("Preparing training datasets for SmileGAN_3D")
        cn_set = Load_numpy_batch(self.dataset_path, CN_list, self.opt.batchsize) # (295, 1, 80, 96, 80)
        pt_set = Load_numpy_batch(self.dataset_path, PT_list, self.opt.batchsize) # (602, 1, 80, 96, 80)

        cn_eval_data = Load_batch_through_encoder(cn_set, self.opt.batchsize, self.device, model) # (295, 150)
        pt_eval_data = Load_batch_through_encoder(pt_set, self.opt.batchsize, self.device, model) # (602, 150)

        cn_train_dataset, pt_train_dataset, normalization_variables, correction_variables = parse_train_data_after_encoder(cn_eval_data, pt_eval_data, covariate, random_seed, data_fraction, self.opt.batchsize)
        self.opt.normalization_variables = normalization_variables
        self.opt.correction_variables = correction_variables

        if not self.is_Encoder_frozen:
            # we just override the train datasets to avoid running parse_train_data_after_encoder twice
            cn_train_dataset, pt_train_dataset = parse_train_data(cn_set, pt_set, random_seed, data_fraction, self.opt.batchsize)
            self.opt.ema_normalization_variables = normalization_variables

        print("Preparing evaluation datasets for SmileGAN_3D")
        cn_eval_dataset, pt_eval_dataset = parse_validation_data(cn_eval_data, pt_eval_data, covariate, correction_variables, normalization_variables)
        self.opt.pt_eval_dataset = pt_eval_dataset
        cn_eval_dataset, pt_eval_dataset = cn_eval_dataset.to(self.device), pt_eval_dataset.to(self.device)

        self.opt.n_val_data = pt_eval_dataset.shape[0]
        self.opt.nROI = pt_eval_dataset.shape[1]
        self.opt.covariate = covariate if covariate else False

        return cn_train_dataset, pt_train_dataset, cn_eval_dataset, pt_eval_dataset


    # not_conv_flag is False if model doesn't converge so we don't load previous model weights
    def train(self, model_name, save_dir, random_seed, not_conv_flag, data_fraction, verbose, covariate, independent_ROI = True):
        if verbose: result_f = open("%s/results.txt" % save_dir, 'w')

        #create model_v2
        model = SmileGAN_3D(self.is_Encoder_frozen, self.trained_unet_path)
        success_streak = 0

        data = lsort(self.dataset_path)
        cn_train_dataset, pt_train_dataset, eval_X, eval_Y = self.parse_data(data, random_seed, data_fraction, model, covariate)
        cn_iter = iter(cn_train_dataset)

        # for debug logging
        self.opt._lr_hist_M = []
        self.opt._lr_hist_D = []

        model.create(self.opt)

        total_steps = 0
        print_start_time = time.time()
        max_distance_list = [0,0] ##### number of consecutive epochs with max_wd < threshold
        aq_loss_cluster_list = [[0 for _ in range(4)] for _ in range(2)] ##### number of consecutive epochs with aq and cluster_loss < threshold
        early_retrain_list = [0 for _ in range(10)]

        savetime=0 ##### keep track of number of times that stopping criteria is satisfied if choosing not to stop model
        predicted_label_past=np.zeros(self.opt.n_val_data) ##### keep track of assigned clustering membership in epochs
        if not verbose:
            pbar = tqdm(total = self.opt.max_epoch)
        for epoch in range(1, self.opt.max_epoch + 1):
            if not verbose:
                pbar.update(1)
            epoch_iter = 0

            epoch_losses = []
            # for debug logging
            self.opt.gnorm_D_norms = []
            self.opt.gnorm_M_norms = []
            for real_Y in pt_train_dataset:
                real_X = next(cn_iter)

                total_steps += self.opt.batchsize
                epoch_iter += self.opt.batchsize

                real_X, real_Y = real_X.to(self.device), real_Y.to(self.device)
                
                losses = model.train_instance(real_X, real_Y)
                epoch_losses.append(losses)

                if total_steps % self.opt.print_freq == 0:
                    t = (time.time() - print_start_time) / self.opt.batchsize
                    if verbose:
                        self.print_log(result_f, self.format_log(epoch, epoch_iter, losses, t))
                        print_start_time = time.time()

            # Compute average losses AFTER all batches are done
            avg_losses = {}
            for key in epoch_losses[0]:
                avg_losses[key] = float(np.mean([loss[key] for loss in epoch_losses]))

            _output_dir = os.path.join(save_dir, 'loss_batches')
            # Save every 5 epochs
            if epoch % 5 == 0:
                if not_conv_flag:
                    self.cumulative_losses_withoutflag.append({"epoch": epoch, **avg_losses})
                    self.save_losses(self.cumulative_losses_withoutflag, _output_dir, not_conv_flag, random_seed)
                else:
                    self.cumulative_losses_withflag.append({"epoch": epoch, **avg_losses})
                    self.save_losses(self.cumulative_losses_withflag, _output_dir, not_conv_flag, random_seed)

            if epoch % self.opt.save_epoch_freq == 0 and verbose:
                self.print_log(result_f, 'saving the model at the end of epoch %d.' % (epoch))
                model.save(save_dir,'latest')

            if epoch % self.opt.eval_freq == 0:
                t = time.time()
                
                predicted_label,predicted_class = label_change(model,eval_Y,self.opt)
                total_label_change = np.count_nonzero(np.absolute(np.array(predicted_label)-np.array(predicted_label_past))) 
                predicted_label_past = predicted_label
                max_distance, w_distances = eval_w_distances(eval_X, eval_Y, model, independent_ROI, self.device)
                max_distance_list.append(max_distance)
                max_distance_list.pop(0)
                aq_loss_cluster_list[0].append(total_label_change)
                aq_loss_cluster_list[1].append(losses['loss_cluster'])
                early_retrain_list.append(losses['loss_cluster'])
                for _ in range(2):
                    aq_loss_cluster_list[_].pop(0) 
                early_retrain_list.pop(0)

                ok_wd = (float(max_distance) < self.opt.WD_threshold) and (float(max(max_distance_list)) < self.opt.WD_threshold)
                ok_aq = np.median(aq_loss_cluster_list[0]) < self.opt.AQ_threshold
                ok_cl = np.median(aq_loss_cluster_list[1]) < self.opt.cluster_loss_threshold

                # Save the stop training metrics
                convergence_metrics = {
                    "epoch": epoch,
                    "max_distance": float(max_distance),
                    "label_change": int(total_label_change),
                    "cluster_loss": float(losses['loss_cluster']),
                    "max_WD_last_2": float(max(max_distance_list)),
                    "max_AQ_last_4": int(max(aq_loss_cluster_list[0])),
                    "max_cluster_loss_last_4": float(max(aq_loss_cluster_list[1])),
                    "min_cluster_loss_last_10": float(min(early_retrain_list)),
                    "converged_this_epoch": (
                            max(max_distance_list) < self.opt.WD_threshold and
                            max(aq_loss_cluster_list[0]) < self.opt.AQ_threshold and
                            max(aq_loss_cluster_list[1]) < self.opt.cluster_loss_threshold and
                            epoch > self.opt.start_saving_epoch
                    ),
                    "mean_D_norm": self.safe_mean(self.opt.gnorm_D_norms, default=0.0),
                    "max_D_norm": self.safe_max(self.opt.gnorm_D_norms, default=0.0),
                    "mean_M_norm": self.safe_mean(self.opt.gnorm_M_norms, default=0.0),
                    "max_M_norm": self.safe_max(self.opt.gnorm_M_norms, default=0.0),
                    "mean_lr_M": self.safe_mean(self.opt._lr_hist_M, default=self.opt.lr),
                    "mean_lr_D": self.safe_mean(self.opt._lr_hist_D, default=self.opt.lr),
                    "WD_converged": ok_wd,
                    "AQ_converged": ok_aq,
                    "Cluster_loss_converged": ok_cl
                }

                self.opt._lr_hist_M = []
                self.opt._lr_hist_D = []

                self.save_convergence_logs(save_dir, not_conv_flag, random_seed, convergence_metrics)

                t = time.time() - t
                res_str_list = ["[%d], Mean_W_Distance: %.4f, TIME: %.4f" % (epoch,max_distance, t)]
                res_str_list.extend(['W_Distances: %s' % [round(ele, 4) for ele in w_distances],'Subtype_Quantity: %s' %predicted_class])

                if min(early_retrain_list) > 0.4:
                    return False

                if len(w_distances) == model.opt.ncluster and epoch > self.opt.start_saving_epoch:
                    if ok_wd and ok_aq and ok_cl:
                        success_streak += 1
                    else:
                        success_streak = 0

                    if success_streak >= 3:
                        savetime += 1
                        model.save(save_dir, model_name)
                        if not verbose: pbar.close()
                        res_str_list += ["*** Stopping Criterion Satisfied ***"]
                        res_str = "\n".join(["-"*60] + res_str_list + ["-"*60])
                        if verbose:
                            self.print_log(result_f, res_str)
                            result_f.close()
                        return True

                res_str = "\n".join(["-"*60] + res_str_list + ["-"*60])
                res_str_list += ["*** Max iteration reached and criterion not satisfied ***"]
                if verbose:  
                    self.print_log(result_f, res_str)
        if verbose: result_f.close()
        if not verbose: pbar.close()
        return False
    

    def save_losses(self, losses, output_dir, not_conv_flag, random_seed):
        os.makedirs(output_dir, exist_ok=True)
        flag_type = "withoutflag" if not_conv_flag else "withflag"
        filename = f'{output_dir}/losses_{self.flag_counter}_{flag_type}{random_seed}.json'
        with open(filename, 'w') as f:
            json.dump(losses, f, indent=2)

    def save_convergence_logs(self, output_dir, not_conv_flag, random_seed, convergence_metrics):
        flag_type = "withoutflag" if not_conv_flag else "withflag"
        log_folder = os.path.join(output_dir, f'convergence_logs_{flag_type}_fold{random_seed}')
        os.makedirs(log_folder, exist_ok=True)
        log_file = os.path.join(log_folder, "convergence_logs.csv")
        file_exists = os.path.exists(log_file)

        # Convert numpy types to pure Python for CSV
        clean_metrics = {
            k: v.item() if hasattr(v, "item") else v
            for k, v in convergence_metrics.items()
        }

        with open(log_file, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=clean_metrics.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(clean_metrics)

    def safe_mean(self, x, default=float("nan")):
        return float(np.mean(x)) if len(x) else default

    def safe_max(self, x, default=float("nan")):
        return float(np.max(x)) if len(x) else default