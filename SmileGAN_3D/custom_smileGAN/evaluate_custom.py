import numpy as np
from scipy.linalg import sqrtm
from .model_custom import sample_z
import torch

__author__ = "Zhijian Yang"
__copyright__ = "Copyright 2019-2020 The CBICA & SBIA Lab"
__credits__ = ["Zhijian Yang"]
__license__ = "See LICENSE file"
__version__ = "0.1.0"
__maintainer__ = "Zhijian Yang"
__email__ = "zhijianyang@outlook.com"
__status__ = "Development"

## calculate wasserstein distance assuming independent ROIs
def cal_w_distance(mean_1, mean_2, std_1, std_2):
    std_1 = np.clip(std_1, 1e-6, None)
    std_2 = np.clip(std_2, 1e-6, None)
    distance = 0.0
    for i in range(mean_1.size):
        m_diff = (mean_1[i] - mean_2[i]) ** 2
        s1_sq = std_1[i] ** 2
        s2_sq = std_2[i] ** 2
        s_cross = 2 * std_1[i] * std_2[i]

        val = m_diff + s1_sq + s2_sq - s_cross
        if np.isfinite(val):
            distance += val
        else:
            distance += 1e6  # Penalize but avoid crash
    return float(distance)
    
## calculate wasserstein distance without assuming independent ROIs
def cal_w_distance_with_cov(mean_1, mean_2, std_1, std_2):
    try:
        cov_root = sqrtm(std_2)
        if np.any(np.isnan(cov_root)) or np.any(np.isinf(cov_root)):
            raise ValueError("Invalid sqrtm(std_2)")
        product = cov_root.dot(std_1).dot(cov_root)
        inter_term = sqrtm(product)
        if np.any(np.isnan(inter_term)) or np.any(np.isinf(inter_term)):
            raise ValueError("Invalid sqrtm(composed)")
        val = np.sum(np.square(mean_1 - mean_2)) + np.trace(std_1 + std_2 - 2 * inter_term)
        return float(np.real(val)) if np.isfinite(val) else 1e6
    except Exception as e:
        return 1e6  # fallback distance

## return mean wasserstein distance and wasserstein distance of each mapping direction
def cal_validate_distance(model, mean, std, eva_data, independent):
    predicted_z = model.predict_cluster(eva_data)
    cluster = [[] for _ in range(model.opt.ncluster)]
    adjusted_eva_data = eva_data.detach().cpu().numpy()

    distances = []

    for i in range(predicted_z.shape[0]):
        a = np.argmax(predicted_z[i])  # faster than .tolist().index(max())
        cluster[a].append(adjusted_eva_data[i])

    for j in range(model.opt.ncluster):
        if len(cluster[j]) > 1:
            cluster_data = np.array(cluster[j])
            cluster_mean = np.mean(cluster_data, axis=0)
            cluster_std = np.std(cluster_data, axis=0) if independent else np.cov(cluster_data.T)

            d = cal_w_distance(mean[j], cluster_mean, std[j], cluster_std) if independent else cal_w_distance_with_cov(mean[j], cluster_mean, std[j], cluster_std)

            distances.append(d if np.isfinite(d) else 1e9)
        else:
            distances.append(1e9)

    return np.mean(distances), distances
      
def eval_w_distances(real_X, real_Y, model, independent, device):
    predict_Y = []
    mean = []
    std = []

    for i in range(model.opt.ncluster):
        z, _ = sample_z(real_X, model.opt.ncluster, fix_class=i)
        pred = model.predict_Y(real_X, z.to(device)).detach().cpu().numpy()

        if pred.size == 0 or np.any(np.isnan(pred)) or np.any(np.isinf(pred)):
            return 1e9, [1e9] * model.opt.ncluster

        predict_Y.append(pred)

    for j in range(model.opt.ncluster):
        mu = np.mean(predict_Y[j], axis=0)
        sigma = np.std(predict_Y[j], axis=0) if independent else np.cov(np.transpose(predict_Y[j]))

        if np.any(np.isnan(mu)) or np.any(np.isnan(sigma)) or np.any(np.isinf(mu)) or np.any(np.isinf(sigma)):
            return 1e9, [1e9] * model.opt.ncluster

        mean.append(mu)
        std.append(sigma)

    max_distance, w_distances = cal_validate_distance(model, mean, std, real_Y, independent)

    if not np.isfinite(max_distance) or any([not np.isfinite(w) for w in w_distances]):
        return 1e9, [1e9] * model.opt.ncluster

    return max_distance, w_distances

# return clustering memberships of valY datapoints and quantity of subjects assigned to each subtype
def label_change(model, test_Y, opt):
    predicted_label=[]
    predicted_class=[0 for _ in range(opt.ncluster)]
    prediction=model.predict_cluster(test_Y)
    for i in range(prediction.shape[0]):
        label=prediction[i].tolist().index(max(prediction[i].tolist()))
        predicted_label.append(label)
        predicted_class[label]+=1
    return predicted_label, predicted_class